"""
conformal_detector.py -- Split Conformal Prediction for Anomaly Detection
================================================================================

Provides calibrated p-values with finite-sample coverage guarantees (Vovk et al., 2005).

Given a calibration set of normal scores, computes non-conformity quantiles.
For new windows: p-value = fraction of calibration scores >= test score.
If p-value < alpha -> anomaly with guarantee P(FP) <= alpha.

Key advantage over raw thresholds:
  - Distribution-free: no Gaussian/parametric assumptions
  - Finite-sample valid: works with any sample size
  - Calibrated: actual FPR matches target FPR

Usage:
    detector = ConformalAnomalyDetector(alpha=0.05)
    detector.calibrate(val_normal_scores)  # numpy array of normal scores
    results = detector.predict(test_scores)
    # results['is_anomaly'] = bool array
    # results['p_values'] = float array
    # results['alpha'] = significance level used

Evaluation:
    metrics = detector.evaluate(test_scores, test_labels)
    # metrics['coverage'] = fraction of normals NOT flagged (should be >= 1-alpha)
    # metrics['avg_pvalue_normal'] = mean p-value for normal windows
    # metrics['avg_pvalue_attack'] = mean p-value for attack windows
    # metrics['f1'], metrics['precision'], metrics['recall']
"""

from __future__ import annotations

import logging
import os
from collections import deque

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)

SEED = 42


# ----------------------------------------
# Split Conformal Anomaly Detector
# ----------------------------------------

class ConformalAnomalyDetector:
    """Distribution-free anomaly detector via split conformal prediction.

    Calibrates on a held-out set of normal (in-distribution) anomaly scores
    and produces p-values with finite-sample coverage guarantee:
        P(false positive) <= alpha  for any score distribution.

    Args:
        alpha: significance level (default 0.05 = 5% target FPR).
    """

    def __init__(self, alpha: float = 0.05) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.cal_scores: np.ndarray | None = None
        self.n_cal: int = 0
        self.quantile_threshold: float = 0.0

    def calibrate(self, cal_scores: np.ndarray) -> None:
        """Calibrate on normal (in-distribution) anomaly scores.

        Stores sorted calibration scores and computes the conformal quantile
        at level (1 - alpha) using the 'higher' interpolation method for
        finite-sample validity.

        Args:
            cal_scores: 1-D array of anomaly scores from the calibration set
                        (should contain only normal / in-distribution windows).
        """
        cal_scores = np.asarray(cal_scores, dtype=np.float64).ravel()
        if len(cal_scores) < 2:
            raise ValueError(
                f"Need at least 2 calibration scores, got {len(cal_scores)}"
            )

        self.cal_scores = np.sort(cal_scores)
        self.n_cal = len(self.cal_scores)
        self.quantile_threshold = float(
            np.quantile(self.cal_scores, 1 - self.alpha, method="higher")
        )
        logger.info(
            "Calibrated on %d scores | alpha=%.3f | q_hat=%.6f",
            self.n_cal, self.alpha, self.quantile_threshold,
        )

    def predict(self, test_scores: np.ndarray) -> dict:
        """Compute conformal p-values and anomaly predictions.

        For each test score *s* the p-value is::

            p = (#{cal scores >= s} + 1) / (n_cal + 1)

        The +1 ensures finite-sample validity (Vovk et al., 2005).

        Args:
            test_scores: 1-D array of anomaly scores for test windows.

        Returns:
            dict with keys:
                p_values            -- (N,) conformal p-values
                is_anomaly          -- (N,) boolean predictions
                alpha               -- significance level used
                quantile_threshold  -- calibration quantile
        """
        if self.cal_scores is None:
            raise RuntimeError("Must call calibrate() before predict()")

        test_scores = np.asarray(test_scores, dtype=np.float64).ravel()

        # Vectorised via searchsorted on the sorted calibration array.
        # searchsorted(..., side='left') returns the first index where the
        # value could be inserted; n_cal - that index = count of cal >= s.
        counts_ge = self.n_cal - np.searchsorted(
            self.cal_scores, test_scores, side="left"
        )
        p_values = (counts_ge + 1) / (self.n_cal + 1)
        is_anomaly = p_values < self.alpha

        return {
            "p_values": p_values,
            "is_anomaly": is_anomaly,
            "alpha": self.alpha,
            "quantile_threshold": self.quantile_threshold,
        }

    def evaluate(
        self,
        test_scores: np.ndarray,
        test_labels: np.ndarray,
    ) -> dict:
        """Evaluate conformal predictions against ground-truth labels.

        Args:
            test_scores: (N,) anomaly scores.
            test_labels: (N,) binary labels (0=normal, 1=attack).

        Returns:
            dict with coverage, F1, precision, recall, PR-AUC,
            avg p-values per class, and conditional coverage.
        """
        test_labels = np.asarray(test_labels).ravel()
        results = self.predict(test_scores)
        preds = results["is_anomaly"].astype(int)
        p_values = results["p_values"]

        normal_mask = test_labels == 0
        attack_mask = test_labels == 1
        n_normal = int(normal_mask.sum())
        n_attack = int(attack_mask.sum())

        # Coverage = fraction of normals NOT flagged (should be >= 1 - alpha)
        coverage = (
            float((preds[normal_mask] == 0).sum() / n_normal)
            if n_normal > 0 else 1.0
        )

        # Standard classification metrics
        f1 = float(f1_score(test_labels, preds, zero_division=0))
        prec = float(precision_score(test_labels, preds, zero_division=0))
        rec = float(recall_score(test_labels, preds, zero_division=0))

        # PR-AUC using (1 - p_value) as the ranking score
        pr_prec_arr, pr_rec_arr, _ = precision_recall_curve(
            test_labels, 1.0 - p_values,
        )
        pr_auc = float(auc(pr_rec_arr, pr_prec_arr))

        # Average p-values per class
        avg_pv_normal = float(p_values[normal_mask].mean()) if n_normal > 0 else 0.0
        avg_pv_attack = float(p_values[attack_mask].mean()) if n_attack > 0 else 0.0

        # Conditional coverage per unique label value
        conditional_coverage: dict[int, float] = {}
        for lbl in np.unique(test_labels):
            mask = test_labels == lbl
            if lbl == 0:
                conditional_coverage[int(lbl)] = float(
                    (preds[mask] == 0).sum() / mask.sum()
                )
            else:
                conditional_coverage[int(lbl)] = float(
                    (preds[mask] == 1).sum() / mask.sum()
                )

        return {
            "alpha": self.alpha,
            "n_cal": self.n_cal,
            "quantile_threshold": self.quantile_threshold,
            "coverage": coverage,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "pr_auc": pr_auc,
            "avg_pvalue_normal": avg_pv_normal,
            "avg_pvalue_attack": avg_pv_attack,
            "conditional_coverage": conditional_coverage,
            "n_test": len(test_labels),
            "n_normal": n_normal,
            "n_attack": n_attack,
        }

    def predict_with_scenarios(
        self,
        test_scores: np.ndarray,
        test_labels: np.ndarray,
        scenario_ids: np.ndarray,
    ) -> dict:
        """Predict and compute per-scenario detection metrics.

        Args:
            test_scores:  (N,) anomaly scores.
            test_labels:  (N,) binary labels.
            scenario_ids: (N,) scenario identifiers (e.g. "s1_cryptominer").

        Returns:
            dict with standard predict() results plus 'per_scenario':
                {scenario: {n_windows, n_attack, n_detected, recall, avg_pvalue}}
        """
        results = self.predict(test_scores)
        preds = results["is_anomaly"]
        p_values = results["p_values"]
        scenario_ids = np.asarray(scenario_ids)

        per_scenario: dict[str, dict] = {}
        for scen in np.unique(scenario_ids):
            mask = scenario_ids == scen
            scen_labels = np.asarray(test_labels)[mask]
            scen_preds = preds[mask]
            scen_pv = p_values[mask]

            attack_mask = scen_labels == 1
            n_attack = int(attack_mask.sum())
            n_detected = int(scen_preds[attack_mask].sum()) if n_attack > 0 else 0
            scen_recall = n_detected / n_attack if n_attack > 0 else float("nan")
            avg_pv = (
                float(scen_pv[attack_mask].mean()) if n_attack > 0 else float("nan")
            )

            per_scenario[str(scen)] = {
                "n_windows": int(mask.sum()),
                "n_attack": n_attack,
                "n_detected": n_detected,
                "recall": scen_recall,
                "avg_pvalue": avg_pv,
            }

        results["per_scenario"] = per_scenario
        return results


# ----------------------------------------
# Adaptive Conformal Detector (online / streaming)
# ----------------------------------------

class AdaptiveConformalDetector(ConformalAnomalyDetector):
    """Online conformal detector that recalibrates from a sliding buffer.

    Maintains a circular buffer of recent scores labelled as normal
    (via optional feedback) and periodically recomputes the conformal
    quantile so the detector adapts to distributional drift.

    Args:
        alpha:              significance level.
        buffer_size:        max calibration scores to retain (default 1440 = 24h @ 1-min windows).
        recalibrate_every:  recompute quantile every N updates (default 360 = 6h).
    """

    def __init__(
        self,
        alpha: float = 0.05,
        buffer_size: int = 1440,
        recalibrate_every: int = 360,
    ) -> None:
        super().__init__(alpha=alpha)
        self.buffer_size = buffer_size
        self.recalibrate_every = recalibrate_every
        self._buffer: deque[float] = deque(maxlen=buffer_size)
        self._update_count: int = 0

    def update(
        self,
        new_score: float,
        is_feedback_normal: bool | None = None,
    ) -> None:
        """Ingest a new score and optionally recalibrate.

        Args:
            new_score:          latest anomaly score.
            is_feedback_normal: if True or None, score is added to the
                                calibration buffer (assumed normal).
                                If False, the score is skipped.
        """
        if is_feedback_normal is None or is_feedback_normal:
            self._buffer.append(float(new_score))

        self._update_count += 1

        if (
            self._update_count % self.recalibrate_every == 0
            and len(self._buffer) >= 10
        ):
            buf_array = np.array(self._buffer, dtype=np.float64)
            self.calibrate(buf_array)
            logger.info(
                "AdaptiveConformal recalibrated at update %d (buffer=%d)",
                self._update_count, len(self._buffer),
            )


# ----------------------------------------
# Standalone evaluation
# ----------------------------------------

def _load_evaluation_data() -> tuple[
    dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray
]:
    """Load saved test scores, reproduce the train/val/test split, and return
    everything needed for conformal evaluation.

    Returns:
        score_dict:    {model_name: (N_test,) scores}
        y_test:        (N_test,) labels
        val_normal_idx: indices of normal validation windows in the full dataset
        scenario_test: (N_test,) scenario strings
    """
    from src.config import ALL_FEATURES  # noqa: F401 (used by parquet column selection, SAVE_DIR)
    PROJECT_ROOT,
    PROJECT_ROOT,

    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    y = df["label"].values.astype(np.int64)
    scenarios = (
        df["scenario"].values
        if "scenario" in df.columns
        else np.full(len(df), "")
    )

    # Reproduce train/val/test split (same as cross_model_ensemble.py)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)

    val_idx = normal_idx[n_train : n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val :]
    np.random.seed(SEED)
    perm_attack = np.random.permutation(attack_idx)
    test_idx = np.concatenate([test_normal_idx, perm_attack])

    y_test = y[test_idx]
    scenario_test = scenarios[test_idx]

    # Discover all score files that match test set length
    score_files = {
        "attn_base":        "scores_attn_base_test.npy",
        "attn_ext":         "scores_attn_ext_test.npy",
        "deepsad_mahal":    "scores_deepsad_mahal_test.npy",
        "deepsad_maxnorm":  "scores_deepsad_maxnorm_test.npy",
        "usad_base":        "scores_usad_base_test.npy",
        "usad_ext":         "scores_usad_ext_test.npy",
    }

    score_dict: dict[str, np.ndarray] = {}
    for name, fname in score_files.items():
        path = os.path.join(SAVE_DIR, fname)
        if os.path.exists(path):
            scores = np.load(path)
            if len(scores) == len(y_test):
                score_dict[name] = scores
            else:
                logger.warning(
                    "Skipping %s: length %d != y_test %d",
                    name, len(scores), len(y_test),
                )

    if not score_dict:
        raise FileNotFoundError("No matching score files found in models/saved/")

    return score_dict, y_test, val_idx, scenario_test


def run_conformal_evaluation() -> pd.DataFrame:
    """Run conformal prediction on all saved score files and print results.

    For each model and each alpha in {0.05, 0.01}:
      - Calibrates on the first half of test-normal scores
      - Evaluates coverage, F1, precision, recall, PR-AUC
      - Prints per-scenario breakdown
      - Saves aggregate results to ``models/saved/conformal_results.csv``

    Returns:
        DataFrame with one row per (model, alpha).
    """
    score_dict, y_test, val_idx, scenario_test = _load_evaluation_data()

    alphas = [0.05, 0.01]
    rows: list[dict] = []

    normal_test_mask = y_test == 0
    normal_test_indices = np.where(normal_test_mask)[0]
    n_cal = len(normal_test_indices) // 2
    cal_indices = normal_test_indices[:n_cal]

    for model_name, test_scores in sorted(score_dict.items()):
        cal_scores = test_scores[cal_indices]

        for alpha in alphas:
            detector = ConformalAnomalyDetector(alpha=alpha)
            detector.calibrate(cal_scores)

            metrics = detector.evaluate(test_scores, y_test)
            scenario_results = detector.predict_with_scenarios(
                test_scores, y_test, scenario_test,
            )

            # Check if model is well-calibrated: coverage should be
            # at least 90% of the target (1 - alpha).
            coverage_floor = (1 - alpha) * 0.90
            is_calibrated = metrics["coverage"] >= coverage_floor

            if not is_calibrated:
                logger.warning(
                    "Model %s (alpha=%.2f): coverage %.4f < %.4f "
                    "(90%% of target %.2f) — marking as uncalibrated",
                    model_name, alpha, metrics["coverage"],
                    coverage_floor, 1 - alpha,
                )

            row = {
                "model": model_name,
                "alpha": alpha,
                "n_cal": metrics["n_cal"],
                "coverage": metrics["coverage"],
                "calibrated": is_calibrated,
                "f1": metrics["f1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "pr_auc": metrics["pr_auc"],
                "avg_pvalue_normal": metrics["avg_pvalue_normal"],
                "avg_pvalue_attack": metrics["avg_pvalue_attack"],
            }
            rows.append(row)

            # --- Pretty-print ---
            print(f"\n{'=' * 70}")
            print(f"Model: {model_name} | alpha={alpha}")
            print(f"{'=' * 70}")
            cal_tag = "" if is_calibrated else "  *** UNCALIBRATED ***"
            print(
                f"  Coverage (1-FPR normals): {metrics['coverage']:.4f}"
                f"  (target >= {1 - alpha:.2f}){cal_tag}"
            )
            print(
                f"  F1={metrics['f1']:.4f}  Prec={metrics['precision']:.4f}"
                f"  Rec={metrics['recall']:.4f}  PR-AUC={metrics['pr_auc']:.4f}"
            )
            print(
                f"  Avg p-value normal={metrics['avg_pvalue_normal']:.4f}"
                f"  | attack={metrics['avg_pvalue_attack']:.4f}"
            )

            per_scen = scenario_results.get("per_scenario", {})
            if per_scen:
                print(
                    f"\n  {'Scenario':<30s} {'N_atk':>6s} {'Det':>5s}"
                    f" {'Recall':>7s} {'AvgPV':>7s}"
                )
                print(f"  {'-' * 60}")
                for scen in sorted(per_scen.keys()):
                    s = per_scen[scen]
                    if s["n_attack"] > 0:
                        print(
                            f"  {scen:<30s} {s['n_attack']:>6d}"
                            f" {s['n_detected']:>5d}"
                            f" {s['recall']:>7.3f} {s['avg_pvalue']:>7.4f}"
                        )

    results_df = pd.DataFrame(rows)
    out_path = os.path.join(SAVE_DIR, "conformal_results.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")
    return results_df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_conformal_evaluation()
