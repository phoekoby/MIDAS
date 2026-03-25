"""
metrics_utils.py — Shared anomaly detection metrics
==========================================================

Canonical metric computation for MIDAS.
All evaluation, ablation, and ensemble scripts should use these
functions instead of duplicating metric logic.

Metrics:
  - PR-AUC (primary for imbalanced data)
  - ROC-AUC
  - F1-optimal (best F1 over PR curve thresholds)
  - Recall @ FPR <= 1% (operational budget)
  - Recall @ Precision >= 90%
  - Per-scenario recall
  - MTTD (Mean Time To Detect)
  - FP/day estimation
  - Bootstrap confidence intervals
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    model_name: str = "",
    val_normal_scores: np.ndarray | None = None,
    val_percentile: float = 99,
) -> dict:
    """Compute anomaly detection metrics.

    Reports two sets of threshold-dependent metrics:
      - F1-oracle (``f1_opt``): threshold optimised on the test set itself.
        Standard in AD literature (Chandola et al. 2009) but biased upward.
      - F1-val (``f1_val``): threshold = ``val_percentile``-th percentile of
        normal scores on the **validation** set.  Unbiased operational estimate.

    Threshold-free metrics (PR-AUC, ROC-AUC, Recall@FPR1%) are unaffected.

    Args:
        y_true: Binary labels (0=normal, 1=anomaly).
        scores: Anomaly scores (higher = more anomalous).
        model_name: Label for results.
        val_normal_scores: Normal-only scores from the validation set.
            When provided, val-calibrated F1/P/R are added to the output.
        val_percentile: Percentile of validation normal scores to use as
            the val-calibrated threshold (default 99).  Use e.g. 95 for
            smoothed models.

    Returns:
        Dict with: model, pr_auc, roc_auc, f1_opt, p_opt, r_opt,
                    thr_f1opt, recall_at_p90, rec_fpr1,
                    and (if val_normal_scores given) f1_val, p_val, r_val, thr_val.
    """
    # Drop NaN scores
    valid = ~np.isnan(scores)
    if valid.sum() < 10 or len(np.unique(y_true[valid])) < 2:
        return _zero_metrics(model_name, with_val=val_normal_scores is not None)

    y_true = y_true[valid]
    scores = scores[valid]

    precision, recall, thresholds_pr = precision_recall_curve(y_true, scores)
    pr_auc_val = auc(recall, precision)
    roc_auc_val = roc_auc_score(y_true, scores)

    # F1-optimal threshold (oracle — optimised on test set)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thr = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else thresholds_pr[-1]
    preds_opt = (scores >= best_thr).astype(int)
    f1_opt = f1_score(y_true, preds_opt)
    p_opt = precision_score(y_true, preds_opt, zero_division=0)
    r_opt = recall_score(y_true, preds_opt, zero_division=0)

    # Recall @ Precision >= 90%
    recall_at_p90 = 0.0
    for i in range(len(precision)):
        if precision[i] >= 0.90:
            recall_at_p90 = max(recall_at_p90, recall[i])

    # Recall @ FPR <= 1%
    normal_scores = scores[y_true == 0]
    attack_scores = scores[y_true == 1]
    thr_fpr1 = np.percentile(normal_scores, 99)
    rec_fpr1 = float((attack_scores >= thr_fpr1).mean())

    result = {
        "model": model_name,
        "pr_auc": float(pr_auc_val),
        "roc_auc": float(roc_auc_val),
        "f1_opt": float(f1_opt),
        "p_opt": float(p_opt),
        "r_opt": float(r_opt),
        "thr_f1opt": float(best_thr),
        "recall_at_p90": float(recall_at_p90),
        "rec_fpr1": float(rec_fpr1),
    }

    # Val-calibrated threshold (unbiased)
    if val_normal_scores is not None:
        vns = val_normal_scores[~np.isnan(val_normal_scores)]
        if len(vns) > 0:
            thr_val = float(np.percentile(vns, val_percentile))
            preds_val = (scores >= thr_val).astype(int)
            result["f1_val"] = float(f1_score(y_true, preds_val))
            result["p_val"] = float(precision_score(y_true, preds_val, zero_division=0))
            result["r_val"] = float(recall_score(y_true, preds_val, zero_division=0))
            result["thr_val"] = thr_val
        else:
            result.update({"f1_val": 0.0, "p_val": 0.0, "r_val": 0.0, "thr_val": 0.0})

    return result


def find_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Find the threshold that maximizes F1 score."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    return float(thresholds[best_idx]) if best_idx < len(thresholds) else float(thresholds[-1])


def per_scenario_recall(
    y_true: np.ndarray,
    scores: np.ndarray,
    scenarios: np.ndarray,
    threshold: float,
) -> dict:
    """Compute recall per attack scenario at a fixed threshold.

    Returns:
        Dict[scenario_name -> {n_total, n_detected, recall}]
    """
    preds = (scores >= threshold).astype(int)
    results = {}
    for scenario in sorted(set(s for s in np.unique(scenarios) if s != "")):
        mask = scenarios == scenario
        if mask.sum() == 0:
            continue
        n_total = int(mask.sum())
        n_detected = int(preds[mask].sum())
        results[scenario] = {
            "n_total": n_total,
            "n_detected": n_detected,
            "recall": float(n_detected / n_total) if n_total > 0 else 0.0,
        }
    return results


def compute_mttd(
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    test_indices: np.ndarray,
) -> dict:
    """Compute Mean Time To Detect (MTTD) per scenario.

    For each attack run, finds the first window above threshold
    and measures the delay from attack start.
    """
    attack_labels_path = os.path.join(
        str(PROJECT_ROOT),
        "attacks", "attack_labels.csv",
    )
    if not os.path.exists(attack_labels_path):
        return {}

    labels = pd.read_csv(attack_labels_path, parse_dates=["start_utc", "end_utc"])
    labels = labels[labels["type"] != "control"]

    df_test = df.iloc[test_indices].copy()
    df_test["_score"] = scores
    df_test["_pred"] = (scores >= threshold).astype(int)

    mttd_results = {}
    for scenario in labels["scenario"].unique():
        scenario_runs = labels[labels["scenario"] == scenario]
        delays = []
        for _, run in scenario_runs.iterrows():
            mask = (
                (df_test["window_start"] >= run["start_utc"]) &
                (df_test["window_start"] <= run["end_utc"]) &
                (df_test["entity_namespace"] == run["namespace"])
            )
            run_windows = df_test[mask].sort_values("window_start")
            if len(run_windows) == 0:
                continue
            detected = run_windows[run_windows["_pred"] == 1]
            if len(detected) > 0:
                first_detect = pd.to_datetime(detected.iloc[0]["window_start"])
                attack_start = pd.to_datetime(run["start_utc"])
                delay_min = (first_detect - attack_start).total_seconds() / 60.0
                delays.append(max(0, delay_min))

        if delays:
            mttd_results[scenario] = {
                "mean_minutes": float(np.mean(delays)),
                "median_minutes": float(np.median(delays)),
                "max_minutes": float(np.max(delays)),
                "n_runs_detected": len(delays),
                "n_runs_total": len(scenario_runs),
            }

    return mttd_results


def compute_fp_per_day(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    window_minutes: float = 1.0,
) -> float:
    """Estimate false positives per day at a given threshold."""
    preds = (scores >= threshold).astype(int)
    fp = ((preds == 1) & (y_true == 0)).sum()
    n_normal = (y_true == 0).sum()
    windows_per_day = 24 * 60 / window_minutes
    fp_rate = fp / n_normal if n_normal > 0 else 0
    return float(fp_rate * windows_per_day)


def bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval for a metric.

    Args:
        metric_fn: Callable(y_true, scores) -> float

    Returns:
        (mean, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    values = []
    max_attempts = n_bootstrap * 10
    attempts = 0
    while len(values) < n_bootstrap and attempts < max_attempts:
        attempts += 1
        idx = rng.choice(n, size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            values.append(metric_fn(y_true[idx], scores[idx]))
        except Exception:
            continue

    values = np.array(values)
    alpha = (1 - ci) / 2
    return (
        float(np.mean(values)),
        float(np.percentile(values, 100 * alpha)),
        float(np.percentile(values, 100 * (1 - alpha))),
    )


def pr_auc_fn(y: np.ndarray, s: np.ndarray) -> float:
    """PR-AUC metric function for use with bootstrap_ci."""
    p, r, _ = precision_recall_curve(y, s)
    return float(auc(r, p))


# Internal

def _zero_metrics(model_name: str, with_val: bool = False) -> dict:
    d = {
        "model": model_name,
        "pr_auc": 0.0, "roc_auc": 0.0, "f1_opt": 0.0,
        "p_opt": 0.0, "r_opt": 0.0, "thr_f1opt": 0.0,
        "recall_at_p90": 0.0, "rec_fpr1": 0.0,
    }
    if with_val:
        d.update({"f1_val": 0.0, "p_val": 0.0, "r_val": 0.0, "thr_val": 0.0})
    return d
