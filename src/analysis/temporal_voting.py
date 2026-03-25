"""
temporal_voting.py -- Sliding Window Majority Voting
==========================================================

Smooths anomaly scores using a sliding window majority vote:
  "If k out of w consecutive windows are flagged anomalous -> flag"

This reduces false positives from isolated spikes and improves
detection of sustained attack patterns.

Outputs:
  - saved/temporal_voting.csv
  - plots/voting_01_comparison.png

Usage:
  python models/temporal_voting.py
"""
from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import PLOT_DIR, PROJECT_ROOT, SAVE_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs(PLOT_DIR, exist_ok=True)

SEED = 42
DPI = 150

SCENARIO_LABELS = {
    "s1_cryptominer": "s1: Cryptominer",
    "s2_secrets_enum": "s2: Secrets Enum",
    "s3_privileged_pod": "s3: Privileged Pod",
    "s4_network_scan": "s4: Network Scan",
    "s5_exec_storm": "s5: Exec Storm",
    "s6_lateral_move": "s6: Lateral Move",
    "s8_http_error_storm": "s8: HTTP Errors",
    "s9_rbac_escalation": "s9: RBAC Escalation",
    "s10_exfiltration": "s10: Exfiltration",
    "s11_brute_force": "s11: Brute Force",
    "s12_sql_injection": "s12: SQL Injection",
    "s13_cronjob_persistence": "s13: CronJob Persist.",
    "s14_masquerading": "s14: Masquerading",
    "s15_resource_discovery": "s15: Resource Discovery",
}


def sliding_window_vote(binary_preds: np.ndarray, window: int, k: int) -> np.ndarray:
    """Apply majority voting: flag if >= k of w consecutive predictions are 1.

    Uses causal (backward-looking) window to avoid look-ahead bias.

    Args:
        binary_preds: (N,) binary predictions
        window: window size w
        k: minimum votes needed

    Returns:
        voted: (N,) smoothed binary predictions
    """
    n = len(binary_preds)
    voted = np.zeros(n, dtype=int)

    # Use cumsum for O(N) sliding window
    cumsum = np.zeros(n + 1)
    cumsum[1:] = np.cumsum(binary_preds)

    for i in range(n):
        start = max(0, i - window + 1)
        window_sum = cumsum[i + 1] - cumsum[start]
        actual_w = i - start + 1
        if window_sum >= k:
            voted[i] = 1

    return voted


def sliding_window_smooth(scores: np.ndarray, window: int) -> np.ndarray:
    """Smooth anomaly scores using a causal moving average.

    Args:
        scores: (N,) raw anomaly scores
        window: window size

    Returns:
        smoothed: (N,) smoothed scores
    """
    kernel = np.ones(window) / window
    # Causal convolution: pad with zeros on the left
    padded = np.pad(scores, (window - 1, 0), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed


def find_threshold(y, scores):
    """Find F1-optimal threshold."""
    p, r, thr = precision_recall_curve(y, scores)
    f1 = 2 * p * r / (p + r + 1e-10)
    idx = np.argmax(f1)
    return float(thr[idx]) if idx < len(thr) else float(thr[-1])


def evaluate(y, preds, scores=None):
    """Compute key metrics."""
    f1 = f1_score(y, preds, zero_division=0)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)

    pr_auc_val = None
    if scores is not None:
        p, r, _ = precision_recall_curve(y, scores)
        pr_auc_val = auc(r, p)

    return {"F1": f1, "Precision": prec, "Recall": rec, "PR-AUC": pr_auc_val}


def _per_scenario_recall_from_preds(y, preds, scenarios):
    """Compute recall per scenario from pre-computed binary predictions.

    Unlike the canonical ``per_scenario_recall`` in ``metrics_utils``
    (which takes raw scores + threshold), this helper works on
    already-thresholded ``preds``.

    Returns:
        Dict[scenario -> recall_float]
    """
    results = {}
    for sc in sorted(set(s for s in scenarios if s and s != "")):
        mask = scenarios == sc
        n_attacks = int(y[mask].sum())
        if n_attacks == 0:
            continue
        tp = int(((preds[mask] == 1) & (y[mask] == 1)).sum())
        results[sc] = tp / n_attacks
    return results


def load_data():
    """Load scores, labels, and scenario annotations."""

    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    y = df["label"].values.astype(int)
    scenarios = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")

    # Reconstruct v2 test split (unsupervised: ALL attacks in test)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx_v2 = np.concatenate([test_normal_idx, attack_idx])

    y_v2 = y[test_idx_v2]
    sc_v2 = scenarios[test_idx_v2]

    # Load model scores
    model_scores = {}
    score_files = {
        "Temporal Prediction": ("scores_temporal_test.npy", "temporal"),
        "Attention-MFA": ("scores_attn_base_test.npy", "v2"),
        "DeepSAD (MAX-NORM)": ("scores_deepsad_maxnorm_test.npy", "v2"),
        "USAD": ("scores_usad_base_test.npy", "v2"),
        "Early Fusion": ("scores_early_fusion_test.npy", "v2"),
    }

    for name, (fname, split) in score_files.items():
        path = os.path.join(SAVE_DIR, fname)
        if os.path.exists(path):
            s = np.load(path)
            if split == "temporal":
                y_t = np.load(os.path.join(SAVE_DIR, "y_test_temporal.npy"))
                # Rebuild temporal scenarios
                from models.per_scenario_confusion import _build_temporal_scenarios
                sc_t = _build_temporal_scenarios(df, y, scenarios, test_idx_v2)
                model_scores[name] = {"scores": s, "y": y_t, "scenarios": sc_t}
            else:
                if len(s) == len(y_v2):
                    model_scores[name] = {"scores": s, "y": y_v2, "scenarios": sc_v2}

    return model_scores


def run_voting_experiment():
    """Run sliding window voting with different (w, k) configurations."""
    print("="*70)
    print("TEMPORAL VOTING: Sliding Window Majority Vote")
    print("="*70)

    model_scores = load_data()
    if not model_scores:
        print("  No model scores found.")
        return

    # Grid of (window, k) parameters
    configs = [
        (3, 2), (3, 3),
        (5, 2), (5, 3), (5, 4),
        (7, 3), (7, 4), (7, 5),
    ]

    all_rows = []

    for model_name, data in model_scores.items():
        scores = data["scores"]
        y = data["y"]
        scenarios = data["scenarios"]

        thr = find_threshold(y, scores)
        base_preds = (scores >= thr).astype(int)
        base_metrics = evaluate(y, base_preds, scores)
        base_sc_recall = _per_scenario_recall_from_preds(y, base_preds, scenarios)

        print(f"\n  {model_name}: thr={thr:.4f}, baseline F1={base_metrics['F1']:.3f}")

        row_base = {
            "model": model_name,
            "strategy": "Baseline (no voting)",
            "window": 0,
            "k": 0,
            "F1": base_metrics["F1"],
            "Precision": base_metrics["Precision"],
            "Recall": base_metrics["Recall"],
        }
        for sc, rec in base_sc_recall.items():
            label = SCENARIO_LABELS.get(sc, sc)
            row_base[f"recall_{label}"] = rec
        all_rows.append(row_base)

        # Also test score smoothing + new threshold
        for w in [3, 5, 7]:
            smoothed = sliding_window_smooth(scores, w)
            thr_s = find_threshold(y, smoothed)
            preds_s = (smoothed >= thr_s).astype(int)
            m = evaluate(y, preds_s, smoothed)
            sc_r = _per_scenario_recall_from_preds(y, preds_s, scenarios)

            row = {
                "model": model_name,
                "strategy": f"Smooth(w={w})",
                "window": w,
                "k": 0,
                "F1": m["F1"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
            }
            for sc, rec in sc_r.items():
                label = SCENARIO_LABELS.get(sc, sc)
                row[f"recall_{label}"] = rec
            all_rows.append(row)

        # Voting configs
        for w, k in configs:
            voted_preds = sliding_window_vote(base_preds, window=w, k=k)
            m = evaluate(y, voted_preds)
            sc_r = _per_scenario_recall_from_preds(y, voted_preds, scenarios)

            row = {
                "model": model_name,
                "strategy": f"Vote(w={w},k={k})",
                "window": w,
                "k": k,
                "F1": m["F1"],
                "Precision": m["Precision"],
                "Recall": m["Recall"],
            }
            for sc, rec in sc_r.items():
                label = SCENARIO_LABELS.get(sc, sc)
                row[f"recall_{label}"] = rec
            all_rows.append(row)

            if k == min(c[1] for c in configs if c[0] == w):
                print(f"    Vote(w={w},k={k}): F1={m['F1']:.3f}, P={m['Precision']:.3f}, R={m['Recall']:.3f}")

    if not all_rows:
        return

    df_results = pd.DataFrame(all_rows)
    csv_path = os.path.join(SAVE_DIR, "temporal_voting.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # Summary
    sc_cols = [c for c in df_results.columns if c.startswith("recall_")]
    if sc_cols:
        df_results["macro_recall"] = df_results[sc_cols].mean(axis=1)

        print(f"\n{'='*70}")
        print("BEST STRATEGY PER MODEL (by macro scenario recall)")
        print(f"{'='*70}")

        for model in df_results["model"].unique():
            df_m = df_results[df_results["model"] == model]
            best = df_m.loc[df_m["macro_recall"].idxmax()]
            baseline = df_m[df_m["strategy"] == "Baseline (no voting)"].iloc[0]
            improvement = best["macro_recall"] - baseline["macro_recall"]
            print(f"  {model}:")
            print(f"    Best: {best['strategy']} -> macro_recall={best['macro_recall']:.3f} "
                  f"(+{improvement:+.3f} vs baseline)")
            print(f"    F1={best['F1']:.3f}, P={best['Precision']:.3f}, R={best['Recall']:.3f}")

            # Show weak scenarios
            for sc_col in sc_cols:
                base_r = baseline.get(sc_col, 0)
                best_r = best.get(sc_col, 0)
                if base_r < 0.5 or best_r - base_r > 0.1:
                    sc_name = sc_col.replace("recall_", "")
                    print(f"      {sc_name}: {base_r:.2f} -> {best_r:.2f}")

    # Plot
    _plot_comparison(df_results)

    print("\nDone!")


def _plot_comparison(df_results):
    """Plot comparison of voting strategies."""
    models = df_results["model"].unique()
    n_models = len(models)

    fig, axes = plt.subplots(n_models, 1, figsize=(14, 5 * n_models), squeeze=False)

    for i, model in enumerate(models):
        ax = axes[i, 0]
        df_m = df_results[df_results["model"] == model].copy()

        # Plot F1, Precision, Recall for each strategy
        strategies = df_m["strategy"].values
        x = np.arange(len(strategies))

        ax.bar(x - 0.2, df_m["F1"].values, 0.2, label="F1", color="#2196F3", alpha=0.8)
        ax.bar(x, df_m["Precision"].values, 0.2, label="Precision", color="#4CAF50", alpha=0.8)
        ax.bar(x + 0.2, df_m["Recall"].values, 0.2, label="Recall", color="#FF9800", alpha=0.8)

        ax.set_ylabel("Score")
        ax.set_title(f"{model}: Voting Strategy Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=45, ha="right", fontsize=7)
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.axhline(1.0, color="gray", linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "voting_01_comparison.png")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    run_voting_experiment()
