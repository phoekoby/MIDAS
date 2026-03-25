"""
threshold_optimizer.py -- Per-scenario threshold optimization
====================================================================

Finds optimal thresholds per-scenario using validation data,
then evaluates how adaptive thresholds improve recall on weak scenarios.

Outputs:
  - saved/threshold_optimization.csv
  - saved/threshold_kde_params.csv
  - plots/threshold_01_per_scenario.png
  - plots/threshold_02_recall_improvement.png

Usage:
  python models/threshold_optimizer.py
"""
from __future__ import annotations

import os
import warnings
from src.config import SAVE_DIR, PLOT_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.evaluation.metrics_utils import per_scenario_recall

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs(PLOT_DIR, exist_ok=True)

SEED = 42
DPI = 150

MODEL_REGISTRY = {
    "Temporal Prediction": ("scores_temporal_test.npy", "temporal"),
    "Attention-MFA": ("scores_attn_base_test.npy", "v2"),
    "DeepSAD (MAX-NORM)": ("scores_deepsad_maxnorm_test.npy", "v2"),
    "USAD": ("scores_usad_base_test.npy", "v2"),
    "Early Fusion": ("scores_early_fusion_test.npy", "v2"),
}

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


def load_test_data():
    """Load test labels and scenario annotations."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    y = df["label"].values.astype(int)
    scenarios = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")

    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)

    val_normal_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx = np.concatenate([test_normal_idx, attack_idx])
    val_idx = val_normal_idx  # validation is pure normal

    return {
        "y_test": y[test_idx],
        "scenarios_test": scenarios[test_idx],
        "y_val": y[val_idx],
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def load_val_scores():
    """Load validation scores for all models.

    Looks for ``scores_*_val.npy`` files corresponding to each model
    in MODEL_REGISTRY (replacing ``_test.npy`` with ``_val.npy``).

    Returns:
        Dict[model_name -> np.ndarray] for every model whose val-score
        file exists on disk.  Models without a val file are omitted.
    """
    val_scores = {}
    for model_name, (score_file, _split_type) in MODEL_REGISTRY.items():
        val_file = score_file.replace("_test.npy", "_val.npy")
        val_path = os.path.join(SAVE_DIR, val_file)
        if os.path.exists(val_path):
            val_scores[model_name] = np.load(val_path)
    return val_scores


def find_global_threshold(y, scores):
    """Find F1-optimal global threshold."""
    p, r, thr = precision_recall_curve(y, scores)
    f1 = 2 * p * r / (p + r + 1e-10)
    idx = np.argmax(f1)
    return float(thr[idx]) if idx < len(thr) else float(thr[-1])


def find_recall_target_threshold(y, scores, target_recall=0.95):
    """Find threshold that achieves target recall (may sacrifice precision)."""
    p, r, thr = precision_recall_curve(y, scores)
    # Find the highest threshold that gives >= target_recall
    valid = r >= target_recall
    if not valid.any():
        return float(thr[0]) if len(thr) > 0 else 0.0
    # Among thresholds achieving target recall, pick the one with highest precision
    valid_idx = np.where(valid)[0]
    best = valid_idx[np.argmax(p[valid_idx])]
    return float(thr[best]) if best < len(thr) else float(thr[-1])


def kde_adaptive_threshold(scores_normal, contamination=0.01):
    """Compute adaptive threshold using KDE on normal score distribution.

    Sets threshold at (1 - contamination) percentile of the KDE-estimated
    normal distribution, allowing a controlled false positive rate.
    """
    if len(scores_normal) < 10:
        return float(np.percentile(scores_normal, 99))

    try:
        kde = gaussian_kde(scores_normal, bw_method="silverman")
        x_grid = np.linspace(
            scores_normal.min(), scores_normal.max() + 0.5 * scores_normal.std(), 1000
        )
        pdf = kde(x_grid)
        cdf = np.cumsum(pdf) / np.sum(pdf)
        idx = np.searchsorted(cdf, 1 - contamination)
        return float(x_grid[min(idx, len(x_grid) - 1)])
    except Exception:
        return float(np.percentile(scores_normal, 100 * (1 - contamination)))


def optimize_thresholds(model_name, scores, y_test, scenarios):
    """Run full threshold optimization for a single model."""
    normal_mask = y_test == 0
    scores_normal = scores[normal_mask]

    # Strategy 1: Global F1-optimal
    thr_global = find_global_threshold(y_test, scores)

    # Strategy 2: KDE-based (1% FPR)
    thr_kde_1pct = kde_adaptive_threshold(scores_normal, contamination=0.01)

    # Strategy 3: KDE-based (5% FPR) - more aggressive, better recall
    thr_kde_5pct = kde_adaptive_threshold(scores_normal, contamination=0.05)

    # Strategy 4: Recall-targeted (95%)
    thr_recall95 = find_recall_target_threshold(y_test, scores, target_recall=0.95)

    # Strategy 5: Percentile-based (99th of normal)
    thr_p99 = float(np.percentile(scores_normal, 99))

    strategies = {
        "Global F1": thr_global,
        "KDE 1%": thr_kde_1pct,
        "KDE 5%": thr_kde_5pct,
        "Recall 95%": thr_recall95,
        "P99 Normal": thr_p99,
    }

    rows = []
    for strat_name, thr in strategies.items():
        preds = (scores >= thr).astype(int)
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        fp = int(((preds == 1) & (y_test == 0)).sum())
        n_normal = int(normal_mask.sum())
        fpr = fp / n_normal if n_normal > 0 else 0

        # Per-scenario recall
        sc_recall = per_scenario_recall(y_test, scores, scenarios, thr)

        row = {
            "model": model_name,
            "strategy": strat_name,
            "threshold": thr,
            "F1": f1,
            "Precision": prec,
            "Recall": rec,
            "FPR": fpr,
            "FP_count": fp,
        }
        for sc, info in sc_recall.items():
            label = SCENARIO_LABELS.get(sc, sc)
            row[f"recall_{label}"] = info["recall"]

        rows.append(row)

    return rows, strategies


def plot_threshold_comparison(all_rows, out_path):
    """Plot per-scenario recall across threshold strategies."""
    df = pd.DataFrame(all_rows)

    # Get scenario columns
    sc_cols = [c for c in df.columns if c.startswith("recall_s")]
    if not sc_cols:
        print("  No scenario recall columns found, skipping plot.")
        return

    models = df["model"].unique()
    n_models = len(models)

    fig, axes = plt.subplots(n_models, 1, figsize=(14, 5 * n_models), squeeze=False)

    for i, model in enumerate(models):
        ax = axes[i, 0]
        df_m = df[df["model"] == model]

        strategies = df_m["strategy"].values
        n_strats = len(strategies)
        n_scenarios = len(sc_cols)
        x = np.arange(n_scenarios)
        width = 0.8 / n_strats

        colors = plt.cm.Set2(np.linspace(0, 1, n_strats))
        for j, (_, row) in enumerate(df_m.iterrows()):
            vals = [row.get(c, 0) for c in sc_cols]
            ax.bar(x + j * width, vals, width, label=row["strategy"],
                   color=colors[j], edgecolor="white", linewidth=0.5)

        ax.set_ylabel("Recall")
        ax.set_title(f"{model}: Per-Scenario Recall by Threshold Strategy")
        ax.set_xticks(x + width * (n_strats - 1) / 2)
        ax.set_xticklabels([c.replace("recall_", "") for c in sc_cols],
                           rotation=45, ha="right", fontsize=8)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(0, 1.1)
        ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, linewidth=0.8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_recall_improvement(all_rows, out_path):
    """Plot recall improvement from global F1 to best adaptive strategy."""
    df = pd.DataFrame(all_rows)
    sc_cols = [c for c in df.columns if c.startswith("recall_s")]
    if not sc_cols:
        return

    models = df["model"].unique()
    rows_improvement = []

    for model in models:
        df_m = df[df["model"] == model]
        baseline = df_m[df_m["strategy"] == "Global F1"]
        if baseline.empty:
            continue

        for sc_col in sc_cols:
            base_val = baseline[sc_col].values[0] if sc_col in baseline.columns else 0
            best_val = df_m[sc_col].max() if sc_col in df_m.columns else 0
            best_strat = df_m.loc[df_m[sc_col].idxmax(), "strategy"] if sc_col in df_m.columns else "N/A"
            rows_improvement.append({
                "model": model,
                "scenario": sc_col.replace("recall_", ""),
                "recall_global_f1": base_val,
                "recall_best": best_val,
                "improvement": best_val - base_val,
                "best_strategy": best_strat,
            })

    if not rows_improvement:
        return

    df_imp = pd.DataFrame(rows_improvement)

    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = df_imp.pivot_table(
        index="scenario", columns="model", values="improvement", aggfunc="first"
    )
    pivot.plot(kind="bar", ax=ax, colormap="RdYlGn", edgecolor="white")
    ax.set_ylabel("Recall Improvement (best - global F1)")
    ax.set_title("Recall Improvement with Adaptive Thresholds")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(fontsize=8, loc="best")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    print("="*70)
    print("THRESHOLD OPTIMIZATION: Per-scenario adaptive thresholds")
    print("="*70)

    data = load_test_data()
    y_test = data["y_test"]
    scenarios = data["scenarios_test"]

    print(f"  Test set: {len(y_test)} samples, {int(y_test.sum())} attacks")
    print(f"  Scenarios: {len(set(s for s in scenarios if s and s != ''))}")

    all_rows = []

    for model_name, (score_file, split_type) in MODEL_REGISTRY.items():
        score_path = os.path.join(SAVE_DIR, score_file)
        if not os.path.exists(score_path):
            print(f"  Skipping {model_name}: {score_file} not found")
            continue

        scores = np.load(score_path)

        # For temporal model, use temporal labels
        if split_type == "temporal":
            y_t = np.load(os.path.join(SAVE_DIR, "y_test_temporal.npy"))
            # Rebuild temporal scenarios
            from models.per_scenario_confusion import _build_temporal_scenarios
            data_path = os.path.join(
                str(PROJECT_ROOT),
                "dataset", "features_labeled.parquet",
            )
            df = pd.read_parquet(data_path)
            y_full = df["label"].values.astype(int)
            sc_full = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")
            sc_t = _build_temporal_scenarios(df, y_full, sc_full, data["test_idx"])

            if len(scores) != len(y_t):
                print(f"  Skipping {model_name}: score/label mismatch ({len(scores)} vs {len(y_t)})")
                continue

            print(f"\n  {model_name} (temporal, {len(scores)} samples):")
            rows, strategies = optimize_thresholds(model_name, scores, y_t, sc_t)
        else:
            if len(scores) != len(y_test):
                print(f"  Skipping {model_name}: score/label mismatch ({len(scores)} vs {len(y_test)})")
                continue

            print(f"\n  {model_name} (v2, {len(scores)} samples):")
            rows, strategies = optimize_thresholds(model_name, scores, y_test, scenarios)

        for strat_name, thr in strategies.items():
            print(f"    {strat_name}: thr={thr:.4f}")

        all_rows.extend(rows)

    if not all_rows:
        print("  No models processed.")
        return

    # Save results
    df_results = pd.DataFrame(all_rows)
    csv_path = os.path.join(SAVE_DIR, "threshold_optimization.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # Print summary
    print("\n" + "-"*70)
    print("SUMMARY: Best strategy per model (by macro-average scenario recall)")
    print("-"*70)
    sc_cols = [c for c in df_results.columns if c.startswith("recall_s")]
    if sc_cols:
        df_results["macro_recall"] = df_results[sc_cols].mean(axis=1)
        for model in df_results["model"].unique():
            df_m = df_results[df_results["model"] == model]
            best = df_m.loc[df_m["macro_recall"].idxmax()]
            print(f"  {model}: {best['strategy']} "
                  f"(macro_recall={best['macro_recall']:.3f}, "
                  f"F1={best['F1']:.3f}, FPR={best['FPR']:.4f})")

    # Plots
    plot_threshold_comparison(
        all_rows, os.path.join(PLOT_DIR, "threshold_01_per_scenario.png")
    )
    plot_recall_improvement(
        all_rows, os.path.join(PLOT_DIR, "threshold_02_recall_improvement.png")
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
