"""
attention_interpretability.py — Attention Interpretability Analysis
===========================================================================

Deep analysis of attention weights from the Attention-MFA model:
  1. Per-scenario attention heatmap (which modality drives detection for each attack)
  2. Radar charts for each scenario's attention profile
  3. TP vs FP attention comparison (interpretability insight)
  4. Statistical tests (Mann-Whitney U) for modality differences

Uses saved artifacts:
  - attn_weights_base_test.npy  (N_test, 4)
  - y_test.npy                  (N_test,)
  - scores_attn_base_test.npy   (N_test,)
  - dataset/features_labeled.parquet (scenario labels)

Usage:
    python models/attention_interpretability.py
"""

from __future__ import annotations

import os
import warnings
from src.config import SAVE_DIR, PLOT_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.metrics import precision_recall_curve

os.makedirs(PLOT_DIR, exist_ok=True)

MODALITY_NAMES = ["Audit", "Logs", "Metrics", "Network"]
MODALITY_COLORS = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
SEED = 42


# ----------------------------------------
# Data Loading
# ----------------------------------------

def load_data():
    """Load attention weights, labels, scores, and scenario info."""
    attn_weights = np.load(os.path.join(SAVE_DIR, "attn_weights_base_test.npy"))
    # Use y_test_v2 which matches the current model evaluation (25321 samples)
    y_test_path = os.path.join(SAVE_DIR, "y_test_v2.npy")
    if not os.path.exists(y_test_path):
        y_test_path = os.path.join(SAVE_DIR, "y_test.npy")
    y_test = np.load(y_test_path)
    scores = np.load(os.path.join(SAVE_DIR, "scores_attn_base_test.npy"))

    # Load scenario labels from parquet
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    y_full = df["label"].values.astype(np.int64)
    scenarios_full = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")

    # Reproduce test split to get scenarios for test set
    normal_idx = np.where(y_full == 0)[0]
    attack_idx = np.where(y_full == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx = np.concatenate([test_normal_idx, attack_idx])

    scenarios_test = scenarios_full[test_idx]

    # Verify alignment
    assert len(attn_weights) == len(y_test), \
        f"attn_weights ({len(attn_weights)}) != y_test ({len(y_test)})"

    # Truncate scenarios if needed (y_test may differ slightly)
    if len(scenarios_test) != len(y_test):
        print(f"  WARNING: scenarios ({len(scenarios_test)}) != y_test ({len(y_test)}), truncating")
        n = min(len(scenarios_test), len(y_test))
        scenarios_test = scenarios_test[:n]
        attn_weights = attn_weights[:n]
        y_test = y_test[:n]
        scores = scores[:n]

    return attn_weights, y_test, scores, scenarios_test


# ----------------------------------------
# 1. Per-scenario attention statistics
# ----------------------------------------

def compute_scenario_attention_stats(attn_weights, y_test, scenarios):
    """Compute mean/std attention per scenario with statistical tests."""
    # Normal baseline
    normal_mask = y_test == 0
    normal_attn = attn_weights[normal_mask]
    normal_mean = normal_attn.mean(axis=0)
    normal_std = normal_attn.std(axis=0)

    unique_scenarios = sorted(set(s for s in np.unique(scenarios) if s and s != ""))

    rows = []
    for scen in unique_scenarios:
        mask = (scenarios == scen) & (y_test == 1)
        n_attack = mask.sum()
        if n_attack == 0:
            continue

        scen_attn = attn_weights[mask]
        scen_mean = scen_attn.mean(axis=0)
        scen_std = scen_attn.std(axis=0)

        row = {
            "scenario": scen,
            "n_windows": int(n_attack),
        }
        for i, mod in enumerate(MODALITY_NAMES):
            row[f"{mod}_mean"] = float(scen_mean[i])
            row[f"{mod}_std"] = float(scen_std[i])
            row[f"{mod}_delta"] = float(scen_mean[i] - normal_mean[i])

            # Mann-Whitney U test: scenario vs normal for this modality
            if n_attack >= 3:
                stat, pval = mannwhitneyu(
                    scen_attn[:, i], normal_attn[:, i],
                    alternative="two-sided",
                )
                row[f"{mod}_pvalue"] = float(pval)
                row[f"{mod}_sig"] = (
                    "***" if pval < 0.001 else
                    "**" if pval < 0.01 else
                    "*" if pval < 0.05 else "ns"
                )
            else:
                row[f"{mod}_pvalue"] = float("nan")
                row[f"{mod}_sig"] = "n/a"

        rows.append(row)

    # Add normal baseline row
    normal_row = {
        "scenario": "NORMAL (baseline)",
        "n_windows": int(normal_mask.sum()),
    }
    for i, mod in enumerate(MODALITY_NAMES):
        normal_row[f"{mod}_mean"] = float(normal_mean[i])
        normal_row[f"{mod}_std"] = float(normal_std[i])
        normal_row[f"{mod}_delta"] = 0.0
        normal_row[f"{mod}_pvalue"] = float("nan")
        normal_row[f"{mod}_sig"] = "-"
    rows.insert(0, normal_row)

    return pd.DataFrame(rows)


# ----------------------------------------
# 2. Heatmap plot
# ----------------------------------------

def plot_heatmap(stats_df):
    """Plot scenario × modality attention heatmap."""
    scenarios = stats_df["scenario"].values
    n_scen = len(scenarios)

    # Build attention matrix
    attn_matrix = np.zeros((n_scen, 4))
    for i, row in stats_df.iterrows():
        for j, mod in enumerate(MODALITY_NAMES):
            attn_matrix[i, j] = row[f"{mod}_mean"]

    fig, ax = plt.subplots(figsize=(10, max(6, n_scen * 0.5 + 1)))

    im = ax.imshow(attn_matrix, cmap="YlOrRd", aspect="auto")
    plt.colorbar(im, ax=ax, label="Mean Attention Weight")

    ax.set_xticks(range(4))
    ax.set_xticklabels(MODALITY_NAMES, fontsize=11)
    ax.set_yticks(range(n_scen))
    # Shorten scenario names for display
    short_names = [s[:35] for s in scenarios]
    ax.set_yticklabels(short_names, fontsize=9)

    # Add values in cells
    for i in range(n_scen):
        for j in range(4):
            val = attn_matrix[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8, color="white" if val > 0.28 else "black")

    ax.set_title("Attention Weights per Scenario × Modality", fontsize=13)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "attn_01_scenario_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 3. Radar charts
# ----------------------------------------

def plot_radar_charts(stats_df):
    """Plot radar charts for each scenario's attention profile."""
    # Skip normal baseline
    attack_df = stats_df[stats_df["scenario"] != "NORMAL (baseline)"].reset_index(drop=True)
    n_scen = len(attack_df)
    if n_scen == 0:
        print("  No attack scenarios for radar charts")
        return

    normal_row = stats_df[stats_df["scenario"] == "NORMAL (baseline)"].iloc[0]
    normal_vals = [normal_row[f"{mod}_mean"] for mod in MODALITY_NAMES]

    angles = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    ncols = min(5, n_scen)
    nrows = (n_scen + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows),
                             subplot_kw=dict(projection="polar"))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    for idx in range(nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]

        if idx >= n_scen:
            ax.set_visible(False)
            continue

        scen_row = attack_df.iloc[idx]
        scen_vals = [scen_row[f"{mod}_mean"] for mod in MODALITY_NAMES]
        scen_vals_closed = scen_vals + [scen_vals[0]]
        normal_closed = normal_vals + [normal_vals[0]]

        ax.plot(angles, normal_closed, "b--", alpha=0.4, linewidth=1, label="Normal")
        ax.fill(angles, normal_closed, "blue", alpha=0.05)
        ax.plot(angles, scen_vals_closed, "r-", linewidth=2, label="Attack")
        ax.fill(angles, scen_vals_closed, "red", alpha=0.15)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(MODALITY_NAMES, fontsize=8)
        ax.set_title(scen_row["scenario"][:25], fontsize=9, pad=15)
        ax.set_ylim(0, max(max(scen_vals), max(normal_vals)) * 1.2)

    # Add legend to first axes
    axes[0, 0].legend(loc="upper right", fontsize=7, bbox_to_anchor=(1.3, 1.1))

    plt.suptitle("Attention Profiles per Attack Scenario", fontsize=14, y=1.02)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "attn_02_radar_scenarios.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 4. TP vs FP attention comparison
# ----------------------------------------

def plot_tp_vs_fp_attention(attn_weights, y_test, scores):
    """Compare attention weights for True Positives vs False Positives."""
    # Find F1-optimal threshold
    valid = ~np.isnan(scores)
    y_v = y_test[valid]
    s_v = scores[valid]

    if len(np.unique(y_v)) < 2:
        print("  Cannot compute TP/FP: single class in test")
        return

    precision, recall, thr = precision_recall_curve(y_v, s_v)
    f1s = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1s)
    best_thr = thr[best_idx] if best_idx < len(thr) else thr[-1]

    preds = (scores >= best_thr).astype(int)

    # Classify predictions
    tp_mask = (preds == 1) & (y_test == 1)
    fp_mask = (preds == 1) & (y_test == 0)
    tn_mask = (preds == 0) & (y_test == 0)
    fn_mask = (preds == 0) & (y_test == 1)

    categories = {
        "TP": tp_mask,
        "FP": fp_mask,
        "TN": tn_mask,
        "FN": fn_mask,
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: box plots for TP vs FP
    ax = axes[0]
    tp_attn = attn_weights[tp_mask]
    fp_attn = attn_weights[fp_mask]

    if len(tp_attn) > 0 and len(fp_attn) > 0:
        positions_tp = np.arange(4) * 3
        positions_fp = positions_tp + 1

        bp_tp = ax.boxplot([tp_attn[:, i] for i in range(4)],
                           positions=positions_tp, widths=0.8,
                           patch_artist=True, showfliers=False)
        bp_fp = ax.boxplot([fp_attn[:, i] for i in range(4)],
                           positions=positions_fp, widths=0.8,
                           patch_artist=True, showfliers=False)

        for patch in bp_tp["boxes"]:
            patch.set_facecolor("#2ecc71")
            patch.set_alpha(0.7)
        for patch in bp_fp["boxes"]:
            patch.set_facecolor("#e74c3c")
            patch.set_alpha(0.7)

        ax.set_xticks(positions_tp + 0.5)
        ax.set_xticklabels(MODALITY_NAMES, fontsize=10)
        ax.legend([bp_tp["boxes"][0], bp_fp["boxes"][0]],
                  [f"TP (n={tp_mask.sum()})", f"FP (n={fp_mask.sum()})"],
                  fontsize=9)
        ax.set_ylabel("Attention Weight")
        ax.set_title("Attention: True Positives vs False Positives")
    else:
        ax.text(0.5, 0.5, "Insufficient TP/FP data", ha="center", va="center")

    # Right: mean attention per category
    ax2 = axes[1]
    x_pos = np.arange(4)
    bar_width = 0.2
    cat_colors = {"TP": "#2ecc71", "FP": "#e74c3c", "TN": "#3498db", "FN": "#f39c12"}

    for i, (cat_name, mask) in enumerate(categories.items()):
        if mask.sum() == 0:
            continue
        means = attn_weights[mask].mean(axis=0)
        ax2.bar(x_pos + i * bar_width, means, bar_width,
                label=f"{cat_name} (n={mask.sum()})",
                color=cat_colors[cat_name], alpha=0.8)

    ax2.set_xticks(x_pos + 1.5 * bar_width)
    ax2.set_xticklabels(MODALITY_NAMES, fontsize=10)
    ax2.legend(fontsize=8)
    ax2.set_ylabel("Mean Attention Weight")
    ax2.set_title("Mean Attention by Prediction Category")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "attn_03_tp_vs_fp.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    # Print summary
    print("\n  TP/FP Attention Summary:")
    print(f"  {'Category':<6s} {'n':>6s}  {'Audit':>8s} {'Logs':>8s} {'Metrics':>8s} {'Network':>8s}")
    for cat_name, mask in categories.items():
        if mask.sum() == 0:
            continue
        means = attn_weights[mask].mean(axis=0)
        print(f"  {cat_name:<6s} {mask.sum():>6d}  "
              + "  ".join(f"{m:>8.4f}" for m in means))


# ----------------------------------------
# 5. Dominant modality analysis
# ----------------------------------------

def dominant_modality_analysis(attn_weights, y_test, scenarios):
    """Analyze which modality dominates for each scenario."""
    unique_scenarios = sorted(set(s for s in np.unique(scenarios) if s and s != ""))

    rows = []
    for scen in unique_scenarios:
        mask = (scenarios == scen) & (y_test == 1)
        if mask.sum() == 0:
            continue

        scen_attn = attn_weights[mask]
        dominant_per_sample = np.argmax(scen_attn, axis=1)

        row = {"scenario": scen, "n_windows": int(mask.sum())}
        for i, mod in enumerate(MODALITY_NAMES):
            pct = (dominant_per_sample == i).mean()
            row[f"{mod}_dominant_pct"] = float(pct)

        dominant_overall = np.argmax(scen_attn.mean(axis=0))
        row["dominant_modality"] = MODALITY_NAMES[dominant_overall]
        rows.append(row)

    return pd.DataFrame(rows)


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    print("=" * 70)
    print("ATTENTION INTERPRETABILITY ANALYSIS")
    print("=" * 70)

    # ---- Load data ----
    print("\n[1/5] Loading data...")
    attn_weights, y_test, scores, scenarios = load_data()
    print(f"  Test windows: {len(y_test)} ({y_test.sum()} attacks)")
    print(f"  Attention shape: {attn_weights.shape}")
    print(f"  Normal mean attention: {attn_weights[y_test == 0].mean(axis=0).round(4)}")
    print(f"  Attack mean attention: {attn_weights[y_test == 1].mean(axis=0).round(4)}")

    # ---- Compute per-scenario stats ----
    print("\n[2/5] Computing per-scenario attention statistics...")
    stats_df = compute_scenario_attention_stats(attn_weights, y_test, scenarios)

    print(f"\n  {'Scenario':<35s} {'n':>5s}  "
          + "  ".join(f"{m:>8s}" for m in MODALITY_NAMES))
    print(f"  {'-'*35} {'-'*5}  " + "  ".join("-" * 8 for _ in MODALITY_NAMES))
    for _, row in stats_df.iterrows():
        vals = "  ".join(f"{row[f'{m}_mean']:>8.4f}" for m in MODALITY_NAMES)
        print(f"  {row['scenario'][:35]:<35s} {row['n_windows']:>5d}  {vals}")

    # Save stats
    csv_path = os.path.join(SAVE_DIR, "attention_interpretability.csv")
    stats_df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # ---- Heatmap ----
    print("\n[3/5] Plotting attention heatmap...")
    plot_heatmap(stats_df)

    # ---- Radar charts ----
    print("\n[4/5] Plotting radar charts...")
    plot_radar_charts(stats_df)

    # ---- TP vs FP ----
    print("\n[5/5] Analyzing TP vs FP attention patterns...")
    plot_tp_vs_fp_attention(attn_weights, y_test, scores)

    # ---- Dominant modality ----
    print("\n  Dominant Modality per Scenario:")
    dom_df = dominant_modality_analysis(attn_weights, y_test, scenarios)
    if len(dom_df) > 0:
        print(f"  {'Scenario':<35s} {'Dominant':<10s} "
              + "  ".join(f"{m[:5]:>6s}%" for m in MODALITY_NAMES))
        for _, row in dom_df.iterrows():
            pcts = "  ".join(f"{row[f'{m}_dominant_pct']*100:>6.1f}%" for m in MODALITY_NAMES)
            print(f"  {row['scenario'][:35]:<35s} {row['dominant_modality']:<10s} {pcts}")

        dom_path = os.path.join(SAVE_DIR, "attention_dominant_modality.csv")
        dom_df.to_csv(dom_path, index=False)
        print(f"\n  Saved: {dom_path}")

    # ---- Thesis argument ----
    print("\n" + "=" * 70)
    print("THESIS ARGUMENT: Attention Interpretability")
    print("=" * 70)

    # Load evaluation summary for PR-AUC comparison
    eval_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    if os.path.exists(eval_path):
        eval_df = pd.read_csv(eval_path)
        attn_row = eval_df[eval_df["model"].str.contains("Attn", case=False, na=False)]
        ef_row = eval_df[eval_df["model"].str.contains("Early", case=False, na=False)]
        if len(attn_row) > 0:
            print(f"  Attention-MFA PR-AUC: {attn_row.iloc[0].get('pr_auc', 'N/A')}")
        if len(ef_row) > 0:
            print(f"  Early Fusion PR-AUC:  {ef_row.iloc[0].get('pr_auc', 'N/A')}")

    print("\n  Key insight: Attention mechanism provides interpretability —")
    print("  per-modality weights reveal WHICH telemetry channel drives detection")
    print("  for each attack type, enabling rule-based MITRE ATT&CK mapping.")

    # Specific examples
    attack_stats = stats_df[stats_df["scenario"] != "NORMAL (baseline)"]
    if len(attack_stats) > 0:
        print("\n  Examples:")
        for _, row in attack_stats.iterrows():
            means = {m: row[f"{m}_mean"] for m in MODALITY_NAMES}
            dominant = max(means, key=means.get)
            print(f"    {row['scenario'][:40]:<40s} -> {dominant} ({means[dominant]:.3f})")

    print("\nDone!")


if __name__ == "__main__":
    main()
