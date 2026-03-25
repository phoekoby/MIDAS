"""
visualize_ablation.py -- Visualization of ablation studies and ensemble results
======================================================================================

Generates:
  1. Modality ablation bar chart (delta from Full)
  2. Temporal alpha sweep line plot (PR-AUC + F1)
  3. DeepSAD hyperparameter heatmap (lambda x epochs)
  4. Attention hyperparameter heatmap (n_heads x d_attn)
  5. Ensemble per-scenario heatmap (models + ensemble)
  6. Ensemble PR curve overlay
"""

from __future__ import annotations

import os
import warnings
from src.config import SAVE_DIR, PLOT_DIR

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import auc, precision_recall_curve

os.makedirs(PLOT_DIR, exist_ok=True)

DPI = 150

# Colors
C_PRIMARY = "#2563EB"
C_SECONDARY = "#10B981"
C_ACCENT = "#F59E0B"
C_DANGER = "#EF4444"
C_PURPLE = "#8B5CF6"
C_GRAY = "#6B7280"


# ----------------------------------------
# 1. Modality ablation bar chart
# ----------------------------------------

def plot_modality_ablation(csv_path: str = None):
    """Horizontal bar chart: PR-AUC delta when each modality is removed."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "ablation_modality.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    # Expect columns: variant, pr_auc, roc_auc, f1_opt, rec_fpr1, delta_prauc
    # Filter out 'Full' for the delta chart
    full_prauc = df.loc[df["model"] == "Full", "pr_auc"].values[0]
    ablations = df[df["model"] != "Full"].copy()
    ablations["delta"] = ablations["pr_auc"] - full_prauc

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Absolute PR-AUC
    colors = [C_PRIMARY if v == "Full" else C_GRAY for v in df["model"]]
    ax = axes[0]
    bars = ax.barh(df["model"], df["pr_auc"], color=colors, edgecolor="white")
    ax.set_xlabel("PR-AUC")
    ax.set_title("Modality Ablation: Absolute PR-AUC")
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, df["pr_auc"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    # Right: Delta from Full
    ax = axes[1]
    colors_delta = [C_DANGER if d < -0.05 else C_ACCENT if d < -0.02 else C_SECONDARY
                    for d in ablations["delta"]]
    bars = ax.barh(ablations["model"], ablations["delta"], color=colors_delta, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Delta PR-AUC (vs Full)")
    ax.set_title("Impact of Removing Each Modality")
    for bar, val in zip(bars, ablations["delta"]):
        x_pos = val - 0.005 if val < 0 else val + 0.005
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}", va="center", fontsize=9,
                ha="right" if val < 0 else "left")

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_01_modality.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 2. Temporal alpha sweep
# ----------------------------------------

def plot_alpha_sweep(csv_path: str = None):
    """Line plot: PR-AUC and F1 vs alpha."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "ablation_alpha.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path).sort_values("alpha")

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(df["alpha"], df["pr_auc"], "o-", color=C_PRIMARY, linewidth=2,
             markersize=8, label="PR-AUC", zorder=3)
    ax1.set_xlabel("Alpha (reconstruction weight)", fontsize=12)
    ax1.set_ylabel("PR-AUC", color=C_PRIMARY, fontsize=12)
    ax1.tick_params(axis="y", labelcolor=C_PRIMARY)

    ax2 = ax1.twinx()
    ax2.plot(df["alpha"], df["f1_opt"], "s--", color=C_SECONDARY, linewidth=2,
             markersize=8, label="F1 (oracle)", zorder=3)
    if "f1_val" in df.columns:
        ax2.plot(df["alpha"], df["f1_val"], "^:", color=C_PURPLE, linewidth=2,
                 markersize=8, label="F1 (val)", zorder=3)
    ax2.set_ylabel("F1", color=C_SECONDARY, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=C_SECONDARY)

    # Mark best alpha
    best_idx = df["pr_auc"].idxmax()
    best_alpha = df.loc[best_idx, "alpha"]
    best_prauc = df.loc[best_idx, "pr_auc"]
    ax1.annotate(f"Best: alpha={best_alpha}\nPR-AUC={best_prauc:.3f}",
                 xy=(best_alpha, best_prauc),
                 xytext=(best_alpha + 0.1, best_prauc - 0.03),
                 arrowprops=dict(arrowstyle="->", color=C_DANGER),
                 fontsize=10, color=C_DANGER, fontweight="bold")

    # alpha=1.0 annotation (no prediction)
    if 1.0 in df["alpha"].values:
        ax1.axvline(1.0, color=C_GRAY, linestyle=":", alpha=0.5)
        ax1.text(1.0, ax1.get_ylim()[0] + 0.01, "no prediction\n(recon only)",
                 ha="center", fontsize=8, color=C_GRAY)

    ax1.set_title("Temporal Prediction: Alpha Ablation", fontsize=14)
    ax1.grid(True, alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_02_alpha_sweep.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 3. DeepSAD heatmap
# ----------------------------------------

def plot_deepsad_heatmap(csv_path: str = None):
    """Heatmap: lambda_margin x n_epochs -> PR-AUC."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "hyperparam_deepsad.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    # Pivot to create heatmap
    # Expect columns: lambda_margin, n_epochs, pr_auc, f1_opt, rec_fpr1
    col_lambda = "lambda_margin" if "lambda_margin" in df.columns else "lambda"
    pivot = df.pivot_table(index=col_lambda, columns="n_epochs", values="pr_auc")

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{v:.3f}" for v in pivot.index])

    ax.set_xlabel("n_epochs", fontsize=12)
    ax.set_ylabel("lambda_margin", fontsize=12)
    ax.set_title("DeepSAD Hyperparameter Grid: PR-AUC", fontsize=14)

    # Annotate cells
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            color = "white" if val > pivot.values.mean() + 0.02 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

    # Mark best cell
    best_idx = np.unravel_index(pivot.values.argmax(), pivot.values.shape)
    ax.add_patch(plt.Rectangle((best_idx[1] - 0.5, best_idx[0] - 0.5), 1, 1,
                                fill=False, edgecolor=C_PRIMARY, linewidth=3))

    plt.colorbar(im, label="PR-AUC")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_03_deepsad_grid.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 4. Attention heatmap
# ----------------------------------------

def plot_attention_heatmap(csv_path: str = None):
    """Heatmap: n_heads x d_attn -> PR-AUC."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "hyperparam_attention.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    pivot = df.pivot_table(index="n_heads", columns="d_attn", values="pr_auc")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: PR-AUC heatmap
    ax = axes[0]
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("d_attn", fontsize=12)
    ax.set_ylabel("n_heads", fontsize=12)
    ax.set_title("Attention Grid: PR-AUC", fontsize=14)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            color = "white" if val > pivot.values.mean() + 0.02 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

    best_idx = np.unravel_index(pivot.values.argmax(), pivot.values.shape)
    ax.add_patch(plt.Rectangle((best_idx[1] - 0.5, best_idx[0] - 0.5), 1, 1,
                                fill=False, edgecolor=C_PRIMARY, linewidth=3))
    plt.colorbar(im, ax=ax, label="PR-AUC")

    # Right: #Params bar chart
    ax = axes[1]
    if "n_params" in df.columns:
        labels = [f"h={row['n_heads']}, d={row['d_attn']}" for _, row in df.iterrows()]
        ax.barh(labels, df["n_params"], color=C_PURPLE, alpha=0.7)
        ax.set_xlabel("Number of Parameters")
        ax.set_title("Model Size by Configuration")
    else:
        ax.text(0.5, 0.5, "n_params not available", ha="center", va="center",
                transform=ax.transAxes)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_04_attention_grid.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 5. Ensemble per-scenario heatmap
# ----------------------------------------

def plot_ensemble_per_scenario(csv_path: str = None):
    """Heatmap: scenarios x (individual models + ensemble) -> recall."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "per_scenario_ensemble.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path, index_col=0)

    fig, ax = plt.subplots(figsize=(14, 8))

    # Red-Yellow-Green colormap
    cmap = LinearSegmentedColormap.from_list("ryg", ["#EF4444", "#F59E0B", "#10B981"])
    im = ax.imshow(df.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index, fontsize=10)

    # Annotate cells
    for i in range(len(df.index)):
        for j in range(len(df.columns)):
            val = df.values[i, j]
            color = "white" if val < 0.4 else "black"
            ax.text(j, i, f"{val*100:.0f}%", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)

    ax.set_title("Per-Scenario Detection Recall: Individual Models vs Ensemble",
                 fontsize=14)
    plt.colorbar(im, label="Recall", shrink=0.8)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_05_ensemble_scenario.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 6. Ensemble PR curve overlay
# ----------------------------------------

def plot_ensemble_pr_curves(ensemble_csv: str = None):
    """Overlay PR curves for Temporal, Attn-MFA, and best Ensemble."""
    scores_dir = SAVE_DIR

    # Load available scores
    curves = {}

    # Window-level models
    y_test_path = os.path.join(scores_dir, "y_test_v2.npy")
    if os.path.exists(y_test_path):
        y_test = np.load(y_test_path)

        for name, fname in [
            ("Attn-MFA", "scores_attn_base_test.npy"),
            ("DeepSAD", "scores_deepsad_maxnorm_test.npy"),
        ]:
            p = os.path.join(scores_dir, fname)
            if os.path.exists(p):
                s = np.load(p)
                if len(s) == len(y_test):
                    prec, rec, _ = precision_recall_curve(y_test, s)
                    curves[name] = (prec, rec, auc(rec, prec))

    # Temporal
    y_temp_path = os.path.join(scores_dir, "y_test_temporal.npy")
    s_temp_path = os.path.join(scores_dir, "scores_temporal_test.npy")
    if os.path.exists(y_temp_path) and os.path.exists(s_temp_path):
        y_temp = np.load(y_temp_path)
        s_temp = np.load(s_temp_path)
        prec, rec, _ = precision_recall_curve(y_temp, s_temp)
        curves["Temporal Prediction"] = (prec, rec, auc(rec, prec))

    # Ensemble scores
    s_ens_path = os.path.join(scores_dir, "scores_ensemble_best.npy")
    y_ens_path = os.path.join(scores_dir, "y_ensemble_test.npy")
    if os.path.exists(s_ens_path):
        s_ens = np.load(s_ens_path)
        # Use window-level labels if available
        if os.path.exists(y_ens_path):
            y_ens = np.load(y_ens_path)
        elif os.path.exists(y_test_path):
            y_ens = np.load(y_test_path)
        else:
            y_ens = None
        if y_ens is not None and len(s_ens) == len(y_ens):
            prec, rec, _ = precision_recall_curve(y_ens, s_ens)
            curves["Ensemble (best)"] = (prec, rec, auc(rec, prec))

    if not curves:
        print("[SKIP] No score data available for PR curves")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [C_GRAY, C_PURPLE, C_ACCENT, C_DANGER]

    for i, (name, (prec, rec, ap)) in enumerate(curves.items()):
        color = colors[i % len(colors)]
        lw = 3 if "Ensemble" in name else 2
        ls = "-" if "Ensemble" in name else "--"
        ax.plot(rec, prec, color=color, linewidth=lw, linestyle=ls,
                label=f"{name} (AP={ap:.3f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("PR Curves: Individual Models vs Ensemble", fontsize=14)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_06_ensemble_pr.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 7. Scoring method comparison
# ----------------------------------------

def plot_scoring_ablation(csv_path: str = None):
    """Bar chart comparing scoring methods for the same model."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "ablation_scoring.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    # Auto-detect label column
    label_col = "method" if "method" in df.columns else "model"

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    has_f1_val = "f1_val" in df.columns
    n_bars = 4 if has_f1_val else 3
    width = 0.8 / n_bars

    ax.bar(x - width * 1.5, df["pr_auc"], width, label="PR-AUC", color=C_PRIMARY, alpha=0.85)
    ax.bar(x - width * 0.5, df["f1_opt"], width, label="F1 (oracle)", color=C_SECONDARY, alpha=0.85)
    if has_f1_val:
        ax.bar(x + width * 0.5, df["f1_val"], width, label="F1 (val)", color=C_PURPLE, alpha=0.85)
        ax.bar(x + width * 1.5, df["rec_fpr1"], width, label="Rec@FPR1%", color=C_ACCENT, alpha=0.85)
    else:
        ax.bar(x + width * 0.5, df["rec_fpr1"], width, label="Rec@FPR1%", color=C_ACCENT, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(df[label_col], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Scoring Method Ablation (same Attn-MFA model)", fontsize=14)
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_07_scoring.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# 8. Fusion method comparison
# ----------------------------------------

def plot_fusion_ablation(csv_path: str = None):
    """Bar chart comparing fusion methods."""
    if csv_path is None:
        csv_path = os.path.join(SAVE_DIR, "ablation_fusion.csv")
    if not os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    label_col = "method" if "method" in df.columns else "model"

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    has_f1_val = "f1_val" in df.columns
    n_bars = 4 if has_f1_val else 3
    width = 0.8 / n_bars

    ax.bar(x - width * 1.5, df["pr_auc"], width, label="PR-AUC", color=C_PRIMARY, alpha=0.85)
    ax.bar(x - width * 0.5, df["f1_opt"], width, label="F1 (oracle)", color=C_SECONDARY, alpha=0.85)
    if has_f1_val:
        ax.bar(x + width * 0.5, df["f1_val"], width, label="F1 (val)", color=C_PURPLE, alpha=0.85)
        ax.bar(x + width * 1.5, df["rec_fpr1"], width, label="Rec@FPR1%", color=C_ACCENT, alpha=0.85)
    else:
        ax.bar(x + width * 0.5, df["rec_fpr1"], width, label="Rec@FPR1%", color=C_ACCENT, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(df[label_col], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Fusion Method Ablation", fontsize=14)
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "abl_08_fusion.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    print("=" * 60)
    print("  ABLATION & ENSEMBLE VISUALIZATION")
    print("=" * 60)

    plot_modality_ablation()
    plot_alpha_sweep()
    plot_deepsad_heatmap()
    plot_attention_heatmap()
    plot_ensemble_per_scenario()
    plot_ensemble_pr_curves()
    plot_scoring_ablation()
    plot_fusion_ablation()

    print("\nDone! All available plots saved to:", PLOT_DIR)


if __name__ == "__main__":
    main()
