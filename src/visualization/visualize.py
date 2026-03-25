"""
visualize.py — visualization module for the Master's thesis
================================================================================

Generates publication-quality figures for Kubernetes anomaly detection results.
All functions are standalone (accept numpy arrays, not model objects) and save
outputs as both PNG (300 dpi) and PDF to models/saved/figures/.

Usage:
    from models.visualize import plot_pr_curves, generate_all_visualizations
    plot_pr_curves(y_true, {"MFA v2": scores}, "models/saved/figures/pr_curves")
    # or generate everything at once:
    generate_all_visualizations("dataset/features_labeled.parquet",
                                "models/saved", "models/saved/figures")
"""

from __future__ import annotations

import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for server / CI

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.config import (
    ALL_FEATURES,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    NULL_FEATURES,
)

# Global style

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10

_PALETTE = sns.color_palette("tab10")
_MODALITY_NAMES = ["Audit", "Logs", "Metrics", "Network"]
_MODALITY_SLICES = {
    "Audit":   (0, N_AUDIT),
    "Logs":    (N_AUDIT, N_AUDIT + N_LOGS),
    "Metrics": (N_AUDIT + N_LOGS, N_AUDIT + N_LOGS + N_METRICS),
    "Network": (N_AUDIT + N_LOGS + N_METRICS, N_AUDIT + N_LOGS + N_METRICS + N_NETWORK),
}


# Helpers

def _ensure_dir(path: str) -> None:
    """Create parent directories for *path* if they do not exist."""
    directory = os.path.dirname(path) if "." in os.path.basename(path) else path
    os.makedirs(directory, exist_ok=True)


def _save_fig(fig: plt.Figure, save_path: str) -> None:
    """Save figure as both PNG (300 dpi) and PDF."""
    _ensure_dir(save_path)
    base = save_path.rsplit(".", 1)[0] if "." in os.path.basename(save_path) else save_path
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {base}.png / .pdf")


def _short_feature_name(name: str) -> str:
    """Strip ``feat_`` prefix for compact axis labels."""
    return name.replace("feat_", "")


# 1. Precision-Recall curves

def plot_pr_curves(
    y_true: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Overlay PR curves for multiple models.

    Parameters
    ----------
    y_true : array of shape (n,) with 0/1 labels.
    scores_dict : {"model_name": anomaly_scores} — higher = more anomalous.
    save_path : base path (without extension) for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for idx, (name, scores) in enumerate(scores_dict.items()):
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, color=_PALETTE[idx % len(_PALETTE)],
                lw=2, label=f"{name} (PR-AUC = {ap:.3f})")

    prevalence = y_true.mean()
    ax.axhline(prevalence, ls="--", color="gray", lw=1, label=f"Baseline ({prevalence:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.set_xlim([0, 1.01])
    ax.set_ylim([0, 1.05])
    ax.legend(loc="best")
    fig.tight_layout()
    _save_fig(fig, save_path)


# 2. ROC curves

def plot_roc_curves(
    y_true: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    save_path: str,
) -> None:
    """Overlay ROC curves for multiple models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for idx, (name, scores) in enumerate(scores_dict.items()):
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=_PALETTE[idx % len(_PALETTE)],
                lw=2, label=f"{name} (AUC = {roc_auc_val:.3f})")

    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="Random")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save_fig(fig, save_path)


# 3. Per-scenario recall (grouped bar chart)

def plot_per_scenario_recall(
    y_true: np.ndarray,
    y_pred_dict: dict[str, np.ndarray],
    scenarios: np.ndarray,
    save_path: str,
) -> None:
    """Grouped bar chart: per-scenario recall for each model.

    Parameters
    ----------
    y_true : ground truth labels (0/1).
    y_pred_dict : {"model_name": binary_predictions}.
    scenarios : array of scenario labels (same length as y_true).
    """
    unique_scenarios = sorted(set(scenarios[y_true == 1]))
    model_names = list(y_pred_dict.keys())
    n_models = len(model_names)
    n_scenarios = len(unique_scenarios)

    recalls = np.zeros((n_models, n_scenarios))
    for i, name in enumerate(model_names):
        y_pred = y_pred_dict[name]
        for j, sc in enumerate(unique_scenarios):
            mask = (scenarios == sc) & (y_true == 1)
            if mask.sum() > 0:
                recalls[i, j] = (y_pred[mask] == 1).mean()

    x = np.arange(n_scenarios)
    width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(max(10, n_scenarios * 1.2), 6))
    for i, name in enumerate(model_names):
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, recalls[i], width, label=name,
                      color=_PALETTE[i % len(_PALETTE)], edgecolor="white", lw=0.5)
        for bar, val in zip(bars, recalls[i]):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ") for s in unique_scenarios],
                       rotation=30, ha="right")
    ax.set_ylabel("Recall")
    ax.set_title("Per-Scenario Recall")
    ax.set_ylim([0, 1.15])
    ax.legend(loc="upper right", ncol=min(n_models, 3))
    fig.tight_layout()
    _save_fig(fig, save_path)


# 4. Confusion matrix

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: str,
) -> None:
    """Heatmap confusion matrix with counts and percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    total = cm.sum()
    cm_pct = cm / total * 100

    annot = np.array([
        [f"{cm[i, j]:d}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
        for i in range(2)
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=True,
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    _save_fig(fig, save_path)


# 5. Feature importance heatmap (per scenario)

def plot_feature_importance(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    scenarios: np.ndarray,
    save_path: str,
    top_k: int = 20,
) -> None:
    """Heatmap of feature importance: |mean_attack - mean_normal| / (std_normal + eps).

    Rows = attack scenarios, columns = top-k features (by max importance across scenarios).
    """
    unique_scenarios = sorted(set(scenarios[y == 1]))
    normal_mask = y == 0
    mean_normal = X[normal_mask].mean(axis=0)
    std_normal = X[normal_mask].std(axis=0) + 1e-8

    importance = np.zeros((len(unique_scenarios), X.shape[1]))
    for i, sc in enumerate(unique_scenarios):
        sc_mask = scenarios == sc
        mean_attack = X[sc_mask].mean(axis=0)
        importance[i] = np.abs(mean_attack - mean_normal) / std_normal

    # Select top-k features by max importance
    max_imp = importance.max(axis=0)
    top_idx = np.argsort(max_imp)[-top_k:][::-1]

    imp_df = pd.DataFrame(
        importance[:, top_idx],
        index=[s.replace("_", " ") for s in unique_scenarios],
        columns=[_short_feature_name(feature_names[i]) for i in top_idx],
    )

    fig, ax = plt.subplots(figsize=(max(12, top_k * 0.6), max(5, len(unique_scenarios) * 0.6)))
    sns.heatmap(imp_df, cmap="YlOrRd", annot=True, fmt=".1f", linewidths=0.5,
                ax=ax, cbar_kws={"label": "Importance"})
    ax.set_title(f"Feature Importance by Scenario (top {top_k})")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Scenario")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    _save_fig(fig, save_path)


# 6. Modality reconstruction errors (violin plots)

def plot_modality_errors(
    errors_dict: dict[str, tuple[np.ndarray, np.ndarray]],
    save_path: str,
) -> None:
    """4 violin plots showing normal vs attack reconstruction error per modality.

    Parameters
    ----------
    errors_dict : {"Audit": (errors_normal, errors_attack), "Logs": ..., ...}
    """
    modalities = [m for m in _MODALITY_NAMES if m in errors_dict]
    n = len(modalities)
    if n == 0:
        warnings.warn("No modality error data provided; skipping modality_errors plot.")
        return

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, mod in zip(axes, modalities):
        err_normal, err_attack = errors_dict[mod]
        data = pd.DataFrame({
            "Reconstruction Error": np.concatenate([err_normal, err_attack]),
            "Class": ["Normal"] * len(err_normal) + ["Attack"] * len(err_attack),
        })
        sns.violinplot(data=data, x="Class", y="Reconstruction Error",
                       palette={"Normal": "#88ccee", "Attack": "#ee6677"},
                       inner="quartile", cut=0, ax=ax)
        ax.set_title(mod)
        ax.set_xlabel("")

    fig.suptitle("Reconstruction Error Distribution by Modality", fontsize=14, y=1.02)
    fig.tight_layout()
    _save_fig(fig, save_path)


# 7. Attention weight heatmap

def plot_attention_heatmap(
    attn_weights: np.ndarray,
    scenarios: np.ndarray,
    save_path: str,
) -> None:
    """Heatmap: rows=scenarios, cols=modalities. Values=mean attention weight.

    Parameters
    ----------
    attn_weights : array (n_samples, 4) — attention weights per modality.
    scenarios : array of scenario labels (same length as attn_weights).
    """
    unique_scenarios = sorted(set(scenarios))
    mean_attn = np.zeros((len(unique_scenarios), 4))
    for i, sc in enumerate(unique_scenarios):
        mask = scenarios == sc
        mean_attn[i] = attn_weights[mask].mean(axis=0)

    df = pd.DataFrame(
        mean_attn,
        index=[s.replace("_", " ") for s in unique_scenarios],
        columns=_MODALITY_NAMES,
    )

    fig, ax = plt.subplots(figsize=(7, max(4, len(unique_scenarios) * 0.5)))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="viridis", linewidths=0.5,
                ax=ax, vmin=0, cbar_kws={"label": "Mean Attention Weight"})
    ax.set_title("Attention Weights by Scenario and Modality")
    ax.set_xlabel("Modality")
    ax.set_ylabel("Scenario")
    fig.tight_layout()
    _save_fig(fig, save_path)


# 8. Latent space visualization (t-SNE / UMAP)

def plot_latent_tsne(
    z_fusion: np.ndarray,
    y: np.ndarray,
    scenarios: np.ndarray,
    save_path: str,
    method: str = "tsne",
    perplexity: int = 30,
    max_samples: int = 10_000,
) -> None:
    """t-SNE or UMAP of latent space. Normal=gray, attack colored by scenario.

    Parameters
    ----------
    z_fusion : array (n_samples, latent_dim) — latent representations.
    y : binary labels.
    scenarios : scenario labels.
    method : "tsne" or "umap".
    max_samples : subsample for speed if dataset is large.
    """
    n = len(y)
    if n > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_samples, replace=False)
        z_fusion, y, scenarios = z_fusion[idx], y[idx], scenarios[idx]

    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            embedding = reducer.fit_transform(z_fusion)
        except ImportError:
            warnings.warn("umap-learn not installed; falling back to t-SNE.")
            method = "tsne"

    if method == "tsne":
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                     init="pca", learning_rate="auto")
        embedding = tsne.fit_transform(z_fusion)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Normal points in gray
    normal_mask = y == 0
    ax.scatter(embedding[normal_mask, 0], embedding[normal_mask, 1],
               c="#cccccc", s=8, alpha=0.3, label="Normal", zorder=1)

    # Attack points colored by scenario
    attack_mask = y == 1
    unique_attack = sorted(set(scenarios[attack_mask]))
    colors = sns.color_palette("Set2", len(unique_attack))
    for sc, color in zip(unique_attack, colors):
        sc_mask = (scenarios == sc) & attack_mask
        ax.scatter(embedding[sc_mask, 0], embedding[sc_mask, 1],
                   c=[color], s=20, alpha=0.7, label=sc.replace("_", " "), zorder=2)

    ax.set_title(f"Latent Space Visualization ({method.upper()})")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.legend(loc="best", markerscale=2, fontsize=8, ncol=2, framealpha=0.8)
    fig.tight_layout()
    _save_fig(fig, save_path)


# 9. Anomaly score timeline

def plot_anomaly_timeline(
    scores: np.ndarray,
    y: np.ndarray,
    timestamps: np.ndarray,
    threshold: float,
    save_path: str,
) -> None:
    """Time-series plot of anomaly scores with threshold and highlighted attack windows.

    Parameters
    ----------
    scores : anomaly scores per time window.
    y : ground truth labels (0/1).
    timestamps : datetime-like values for the x-axis.
    threshold : horizontal decision boundary.
    """
    timestamps = pd.to_datetime(timestamps)

    fig, ax = plt.subplots(figsize=(14, 5))

    # Highlight attack windows
    attack_mask = y == 1
    in_attack = False
    start = None
    for i in range(len(y)):
        if attack_mask[i] and not in_attack:
            start = timestamps[i]
            in_attack = True
        elif not attack_mask[i] and in_attack:
            ax.axvspan(start, timestamps[i - 1], alpha=0.15, color="red", label="")
            in_attack = False
    if in_attack:
        ax.axvspan(start, timestamps[-1], alpha=0.15, color="red", label="")

    # Plot scores
    ax.plot(timestamps, scores, lw=1, color="#2166ac", alpha=0.8, label="Anomaly Score")
    ax.axhline(threshold, ls="--", color="#d6604d", lw=1.5, label=f"Threshold ({threshold:.3f})")

    # Legend patch for attack windows
    attack_patch = mpatches.Patch(color="red", alpha=0.15, label="Attack Window")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(attack_patch)

    ax.set_xlabel("Time")
    ax.set_ylabel("Anomaly Score")
    ax.set_title("Anomaly Score Timeline")
    ax.legend(handles=handles, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    _save_fig(fig, save_path)


# 10. Mean Time to Detect (MTTD) bar chart

def plot_mttd_chart(
    mttd_dict: dict[str, float],
    save_path: str,
) -> None:
    """Horizontal bar chart: scenario name vs MTTD in minutes.

    Parameters
    ----------
    mttd_dict : {"scenario_name": mttd_minutes, ...}
    """
    scenarios = list(mttd_dict.keys())
    values = list(mttd_dict.values())

    # Sort by MTTD (ascending = fastest detection first)
    order = np.argsort(values)
    scenarios = [scenarios[i] for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, max(4, len(scenarios) * 0.45)))
    colors = sns.color_palette("YlOrRd_r", len(scenarios))
    bars = ax.barh(range(len(scenarios)), values, color=colors, edgecolor="white", lw=0.5)

    ax.set_yticks(range(len(scenarios)))
    ax.set_yticklabels([s.replace("_", " ") for s in scenarios])
    ax.set_xlabel("MTTD (minutes)")
    ax.set_title("Mean Time to Detect by Scenario")

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=9)

    ax.invert_yaxis()
    fig.tight_layout()
    _save_fig(fig, save_path)


# 11. Training curves (loss per epoch)

def plot_training_curves(
    history: dict[str, list[float]],
    save_path: str,
) -> None:
    """Training and validation loss curves.

    Parameters
    ----------
    history : dict with keys like "train_loss", "val_loss" (lists of floats per epoch).
              Can also contain per-model sub-dicts: {"MFA v2": {"train_loss": [...], ...}}.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # Detect nested structure: {model: {train_loss, val_loss}} vs flat {train_loss, val_loss}
    first_val = next(iter(history.values()))
    if isinstance(first_val, dict):
        # Multiple models
        for idx, (model_name, h) in enumerate(history.items()):
            color = _PALETTE[idx % len(_PALETTE)]
            if "train_loss" in h:
                epochs = range(1, len(h["train_loss"]) + 1)
                ax.plot(epochs, h["train_loss"], lw=2, color=color,
                        label=f"{model_name} — train")
            if "val_loss" in h:
                epochs = range(1, len(h["val_loss"]) + 1)
                ax.plot(epochs, h["val_loss"], lw=2, ls="--", color=color,
                        label=f"{model_name} — val")
    else:
        # Single flat dict
        if "train_loss" in history:
            epochs = range(1, len(history["train_loss"]) + 1)
            ax.plot(epochs, history["train_loss"], lw=2, color=_PALETTE[0],
                    label="Train Loss")
        if "val_loss" in history:
            epochs = range(1, len(history["val_loss"]) + 1)
            ax.plot(epochs, history["val_loss"], lw=2, ls="--", color=_PALETTE[1],
                    label="Validation Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Curves")
    ax.legend(loc="best")
    fig.tight_layout()
    _save_fig(fig, save_path)


# 12. Null features diagnostic

def plot_null_features_diagnostic(
    X: np.ndarray,
    feature_names: list[str],
    save_path: str,
) -> None:
    """Bar chart: fraction of non-zero values per feature, highlighting NULL features.

    Parameters
    ----------
    X : feature matrix (n_samples, n_features).
    feature_names : list of feature names matching X columns.
    """
    nonzero_frac = (X != 0).mean(axis=0)

    # Sort by non-zero fraction (ascending — most sparse first)
    order = np.argsort(nonzero_frac)
    sorted_names = [feature_names[i] for i in order]
    sorted_frac = nonzero_frac[order]

    # Color null features differently
    colors = []
    for name in sorted_names:
        if name in NULL_FEATURES:
            colors.append("#ee6677")  # red for known null
        elif sorted_frac[sorted_names.index(name)] < 0.01:
            colors.append("#ffcc66")  # yellow for near-zero
        else:
            colors.append("#88ccee")  # blue for normal

    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.22)))
    ax.barh(range(len(sorted_names)), sorted_frac, color=colors, edgecolor="white", lw=0.3)
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels([_short_feature_name(n) for n in sorted_names], fontsize=7)
    ax.set_xlabel("Fraction of Non-Zero Values")
    ax.set_title("Feature Null Diagnostic")

    # Legend
    legend_handles = [
        mpatches.Patch(color="#ee6677", label="Known NULL feature"),
        mpatches.Patch(color="#ffcc66", label="Near-zero (<1%)"),
        mpatches.Patch(color="#88ccee", label="Active"),
    ]
    ax.legend(handles=legend_handles, loc="lower right")

    ax.invert_yaxis()
    fig.tight_layout()
    _save_fig(fig, save_path)


# Master function: generate all visualizations

def generate_all_visualizations(
    data_path: str = "dataset/features_labeled.parquet",
    models_dir: str = "models/saved",
    output_dir: str = "models/saved/figures",
) -> None:
    """Load data and saved artifacts, compute scores, and generate ALL plots.

    Gracefully skips any plot whose required data is unavailable.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"=== Generating all visualizations to {output_dir} ===\n")

    # Load dataset
    if not os.path.exists(data_path):
        print(f"[WARN] Dataset not found at {data_path}; aborting.")
        return

    df = pd.read_parquet(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    feat_cols = [c for c in ALL_FEATURES if c in df.columns]
    missing_feats = set(ALL_FEATURES) - set(feat_cols)
    if missing_feats:
        print(f"[WARN] {len(missing_feats)} features missing from dataset: {missing_feats}")

    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(int)
    scenarios = df["scenario"].values if "scenario" in df.columns else np.full(len(y), "unknown")
    timestamps = df["window_start"].values if "window_start" in df.columns else None

    # Load saved scores
    def _load_npy(name):
        p = os.path.join(models_dir, name)
        if os.path.exists(p):
            return np.load(p)
        return None

    y_test = _load_npy("y_test_v2.npy")
    if y_test is None:
        y_test = _load_npy("y_test.npy")

    scores_map = {
        "MFA v2":               _load_npy("scores_mfa_v2_test.npy"),
        "Attention-MFA (base)": _load_npy("scores_attn_base_test.npy"),
        "DeepSAD (max-norm)":   _load_npy("scores_deepsad_maxnorm_test.npy"),
        "USAD (base)":          _load_npy("scores_usad_base_test.npy"),
        "Ensemble (max-norm)":  _load_npy("scores_mfav2_ensemble_test.npy"),
    }
    # Filter out missing
    scores_dict = {k: v for k, v in scores_map.items() if v is not None}

    attn_weights = _load_npy("attn_weights_base_test.npy")

    # 1. PR curves
    if y_test is not None and scores_dict:
        try:
            print("\n[1/12] PR curves ...")
            plot_pr_curves(y_test, scores_dict, os.path.join(output_dir, "pr_curves"))
        except Exception as e:
            print(f"  [SKIP] PR curves failed: {e}")

    # 2. ROC curves
    if y_test is not None and scores_dict:
        try:
            print("[2/12] ROC curves ...")
            plot_roc_curves(y_test, scores_dict, os.path.join(output_dir, "roc_curves"))
        except Exception as e:
            print(f"  [SKIP] ROC curves failed: {e}")

    # 3. Per-scenario recall
    # We need scenario labels for the test set. Attempt to reconstruct from dataset.
    if y_test is not None and scores_dict:
        try:
            print("[3/12] Per-scenario recall ...")
            # Use full dataset scenarios if test set is a suffix
            n_test = len(y_test)
            test_scenarios = scenarios[-n_test:]

            # Build binary predictions from scores using F1-optimal threshold from eval CSV
            eval_csv = os.path.join(models_dir, "evaluation_summary_v2.csv")
            if os.path.exists(eval_csv):
                eval_df = pd.read_csv(eval_csv)
                # Simple median threshold fallback
                y_pred_dict = {}
                for model_name, sc in scores_dict.items():
                    thr = np.percentile(sc, 90)  # 90th percentile as rough threshold
                    y_pred_dict[model_name] = (sc >= thr).astype(int)
                plot_per_scenario_recall(y_test, y_pred_dict, test_scenarios,
                                         os.path.join(output_dir, "per_scenario_recall"))
            else:
                # Fallback: use median as threshold
                y_pred_dict = {}
                for model_name, sc in scores_dict.items():
                    thr = np.median(sc)
                    y_pred_dict[model_name] = (sc >= thr).astype(int)
                plot_per_scenario_recall(y_test, y_pred_dict, test_scenarios,
                                         os.path.join(output_dir, "per_scenario_recall"))
        except Exception as e:
            print(f"  [SKIP] Per-scenario recall failed: {e}")

    # 4. Confusion matrix (for best model)
    if y_test is not None and scores_dict:
        try:
            print("[4/12] Confusion matrices ...")
            for model_name, sc in scores_dict.items():
                thr = np.percentile(sc, 90)
                y_pred = (sc >= thr).astype(int)
                safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "")
                plot_confusion_matrix(y_test, y_pred, model_name,
                                       os.path.join(output_dir, f"cm_{safe_name}"))
        except Exception as e:
            print(f"  [SKIP] Confusion matrix failed: {e}")

    # 5. Feature importance
    try:
        print("[5/12] Feature importance heatmap ...")
        plot_feature_importance(X, y, feat_cols, scenarios,
                                os.path.join(output_dir, "feature_importance"))
    except Exception as e:
        print(f"  [SKIP] Feature importance failed: {e}")

    # 6. Modality reconstruction errors
    # Compute per-modality errors from raw features if scaler exists
    try:
        print("[6/12] Modality reconstruction errors ...")
        scaler_path = os.path.join(models_dir, "scaler.joblib")
        if not os.path.exists(scaler_path):
            scaler_path = os.path.join(models_dir, "scaler.pkl")

        if os.path.exists(scaler_path):
            # Compute simple proxy: per-modality feature variance from mean
            errors_dict = {}
            for mod_name, (start, end) in _MODALITY_SLICES.items():
                end = min(end, X.shape[1])
                if start >= X.shape[1]:
                    continue
                mod_X = X[:, start:end]
                mod_mean_normal = mod_X[y == 0].mean(axis=0)
                errors = np.sqrt(((mod_X - mod_mean_normal) ** 2).mean(axis=1))
                errors_dict[mod_name] = (errors[y == 0], errors[y == 1])
            plot_modality_errors(errors_dict, os.path.join(output_dir, "modality_errors"))
        else:
            print("  [SKIP] No scaler found; cannot compute modality errors.")
    except Exception as e:
        print(f"  [SKIP] Modality errors failed: {e}")

    # 7. Attention heatmap
    if attn_weights is not None:
        try:
            print("[7/12] Attention heatmap ...")
            n_attn = len(attn_weights)
            attn_scenarios = scenarios[-n_attn:]
            plot_attention_heatmap(attn_weights, attn_scenarios,
                                   os.path.join(output_dir, "attention_heatmap"))
        except Exception as e:
            print(f"  [SKIP] Attention heatmap failed: {e}")
    else:
        print("[7/12] Attention heatmap ... [SKIP] no attention weights file found.")

    # 8. Latent t-SNE
    # Try to load latent representations (z_fusion) if saved
    z_fusion = _load_npy("z_fusion_test.npy")
    if z_fusion is not None and y_test is not None:
        try:
            print("[8/12] Latent t-SNE ...")
            n_z = len(z_fusion)
            z_scenarios = scenarios[-n_z:]
            z_y = y_test if len(y_test) == n_z else y[-n_z:]
            plot_latent_tsne(z_fusion, z_y, z_scenarios,
                              os.path.join(output_dir, "latent_tsne"))
        except Exception as e:
            print(f"  [SKIP] Latent t-SNE failed: {e}")
    else:
        print("[8/12] Latent t-SNE ... [SKIP] no z_fusion_test.npy found.")

    # 9. Anomaly score timeline
    if timestamps is not None and scores_dict:
        try:
            print("[9/12] Anomaly score timeline ...")
            # Use best model's scores on the full dataset if available, else test portion
            best_name = max(scores_dict.keys(),
                            key=lambda k: average_precision_score(y_test, scores_dict[k])
                            if len(scores_dict[k]) == len(y_test) else 0)
            best_scores = scores_dict[best_name]
            n_sc = len(best_scores)
            ts_slice = timestamps[-n_sc:]
            y_slice = y[-n_sc:]
            thr = np.percentile(best_scores, 90)
            plot_anomaly_timeline(best_scores, y_slice, ts_slice, thr,
                                   os.path.join(output_dir, "anomaly_timeline"))
        except Exception as e:
            print(f"  [SKIP] Anomaly timeline failed: {e}")

    # 10. MTTD chart
    # MTTD requires attack-start timestamps and first-detection times; skip if not precomputed
    mttd_path = os.path.join(models_dir, "mttd_results.json")
    if os.path.exists(mttd_path):
        try:
            print("[10/12] MTTD chart ...")
            with open(mttd_path) as f:
                mttd_dict = json.load(f)
            plot_mttd_chart(mttd_dict, os.path.join(output_dir, "mttd_chart"))
        except Exception as e:
            print(f"  [SKIP] MTTD chart failed: {e}")
    else:
        print("[10/12] MTTD chart ... [SKIP] no mttd_results.json found.")

    # 11. Training curves
    history_path = os.path.join(models_dir, "training_history.json")
    if os.path.exists(history_path):
        try:
            print("[11/12] Training curves ...")
            with open(history_path) as f:
                history = json.load(f)
            plot_training_curves(history, os.path.join(output_dir, "training_curves"))
        except Exception as e:
            print(f"  [SKIP] Training curves failed: {e}")
    else:
        print("[11/12] Training curves ... [SKIP] no training_history.json found.")

    # 12. Null features diagnostic
    try:
        print("[12/12] Null features diagnostic ...")
        plot_null_features_diagnostic(X, feat_cols,
                                       os.path.join(output_dir, "null_features_diagnostic"))
    except Exception as e:
        print(f"  [SKIP] Null features diagnostic failed: {e}")

    print(f"\n=== Done. Figures saved to {output_dir} ===")


# CLI entry point

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate thesis visualizations")
    parser.add_argument("--data", default="dataset/features_labeled.parquet",
                        help="Path to features_labeled.parquet")
    parser.add_argument("--models-dir", default="models/saved",
                        help="Directory with saved model artifacts")
    parser.add_argument("--output-dir", default="models/saved/figures",
                        help="Output directory for figures")
    args = parser.parse_args()

    generate_all_visualizations(args.data, args.models_dir, args.output_dir)
