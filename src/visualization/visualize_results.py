"""
visualize_results.py -- visualization of training results
================================================================================

Generates:
  1. PR-AUC bar chart (all models)
  2. PR curves overlay (top models)
  3. ROC curves overlay (top models)
  4. Confusion matrices (top models at F1-optimal threshold)
  5. Score distributions (normal vs attack)
  6. Attention weights heatmap
  7. Per-scenario detection recall
  8. Feature importance ranking (wide features)
  9. Model comparison radar chart
  10. Training convergence (loss curves from saved models)
"""

from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)

os.makedirs(PLOT_DIR, exist_ok=True)

# Style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
})

COLORS = {
    "Temporal Prediction": "#e74c3c",
    "Attention-MFA (base, sum)": "#2ecc71",
    "DeepSAD (base, sum)": "#3498db",
    "Early Fusion AE (base)": "#9b59b6",
    "TMFA-GRU": "#e67e22",
    "TMFA-LSTM": "#f39c12",
    "USAD (base)": "#1abc9c",
    "OCSVM (standalone)": "#95a5a6",
    "IsolationForest (standalone)": "#bdc3c7",
    "Falco (standalone, all)": "#c0392b",
}

def get_color(name):
    for key, color in COLORS.items():
        if key in name:
            return color
    return "#7f8c8d"


def load_results():
    """Load evaluation summary."""
    csv_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    return pd.read_csv(csv_path)


def load_scores_and_labels():
    """Load saved scores and labels for detailed analysis."""
    data = {}
    y_test = np.load(os.path.join(SAVE_DIR, "y_test_v2.npy"))

    score_files = {
        "Attention-MFA (sum)": "scores_attn_base_test.npy",
        "Early Fusion AE": "scores_early_fusion_test.npy",
        "USAD": "scores_usad_base_test.npy",
        "DeepSAD (MAX-NORM)": "scores_deepsad_maxnorm_test.npy",
    }

    for name, fname in score_files.items():
        path = os.path.join(SAVE_DIR, fname)
        if os.path.exists(path):
            data[name] = np.load(path)

    return data, y_test


def load_temporal_scores():
    """Load Temporal Prediction scores and their pair-based labels.

    The Temporal Prediction model operates on consecutive window pairs,
    so it has its own label array (y_test_temporal.npy) that differs
    from the per-window y_test_v2.npy used by other models.

    Returns:
        scores: (N_pairs,) anomaly scores, or None if unavailable.
        labels: (N_pairs,) binary labels, or None if unavailable.
    """
    scores_path = os.path.join(SAVE_DIR, "scores_temporal_test.npy")
    labels_path = os.path.join(SAVE_DIR, "y_test_temporal.npy")

    if os.path.exists(scores_path) and os.path.exists(labels_path):
        return np.load(scores_path), np.load(labels_path)

    print("  Temporal Prediction scores not found, attempting to regenerate...")
    try:
        import torch
        from sklearn.preprocessing import StandardScaler

        from src.models.attention_fusion_ae import AttentionFusionAutoencoder
        from src.config import (
    PROJECT_ROOT,
    PROJECT_ROOT,
    SAVE_DIR,
            ALL_FEATURES,
            N_AUDIT,
            N_LOGS,
            N_METRICS,
            N_NETWORK,
            Z_AUDIT,
            Z_LOGS,
            Z_METRICS,
            Z_NETWORK,
        )
        from src.models.temporal_prediction import (
            SequenceAnomalyDataset,
            TemporalPredictionAE,
            evaluate_temporal_model,
        )

        ckpt_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
        if not os.path.exists(ckpt_path):
            print("  No temporal_prediction.pt checkpoint found")
            return None, None

        data_path = os.path.join(
            str(PROJECT_ROOT),
            "dataset", "features_labeled.parquet",
        )
        if not os.path.exists(data_path):
            print("  No features_labeled.parquet found")
            return None, None

        df = pd.read_parquet(data_path)
        X = df[ALL_FEATURES].values.astype(np.float32)
        y = df["label"].values.astype(np.int64)
        namespaces = df["entity_namespace"].values

        # Reproduce exact train/test split from train_all.py
        SEED, CLIP = 42, 5.0
        normal_idx = np.where(y == 0)[0]
        attack_idx = np.where(y == 1)[0]
        n_normal = len(normal_idx)
        n_train = int(n_normal * 0.70)
        n_val = int(n_normal * 0.15)
        train_idx = normal_idx[:n_train]
        val_idx = normal_idx[n_train : n_train + n_val]
        test_normal_idx = normal_idx[n_train + n_val:]
        # ALL attacks go to test (unsupervised mode: attack_in_train=False)
        test_idx = np.concatenate([test_normal_idx, attack_idx])

        scaler = StandardScaler()
        X[train_idx] = scaler.fit_transform(X[train_idx])
        X[val_idx] = scaler.transform(X[val_idx])
        X[test_idx] = scaler.transform(X[test_idx])
        X = np.clip(X, -CLIP, CLIP)

        # Build model and load checkpoint
        z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
        d_attn = z_max + z_max % 2  # ensure even for n_heads=2
        base_model = AttentionFusionAutoencoder(
            n_audit=N_AUDIT, n_logs=N_LOGS,
            n_metrics=N_METRICS, n_network=N_NETWORK,
            d_attn=d_attn, n_heads=2,
        )
        base_model.register_buffer("_modality_thresholds", torch.zeros(4))
        model = TemporalPredictionAE(base_model=base_model)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=True)
        model.eval()

        n_feat = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
        seq_test = SequenceAnomalyDataset(
            X[test_idx], y[test_idx], namespaces[test_idx], n_feat,
        )
        scores, labels = evaluate_temporal_model(
            model, seq_test, torch.device("cpu"),
        )

        # Cache for future runs
        np.save(scores_path, scores)
        np.save(labels_path, labels)
        print(f"  Regenerated and saved temporal scores: {scores.shape}")
        return scores, labels

    except Exception as e:
        print(f"  Could not regenerate temporal scores: {e}")
        return None, None


# ----------------------------------------
# 1. PR-AUC Bar Chart
# ----------------------------------------
def plot_prauc_bars(df):
    """Bar chart of PR-AUC for all models."""
    # Filter out broken extended models
    mask = ~df["model"].str.contains("extended|ext\\)", case=False)
    df_plot = df[mask].sort_values("pr_auc", ascending=True).copy()

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = [get_color(m) for m in df_plot["model"]]
    bars = ax.barh(range(len(df_plot)), df_plot["pr_auc"], color=colors, edgecolor="white", height=0.7)

    # Add value labels
    for i, (v, m) in enumerate(zip(df_plot["pr_auc"], df_plot["model"])):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(df_plot["model"], fontsize=9)
    ax.set_xlabel("PR-AUC")
    ax.set_title("PR-AUC Comparison (All Models)", fontweight="bold", fontsize=14)
    ax.set_xlim(0, 1.05)
    ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.3, label="Random baseline")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "01_prauc_bars.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 2. PR Curves
# ----------------------------------------
def plot_pr_curves(scores_dict, y_test, temporal_scores=None, temporal_labels=None):
    """Precision-Recall curves for top models."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, scores in scores_dict.items():
        if len(scores) != len(y_test):
            continue
        precision, recall, _ = precision_recall_curve(y_test, scores)
        pr_auc_val = auc(recall, precision)
        ax.plot(recall, precision, label=f"{name} (AUC={pr_auc_val:.3f})",
                linewidth=2, color=get_color(name))

    # Temporal Prediction (uses its own pair-based labels)
    if temporal_scores is not None and temporal_labels is not None:
        precision, recall, _ = precision_recall_curve(temporal_labels, temporal_scores)
        pr_auc_val = auc(recall, precision)
        ax.plot(recall, precision, label=f"Temporal Prediction (AUC={pr_auc_val:.3f})",
                linewidth=2.5, color=get_color("Temporal Prediction"), linestyle="-")

    # Random baseline
    baseline = y_test.sum() / len(y_test)
    ax.axhline(y=baseline, color="gray", linestyle="--", alpha=0.5, label=f"Random ({baseline:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves", fontweight="bold", fontsize=14)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "02_pr_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 3. ROC Curves
# ----------------------------------------
def plot_roc_curves(scores_dict, y_test, temporal_scores=None, temporal_labels=None):
    """ROC curves for top models."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for name, scores in scores_dict.items():
        if len(scores) != len(y_test):
            continue
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_val:.3f})",
                linewidth=2, color=get_color(name))

    # Temporal Prediction (uses its own pair-based labels)
    if temporal_scores is not None and temporal_labels is not None:
        fpr_t, tpr_t, _ = roc_curve(temporal_labels, temporal_scores)
        roc_auc_val = auc(fpr_t, tpr_t)
        ax.plot(fpr_t, tpr_t, label=f"Temporal Prediction (AUC={roc_auc_val:.3f})",
                linewidth=2.5, color=get_color("Temporal Prediction"))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves", fontweight="bold", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)

    # Zoom inset for FPR < 5%
    axins = ax.inset_axes([0.4, 0.15, 0.55, 0.45])
    for name, scores in scores_dict.items():
        if len(scores) != len(y_test):
            continue
        fpr, tpr, _ = roc_curve(y_test, scores)
        axins.plot(fpr, tpr, linewidth=2, color=get_color(name))
    if temporal_scores is not None and temporal_labels is not None:
        fpr_t, tpr_t, _ = roc_curve(temporal_labels, temporal_scores)
        axins.plot(fpr_t, tpr_t, linewidth=2.5, color=get_color("Temporal Prediction"))
    axins.set_xlim(0, 0.05)
    axins.set_ylim(0.5, 1.0)
    axins.set_title("FPR < 5% (zoom)", fontsize=9)
    axins.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "03_roc_curves.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 4. Confusion Matrices
# ----------------------------------------
def plot_confusion_matrices(scores_dict, y_test, temporal_scores=None, temporal_labels=None):
    """Confusion matrices at F1-optimal thresholds."""
    # Build combined dict: regular models + temporal prediction (with own labels)
    all_models = list(scores_dict.items())
    all_labels = [y_test] * len(all_models)
    if temporal_scores is not None and temporal_labels is not None:
        all_models.append(("Temporal Prediction", temporal_scores))
        all_labels.append(temporal_labels)

    n = len(all_models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, scores), y_ref in zip(axes, all_models, all_labels):
        if len(scores) != len(y_ref):
            continue
        # F1-optimal threshold
        prec, rec, thr = precision_recall_curve(y_ref, scores)
        f1s = 2 * prec * rec / (prec + rec + 1e-10)
        best_idx = np.argmax(f1s)
        best_thr = thr[best_idx] if best_idx < len(thr) else thr[-1]
        preds = (scores >= best_thr).astype(int)

        cm = confusion_matrix(y_ref, preds)
        # Normalize for display
        cm_pct = cm.astype(float)
        cm_pct[0] = cm_pct[0] / cm_pct[0].sum() * 100
        cm_pct[1] = cm_pct[1] / cm_pct[1].sum() * 100

        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)

        # Annotations
        for i in range(2):
            for j in range(2):
                color = "white" if cm_pct[i, j] > 60 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                        ha="center", va="center", fontsize=12, color=color, fontweight="bold")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Attack"])
        ax.set_yticklabels(["Normal", "Attack"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        f1_val = f1_score(y_ref, preds)
        ax.set_title(f"{name}\nF1={f1_val:.3f}", fontweight="bold", fontsize=11)

    plt.suptitle("Confusion Matrices (F1-optimal threshold)", fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "04_confusion_matrices.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 5. Score Distributions
# ----------------------------------------
def plot_score_distributions(scores_dict, y_test, temporal_scores=None, temporal_labels=None):
    """Score distributions for normal vs attack."""
    # Build combined list including temporal prediction
    all_items = list(scores_dict.items())
    all_labels_list = [y_test] * len(all_items)
    if temporal_scores is not None and temporal_labels is not None:
        all_items.append(("Temporal Prediction", temporal_scores))
        all_labels_list.append(temporal_labels)

    n = len(all_items)
    ncols = (n + 1) // 2
    fig, axes = plt.subplots(2, ncols, figsize=(7 * ncols, 10))
    axes = axes.flatten()

    last_used = 0
    for i, ((name, scores), y_ref) in enumerate(zip(all_items, all_labels_list)):
        if len(scores) != len(y_ref):
            continue
        ax = axes[i]
        normal = scores[y_ref == 0]
        attack = scores[y_ref == 1]

        ax.hist(normal, bins=80, alpha=0.6, color="#2ecc71", label=f"Normal (n={len(normal)})", density=True)
        ax.hist(attack, bins=30, alpha=0.7, color="#e74c3c", label=f"Attack (n={len(attack)})", density=True)

        # F1-optimal threshold
        prec, rec, thr = precision_recall_curve(y_ref, scores)
        f1s = 2 * prec * rec / (prec + rec + 1e-10)
        best_idx = np.argmax(f1s)
        best_thr = thr[best_idx] if best_idx < len(thr) else thr[-1]
        ax.axvline(x=best_thr, color="black", linestyle="--", linewidth=2, label=f"Threshold={best_thr:.3f}")

        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        last_used = i

    # Hide unused axes
    for j in range(last_used + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Score Distributions: Normal vs Attack", fontweight="bold", fontsize=14)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "05_score_distributions.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 6. Attention Weights Heatmap
# ----------------------------------------
def plot_attention_weights():
    """Attention weights: normal vs attack windows."""
    attn_path = os.path.join(SAVE_DIR, "attn_weights_base_test.npy")
    y_path = os.path.join(SAVE_DIR, "y_test_v2.npy")

    if not os.path.exists(attn_path):
        print("  Skipping attention weights (file not found)")
        return

    attn = np.load(attn_path)  # (N, 4)
    y_test = np.load(y_path)

    modalities = ["Audit", "Logs", "Metrics", "Network"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Average attention weights
    normal_attn = attn[y_test == 0].mean(axis=0)
    attack_attn = attn[y_test == 1].mean(axis=0)

    x = np.arange(4)
    width = 0.35
    axes[0].bar(x - width/2, normal_attn, width, label="Normal", color="#2ecc71", alpha=0.8)
    axes[0].bar(x + width/2, attack_attn, width, label="Attack", color="#e74c3c", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modalities)
    axes[0].set_ylabel("Mean Attention Weight")
    axes[0].set_title("Attention Weights: Normal vs Attack", fontweight="bold")
    axes[0].legend()

    # Attention shift (attack - normal)
    shift = attack_attn - normal_attn
    colors = ["#e74c3c" if s > 0 else "#2ecc71" for s in shift]
    axes[1].bar(modalities, shift, color=colors, alpha=0.8)
    axes[1].axhline(y=0, color="black", linewidth=0.5)
    axes[1].set_ylabel("Attention Shift (Attack - Normal)")
    axes[1].set_title("Attention Shift During Attack", fontweight="bold")

    # Box plot of attention distributions
    data_normal = [attn[y_test == 0, i] for i in range(4)]
    data_attack = [attn[y_test == 1, i] for i in range(4)]

    bp1 = axes[2].boxplot(data_normal, positions=x - 0.2, widths=0.3,
                           patch_artist=True, boxprops=dict(facecolor="#2ecc71", alpha=0.5))
    bp2 = axes[2].boxplot(data_attack, positions=x + 0.2, widths=0.3,
                           patch_artist=True, boxprops=dict(facecolor="#e74c3c", alpha=0.5))
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(modalities)
    axes[2].set_ylabel("Attention Weight")
    axes[2].set_title("Attention Distribution", fontweight="bold")
    axes[2].legend([bp1["boxes"][0], bp2["boxes"][0]], ["Normal", "Attack"])

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "06_attention_weights.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 7. Per-Scenario Detection Recall
# ----------------------------------------
def _compute_per_scenario_recalls(scores, y_ref, scenarios_ref, unique_scenarios):
    """Compute per-scenario recall at F1-optimal threshold."""
    prec, rec, thr = precision_recall_curve(y_ref, scores)
    f1s = 2 * prec * rec / (prec + rec + 1e-10)
    best_idx = np.argmax(f1s)
    best_thr = thr[best_idx] if best_idx < len(thr) else thr[-1]
    preds = (scores >= best_thr).astype(int)

    recalls = {}
    for scen in unique_scenarios:
        mask = scenarios_ref == scen
        if mask.sum() == 0:
            continue
        scen_preds = preds[mask]
        scen_labels = y_ref[mask]
        atk_mask = scen_labels == 1
        if atk_mask.sum() > 0:
            recalls[scen] = scen_preds[atk_mask].mean()
        else:
            recalls[scen] = np.nan
    return recalls


def _build_temporal_pair_scenarios(scenarios_test, y_test):
    """Reconstruct per-pair scenario labels matching SequenceAnomalyDataset.

    SequenceAnomalyDataset sorts by (namespace_str, original_index)
    and pairs consecutive windows within the same namespace.
    For scenario tracking, we assign each pair the scenario of the
    attack window (if any) in the pair.
    """
    # SequenceAnomalyDataset uses entity_namespace, but for scenario we
    # need to reproduce the same sort order and pair logic using
    # the full dataframe.  Since we don't have namespaces here,
    # load them from the parquet.
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    y_all = df["label"].values
    scenarios_all = df["scenario"].values
    namespaces_all = df["entity_namespace"].values

    # Reproduce split
    np.random.seed(42)
    normal_idx = np.where(y_all == 0)[0]
    attack_idx = np.where(y_all == 1)[0]
    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]
    perm_attack = np.random.permutation(attack_idx)
    # Unsupervised mode: ALL attacks go to test
    attack_test_idx = perm_attack  # all attacks
    test_idx = np.concatenate([test_normal_idx, attack_test_idx])

    y_t = y_all[test_idx]
    scen_t = scenarios_all[test_idx]
    ns_t = namespaces_all[test_idx]

    # Reproduce SequenceAnomalyDataset sort and pair logic
    indices = np.arange(len(test_idx))
    ns_keys = np.array([str(ns) for ns in ns_t])
    sort_order = np.lexsort((indices, ns_keys))

    y_sorted = y_t[sort_order]
    scen_sorted = scen_t[sort_order]
    ns_sorted = ns_keys[sort_order]

    pair_scenarios = []
    pair_labels = []
    for i in range(len(y_sorted) - 1):
        if ns_sorted[i] == ns_sorted[i + 1]:
            label = int(y_sorted[i] == 1 or y_sorted[i + 1] == 1)
            pair_labels.append(label)
            # Assign scenario: prefer the attack window's scenario
            if y_sorted[i + 1] == 1:
                pair_scenarios.append(scen_sorted[i + 1])
            elif y_sorted[i] == 1:
                pair_scenarios.append(scen_sorted[i])
            else:
                pair_scenarios.append(scen_sorted[i])

    return np.array(pair_scenarios), np.array(pair_labels)


def plot_per_scenario_recall():
    """Per-scenario detection heatmap for top models."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet"
    )
    if not os.path.exists(data_path):
        print("  Skipping per-scenario (dataset not found)")
        return

    df = pd.read_parquet(data_path)
    y = df["label"].values
    scenarios = df["scenario"].values

    # Reproduce split
    np.random.seed(42)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]
    perm_attack = np.random.permutation(attack_idx)
    # Unsupervised mode: ALL attacks go to test
    attack_test_idx = perm_attack  # all attacks
    test_idx = np.concatenate([test_normal_idx, attack_test_idx])

    y_test = y[test_idx]
    scenarios_test = scenarios[test_idx]

    # Load scores for window-level models
    score_files = {
        "Attn-MFA": "scores_attn_base_test.npy",
        "Early Fusion": "scores_early_fusion_test.npy",
        "USAD": "scores_usad_base_test.npy",
        "DeepSAD": "scores_deepsad_maxnorm_test.npy",
    }

    unique_scenarios = sorted([s for s in np.unique(scenarios_test) if s])
    results = {}

    for model_name, fname in score_files.items():
        path = os.path.join(SAVE_DIR, fname)
        if not os.path.exists(path):
            continue
        scores = np.load(path)
        if len(scores) != len(y_test):
            continue
        results[model_name] = _compute_per_scenario_recalls(
            scores, y_test, scenarios_test, unique_scenarios,
        )

    # Temporal Prediction (pair-based)
    temporal_scores_path = os.path.join(SAVE_DIR, "scores_temporal_test.npy")
    temporal_labels_path = os.path.join(SAVE_DIR, "y_test_temporal.npy")
    if os.path.exists(temporal_scores_path) and os.path.exists(temporal_labels_path):
        try:
            t_scores = np.load(temporal_scores_path)
            t_labels = np.load(temporal_labels_path)
            pair_scenarios, pair_labels_check = _build_temporal_pair_scenarios(
                scenarios_test, y_test,
            )
            if len(pair_scenarios) == len(t_scores):
                results["Temporal"] = _compute_per_scenario_recalls(
                    t_scores, t_labels, pair_scenarios, unique_scenarios,
                )
            else:
                print(f"  Warning: temporal pair count mismatch "
                      f"({len(pair_scenarios)} vs {len(t_scores)})")
        except Exception as e:
            print(f"  Warning: could not add Temporal Prediction to per-scenario: {e}")

    if not results:
        print("  Skipping per-scenario (no scores)")
        return

    # Build heatmap
    models = list(results.keys())
    heatmap = np.zeros((len(unique_scenarios), len(models)))
    for j, model in enumerate(models):
        for i, scen in enumerate(unique_scenarios):
            heatmap[i, j] = results[model].get(scen, np.nan)

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(heatmap, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    for i in range(len(unique_scenarios)):
        for j in range(len(models)):
            val = heatmap[i, j]
            if np.isnan(val):
                continue
            color = "white" if val < 0.4 or val > 0.8 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=11,
                    fontweight="bold", color=color)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_yticks(range(len(unique_scenarios)))
    ax.set_yticklabels([s.replace("_", " ") for s in unique_scenarios], fontsize=10)
    ax.set_title("Per-Scenario Detection Recall (F1-optimal threshold)", fontweight="bold", fontsize=13)

    fig.colorbar(im, ax=ax, label="Recall", shrink=0.8)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "07_per_scenario_recall.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 8. Feature Importance Ranking
# ----------------------------------------
def plot_feature_ranking():
    """Top features from wide feature selection."""
    rank_path = os.path.join(SAVE_DIR, "feature_ranking_wide.csv")
    if not os.path.exists(rank_path):
        print("  Skipping feature ranking (file not found)")
        return

    ranking = pd.read_csv(rank_path)
    top = ranking.head(30).copy()
    # Use mi_score as the bar value; sort by combined_rank (ascending = best first -> reverse for barh)
    top = top.sort_values("mi_score", ascending=True)

    # Color by modality
    from src.config import classify_feature_modality
    mod_colors = {"audit": "#e74c3c", "logs": "#3498db", "metrics": "#2ecc71", "network": "#9b59b6"}
    colors = [mod_colors.get(classify_feature_modality(f), "#95a5a6") for f in top["feature"]]

    fig, ax = plt.subplots(figsize=(12, 10))
    bars = ax.barh(range(len(top)), top["mi_score"], color=colors, edgecolor="white", height=0.7)

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=8)
    ax.set_xlabel("Mutual Information Score")
    ax.set_title("Top-30 Features (Wide Selection)", fontweight="bold", fontsize=14)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=m.title()) for m, c in mod_colors.items()]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "08_feature_ranking.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 9. Model Comparison Radar
# ----------------------------------------
def plot_radar(df):
    """Radar chart comparing top models across metrics."""
    top_models = [
        "Temporal Prediction",
        "Attention-MFA (base, sum)",
        "DeepSAD (base, sum)",
        "Early Fusion AE (base)",
        "TMFA-GRU",
        "USAD (base)",
    ]

    metrics = ["pr_auc", "roc_auc", "f1_opt", "f1_val", "p_opt", "r_opt", "rec_fpr1"]
    metric_labels = ["PR-AUC", "ROC-AUC", "F1 (oracle)", "F1 (val)", "Precision", "Recall", "Rec@FPR1%"]

    # Drop f1_val axis if column is missing from the data
    if "f1_val" not in df.columns:
        idx = metrics.index("f1_val")
        metrics.pop(idx)
        metric_labels.pop(idx)

    df_top = df[df["model"].isin(top_models)].copy()
    if len(df_top) < 2:
        print("  Skipping radar (not enough models)")
        return

    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for _, row in df_top.iterrows():
        values = [row[m] for m in metrics]
        values += values[:1]
        color = get_color(row["model"])
        ax.plot(angles, values, "o-", linewidth=2, label=row["model"], color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison (Multi-metric)", fontweight="bold", fontsize=14, y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "09_radar_chart.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# 10. Summary Dashboard
# ----------------------------------------
def plot_summary_dashboard(df):
    """Combined dashboard with key results."""
    # Filter working models
    mask = ~df["model"].str.contains("extended|ext\\)|MFA v2|Falco.*critical", case=False)
    df_plot = df[mask].sort_values("pr_auc", ascending=False).head(10)

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 1. PR-AUC bars (main)
    ax1 = fig.add_subplot(gs[0, :2])
    df_sorted = df_plot.sort_values("pr_auc", ascending=True)
    colors = [get_color(m) for m in df_sorted["model"]]
    ax1.barh(range(len(df_sorted)), df_sorted["pr_auc"], color=colors, height=0.65)
    for i, (v, m) in enumerate(zip(df_sorted["pr_auc"], df_sorted["model"])):
        ax1.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
    ax1.set_yticks(range(len(df_sorted)))
    ax1.set_yticklabels(df_sorted["model"], fontsize=9)
    ax1.set_xlabel("PR-AUC")
    ax1.set_title("Model Ranking (PR-AUC)", fontweight="bold")
    ax1.set_xlim(0, 1.05)

    # 2. Key stats box
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    best = df_plot.iloc[0]
    stats_text = (
        f"Best Model: {best['model']}\n\n"
        f"PR-AUC:      {best['pr_auc']:.4f}\n"
        f"ROC-AUC:     {best['roc_auc']:.4f}\n"
        f"F1 (oracle): {best['f1_opt']:.4f}\n"
        f"F1 (val):    {best.get('f1_val', 0):.4f}\n"
        f"Precision:   {best['p_opt']:.4f}\n"
        f"Recall:      {best['r_opt']:.4f}\n"
        f"Rec@FPR1%:   {best['rec_fpr1']:.4f}\n\n"
        f"Dataset: 56,087 windows\n"
        f"Attacks: 168 (10 scenarios)\n"
        f"Imbalance: 1:332\n"
        f"Models tested: {len(df)}"
    )
    ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, fontsize=11,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#ecf0f1", alpha=0.8))

    # 3. Recall@FPR1% comparison
    ax3 = fig.add_subplot(gs[1, 0])
    df_rec = df_plot.sort_values("rec_fpr1", ascending=True)
    colors_rec = [get_color(m) for m in df_rec["model"]]
    ax3.barh(range(len(df_rec)), df_rec["rec_fpr1"], color=colors_rec, height=0.65)
    for i, v in enumerate(df_rec["rec_fpr1"]):
        ax3.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax3.set_yticks(range(len(df_rec)))
    ax3.set_yticklabels(df_rec["model"], fontsize=8)
    ax3.set_xlabel("Recall @ FPR=1%")
    ax3.set_title("Recall @ FPR=1%", fontweight="bold")
    ax3.set_xlim(0, 1.05)

    # 4. F1 comparison
    ax4 = fig.add_subplot(gs[1, 1])
    df_f1 = df_plot.sort_values("f1_opt", ascending=True)
    colors_f1 = [get_color(m) for m in df_f1["model"]]
    ax4.barh(range(len(df_f1)), df_f1["f1_opt"], color=colors_f1, height=0.65)
    for i, v in enumerate(df_f1["f1_opt"]):
        ax4.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax4.set_yticks(range(len(df_f1)))
    ax4.set_yticklabels(df_f1["model"], fontsize=8)
    ax4.set_xlabel("F1 Score")
    ax4.set_title("F1 (oracle threshold)", fontweight="bold")
    ax4.set_xlim(0, 1.05)

    # 5. Improvement vs v2
    ax5 = fig.add_subplot(gs[1, 2])
    old_csv = os.path.join(SAVE_DIR, "evaluation_summary_v2.csv")
    if os.path.exists(old_csv):
        old_df = pd.read_csv(old_csv)
        compare = []
        for _, row in df_plot.iterrows():
            old_match = old_df[old_df["model"] == row["model"]]
            if len(old_match) > 0:
                delta = row["pr_auc"] - old_match.iloc[0]["pr_auc"]
                compare.append({"model": row["model"], "delta": delta})
        if compare:
            comp_df = pd.DataFrame(compare).sort_values("delta")
            colors_d = ["#2ecc71" if d > 0 else "#e74c3c" for d in comp_df["delta"]]
            ax5.barh(range(len(comp_df)), comp_df["delta"], color=colors_d, height=0.65)
            for i, v in enumerate(comp_df["delta"]):
                ax5.text(v + 0.002 if v > 0 else v - 0.02, i, f"{v:+.3f}", va="center", fontsize=8)
            ax5.set_yticks(range(len(comp_df)))
            ax5.set_yticklabels(comp_df["model"], fontsize=8)
            ax5.axvline(x=0, color="black", linewidth=0.5)
            ax5.set_xlabel("PR-AUC Delta")
            ax5.set_title("Improvement vs v2", fontweight="bold")
        else:
            ax5.axis("off")
            ax5.text(0.5, 0.5, "No comparable\nmodels", ha="center", va="center", fontsize=12)
    else:
        ax5.axis("off")
        ax5.text(0.5, 0.5, "No v2 results\navailable", ha="center", va="center", fontsize=12)

    fig.suptitle("MIDAS - Training Results Dashboard",
                 fontweight="bold", fontsize=16, y=1.01)
    path = os.path.join(PLOT_DIR, "10_summary_dashboard.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# Main
# ----------------------------------------
def main():
    print("=" * 60)
    print("Generating visualizations...")
    print("=" * 60)

    df = load_results()
    scores_dict, y_test = load_scores_and_labels()
    temporal_scores, temporal_labels = load_temporal_scores()

    print(f"\nLoaded {len(df)} model results, {len(scores_dict)} score arrays")
    print(f"Test set: {len(y_test)} samples ({y_test.sum()} attacks)")
    if temporal_scores is not None:
        print(f"Temporal Prediction: {len(temporal_scores)} pairs ({temporal_labels.sum()} attacks)")
    else:
        print("Temporal Prediction: scores not available")
    print()

    plot_prauc_bars(df)
    plot_pr_curves(scores_dict, y_test, temporal_scores, temporal_labels)
    plot_roc_curves(scores_dict, y_test, temporal_scores, temporal_labels)
    plot_confusion_matrices(scores_dict, y_test, temporal_scores, temporal_labels)
    plot_score_distributions(scores_dict, y_test, temporal_scores, temporal_labels)
    plot_attention_weights()
    plot_per_scenario_recall()
    plot_feature_ranking()
    plot_radar(df)
    plot_summary_dashboard(df)

    print(f"\nAll plots saved to: {PLOT_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
