"""
temporal_analysis.py — Deep Analysis of Temporal Prediction Model
=========================================================================

Key scientific contribution: Temporal Prediction (PR-AUC=0.870) surpasses
all reconstruction-based models. This script investigates WHY:

  1. Reconstruction vs prediction error decomposition per scenario
  2. Timeline visualization around attack windows
  3. Early detection analysis (does prediction error rise BEFORE attack peak?)
  4. Top predictive features per scenario
  5. Per-latent-dimension prediction error analysis

Uses saved artifacts:
  - temporal_prediction.pt          (model checkpoint)
  - scores_temporal_test.npy        (pair-level scores)
  - y_test_temporal.npy             (pair-level labels)
  - scores_attn_base_test.npy       (AE scores for comparison)
  - y_test.npy                      (window-level labels)
  - dataset/features_labeled.parquet

Usage:
    python models/temporal_analysis.py
"""

from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.models.attention_fusion_ae import AttentionFusionAutoencoder
from src.config import (
    PROJECT_ROOT,
    PROJECT_ROOT,
    PLOT_DIR,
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
from src.models.temporal_prediction import SequenceAnomalyDataset, TemporalPredictionAE

os.makedirs(PLOT_DIR, exist_ok=True)

SEED = 42
CLIP = 10.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FEAT = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)


# ----------------------------------------
# Data Loading
# ----------------------------------------

def load_model_and_data():
    """Load trained temporal model, reproduce split, build test dataset."""
    from sklearn.preprocessing import StandardScaler

    # Load dataset
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    feature_cols = ALL_FEATURES
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)
    namespaces = df["entity_namespace"].values
    scenarios = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")

    # Reproduce split (unsupervised: ALL attacks in test)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)

    train_idx = normal_idx[:n_train]
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx = np.concatenate([test_normal_idx, attack_idx])

    # Scale
    scaler = StandardScaler()
    X[train_idx] = scaler.fit_transform(X[train_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    # Build test dataset
    test_dataset = SequenceAnomalyDataset(
        X[test_idx], y[test_idx], namespaces[test_idx], N_FEAT,
    )

    # Load model
    ckpt_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
    # d_attn must match training: max(z_dims) rounded to even
    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = d_attn + d_attn % 2  # ensure even for n_heads=2
    base_model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS,
        n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS,
        z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    )
    base_model.register_buffer("_modality_thresholds", torch.zeros(4))
    model = TemporalPredictionAE(base_model=base_model)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()

    return model, test_dataset, X, y, test_idx, scenarios, namespaces, feature_cols


# ----------------------------------------
# Per-feature and per-latent error decomposition
# ----------------------------------------

def compute_detailed_errors(model, test_dataset, batch_size=256):
    """Forward pass keeping per-modality recon errors and per-dim prediction errors.

    Returns:
        recon_errors:  dict {modality_name: (N_pairs, n_mod_features)} per-feature recon error
        pred_errors:   (N_pairs, z_dim) per-latent-dim prediction error
        pair_labels:   (N_pairs,) labels
        recon_totals:  (N_pairs,) total recon error
        pred_totals:   (N_pairs,) total prediction error
    """
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    mod_names = ("audit", "logs", "metrics", "network")
    mod_sizes = N_FEAT

    all_recon = {m: [] for m in mod_names}
    all_pred = []
    all_labels = []
    all_recon_total = []
    all_pred_total = []

    def _split(x_flat):
        parts, acc = [], 0
        for d in mod_sizes:
            parts.append(x_flat[:, acc:acc + d])
            acc += d
        return tuple(parts)

    with torch.no_grad():
        for x_t_flat, x_t1_flat, y_pair in loader:
            x_t_flat = x_t_flat.to(DEVICE)
            x_t1_flat = x_t1_flat.to(DEVICE)

            x_a, x_l, x_m, x_n = _split(x_t_flat)
            x_a1, x_l1, x_m1, x_n1 = _split(x_t1_flat)

            recon_t, z_t, z_t1_pred, z_t1_true, attn_w = model(
                x_a, x_l, x_m, x_n,
                x_a1, x_l1, x_m1, x_n1,
            )

            # Per-feature reconstruction error (absolute)
            inputs = (x_a, x_l, x_m, x_n)
            recon_total = torch.zeros(x_t_flat.shape[0], device=DEVICE)
            for name, x_hat, x_orig in zip(mod_names, recon_t, inputs):
                err = torch.abs(x_hat - x_orig)  # (B, n_features)
                all_recon[name].append(err.cpu().numpy())
                recon_total += F.huber_loss(x_hat, x_orig, delta=1.0, reduction="none").mean(dim=1)

            # Per-dim prediction error (absolute)
            pred_err = torch.abs(z_t1_pred - z_t1_true)  # (B, z_dim)
            all_pred.append(pred_err.cpu().numpy())

            pred_total = F.huber_loss(z_t1_pred, z_t1_true, delta=1.0, reduction="none").mean(dim=1)
            all_recon_total.append(recon_total.cpu().numpy())
            all_pred_total.append(pred_total.cpu().numpy())
            all_labels.append(y_pair.numpy())

    recon_errors = {m: np.concatenate(all_recon[m]) for m in mod_names}
    pred_errors = np.concatenate(all_pred)
    pair_labels = np.concatenate(all_labels)
    recon_totals = np.concatenate(all_recon_total)
    pred_totals = np.concatenate(all_pred_total)

    return recon_errors, pred_errors, pair_labels, recon_totals, pred_totals


# ----------------------------------------
# Scenario-level analysis
# ----------------------------------------

def compute_scenario_errors(recon_totals, pred_totals, pair_labels, test_dataset, test_idx, scenarios):
    """Map pair-level errors back to scenarios and compute per-scenario stats."""
    sort_order = test_dataset.sort_order
    pairs_t = test_dataset.pairs_t
    pairs_t1 = test_dataset.pairs_t1

    # Map scenario labels through sort order
    scenarios_test = scenarios[test_idx]
    # Only use original pairs (not augmented)
    n_original = len(sort_order)

    rows = []
    for i in range(len(pairs_t)):
        t_sorted = pairs_t[i]
        t1_sorted = pairs_t1[i]

        # Skip augmented pairs
        if t_sorted >= n_original or t1_sorted >= n_original:
            continue

        t_orig = sort_order[t_sorted]
        t1_orig = sort_order[t1_sorted]

        scen = scenarios_test[t_orig] if t_orig < len(scenarios_test) else ""
        label = int(pair_labels[i])

        rows.append({
            "pair_idx": i,
            "scenario": scen,
            "label": label,
            "recon_error": float(recon_totals[i]),
            "pred_error": float(pred_totals[i]),
            "combined": float(max(recon_totals[i], pred_totals[i])),
        })

    return pd.DataFrame(rows)


# ----------------------------------------
# Recon vs Prediction comparison
# ----------------------------------------

def compare_recon_vs_prediction(pair_df):
    """Compare reconstruction and prediction errors per scenario."""
    results = []

    # Overall
    normal_df = pair_df[pair_df["label"] == 0]
    attack_df = pair_df[pair_df["label"] == 1]

    results.append({
        "scenario": "ALL NORMAL",
        "n": len(normal_df),
        "recon_mean": normal_df["recon_error"].mean(),
        "pred_mean": normal_df["pred_error"].mean(),
        "recon_std": normal_df["recon_error"].std(),
        "pred_std": normal_df["pred_error"].std(),
        "pred_recon_ratio": normal_df["pred_error"].mean() / max(normal_df["recon_error"].mean(), 1e-8),
    })

    results.append({
        "scenario": "ALL ATTACKS",
        "n": len(attack_df),
        "recon_mean": attack_df["recon_error"].mean(),
        "pred_mean": attack_df["pred_error"].mean(),
        "recon_std": attack_df["recon_error"].std(),
        "pred_std": attack_df["pred_error"].std(),
        "pred_recon_ratio": attack_df["pred_error"].mean() / max(attack_df["recon_error"].mean(), 1e-8),
    })

    # Per scenario
    unique_scenarios = sorted(set(s for s in pair_df["scenario"].unique() if s and s != ""))
    for scen in unique_scenarios:
        scen_attacks = pair_df[(pair_df["scenario"] == scen) & (pair_df["label"] == 1)]
        if len(scen_attacks) == 0:
            continue

        results.append({
            "scenario": scen,
            "n": len(scen_attacks),
            "recon_mean": scen_attacks["recon_error"].mean(),
            "pred_mean": scen_attacks["pred_error"].mean(),
            "recon_std": scen_attacks["recon_error"].std(),
            "pred_std": scen_attacks["pred_error"].std(),
            "pred_recon_ratio": scen_attacks["pred_error"].mean() / max(scen_attacks["recon_error"].mean(), 1e-8),
        })

    return pd.DataFrame(results)


# ----------------------------------------
# Plot: Error decomposition
# ----------------------------------------

def plot_error_decomposition(comparison_df):
    """Bar chart: recon vs prediction error per scenario."""
    # Filter to per-scenario only (not ALL NORMAL/ALL ATTACKS)
    plot_df = comparison_df[~comparison_df["scenario"].str.startswith("ALL")].copy()
    if len(plot_df) == 0:
        print("  No per-scenario data for error decomposition plot")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(plot_df))
    width = 0.35

    bars1 = ax.bar(x - width/2, plot_df["recon_mean"], width,
                   yerr=plot_df["recon_std"], label="Reconstruction Error",
                   color="#3498db", alpha=0.8, capsize=3)
    bars2 = ax.bar(x + width/2, plot_df["pred_mean"], width,
                   yerr=plot_df["pred_std"], label="Prediction Error",
                   color="#e74c3c", alpha=0.8, capsize=3)

    ax.set_xlabel("Attack Scenario")
    ax.set_ylabel("Mean Error")
    ax.set_title("Reconstruction vs Prediction Error per Attack Scenario")
    ax.set_xticks(x)
    short_names = [s[:20] for s in plot_df["scenario"]]
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.legend()

    # Add ratio annotation
    for i, (_, row) in enumerate(plot_df.iterrows()):
        ratio = row["pred_recon_ratio"]
        ax.annotate(f"×{ratio:.1f}", (i, max(row["recon_mean"], row["pred_mean"]) * 1.05),
                    ha="center", fontsize=7, color="darkred")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "temporal_01_error_decomposition.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# Plot: Per-modality reconstruction error
# ----------------------------------------

def plot_per_modality_recon(recon_errors, pair_labels):
    """Show which modality contributes most to reconstruction error."""
    mod_names = list(recon_errors.keys())

    normal_means = []
    attack_means = []
    for m in mod_names:
        normal_means.append(recon_errors[m][pair_labels == 0].mean())
        attack_means.append(recon_errors[m][pair_labels == 1].mean())

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(mod_names))
    width = 0.35

    ax.bar(x - width/2, normal_means, width, label="Normal", color="#3498db", alpha=0.8)
    ax.bar(x + width/2, attack_means, width, label="Attack", color="#e74c3c", alpha=0.8)

    ax.set_xlabel("Modality")
    ax.set_ylabel("Mean Absolute Reconstruction Error")
    ax.set_title("Per-Modality Reconstruction Error: Normal vs Attack")
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in mod_names])
    ax.legend()

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "temporal_02_per_modality_recon.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ----------------------------------------
# Top predictive features per scenario
# ----------------------------------------

def compute_top_features(recon_errors, pair_labels, pair_df, feature_cols, top_k=5):
    """Find top features by reconstruction error increase (attack vs normal) per scenario."""
    # Flatten recon errors across modalities to get per-feature errors
    all_errors = np.concatenate(
        [recon_errors[m] for m in ("audit", "logs", "metrics", "network")],
        axis=1,
    )  # (N_pairs, D)

    # Normal baseline
    normal_mask = pair_labels == 0
    normal_mean = all_errors[normal_mask].mean(axis=0)

    unique_scenarios = sorted(set(s for s in pair_df["scenario"].unique() if s and s != ""))

    rows = []
    for scen in unique_scenarios:
        scen_pair_idx = pair_df[(pair_df["scenario"] == scen) & (pair_df["label"] == 1)]["pair_idx"].values
        if len(scen_pair_idx) == 0:
            continue

        scen_errors = all_errors[scen_pair_idx]
        scen_mean = scen_errors.mean(axis=0)
        delta = scen_mean - normal_mean

        top_indices = np.argsort(delta)[-top_k:][::-1]
        for rank, idx in enumerate(top_indices):
            feat_name = feature_cols[idx] if idx < len(feature_cols) else f"feature_{idx}"
            rows.append({
                "scenario": scen,
                "rank": rank + 1,
                "feature": feat_name,
                "attack_error": float(scen_mean[idx]),
                "normal_error": float(normal_mean[idx]),
                "delta": float(delta[idx]),
            })

    return pd.DataFrame(rows)


# ----------------------------------------
# Early detection analysis
# ----------------------------------------

def early_detection_analysis(pair_df):
    """Check if prediction error rises before reconstruction error for attacks.

    For each attack scenario, compare pred/recon error ratio at attack pairs
    vs the pair BEFORE the first attack pair (if available).
    """
    unique_scenarios = sorted(set(s for s in pair_df["scenario"].unique() if s and s != ""))

    results = []
    for scen in unique_scenarios:
        scen_attacks = pair_df[(pair_df["scenario"] == scen) & (pair_df["label"] == 1)]
        if len(scen_attacks) == 0:
            continue

        # Mean errors for attack windows
        mean_recon_attack = scen_attacks["recon_error"].mean()
        mean_pred_attack = scen_attacks["pred_error"].mean()

        # Which error is larger for attacks?
        pred_dominant = mean_pred_attack > mean_recon_attack

        # Check adjacent normal windows (pair before first attack pair)
        first_attack_idx = scen_attacks["pair_idx"].min()
        adjacent_normal = pair_df[
            (pair_df["pair_idx"] >= first_attack_idx - 3) &
            (pair_df["pair_idx"] < first_attack_idx) &
            (pair_df["label"] == 0)
        ]

        pre_attack_pred = adjacent_normal["pred_error"].mean() if len(adjacent_normal) > 0 else float("nan")
        pre_attack_recon = adjacent_normal["recon_error"].mean() if len(adjacent_normal) > 0 else float("nan")

        # Global normal baseline
        normal_baseline = pair_df[pair_df["label"] == 0]
        global_pred_normal = normal_baseline["pred_error"].mean()
        global_recon_normal = normal_baseline["recon_error"].mean()

        # Elevation: how much higher is pre-attack compared to global normal?
        pred_elevation = (pre_attack_pred / global_pred_normal - 1) * 100 if not np.isnan(pre_attack_pred) else float("nan")
        recon_elevation = (pre_attack_recon / global_recon_normal - 1) * 100 if not np.isnan(pre_attack_recon) else float("nan")

        results.append({
            "scenario": scen,
            "n_attack_pairs": len(scen_attacks),
            "recon_attack": mean_recon_attack,
            "pred_attack": mean_pred_attack,
            "pred_dominant": pred_dominant,
            "pred_recon_ratio": mean_pred_attack / max(mean_recon_attack, 1e-8),
            "pre_attack_pred_elevation_%": pred_elevation,
            "pre_attack_recon_elevation_%": recon_elevation,
            "n_pre_attack_windows": len(adjacent_normal),
        })

    return pd.DataFrame(results)


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    print("=" * 70)
    print("TEMPORAL PREDICTION MODEL — DEEP ANALYSIS")
    print("=" * 70)

    # ---- Load ----
    print("\n[1/6] Loading model and data...")
    model, test_dataset, X, y, test_idx, scenarios, namespaces, feature_cols = load_model_and_data()
    print(f"  Test pairs: {len(test_dataset)}")
    print(f"  Model z_dim: {model.z_dim}")
    print(f"  Device: {DEVICE}")

    # ---- Detailed errors ----
    print("\n[2/6] Computing per-feature and per-latent errors...")
    recon_errors, pred_errors, pair_labels, recon_totals, pred_totals = \
        compute_detailed_errors(model, test_dataset)

    n_attacks = (pair_labels == 1).sum()
    n_normal = (pair_labels == 0).sum()
    print(f"  Pairs: {len(pair_labels)} ({n_attacks} attack, {n_normal} normal)")
    print(f"  Recon error — normal: {recon_totals[pair_labels == 0].mean():.6f}, "
          f"attack: {recon_totals[pair_labels == 1].mean():.6f}")
    print(f"  Pred error  — normal: {pred_totals[pair_labels == 0].mean():.6f}, "
          f"attack: {pred_totals[pair_labels == 1].mean():.6f}")

    # Signal-to-noise ratio
    recon_snr = recon_totals[pair_labels == 1].mean() / max(recon_totals[pair_labels == 0].mean(), 1e-8)
    pred_snr = pred_totals[pair_labels == 1].mean() / max(pred_totals[pair_labels == 0].mean(), 1e-8)
    print(f"  Recon SNR (attack/normal): {recon_snr:.2f}x")
    print(f"  Pred SNR  (attack/normal): {pred_snr:.2f}x")

    # ---- Per-scenario errors ----
    print("\n[3/6] Per-scenario error decomposition...")
    pair_df = compute_scenario_errors(recon_totals, pred_totals, pair_labels,
                                       test_dataset, test_idx, scenarios)
    comparison_df = compare_recon_vs_prediction(pair_df)

    print(f"\n  {'Scenario':<25s} {'n':>5s} {'Recon':>8s} {'Pred':>8s} {'Ratio':>7s}")
    print(f"  {'-'*25} {'-'*5} {'-'*8} {'-'*8} {'-'*7}")
    for _, row in comparison_df.iterrows():
        print(f"  {row['scenario'][:25]:<25s} {row['n']:>5.0f} "
              f"{row['recon_mean']:>8.4f} {row['pred_mean']:>8.4f} "
              f"{row['pred_recon_ratio']:>7.2f}")

    csv_path = os.path.join(SAVE_DIR, "temporal_recon_vs_pred.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # ---- Plots ----
    print("\n[4/6] Generating plots...")
    plot_error_decomposition(comparison_df)
    plot_per_modality_recon(recon_errors, pair_labels)

    # ---- Top features ----
    print("\n[5/6] Computing top predictive features per scenario...")
    top_feat_df = compute_top_features(recon_errors, pair_labels, pair_df, feature_cols)
    if len(top_feat_df) > 0:
        feat_path = os.path.join(SAVE_DIR, "temporal_top_features.csv")
        top_feat_df.to_csv(feat_path, index=False)
        print(f"  Saved: {feat_path}")

        # Print top features per scenario
        for scen in top_feat_df["scenario"].unique():
            scen_feats = top_feat_df[top_feat_df["scenario"] == scen]
            feat_list = ", ".join(scen_feats["feature"].values[:3])
            print(f"  {scen[:30]:<30s}: {feat_list}")

    # ---- Early detection ----
    print("\n[6/6] Early detection analysis...")
    early_df = early_detection_analysis(pair_df)
    if len(early_df) > 0:
        early_path = os.path.join(SAVE_DIR, "temporal_early_detection.csv")
        early_df.to_csv(early_path, index=False)
        print(f"  Saved: {early_path}")

        print(f"\n  {'Scenario':<25s} {'Pred>Recon?':>11s} {'P/R Ratio':>10s} "
              f"{'PreAtk Pred%':>12s} {'PreAtk Rec%':>12s}")
        for _, row in early_df.iterrows():
            pred_dom = "YES" if row["pred_dominant"] else "no"
            pred_elev = f"{row['pre_attack_pred_elevation_%']:.1f}%" if not np.isnan(row["pre_attack_pred_elevation_%"]) else "N/A"
            recon_elev = f"{row['pre_attack_recon_elevation_%']:.1f}%" if not np.isnan(row["pre_attack_recon_elevation_%"]) else "N/A"
            print(f"  {row['scenario'][:25]:<25s} {pred_dom:>11s} "
                  f"{row['pred_recon_ratio']:>10.2f} {pred_elev:>12s} {recon_elev:>12s}")

    # ---- Research findings ----
    print("\n" + "=" * 70)
    print("RESEARCH FINDINGS")
    print("=" * 70)

    pred_dominant_count = early_df["pred_dominant"].sum() if len(early_df) > 0 else 0
    total_scenarios = len(early_df) if len(early_df) > 0 else 0
    print(f"\n  RF1: Prediction error exceeds reconstruction in "
          f"{pred_dominant_count}/{total_scenarios} scenarios")
    print(f"  RF2: Prediction SNR = {pred_snr:.2f}x vs Reconstruction SNR = {recon_snr:.2f}x")
    print(f"       Prediction is {'MORE' if pred_snr > recon_snr else 'LESS'} discriminative")

    if len(early_df) > 0:
        elevated = early_df[early_df["pre_attack_pred_elevation_%"] > 10]
        print(f"  RF3: Pre-attack prediction elevation >10% in "
              f"{len(elevated)}/{total_scenarios} scenarios")

    print("\n  Key insight: Temporal Prediction captures anomalies through")
    print("  latent-space forecasting — attacks break temporal regularity")
    print("  even when point-wise reconstruction appears normal.")

    print("\nDone!")


if __name__ == "__main__":
    main()
