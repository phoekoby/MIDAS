"""
train_all.py -- Train and evaluate all model variants
==============================================================

Orchestrates the full training and evaluation pipeline across 10 phases:

  Phase 1   : Attention Fusion AE + USAD on base features (75)
  Phase 1b  : DeepSAD semi-supervised fine-tuning (margin loss)
  Phase 1b+ : DeepSAD weighted fine-tuning (class-weighted margin)
  Phase 1c  : Early Fusion baseline (concatenated input, no modality split)
  Phase 1d  : L1->L2 two-stage cascade (IsolationForest -> AttentionFusionAE)
  Phase 2   : Attention Fusion AE + USAD on extended features (97 with rolling)
  Phase 3   : MFA v2 ensemble evaluation (per-modality MAX-NORM scoring)
  Phase 4   : Wide features (71 base + top-K temporal selection)
  Phase 5   : Temporal prediction (next-step latent forecasting, LSTM + GRU)
  Phase 6   : Falco standalone baseline
  Phase 7   : AnomalyTransformer baseline
  Phase 8   : Final summary (evaluation_summary_v3.csv)

Key functions:
  load_data()        -- load parquet, apply feature engineering, train/val/test split
  train_attn_ae()    -- train AttentionFusionAutoencoder with early stopping
  train_usad()       -- train USAD with adversarial loss schedule
  score_attn_ae()    -- compute per-modality anomaly scores
  score_usad()       -- compute USAD anomaly scores
  evaluate_scores()  -- PR-AUC, ROC-AUC, F1-optimal, Recall@FPR1%
  main()             -- run all phases sequentially

Saves all model weights, scores, and evaluation summaries to models/saved/.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from torch.utils.data import DataLoader

from src.models.anomaly_transformer import AnomalyTransformer, WindowDataset
from src.models.attention_fusion_ae import AnomalyDatasetExt, AttentionFusionAutoencoder
from src.training.augmentation import add_gaussian_noise, smote_augment
from src.config import (
    PROJECT_ROOT,
    PROJECT_ROOT,
    SAVE_DIR,
    ALL_FEATURES,
    ALL_FEATURES_EXT,
    N_AUDIT,
    N_AUDIT_EXT,
    N_LOGS,
    N_LOGS_EXT,
    N_METRICS,
    N_METRICS_EXT,
    N_NETWORK,
    N_NETWORK_EXT,
    Z_AUDIT,
    Z_AUDIT_EXT,
    Z_LOGS,
    Z_LOGS_EXT,
    Z_METRICS,
    Z_METRICS_EXT,
    Z_NETWORK,
    Z_NETWORK_EXT,
    classify_feature_modality,
    compute_wide_dimensions,
)
from src.models.early_fusion_ae import EarlyFusionAutoencoder, EarlyFusionDataset
from src.inference.ensemble_detector import EnsembleAnomalyDetector
from src.inference.falco_baseline import evaluate_falco, print_falco_report
from src.training.feature_engineering import (
    add_temporal_features,
    add_wide_temporal_features,
    combined_feature_ranking,
)
from src.training.semi_supervised import (
    compute_normal_statistics,
    fine_tune_deepsad,
    fine_tune_deepsad_weighted,
    mahalanobis_score,
)
from src.inference.two_stage_detector import TwoStageDetector
from src.models.usad import USAD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP = 10.0
SEED = 42


# ----------------------------------------
# Diagnostic: Extended/Wide Feature Failure Analysis
# ----------------------------------------

def diagnose_extended_features():
    """Analyze why Extended (97) and Wide (155) feature models catastrophically fail.

    Hypothesis: QuantileTransformer on rolling/delta features creates distribution
    mismatch between train and test due to cold-start rows (first WINDOW=5 rows
    per namespace where rolling stats are NaN -> fillna(0)).

    Produces:
    - KS-test p-values for each temporal feature (train vs test)
    - Histogram overlays for top-5 divergent features
    - Comparison: QuantileTransformer vs RobustScaler vs drop-cold-start
    """
    from scipy.stats import ks_2samp

    print("=" * 70)
    print("DIAGNOSTIC: Extended Feature Distribution Analysis")
    print("=" * 70)

    set_seed()

    # Load raw data with extended features (before scaling)
    from src.training.feature_engineering import add_temporal_features
    from src.config import ALL_FEATURES, ALL_FEATURES_EXT

    data_path = os.path.join(SAVE_DIR, "..", "..", "dataset", "features_labeled.parquet")
    if not os.path.exists(data_path):
        data_path = os.path.join("dataset", "features_labeled.parquet")
    df = pd.read_parquet(data_path)
    df = add_temporal_features(df)

    # Get temporal-only columns
    temporal_cols = [c for c in ALL_FEATURES_EXT if c not in ALL_FEATURES]
    print(f"\nTemporal features: {len(temporal_cols)}")

    # Split (same logic as load_data)
    y = df["label"].values.astype(np.int64)
    normal_idx = np.where(y == 0)[0]
    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)
    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    # Raw (unscaled) distributions
    X_raw = df[temporal_cols].values.astype(np.float32)

    # KS-test: train vs test for each temporal feature
    ks_results = []
    for i, col in enumerate(temporal_cols):
        train_vals = X_raw[train_idx, i]
        test_vals = X_raw[test_normal_idx, i]

        # Remove NaN/inf
        train_vals = train_vals[np.isfinite(train_vals)]
        test_vals = test_vals[np.isfinite(test_vals)]

        if len(train_vals) < 10 or len(test_vals) < 10:
            continue

        stat, pval = ks_2samp(train_vals, test_vals)
        ks_results.append({
            "feature": col,
            "ks_statistic": round(stat, 4),
            "p_value": pval,
            "train_mean": round(float(np.mean(train_vals)), 4),
            "test_mean": round(float(np.mean(test_vals)), 4),
            "train_std": round(float(np.std(train_vals)), 4),
            "test_std": round(float(np.std(test_vals)), 4),
            "train_zeros_pct": round(float((train_vals == 0).mean() * 100), 1),
            "test_zeros_pct": round(float((test_vals == 0).mean() * 100), 1),
        })

    ks_df = pd.DataFrame(ks_results).sort_values("ks_statistic", ascending=False)
    ks_path = os.path.join(SAVE_DIR, "diagnostic_extended_ks_test.csv")
    ks_df.to_csv(ks_path, index=False)
    print(f"\nKS-test results saved: {ks_path}")

    # Print top-10 most divergent features
    print(f"\n{'Feature':<40s} {'KS-stat':>8s} {'p-value':>12s} {'Train 0%':>9s} {'Test 0%':>9s}")
    print("-" * 80)
    for _, row in ks_df.head(10).iterrows():
        print(f"{row['feature']:<40s} {row['ks_statistic']:>8.4f} {row['p_value']:>12.2e} "
              f"{row['train_zeros_pct']:>8.1f}% {row['test_zeros_pct']:>8.1f}%")

    # Cold-start analysis
    print(f"\n--- Cold-start Analysis ---")
    ns_col = "namespace_str" if "namespace_str" in df.columns else "namespace"
    if ns_col in df.columns:
        namespaces = df[ns_col].values
        unique_ns = np.unique(namespaces)
        cold_start_count = 0
        for ns in unique_ns:
            ns_mask = namespaces == ns
            cold_start_count += min(5, ns_mask.sum())  # WINDOW=5
        total = len(df)
        print(f"  Total windows: {total}")
        print(f"  Cold-start windows (first 5/namespace): {cold_start_count} ({cold_start_count/total*100:.1f}%)")
        print(f"  In train: ~{int(cold_start_count * 0.70)} cold-start rows")
        print(f"  In test:  ~{int(cold_start_count * 0.15)} cold-start rows")

    # Visualization: top-5 divergent features
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        top5 = ks_df.head(5)["feature"].values
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        fig.suptitle("Extended Feature Distribution: Train vs Test (Top-5 KS divergence)", fontsize=14)

        for ax, col in zip(axes, top5):
            col_idx = temporal_cols.index(col)
            train_vals = X_raw[train_idx, col_idx]
            test_vals = X_raw[test_normal_idx, col_idx]
            train_vals = train_vals[np.isfinite(train_vals)]
            test_vals = test_vals[np.isfinite(test_vals)]

            # Clip for visualization
            p99 = np.percentile(np.concatenate([train_vals, test_vals]), 99)
            bins = np.linspace(0, max(p99, 1e-6), 50)

            ax.hist(train_vals, bins=bins, alpha=0.5, density=True, label="Train", color="blue")
            ax.hist(test_vals, bins=bins, alpha=0.5, density=True, label="Test", color="red")
            ax.set_title(col.replace("feat_", ""), fontsize=9)
            ax.legend(fontsize=8)
            ax.tick_params(labelsize=7)

        plt.tight_layout()
        plot_path = os.path.join(SAVE_DIR, "plots", "negative_result_extended_distribution.png")
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n  Distribution plot saved: {plot_path}")
    except Exception as e:
        print(f"  WARNING: Could not create plots: {e}")

    # --- Fix attempts ---
    print(f"\n{'='*70}")
    print("FIX ATTEMPTS: Alternative scalers for temporal features")
    print(f"{'='*70}")

    from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer

    # Prepare data
    X_temporal_train = X_raw[train_idx]
    X_temporal_val = X_raw[val_idx]
    X_temporal_test = X_raw[test_normal_idx]

    scalers_to_test = {
        "QuantileTransformer (current)": QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(train_idx)),
        ),
        "RobustScaler": RobustScaler(),
        "StandardScaler": StandardScaler(),
    }

    for name, scaler in scalers_to_test.items():
        try:
            X_tr = scaler.fit_transform(X_temporal_train)
            X_te = scaler.transform(X_temporal_test)

            # Measure distribution divergence after scaling
            divergences = []
            for i in range(X_tr.shape[1]):
                tr = X_tr[:, i][np.isfinite(X_tr[:, i])]
                te = X_te[:, i][np.isfinite(X_te[:, i])]
                if len(tr) > 10 and len(te) > 10:
                    stat, _ = ks_2samp(tr, te)
                    divergences.append(stat)

            mean_ks = np.mean(divergences) if divergences else float("nan")
            max_ks = np.max(divergences) if divergences else float("nan")
            print(f"  {name:<35s}: mean KS={mean_ks:.4f}, max KS={max_ks:.4f}")
        except Exception as e:
            print(f"  {name:<35s}: FAILED ({e})")

    print(f"\nDiagnostic complete. Check {ks_path} for full results.")
    print("If RobustScaler has lower KS divergence, consider switching in load_data().")


def set_seed(seed: int = SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(use_extended: bool = False, use_wide: bool = False, top_k: int = 80,
              attack_in_train: bool = True):
    """Load dataset, apply feature engineering, split.

    Modes:
      - base (default): 71 raw features
      - extended: 71 base + ~36 rolling features (legacy)
      - wide: 71 base + top_k selected from 781 temporal candidates

    Args:
      attack_in_train: If True (default), 50% attacks go to train (for DeepSAD
          semi-supervised fine-tuning). If False, ALL attacks go to test only
          (for unsupervised models — maximizes test attack windows for evaluation).

    Scaling strategy:
      - Base features: StandardScaler (well-behaved point-in-time)
      - Temporal features: QuantileTransformer (handles cold-start distribution shift)
    """
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet"
    )
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")

    # Feature engineering
    n_features_info = None  # (n_audit, n_logs, n_metrics, n_network) for wide
    z_features_info = None  # (z_audit, z_logs, z_metrics, z_network) for wide

    if use_wide:
        print("Adding wide temporal features (all 71 base x 11 suffixes)...")
        df = add_wide_temporal_features(df)
        all_feat = [c for c in df.columns if c.startswith("feat_")]
        print(f"  Generated {len(all_feat)} total feature columns")

        # Feature selection: combined MI + RF ranking (ONLY on train+val to prevent leakage)
        print(f"Running feature selection (top {top_k})...")
        # Pre-compute split to exclude test data from ranking
        y_pre = df["label"].values.astype(np.int64)
        normal_idx_pre = np.where(y_pre == 0)[0]
        n_train_pre = int(len(normal_idx_pre) * 0.70)
        n_val_pre = int(len(normal_idx_pre) * 0.15)
        trainval_normal = normal_idx_pre[:n_train_pre + n_val_pre]
        np.random.seed(SEED)
        attack_idx_pre = np.random.permutation(np.where(y_pre == 1)[0])
        trainval_attacks = attack_idx_pre[:len(attack_idx_pre) // 2]
        trainval_idx = np.concatenate([trainval_normal, trainval_attacks])
        ranking = combined_feature_ranking(df.iloc[trainval_idx], label_col="label", top_k=0)
        np.random.seed(SEED)  # Reset seed so downstream split is identical

        # Save full ranking for thesis analysis
        rank_path = os.path.join(SAVE_DIR, "feature_ranking_wide.csv")
        ranking.to_csv(rank_path, index=False)
        print(f"  Full ranking saved: {rank_path}")

        # Select: all base features + top_k temporal features
        temporal_selected = []
        for _, row in ranking.iterrows():
            feat = row["feature"]
            # Skip base features (they're always included)
            if feat in ALL_FEATURES:
                continue
            temporal_selected.append(feat)
            if len(temporal_selected) >= top_k:
                break

        feature_cols = list(ALL_FEATURES) + temporal_selected
        print(f"  Selected: {len(ALL_FEATURES)} base + {len(temporal_selected)} temporal = {len(feature_cols)}")

        # Compute dynamic dimensions
        n_features_info, z_features_info = compute_wide_dimensions(feature_cols)
        print(f"  Modality dims: n={n_features_info}, z={z_features_info}")

        # Show top temporal features per modality
        for mod in ["audit", "logs", "metrics", "network"]:
            mod_feats = [f for f in temporal_selected if classify_feature_modality(f) == mod]
            print(f"    {mod}: +{len(mod_feats)} temporal ({', '.join(mod_feats[:3])}{'...' if len(mod_feats) > 3 else ''})")

    elif use_extended:
        print("Adding rolling/delta features (legacy)...")
        df = add_temporal_features(df)
        feature_cols = ALL_FEATURES_EXT
    else:
        feature_cols = ALL_FEATURES

    # Ensure all feature columns exist
    missing = [f for f in feature_cols if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # Split: temporal 70/15/15 on normal
    # Attacks: 50% to train/val (for DeepSAD fine-tuning), 50% to test (for evaluation)
    normal_mask = y == 0
    attack_mask = y == 1
    normal_idx = np.where(normal_mask)[0]
    attack_idx = np.where(attack_mask)[0]

    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)

    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    # Split attacks depending on mode
    np.random.seed(SEED)
    n_attack = len(attack_idx)
    perm_attack = np.random.permutation(attack_idx)

    if attack_in_train:
        # Semi-supervised mode (DeepSAD): 50% attacks to train, 50% to test
        n_attack_train = n_attack // 2
        attack_train_idx = perm_attack[:n_attack_train]
        attack_test_idx = perm_attack[n_attack_train:]
        train_idx = np.concatenate([train_idx, attack_train_idx])
        test_idx = np.concatenate([test_normal_idx, attack_test_idx])
        print(f"  Attack split (semi-supervised): {n_attack_train} train, {len(attack_test_idx)} test")
    else:
        # Unsupervised mode: ALL attacks to test (no attack data in training)
        attack_train_idx = np.array([], dtype=np.int64)
        attack_test_idx = perm_attack  # all attacks
        test_idx = np.concatenate([test_normal_idx, attack_test_idx])
        print(f"  Attack split (unsupervised): 0 train, {len(attack_test_idx)} test (ALL)")

    # Scale — split strategy for temporal features
    n_base = len(ALL_FEATURES)

    if use_extended or use_wide:
        # Base features — StandardScaler
        scaler_base = StandardScaler()
        X[np.ix_(train_idx, range(n_base))] = scaler_base.fit_transform(
            X[np.ix_(train_idx, range(n_base))]
        )
        X[np.ix_(val_idx, range(n_base))] = scaler_base.transform(
            X[np.ix_(val_idx, range(n_base))]
        )
        X[np.ix_(test_idx, range(n_base))] = scaler_base.transform(
            X[np.ix_(test_idx, range(n_base))]
        )

        # Temporal features — QuantileTransformer (handles distribution shift)
        n_ext = X.shape[1]
        scaler_rolling = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(train_idx)),
            subsample=len(train_idx),
        )
        X[np.ix_(train_idx, range(n_base, n_ext))] = scaler_rolling.fit_transform(
            X[np.ix_(train_idx, range(n_base, n_ext))]
        )
        X[np.ix_(val_idx, range(n_base, n_ext))] = scaler_rolling.transform(
            X[np.ix_(val_idx, range(n_base, n_ext))]
        )
        X[np.ix_(test_idx, range(n_base, n_ext))] = scaler_rolling.transform(
            X[np.ix_(test_idx, range(n_base, n_ext))]
        )
        scaler = (scaler_base, scaler_rolling)
        print(f"  Split scaling: StandardScaler(0:{n_base}) + QuantileTransformer({n_base}:{n_ext})")
    else:
        scaler = StandardScaler()
        X[train_idx] = scaler.fit_transform(X[train_idx])
        X[val_idx] = scaler.transform(X[val_idx])
        X[test_idx] = scaler.transform(X[test_idx])

    # Clip
    X = np.clip(X, -CLIP, CLIP)

    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)} "
          f"(attacks in test: {attack_mask[test_idx].sum()}, attacks in train: {len(attack_train_idx)})")

    return (X, y, train_idx, val_idx, test_idx, scaler,
            feature_cols, n_features_info, z_features_info, attack_train_idx)


def train_attention_ae(
    X, y, train_idx, val_idx,
    n_features: tuple[int, int, int, int],
    z_features: tuple[int, int, int, int],
    n_epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 12,
    dropout_p: float = 0.1,
    weight_decay: float = 1e-5,
    model_name: str = "attn_ae",
):
    """Train AttentionFusionAutoencoder."""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    n_a, n_l, n_m, n_n = n_features
    z_a, z_l, z_m, z_n = z_features

    model = AttentionFusionAutoencoder(
        n_audit=n_a, n_logs=n_l, n_metrics=n_m, n_network=n_n,
        z_audit=z_a, z_logs=z_l, z_metrics=z_m, z_network=z_n,
        d_attn=max(z_a, z_l, z_m, z_n) + max(z_a, z_l, z_m, z_n) % 2,  # ensure even for n_heads=2
        n_heads=2,
        dropout_p=dropout_p,
    ).to(DEVICE)
    print(model)

    train_ds = AnomalyDatasetExt(X[train_idx], y[train_idx], n_features)
    val_ds = AnomalyDatasetExt(X[val_idx], y[val_idx], n_features)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    train_losses, val_losses = [], []

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for batch in train_dl:
            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
            recon, _, _ = model(x_a, x_l, x_m, x_n)
            loss = model.reconstruction_loss(recon, (x_a, x_l, x_m, x_n))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                recon, _, _ = model(x_a, x_l, x_m, x_n)
                loss = model.reconstruction_loss(recon, (x_a, x_l, x_m, x_n))
                val_loss += loss.item()
        val_loss /= len(val_dl)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")

    model.load_state_dict(best_state)
    model.to(DEVICE)

    # Save model + loss history
    save_path = os.path.join(SAVE_DIR, f"{model_name}.pt")
    torch.save(best_state, save_path)
    np.save(os.path.join(SAVE_DIR, f"{model_name}_train_losses.npy"), train_losses)
    np.save(os.path.join(SAVE_DIR, f"{model_name}_val_losses.npy"), val_losses)
    print(f"  Saved: {save_path}")

    return model


def train_usad(
    X, y, train_idx, val_idx,
    input_dim: int,
    n_epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 12,
    model_name: str = "usad",
):
    """Train USAD model."""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    model = USAD(input_dim=input_dim).to(DEVICE)
    print(model)

    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    X_val = torch.tensor(X[val_idx], dtype=torch.float32)
    train_dl = DataLoader(X_train, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(X_val, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    train_losses, val_losses = [], []

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_dl:
            x = batch.to(DEVICE)
            loss = model.training_loss(x, epoch=epoch, n_epochs=n_epochs)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                x = batch.to(DEVICE)
                loss = model.training_loss(x, epoch=epoch, n_epochs=n_epochs)
                val_loss += loss.item()
        val_loss /= len(val_dl)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")

    model.load_state_dict(best_state)
    model.to(DEVICE)

    save_path = os.path.join(SAVE_DIR, f"{model_name}.pt")
    torch.save(best_state, save_path)
    np.save(os.path.join(SAVE_DIR, f"{model_name}_train_losses.npy"), train_losses)
    np.save(os.path.join(SAVE_DIR, f"{model_name}_val_losses.npy"), val_losses)
    print(f"  Saved: {save_path}")

    return model


def train_early_fusion_ae(
    X, y, train_idx, val_idx,
    input_dim: int,
    n_epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 12,
    model_name: str = "early_fusion",
):
    """Train Early Fusion Autoencoder baseline."""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    model = EarlyFusionAutoencoder(n_features=input_dim).to(DEVICE)
    print(model)

    train_ds = EarlyFusionDataset(X[train_idx], y[train_idx])
    val_ds = EarlyFusionDataset(X[val_idx], y[val_idx])
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_dl:
            x, _ = batch[0].to(DEVICE), batch[1]
            x_hat, _ = model(x)
            loss = model.reconstruction_loss(x_hat, x)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                x, _ = batch[0].to(DEVICE), batch[1]
                x_hat, _ = model(x)
                loss = model.reconstruction_loss(x_hat, x)
                val_loss += loss.item()
        val_loss /= len(val_dl)

        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")

    model.load_state_dict(best_state)
    model.to(DEVICE)

    save_path = os.path.join(SAVE_DIR, f"{model_name}.pt")
    torch.save(best_state, save_path)
    print(f"  Saved: {save_path}")

    return model


def score_early_fusion(model, X, indices):
    """Get anomaly scores from EarlyFusionAutoencoder."""
    model.eval()
    X_t = torch.tensor(X[indices], dtype=torch.float32)
    dl = DataLoader(X_t, batch_size=1024, shuffle=False)
    all_scores = []
    with torch.no_grad():
        for batch in dl:
            s = model.anomaly_score(batch.to(DEVICE))
            all_scores.append(s.cpu().numpy())
    return np.concatenate(all_scores)


def train_anomaly_transformer(
    X, y, train_idx, val_idx,
    input_dim: int,
    window_size: int = 5,
    n_epochs: int = 60,
    batch_size: int = 512,
    lr: float = 1e-3,
    patience: int = 12,
    model_name: str = "anomaly_transformer",
):
    """Train AnomalyTransformer baseline."""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    model = AnomalyTransformer(
        n_features=input_dim, d_model=64, n_heads=4,
        n_layers=2, d_ff=256, window_size=window_size,
    ).to(DEVICE)
    print(model)

    # Create windowed datasets
    train_ds = WindowDataset(X[train_idx], y[train_idx], window_size=window_size, stride=1)
    val_ds = WindowDataset(X[val_idx], y[val_idx], window_size=window_size, stride=1)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"  Train windows: {len(train_ds)}, Val windows: {len(val_ds)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_dl:
            x_window, _ = batch[0].to(DEVICE), batch[1]
            loss, _ = model.compute_loss(x_window)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                x_window, _ = batch[0].to(DEVICE), batch[1]
                loss, _ = model.compute_loss(x_window)
                val_loss += loss.item()
        val_loss /= len(val_dl)

        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}: train={train_loss:.6f}  val={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")

    model.load_state_dict(best_state)
    model.to(DEVICE)

    save_path = os.path.join(SAVE_DIR, f"{model_name}.pt")
    torch.save(best_state, save_path)
    print(f"  Saved: {save_path}")

    return model


def score_anomaly_transformer(model, X, indices, window_size=5):
    """Score using AnomalyTransformer (point-wise fallback for compatibility)."""
    model.eval()
    X_t = torch.tensor(X[indices], dtype=torch.float32)
    dl = DataLoader(X_t, batch_size=1024, shuffle=False)
    all_scores = []
    with torch.no_grad():
        for batch in dl:
            s = model.anomaly_score_pointwise(batch.to(DEVICE))
            all_scores.append(s.cpu().numpy())
    return np.concatenate(all_scores)


def evaluate_model(
    model_name: str,
    scores: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Compute PR-AUC, ROC-AUC, F1-optimal, Recall@FPR=1%."""
    precision, recall, thresholds_pr = precision_recall_curve(y_test, scores)
    pr_auc = auc(recall, precision)
    roc_auc_val = roc_auc_score(y_test, scores)

    # F1-optimal threshold
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thr = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else thresholds_pr[-1]
    preds_opt = (scores >= best_thr).astype(int)
    f1_opt = f1_score(y_test, preds_opt)
    p_opt = precision_score(y_test, preds_opt, zero_division=0)
    r_opt = recall_score(y_test, preds_opt, zero_division=0)

    # Recall @ FPR <= 1%
    normal_scores = scores[y_test == 0]
    attack_scores = scores[y_test == 1]
    thr_fpr1 = np.percentile(normal_scores, 99)
    rec_fpr1 = (attack_scores >= thr_fpr1).mean()

    result = {
        "model": model_name,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc_val,
        "thr_f1opt": best_thr,
        "f1_opt": f1_opt,
        "p_opt": p_opt,
        "r_opt": r_opt,
        "rec_fpr1": rec_fpr1,
        "thr_fpr1": thr_fpr1,
    }

    print(f"  {model_name:30s}  PR-AUC={pr_auc:.4f}  F1={f1_opt:.4f}  "
          f"P={p_opt:.4f}  R={r_opt:.4f}  Rec@FPR1%={rec_fpr1:.4f}")

    return result


def score_attention_ae(model, X, indices, n_features, use_adaptive=False):
    """Get anomaly scores from AttentionFusionAE.

    Args:
        use_adaptive: if True, uses anomaly_score_adaptive() (MAX-NORM).
            Requires model.calibrate_thresholds() to have been called.
    """
    model.eval()
    ds = AnomalyDatasetExt(X[indices], np.zeros(len(indices)), n_features)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    all_scores = []
    all_max_norm = []
    all_attn = []
    all_per_mod = {"audit": [], "logs": [], "metrics": [], "network": []}

    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
            if use_adaptive:
                result = model.anomaly_score_adaptive(
                    x_a, x_l, x_m, x_n, per_modality=True,
                )
                all_scores.append(result["total"].cpu().numpy())
                all_max_norm.append(result["max_norm"].cpu().numpy())
                all_attn.append(result["attn_weights"].cpu().numpy())
            else:
                result = model.anomaly_score(
                    x_a, x_l, x_m, x_n, per_modality=True,
                )
                all_scores.append(result["total"].cpu().numpy())
                all_attn.append(result["attn_weights"].cpu().numpy())
            for m in ["audit", "logs", "metrics", "network"]:
                all_per_mod[m].append(result[m].cpu().numpy())

    scores = np.concatenate(all_scores)
    attn_weights = np.concatenate(all_attn)
    per_mod = {m: np.concatenate(v) for m, v in all_per_mod.items()}

    if use_adaptive and all_max_norm:
        max_norm_scores = np.concatenate(all_max_norm)
        return scores, max_norm_scores, attn_weights, per_mod

    return scores, attn_weights, per_mod


def score_usad(model, X, indices):
    """Get anomaly scores from USAD."""
    model.eval()
    X_t = torch.tensor(X[indices], dtype=torch.float32)
    dl = DataLoader(X_t, batch_size=1024, shuffle=False)
    all_scores = []
    with torch.no_grad():
        for batch in dl:
            s = model.anomaly_score(batch.to(DEVICE))
            all_scores.append(s.cpu().numpy())
    return np.concatenate(all_scores)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train all MIDAS models")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable Gaussian noise augmentation (for ablation)")
    parser.add_argument("--noise-sigma-min", type=float, default=0.05,
                        help="Min sigma for Gaussian noise (default: 0.05)")
    parser.add_argument("--noise-sigma-max", type=float, default=0.25,
                        help="Max sigma for Gaussian noise (default: 0.25)")
    parser.add_argument("--noise-copies", type=int, default=2,
                        help="Number of noisy copies per normal sample (default: 2)")
    parser.add_argument("--diagnose-extended", action="store_true",
                        help="Run diagnostic analysis of Extended/Wide feature failure (KS-test + plots)")
    args = parser.parse_args()

    # Diagnostic mode: analyze Extended/Wide failure, then exit
    if args.diagnose_extended:
        diagnose_extended_features()
        sys.exit(0)

    use_augment = not args.no_augment

    set_seed()
    os.makedirs(SAVE_DIR, exist_ok=True)

    results = []

    # 1. Load base data (61 features)
    print("\n" + "="*70)
    print("PHASE 1: Base features (61)")
    print("="*70)
    X_base, y, train_idx, val_idx, test_idx, scaler_base, _, _, _, _ = load_data(use_extended=False, attack_in_train=False)

    # Save original train_idx before augmentation (needed for temporal models)
    orig_train_idx = train_idx.copy()

    # Gaussian noise augmentation: normal training samples only
    if use_augment:
        X_base, y, train_idx = add_gaussian_noise(
            X_base, y, train_idx,
            sigma_range=(args.noise_sigma_min, args.noise_sigma_max),
            n_copies=args.noise_copies, clip=CLIP, seed=SEED,
        )

    y_test = y[test_idx]

    # Save y_test and test_idx for evaluate_v3.py
    np.save(os.path.join(SAVE_DIR, "y_test.npy"), y_test)
    np.save(os.path.join(SAVE_DIR, "test_idx.npy"), test_idx)
    print(f"  Saved y_test.npy ({len(y_test)} samples, {y_test.sum()} attacks)")

    # Save scaler for inference service
    import joblib
    scaler_path = os.path.join(SAVE_DIR, "scaler.joblib")
    joblib.dump(scaler_base, scaler_path)
    print(f"  Saved scaler: {scaler_path}")

    # Train Attention AE on base features
    model_attn_base = train_attention_ae(
        X_base, y, train_idx, val_idx,
        n_features=(N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
        z_features=(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK),
        model_name="attn_ae_base",
    )

    # Calibrate per-modality thresholds on validation normal data
    print("\n  Calibrating per-modality thresholds...")
    val_ds_cal = AnomalyDatasetExt(X_base[val_idx], y[val_idx],
                                   (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK))
    val_dl_cal = DataLoader(val_ds_cal, batch_size=1024, shuffle=False)
    model_attn_base.calibrate_thresholds(
        val_dl_cal, device=DEVICE, percentile=95.0,
    )
    # Re-save model with calibrated thresholds
    save_path = os.path.join(SAVE_DIR, "attn_ae_base.pt")
    torch.save(model_attn_base.state_dict(), save_path)
    print(f"  Re-saved with thresholds: {save_path}")

    # Score with old method (backward compat)
    scores_attn_base, attn_w_base, per_mod_base = score_attention_ae(
        model_attn_base, X_base, test_idx,
        (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
    )
    results.append(evaluate_model("Attention-MFA (base, sum)", scores_attn_base, y_test))

    # Score with MAX-NORM adaptive scoring
    _, max_norm_base, attn_w_base_mn, per_mod_base_mn = score_attention_ae(
        model_attn_base, X_base, test_idx,
        (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
        use_adaptive=True,
    )
    results.append(evaluate_model("Attention-MFA (base, MAX-NORM)", max_norm_base, y_test))

    # Ensemble evaluation on base
    _, _, per_mod_val = score_attention_ae(
        model_attn_base, X_base, val_idx,
        (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
    )
    mod_thresholds = EnsembleAnomalyDetector.compute_modality_thresholds(per_mod_val)

    # Calibrated MAX with attention weights
    det_cal = EnsembleAnomalyDetector(mod_thresholds, strategy="calibrated_max")
    ens_cal = det_cal.predict(per_mod_base, attention_weights=attn_w_base)
    results.append(evaluate_model("Ensemble calibrated_max (base)", ens_cal.scores, y_test))

    # 1b. DeepSAD Semi-Supervised Fine-Tuning
    print("\n" + "="*70)
    print("PHASE 1b: DeepSAD Semi-Supervised Fine-Tuning (base)")
    print("="*70)

    # Create a copy for fine-tuning (keep original for comparison)
    import copy
    model_deepsad = copy.deepcopy(model_attn_base)

    # Compute normal centroid and covariance from validation normal data
    print("  Computing normal centroid...")
    centroid, cov_inv = compute_normal_statistics(
        model_deepsad, val_dl_cal, device=DEVICE,
    )

    # DeepSAD uses 50% of attacks for fine-tuning (same random split as semi-supervised mode)
    np.random.seed(SEED)
    all_attack_idx = np.where(y == 1)[0]
    perm_attack_ft = np.random.permutation(all_attack_idx)
    attack_idx_ft = perm_attack_ft[:len(all_attack_idx) // 2]
    n_attacks = len(attack_idx_ft)
    print(f"  Attack samples for DeepSAD fine-tuning: {n_attacks} out of {len(all_attack_idx)} total")
    # Use ~3x attacks of normal samples for fine-tuning balance
    ft_normal_idx = train_idx[:min(n_attacks * 3, len(train_idx))]
    ft_all_idx = np.concatenate([ft_normal_idx, attack_idx_ft])

    X_ft = X_base[ft_all_idx]
    y_ft = y[ft_all_idx]

    # SMOTE augmentation for attack minority class if < 200 samples
    if n_attacks < 200:
        print(f"  Augmenting attack samples: {n_attacks} -> 200 (SMOTE)")
        X_ft, y_ft = smote_augment(
            X_ft, y_ft, target_label=1, target_count=200,
            k_neighbors=5, seed=SEED,
        )

    # Shuffle
    perm = np.random.permutation(len(X_ft))
    X_ft, y_ft = X_ft[perm], y_ft[perm]

    n_feat_base = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
    ft_ds = AnomalyDatasetExt(X_ft, y_ft, n_feat_base)
    ft_dl = DataLoader(ft_ds, batch_size=256, shuffle=True)

    print(f"  Fine-tuning set: {(y_ft==0).sum()} normal + {(y_ft==1).sum()} attack = {len(y_ft)}")

    # Fine-tune with DeepSAD margin loss
    # lambda_margin=0.01: gentle regularizer, NOT primary loss
    # freeze_encoders=True: preserve reconstruction quality
    ft_history = fine_tune_deepsad(
        model_deepsad, ft_dl, centroid, device=DEVICE,
        n_epochs=10, lr=5e-5, lambda_margin=0.01, margin=2.0, patience=5,
        freeze_encoders=True,
    )

    # Re-calibrate thresholds after fine-tuning
    print("  Re-calibrating thresholds after fine-tuning...")
    model_deepsad.calibrate_thresholds(
        val_dl_cal, device=DEVICE, percentile=95.0,
    )

    # Save fine-tuned model
    save_path_ft = os.path.join(SAVE_DIR, "attn_ae_deepsad.pt")
    torch.save(model_deepsad.state_dict(), save_path_ft)
    print(f"  Saved fine-tuned model: {save_path_ft}")

    # Save centroid and cov_inv for inference
    torch.save({
        "centroid": centroid, "cov_inv": cov_inv,
    }, os.path.join(SAVE_DIR, "deepsad_stats.pt"))

    # Evaluate fine-tuned model — SUM scoring
    scores_ft_sum, attn_w_ft, per_mod_ft = score_attention_ae(
        model_deepsad, X_base, test_idx, n_feat_base,
    )
    results.append(evaluate_model("DeepSAD (base, sum)", scores_ft_sum, y_test))

    # Evaluate fine-tuned model — MAX-NORM scoring
    _, max_norm_ft, attn_w_ft_mn, per_mod_ft_mn = score_attention_ae(
        model_deepsad, X_base, test_idx, n_feat_base, use_adaptive=True,
    )
    results.append(evaluate_model("DeepSAD (base, MAX-NORM)", max_norm_ft, y_test))

    # Composite score: alpha * MAX-NORM + (1-alpha) * Mahalanobis
    print("  Computing composite scores (recon + Mahalanobis)...")
    model_deepsad.eval()
    ds_test = AnomalyDatasetExt(X_base[test_idx], y_test, n_feat_base)
    dl_test = DataLoader(ds_test, batch_size=1024, shuffle=False)
    all_z_test = []
    with torch.no_grad():
        for batch in dl_test:
            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
            z_fused, _, _ = model_deepsad.encode(x_a, x_l, x_m, x_n)
            all_z_test.append(z_fused.cpu())
    z_test = torch.cat(all_z_test, dim=0)
    mahal_scores = mahalanobis_score(z_test, centroid.cpu(), cov_inv.cpu()).numpy()

    # Normalize both scores to [0, 1] range for combination
    mn_norm = max_norm_ft / (max_norm_ft.max() + 1e-8)
    mh_norm = mahal_scores / (mahal_scores.max() + 1e-8)

    for alpha in [0.7, 0.8, 0.9]:
        composite = alpha * mn_norm + (1 - alpha) * mh_norm
        results.append(evaluate_model(
            f"DeepSAD composite a={alpha}", composite, y_test,
        ))

    # Save DeepSAD scores
    np.save(os.path.join(SAVE_DIR, "scores_deepsad_maxnorm_test.npy"), max_norm_ft)
    np.save(os.path.join(SAVE_DIR, "scores_deepsad_mahal_test.npy"), mahal_scores)

    for strategy in ["max_norm", "any_1"]:
        det = EnsembleAnomalyDetector(mod_thresholds, strategy=strategy)
        ens_result = det.predict(per_mod_base)
        if strategy == "max_norm":
            results.append(evaluate_model(
                f"Ensemble {strategy} (base)", ens_result.scores, y_test
            ))

    # 1b+. DeepSAD Weighted Fine-Tuning
    print("\n" + "="*70)
    print("PHASE 1b+: DeepSAD WEIGHTED Fine-Tuning (class-weighted margin)")
    print("="*70)
    try:
        model_deepsad_w2 = copy.deepcopy(model_attn_base)
        centroid_w2, cov_inv_w2 = compute_normal_statistics(
            model_deepsad_w2, val_dl_cal, device=DEVICE,
        )

        # Load scenario labels for weight computation
        data_path_sc = os.path.join(
            str(PROJECT_ROOT),
            "dataset", "features_labeled.parquet",
        )
        df_sc = pd.read_parquet(data_path_sc, columns=["scenario"])
        all_scenarios = df_sc["scenario"].values

        # Get scenarios for fine-tuning set
        sc_ft = all_scenarios[ft_all_idx] if len(all_scenarios) > max(ft_all_idx) else np.full(len(ft_all_idx), "")

        # Augment with more SMOTE for weak scenarios
        X_ft_w, y_ft_w = X_base[ft_all_idx], y[ft_all_idx]
        n_attacks_w = int((y_ft_w == 1).sum())
        if n_attacks_w < 400:
            print(f"  Augmenting attack samples: {n_attacks_w} -> 400 (SMOTE for weighted)")
            X_ft_w, y_ft_w = smote_augment(
                X_ft_w, y_ft_w, target_label=1, target_count=400,
                k_neighbors=5, seed=SEED,
            )
            # Extend scenarios for augmented samples
            sc_ft_ext = np.concatenate([sc_ft, np.full(len(y_ft_w) - len(sc_ft), "")])
        else:
            sc_ft_ext = sc_ft

        perm_w = np.random.permutation(len(X_ft_w))
        X_ft_w, y_ft_w, sc_ft_ext = X_ft_w[perm_w], y_ft_w[perm_w], sc_ft_ext[perm_w]

        ft_ds_w = AnomalyDatasetExt(X_ft_w, y_ft_w, n_feat_base)
        ft_dl_w = DataLoader(ft_ds_w, batch_size=256, shuffle=False)  # no shuffle — weights aligned

        ft_history_w = fine_tune_deepsad_weighted(
            model_deepsad_w2, ft_dl_w, centroid_w2,
            sample_scenarios=sc_ft_ext,
            device=DEVICE,
            n_epochs=15, lr=5e-5, lambda_margin=0.02, margin=2.0, patience=5,
            freeze_encoders=True,
        )

        model_deepsad_w2.calibrate_thresholds(val_dl_cal, device=DEVICE, percentile=95.0)
        torch.save(model_deepsad_w2.state_dict(), os.path.join(SAVE_DIR, "attn_ae_deepsad_weighted.pt"))

        _, mn_weighted, _, _ = score_attention_ae(
            model_deepsad_w2, X_base, test_idx, n_feat_base, use_adaptive=True,
        )
        results.append(evaluate_model("DeepSAD Weighted (MAX-NORM)", mn_weighted, y_test))
        np.save(os.path.join(SAVE_DIR, "scores_deepsad_weighted_test.npy"), mn_weighted)

    except Exception as e:
        print(f"  DeepSAD Weighted error: {e}")
        import traceback; traceback.print_exc()

    # Train USAD on base features
    model_usad_base = train_usad(
        X_base, y, train_idx, val_idx,
        input_dim=len(ALL_FEATURES),
        model_name="usad_base",
    )
    scores_usad_base = score_usad(model_usad_base, X_base, test_idx)
    results.append(evaluate_model("USAD (base)", scores_usad_base, y_test))

    # Save base scores
    np.save(os.path.join(SAVE_DIR, "scores_attn_base_test.npy"), scores_attn_base)
    np.save(os.path.join(SAVE_DIR, "attn_weights_base_test.npy"), attn_w_base)
    np.save(os.path.join(SAVE_DIR, "scores_usad_base_test.npy"), scores_usad_base)
    np.save(os.path.join(SAVE_DIR, "y_test_v2.npy"), y_test)

    # 1c. Early Fusion Baseline
    print("\n" + "="*70)
    print("PHASE 1c: Early Fusion Baseline (concatenated input, no modality split)")
    print("="*70)
    model_early = train_early_fusion_ae(
        X_base, y, train_idx, val_idx,
        input_dim=len(ALL_FEATURES),
        model_name="early_fusion_base",
    )
    scores_early = score_early_fusion(model_early, X_base, test_idx)
    results.append(evaluate_model("Early Fusion AE (base)", scores_early, y_test))
    np.save(os.path.join(SAVE_DIR, "scores_early_fusion_test.npy"), scores_early)

    # 1d. L1->L2 Cascade (IsolationForest -> AttentionFusionAE)
    print("\n" + "="*70)
    print("PHASE 1d: L1->L2 Two-Stage Cascade")
    print("="*70)
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM

    # Train L1: IsolationForest
    print("  Training L1: IsolationForest...")
    l1_if = IsolationForest(
        n_estimators=200, max_samples=min(8192, len(train_idx)),
        contamination=0.01, random_state=SEED, n_jobs=-1,
    )
    l1_if.fit(X_base[train_idx])
    joblib.dump(l1_if, os.path.join(SAVE_DIR, "l1_isolation_forest.joblib"))

    # IF standalone (for comparison)
    scores_if = -l1_if.decision_function(X_base[test_idx])  # negate: higher = more anomalous
    results.append(evaluate_model("IsolationForest (standalone)", scores_if, y_test))

    # L1->L2 cascade with IF
    for k_pct in [5.0, 10.0, 15.0]:
        cascade_if = TwoStageDetector(
            l1_model=l1_if, l2_model=model_attn_base,
            l1_top_k_percent=k_pct, device=str(DEVICE),
        )
        cascade_scores = cascade_if.predict(
            X_base[test_idx],
            modality_dims=(N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
            use_adaptive=True,
        )
        results.append(evaluate_model(f"L1(IF)->L2(AttnAE) k={k_pct}%", cascade_scores, y_test))

    # Train L1: OCSVM
    print("  Training L1: OneClassSVM...")
    l1_ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    # Subsample for OCSVM (slow on large datasets)
    ocsvm_train_idx = train_idx[:min(10000, len(train_idx))]
    l1_ocsvm.fit(X_base[ocsvm_train_idx])
    joblib.dump(l1_ocsvm, os.path.join(SAVE_DIR, "l1_ocsvm.joblib"))

    scores_ocsvm = -l1_ocsvm.decision_function(X_base[test_idx])
    results.append(evaluate_model("OCSVM (standalone)", scores_ocsvm, y_test))

    # L1->L2 cascade with OCSVM
    cascade_ocsvm = TwoStageDetector(
        l1_model=l1_ocsvm, l2_model=model_attn_base,
        l1_top_k_percent=10.0, device=str(DEVICE),
    )
    cascade_ocsvm_scores = cascade_ocsvm.predict(
        X_base[test_idx],
        modality_dims=(N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
        use_adaptive=True,
    )
    results.append(evaluate_model("L1(OCSVM)->L2(AttnAE) k=10%", cascade_ocsvm_scores, y_test))

    print("\n  Cascade summary:")
    print(f"    IF candidates:    {(scores_if > np.percentile(scores_if, 90)).sum()}/{len(scores_if)}")
    print(f"    OCSVM candidates: {(scores_ocsvm > np.percentile(scores_ocsvm, 90)).sum()}/{len(scores_ocsvm)}")

    # 2. Load extended data (97 features)
    print("\n" + "="*70)
    print("PHASE 2: Extended features (97 with rolling/delta)")
    print("="*70)
    X_ext, y_ext, train_idx_e, val_idx_e, test_idx_e, scaler_ext, _, _, _, _ = load_data(use_extended=True, attack_in_train=False)

    if use_augment:
        X_ext, y_ext, train_idx_e = add_gaussian_noise(
            X_ext, y_ext, train_idx_e,
            sigma_range=(args.noise_sigma_min, args.noise_sigma_max),
            n_copies=args.noise_copies, clip=CLIP, seed=SEED + 1,
        )

    y_test_ext = y_ext[test_idx_e]

    # Save extended scaler for inference
    joblib.dump(scaler_ext, os.path.join(SAVE_DIR, "scaler_extended.joblib"))
    print("  Saved extended scaler")

    # Train Attention AE on extended features
    # More regularization: higher dropout, weight decay, lower LR, longer patience
    model_attn_ext = train_attention_ae(
        X_ext, y_ext, train_idx_e, val_idx_e,
        n_features=(N_AUDIT_EXT, N_LOGS_EXT, N_METRICS_EXT, N_NETWORK_EXT),
        z_features=(Z_AUDIT_EXT, Z_LOGS_EXT, Z_METRICS_EXT, Z_NETWORK_EXT),
        n_epochs=120,
        lr=5e-4,
        patience=20,
        dropout_p=0.2,
        weight_decay=1e-4,
        model_name="attn_ae_ext",
    )
    scores_attn_ext, attn_w_ext, per_mod_ext = score_attention_ae(
        model_attn_ext, X_ext, test_idx_e,
        (N_AUDIT_EXT, N_LOGS_EXT, N_METRICS_EXT, N_NETWORK_EXT),
    )
    results.append(evaluate_model("Attention-MFA (extended)", scores_attn_ext, y_test_ext))

    # Ensemble on extended
    _, _, per_mod_val_ext = score_attention_ae(
        model_attn_ext, X_ext, val_idx_e,
        (N_AUDIT_EXT, N_LOGS_EXT, N_METRICS_EXT, N_NETWORK_EXT),
    )
    mod_thresholds_ext = EnsembleAnomalyDetector.compute_modality_thresholds(per_mod_val_ext)
    det_ext = EnsembleAnomalyDetector(mod_thresholds_ext, strategy="max_norm")
    ens_ext = det_ext.predict(per_mod_ext)
    results.append(evaluate_model("Ensemble max_norm (ext)", ens_ext.scores, y_test_ext))

    # Train USAD on extended features
    model_usad_ext = train_usad(
        X_ext, y_ext, train_idx_e, val_idx_e,
        input_dim=len(ALL_FEATURES_EXT),
        model_name="usad_ext",
    )
    scores_usad_ext = score_usad(model_usad_ext, X_ext, test_idx_e)
    results.append(evaluate_model("USAD (extended)", scores_usad_ext, y_test_ext))

    # Save extended scores
    np.save(os.path.join(SAVE_DIR, "scores_attn_ext_test.npy"), scores_attn_ext)
    np.save(os.path.join(SAVE_DIR, "attn_weights_ext_test.npy"), attn_w_ext)
    np.save(os.path.join(SAVE_DIR, "scores_usad_ext_test.npy"), scores_usad_ext)

    # 3. Evaluate existing MFA v2 with ensemble
    print("\n" + "="*70)
    print("PHASE 3: MFA v2 ensemble evaluation (best existing model)")
    print("="*70)
    try:
        from src.models.attention_fusion_ae import AnomalyDatasetExt as DS
        from src.models.fusion_autoencoder import MultimodalFusionAutoencoderV2

        mfa_v2_path = os.path.join(SAVE_DIR, "mfa_v2_best.pt")
        if os.path.exists(mfa_v2_path):
            model_v2 = MultimodalFusionAutoencoderV2().to(DEVICE)
            state = torch.load(mfa_v2_path, map_location=DEVICE, weights_only=True)
            model_v2.load_state_dict(state)
            model_v2.eval()
            print("  Loaded MFA v2 from", mfa_v2_path)

            # Score test and val sets (using base 61 features)
            n_feat_base = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)

            def _score_mfa_v2(model, X_data, indices, n_feat):
                ds = DS(X_data[indices], np.zeros(len(indices)), n_feat)
                dl = DataLoader(ds, batch_size=1024, shuffle=False)
                all_per_mod = {"audit": [], "logs": [], "metrics": [], "network": []}
                all_total = []
                with torch.no_grad():
                    for batch in dl:
                        x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                        result = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
                        all_total.append(result["total"].cpu().numpy())
                        for m in ["audit", "logs", "metrics", "network"]:
                            all_per_mod[m].append(result[m].cpu().numpy())
                total = np.concatenate(all_total)
                per_mod = {m: np.concatenate(v) for m, v in all_per_mod.items()}
                return total, per_mod

            # Val scores for threshold computation
            _, per_mod_v2_val = _score_mfa_v2(model_v2, X_base, val_idx, n_feat_base)
            # Test scores
            scores_v2_total, per_mod_v2_test = _score_mfa_v2(model_v2, X_base, test_idx, n_feat_base)

            # MFA v2 total score (should match existing PR-AUC ~0.765)
            results.append(evaluate_model("MFA v2 (existing)", scores_v2_total, y_test))

            # MFA v2 + ensemble max_norm
            mod_thr_v2 = EnsembleAnomalyDetector.compute_modality_thresholds(per_mod_v2_val)
            det_v2 = EnsembleAnomalyDetector(mod_thr_v2, strategy="max_norm")
            ens_v2 = det_v2.predict(per_mod_v2_test)
            results.append(evaluate_model("MFA v2 + Ensemble max_norm", ens_v2.scores, y_test))

            # Save MFA v2 ensemble scores
            np.save(os.path.join(SAVE_DIR, "scores_mfav2_ensemble_test.npy"), ens_v2.scores)
            print("  MFA v2 ensemble scores saved")
        else:
            print(f"  MFA v2 model not found at {mfa_v2_path}, skipping")
    except Exception as e:
        print(f"  Error loading MFA v2: {e}")

    # 4. Wide Features (71 base + top-K temporal)
    print("\n" + "="*70)
    print("PHASE 4: Wide Features (71 base + temporal selection)")
    print("="*70)
    try:
        X_wide, y_wide, train_w, val_w, test_w, scaler_wide, feat_cols_w, n_feat_w, z_feat_w, _ = \
            load_data(use_wide=True, top_k=80, attack_in_train=False)

        if use_augment:
            X_wide, y_wide, train_w = add_gaussian_noise(
                X_wide, y_wide, train_w,
                sigma_range=(args.noise_sigma_min, args.noise_sigma_max),
                n_copies=args.noise_copies, clip=CLIP, seed=SEED + 2,
            )

        y_test_w = y_wide[test_w]

        if n_feat_w is None or z_feat_w is None:
            raise ValueError("Wide dimensions not computed")

        # Save wide scaler + feature list for inference
        joblib.dump(scaler_wide, os.path.join(SAVE_DIR, "scaler_wide.joblib"))
        joblib.dump(feat_cols_w, os.path.join(SAVE_DIR, "wide_feature_cols.joblib"))
        print(f"  Saved wide scaler + feature list ({len(feat_cols_w)} features)")

        # Train Attention AE on wide features
        model_attn_wide = train_attention_ae(
            X_wide, y_wide, train_w, val_w,
            n_features=n_feat_w,
            z_features=z_feat_w,
            n_epochs=120,
            lr=5e-4,
            patience=20,
            dropout_p=0.2,
            weight_decay=1e-4,
            model_name="attn_ae_wide",
        )

        # Calibrate thresholds
        val_ds_w = AnomalyDatasetExt(X_wide[val_w], y_wide[val_w], n_feat_w)
        val_dl_w = DataLoader(val_ds_w, batch_size=1024, shuffle=False)
        model_attn_wide.calibrate_thresholds(val_dl_w, device=DEVICE, percentile=95.0)

        save_path_w = os.path.join(SAVE_DIR, "attn_ae_wide.pt")
        torch.save(model_attn_wide.state_dict(), save_path_w)
        print(f"  Saved with thresholds: {save_path_w}")

        # Score — MAX-NORM
        _, max_norm_wide, attn_w_wide, per_mod_wide = score_attention_ae(
            model_attn_wide, X_wide, test_w, n_feat_w, use_adaptive=True,
        )
        results.append(evaluate_model("Attention-MFA (wide, MAX-NORM)", max_norm_wide, y_test_w))

        # DeepSAD on wide
        import copy
        model_deepsad_w = copy.deepcopy(model_attn_wide)
        centroid_w, cov_inv_w = compute_normal_statistics(model_deepsad_w, val_dl_w, device=DEVICE)

        all_attack_w = np.where(y_wide == 1)[0]
        attack_idx_w = np.intersect1d(all_attack_w, np.concatenate([train_w, val_w]))
        ft_normal_w = train_w[:min(len(attack_idx_w) * 3, len(train_w))]
        ft_all_w = np.concatenate([ft_normal_w, attack_idx_w])
        X_ft_w, y_ft_w = X_wide[ft_all_w], y_wide[ft_all_w]
        if len(attack_idx_w) < 200:
            X_ft_w, y_ft_w = smote_augment(X_ft_w, y_ft_w, target_label=1, target_count=200, seed=SEED)
        perm_w = np.random.permutation(len(X_ft_w))
        X_ft_w, y_ft_w = X_ft_w[perm_w], y_ft_w[perm_w]

        ft_ds_w = AnomalyDatasetExt(X_ft_w, y_ft_w, n_feat_w)
        ft_dl_w = DataLoader(ft_ds_w, batch_size=256, shuffle=True)

        fine_tune_deepsad(
            model_deepsad_w, ft_dl_w, centroid_w, device=DEVICE,
            n_epochs=10, lr=5e-5, lambda_margin=0.01, margin=2.0, patience=5,
            freeze_encoders=True,
        )
        model_deepsad_w.calibrate_thresholds(val_dl_w, device=DEVICE, percentile=95.0)

        torch.save(model_deepsad_w.state_dict(), os.path.join(SAVE_DIR, "attn_ae_wide_deepsad.pt"))
        torch.save({"centroid": centroid_w, "cov_inv": cov_inv_w},
                    os.path.join(SAVE_DIR, "deepsad_wide_stats.pt"))

        _, mn_wide_ft, _, _ = score_attention_ae(
            model_deepsad_w, X_wide, test_w, n_feat_w, use_adaptive=True,
        )
        results.append(evaluate_model("DeepSAD (wide, MAX-NORM)", mn_wide_ft, y_test_w))

        # Composite
        ds_test_w = AnomalyDatasetExt(X_wide[test_w], y_test_w, n_feat_w)
        dl_test_w = DataLoader(ds_test_w, batch_size=1024, shuffle=False)
        all_z_w = []
        model_deepsad_w.eval()
        with torch.no_grad():
            for batch in dl_test_w:
                x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                z_f, _, _ = model_deepsad_w.encode(x_a, x_l, x_m, x_n)
                all_z_w.append(z_f.cpu())
        z_test_w = torch.cat(all_z_w, dim=0)
        mahal_w = mahalanobis_score(z_test_w, centroid_w.cpu(), cov_inv_w.cpu()).numpy()

        mn_n_w = mn_wide_ft / (mn_wide_ft.max() + 1e-8)
        mh_n_w = mahal_w / (mahal_w.max() + 1e-8)
        composite_w = 0.8 * mn_n_w + 0.2 * mh_n_w
        results.append(evaluate_model("DeepSAD composite (wide, a=0.8)", composite_w, y_test_w))

        np.save(os.path.join(SAVE_DIR, "scores_wide_maxnorm_test.npy"), mn_wide_ft)

    except Exception as e:
        print(f"  Wide features error: {e}")
        import traceback; traceback.print_exc()

    # 5. Temporal Prediction
    print("\n" + "="*70)
    print("PHASE 5: Temporal Prediction (next-step latent forecasting)")
    print("="*70)
    try:
        from src.models.temporal_prediction import (
            SequenceAnomalyDataset,
            evaluate_temporal_model,
            train_temporal_model,
        )

        n_feat_base = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)

        # Build sequence datasets (pairs of consecutive windows per namespace)
        # Uses already-scaled X_base
        print("  Building sequence pairs from scaled data...")

        # Extract namespace info from original dataframe
        data_path = os.path.join(
            str(PROJECT_ROOT),
            "dataset", "features_labeled.parquet"
        )
        df_temporal = pd.read_parquet(data_path)
        namespaces = df_temporal["entity_namespace"].values

        # Use orig_train_idx for temporal model: augmented rows don't have
        # namespace info and can't form valid temporal pairs.
        # Noise augmentation is handled inside SequenceAnomalyDataset instead.
        seq_train = SequenceAnomalyDataset(
            X_base[orig_train_idx], y[orig_train_idx],
            namespaces[orig_train_idx], n_feat_base,
            noise_sigma=args.noise_sigma_max if use_augment else 0.0,
            noise_copies=args.noise_copies if use_augment else 0,
            clip=CLIP,
            seed=SEED + 3,
        )
        seq_val = SequenceAnomalyDataset(
            X_base[val_idx], y[val_idx],
            namespaces[val_idx], n_feat_base,
        )
        seq_test = SequenceAnomalyDataset(
            X_base[test_idx], y[test_idx],
            namespaces[test_idx], n_feat_base,
        )

        print(f"  Sequence pairs: train={len(seq_train)}, val={len(seq_val)}, test={len(seq_test)}")

        if len(seq_train) > 0 and len(seq_val) > 0:
            # train_temporal_model creates TemporalPredictionAE internally
            model_temporal, history = train_temporal_model(
                base_model=copy.deepcopy(model_attn_base),
                dataset=seq_train, val_dataset=seq_val,
                device=DEVICE, n_epochs=50, lr=1e-4, patience=10,
            )

            save_path_t = os.path.join(SAVE_DIR, "temporal_prediction.pt")
            torch.save(model_temporal.state_dict(), save_path_t)
            print(f"  Saved: {save_path_t}")

            # Evaluate
            scores_temporal, labels_temporal = evaluate_temporal_model(
                model_temporal, seq_test, device=DEVICE,
            )
            results.append(evaluate_model("Temporal Prediction", scores_temporal, labels_temporal))

            # Save scores and labels for visualization
            np.save(os.path.join(SAVE_DIR, "scores_temporal_test.npy"), scores_temporal)
            np.save(os.path.join(SAVE_DIR, "y_test_temporal.npy"), labels_temporal)
            print(f"  Saved temporal scores: {scores_temporal.shape}, labels: {labels_temporal.shape}")
        else:
            print("  Not enough sequence pairs for temporal prediction")

    except Exception as e:
        print(f"  Temporal prediction error: {e}")
        import traceback; traceback.print_exc()

    # 5b. GRU Temporal Variant
    print("\n" + "="*70)
    print("PHASE 5b: TMFA with GRU (ablation: LSTM vs GRU)")
    print("="*70)
    try:
        from src.models.temporal_fusion_ae import TemporalAnomalyDataset, TemporalFusionAutoencoder

        model_gru = TemporalFusionAutoencoder(seq_len=5, rnn_type="gru").to(DEVICE)
        model_lstm = TemporalFusionAutoencoder(seq_len=5, rnn_type="lstm").to(DEVICE)
        print(f"  GRU params:  {model_gru.count_parameters():,}")
        print(f"  LSTM params: {model_lstm.count_parameters():,}")

        # Build temporal datasets using base features
        # Use orig_train_idx to preserve temporal ordering (augmented rows break it)
        seq_len_t = 5
        X_train_t = X_base[orig_train_idx]
        y_train_t = y[orig_train_idx]
        X_val_t = X_base[val_idx]
        y_val_t = y[val_idx]
        X_test_t = X_base[test_idx]
        y_test_t = y[test_idx]

        train_tds = TemporalAnomalyDataset(X_train_t, y_train_t, seq_len=seq_len_t)
        val_tds = TemporalAnomalyDataset(X_val_t, y_val_t, seq_len=seq_len_t)
        test_tds = TemporalAnomalyDataset(X_test_t, y_test_t, seq_len=seq_len_t)

        if len(train_tds) > 0:
            train_tdl = DataLoader(train_tds, batch_size=256, shuffle=True)
            val_tdl = DataLoader(val_tds, batch_size=256, shuffle=False)
            test_tdl = DataLoader(test_tds, batch_size=256, shuffle=False)

            for rnn_type, model_rnn in [("lstm", model_lstm), ("gru", model_gru)]:
                print(f"\n  Training TMFA-{rnn_type.upper()}...")
                optimizer_rnn = torch.optim.Adam(model_rnn.parameters(), lr=1e-3, weight_decay=1e-5)
                scheduler_rnn = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_rnn, T_max=60)
                best_loss_rnn = float("inf")
                patience_rnn = 0
                best_state_rnn = None

                for epoch in range(1, 61):
                    model_rnn.train()
                    t_loss = 0.0
                    for batch in train_tdl:
                        x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                        recon, _ = model_rnn(x_a, x_l, x_m, x_n)
                        last = (x_a[:, -1, :], x_l[:, -1, :], x_m[:, -1, :], x_n[:, -1, :])
                        loss = TemporalFusionAutoencoder.reconstruction_loss(recon, last)
                        optimizer_rnn.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model_rnn.parameters(), 1.0)
                        optimizer_rnn.step()
                        t_loss += loss.item()
                    t_loss /= len(train_tdl)

                    model_rnn.eval()
                    v_loss = 0.0
                    with torch.no_grad():
                        for batch in val_tdl:
                            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                            recon, _ = model_rnn(x_a, x_l, x_m, x_n)
                            last = (x_a[:, -1, :], x_l[:, -1, :], x_m[:, -1, :], x_n[:, -1, :])
                            loss = TemporalFusionAutoencoder.reconstruction_loss(recon, last)
                            v_loss += loss.item()
                    v_loss /= len(val_tdl)
                    scheduler_rnn.step()

                    if epoch % 10 == 0:
                        print(f"    Epoch {epoch}: train={t_loss:.6f}  val={v_loss:.6f}")

                    if v_loss < best_loss_rnn:
                        best_loss_rnn = v_loss
                        patience_rnn = 0
                        best_state_rnn = {k: v.cpu().clone() for k, v in model_rnn.state_dict().items()}
                    else:
                        patience_rnn += 1
                        if patience_rnn >= 12:
                            print(f"    Early stopping at epoch {epoch}")
                            break

                model_rnn.load_state_dict(best_state_rnn)
                model_rnn.to(DEVICE)
                torch.save(best_state_rnn, os.path.join(SAVE_DIR, f"tmfa_{rnn_type}.pt"))

                # Score test set
                model_rnn.eval()
                all_rnn_scores = []
                all_rnn_labels = []
                with torch.no_grad():
                    for batch in test_tdl:
                        x_a, x_l, x_m, x_n, lbl = [b.to(DEVICE) for b in batch]
                        s = model_rnn.anomaly_score(x_a, x_l, x_m, x_n)
                        all_rnn_scores.append(s.cpu().numpy())
                        all_rnn_labels.append(lbl.cpu().numpy())
                scores_rnn = np.concatenate(all_rnn_scores)
                labels_rnn = np.concatenate(all_rnn_labels)
                results.append(evaluate_model(f"TMFA-{rnn_type.upper()}", scores_rnn, labels_rnn))
        else:
            print("  Not enough data for temporal sequences")

    except Exception as e:
        print(f"  GRU temporal error: {e}")
        import traceback; traceback.print_exc()

    # 5c. Multi-Step Temporal Prediction
    print("\n" + "="*70)
    print("PHASE 5c: Multi-Step Temporal Prediction (horizons=3)")
    print("="*70)
    try:
        from src.models.temporal_prediction import (
            SequenceAnomalyDataset_MultiStep,
            TemporalPredictionAE_MultiStep,
            evaluate_multistep_model,
            train_temporal_model_multistep,
        )

        HORIZONS = 3
        n_feat_base = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)

        # Reuse namespaces from Phase 5 (or reload if needed)
        if "namespaces" not in dir():
            data_path_ms = os.path.join(
                str(PROJECT_ROOT),
                "dataset", "features_labeled.parquet",
            )
            df_ms = pd.read_parquet(data_path_ms)
            namespaces = df_ms["entity_namespace"].values

        print(f"  Building multi-step sequences (horizons={HORIZONS})...")
        ms_train = SequenceAnomalyDataset_MultiStep(
            X_base[orig_train_idx], y[orig_train_idx],
            namespaces[orig_train_idx], n_feat_base, horizons=HORIZONS,
        )
        ms_val = SequenceAnomalyDataset_MultiStep(
            X_base[val_idx], y[val_idx],
            namespaces[val_idx], n_feat_base, horizons=HORIZONS,
        )
        ms_test = SequenceAnomalyDataset_MultiStep(
            X_base[test_idx], y[test_idx],
            namespaces[test_idx], n_feat_base, horizons=HORIZONS,
        )

        if len(ms_train) > 0 and len(ms_val) > 0:
            model_multistep, ms_history = train_temporal_model_multistep(
                base_model=copy.deepcopy(model_attn_base),
                dataset=ms_train, val_dataset=ms_val,
                device=DEVICE, n_epochs=40, lr=1e-4, patience=8,
                horizons=HORIZONS,
            )

            save_path_ms = os.path.join(SAVE_DIR, "temporal_multistep.pt")
            torch.save(model_multistep.state_dict(), save_path_ms)
            print(f"  Saved: {save_path_ms}")

            # Evaluate
            scores_ms, labels_ms = evaluate_multistep_model(
                model_multistep, ms_test, device=DEVICE,
            )
            results.append(evaluate_model(
                f"MultiStep Temporal (h={HORIZONS})", scores_ms, labels_ms,
            ))

            np.save(os.path.join(SAVE_DIR, "scores_multistep_test.npy"), scores_ms)
            np.save(os.path.join(SAVE_DIR, "y_test_multistep.npy"), labels_ms)
            print(f"  Saved multi-step scores: {scores_ms.shape}")
        else:
            print("  Not enough multi-step sequences")

    except Exception as e:
        print(f"  Multi-step temporal error: {e}")
        import traceback; traceback.print_exc()

    # 6. Falco Standalone Baseline
    print("\n" + "="*70)
    print("PHASE 6: Falco Standalone Evaluation")
    print("="*70)
    try:
        data_path = os.path.join(
            str(PROJECT_ROOT),
            "dataset", "features_labeled.parquet"
        )
        df_falco = pd.read_parquet(data_path)

        # Evaluate on test set only
        df_test_falco = df_falco.iloc[test_idx].copy()
        falco_results = evaluate_falco(df_test_falco)
        print_falco_report(falco_results)

        # Add to results table
        results.append({
            "model": "Falco (standalone, all)",
            "pr_auc": falco_results.get("pr_auc", 0),
            "roc_auc": falco_results.get("roc_auc", 0),
            "thr_f1opt": 0.5,
            "f1_opt": falco_results.get("f1", 0),
            "p_opt": falco_results.get("precision", 0),
            "r_opt": falco_results.get("recall", 0),
            "rec_fpr1": falco_results.get("recall", 0),
            "thr_fpr1": 0.5,
        })

        # Critical-only variant
        falco_crit = evaluate_falco(df_test_falco, use_critical_only=True)
        results.append({
            "model": "Falco (standalone, critical)",
            "pr_auc": falco_crit.get("pr_auc", 0),
            "roc_auc": falco_crit.get("roc_auc", 0),
            "thr_f1opt": 0.5,
            "f1_opt": falco_crit.get("f1", 0),
            "p_opt": falco_crit.get("precision", 0),
            "r_opt": falco_crit.get("recall", 0),
            "rec_fpr1": falco_crit.get("recall", 0),
            "thr_fpr1": 0.5,
        })

        # Save per-scenario results
        import json
        falco_path = os.path.join(SAVE_DIR, "falco_evaluation.json")
        with open(falco_path, "w") as f:
            json.dump({"all": falco_results, "critical": falco_crit}, f, indent=2, default=str)
        print(f"  Saved: {falco_path}")

    except Exception as e:
        print(f"  Falco evaluation error: {e}")
        import traceback; traceback.print_exc()

    # 7. AnomalyTransformer Baseline
    print("\n" + "="*70)
    print("PHASE 7: AnomalyTransformer Baseline")
    print("="*70)
    try:
        input_dim_at = sum((N_AUDIT, N_LOGS, N_METRICS, N_NETWORK))
        model_at = train_anomaly_transformer(
            X_base, y, train_idx, val_idx,
            input_dim=input_dim_at,
            window_size=5,
            n_epochs=60,
            model_name="anomaly_transformer",
        )

        scores_at = score_anomaly_transformer(model_at, X_base, test_idx)
        results.append(evaluate_model("AnomalyTransformer", scores_at, y_test))

        # Save scores
        np.save(os.path.join(SAVE_DIR, "scores_anomaly_transformer_test.npy"), scores_at)
        print("  Saved scores: scores_anomaly_transformer_test.npy")

    except Exception as e:
        print(f"  AnomalyTransformer error: {e}")
        import traceback; traceback.print_exc()

    # 8. Final Summary
    print("\n" + "="*70)
    print("FINAL RESULTS (all models)")
    print("="*70)

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    # Save
    csv_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Compare with existing results
    old_csv = os.path.join(SAVE_DIR, "evaluation_summary_v2.csv")
    if os.path.exists(old_csv):
        print("\n--- Previous results ---")
        old_df = pd.read_csv(old_csv)
        print(old_df[["model", "pr_auc", "f1_opt", "rec_fpr1"]].to_string(index=False))

    print("\nDone!")


if __name__ == "__main__":
    main()
