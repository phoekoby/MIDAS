"""
ablation_study.py -- Ablation Studies for Thesis
========================================================

Four ablation experiments:
  1A. Modality Ablation      -- zero-mask each modality, retrain, compare
  1B. Temporal Alpha Sweep   -- vary alpha in temporal prediction loss
  1C. Fusion Method Ablation -- compare fusion strategies (collect existing + late fusion)
  1D. Scoring Method Ablation -- compare scoring methods on same model

Usage:
    python models/ablation_study.py --all
    python models/ablation_study.py --modality
    python models/ablation_study.py --alpha
    python models/ablation_study.py --fusion
    python models/ablation_study.py --scoring
"""

from __future__ import annotations

import argparse
import copy
import os
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.models.attention_fusion_ae import AnomalyDatasetExt, AttentionFusionAutoencoder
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
from src.evaluation.metrics_utils import compute_metrics as compute_metrics_canonical
from src.training.semi_supervised import compute_normal_statistics, mahalanobis_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP = 10.0
SEED = 42

N_FEAT = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
Z_FEAT = (Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
from src.config import MODALITY_NAMES

# ----------------------------------------
# Utilities
# ----------------------------------------

def set_seed(seed: int = SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data():
    """Load dataset, split, scale -- same logic as train_all.py base mode."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows, {(df['label']==1).sum()} attacks")

    X = df[ALL_FEATURES].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # Split: 70/15/15 on normal, ALL attacks to test (unsupervised mode)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]

    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)

    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx = np.concatenate([test_normal_idx, attack_idx])

    # Scale
    scaler = StandardScaler()
    X[train_idx] = scaler.fit_transform(X[train_idx])
    X[val_idx] = scaler.transform(X[val_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    y_test = y[test_idx]
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)} "
          f"(attacks: {(y_test==1).sum()})")

    return df, X, y, train_idx, val_idx, test_idx, scaler


def evaluate_scores(model_name: str, scores: np.ndarray, y_test: np.ndarray,
                     val_normal_scores: np.ndarray | None = None) -> dict:
    """Compute metrics via the canonical compute_metrics (includes f1_val when val scores provided)."""
    return compute_metrics_canonical(
        y_test, scores, model_name, val_normal_scores=val_normal_scores,
    )


def score_model(model, X, indices, n_features=N_FEAT):
    """Score test data with AttentionFusionAE (SUM scores)."""
    model.eval()
    ds = AnomalyDatasetExt(X[indices], np.zeros(len(indices)), n_features)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    all_scores = []
    all_attn = []

    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
            result = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
            all_scores.append(result["total"].cpu().numpy())
            all_attn.append(result["attn_weights"].cpu().numpy())

    return np.concatenate(all_scores), np.concatenate(all_attn)


def score_model_per_modality(model, X, indices, n_features=N_FEAT):
    """Score test data, return per-modality scores + attention."""
    model.eval()
    ds = AnomalyDatasetExt(X[indices], np.zeros(len(indices)), n_features)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    all_total = []
    all_per_mod = {m: [] for m in MODALITY_NAMES}
    all_attn = []
    all_z = []

    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
            result = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
            all_total.append(result["total"].cpu().numpy())
            all_attn.append(result["attn_weights"].cpu().numpy())
            for m in MODALITY_NAMES:
                all_per_mod[m].append(result[m].cpu().numpy())

            z_fused, _, _ = model.encode(x_a, x_l, x_m, x_n)
            all_z.append(z_fused.cpu())

    total = np.concatenate(all_total)
    attn = np.concatenate(all_attn)
    per_mod = {m: np.concatenate(v) for m, v in all_per_mod.items()}
    z_all = torch.cat(all_z, dim=0)

    return total, per_mod, attn, z_all


def load_base_model(device=DEVICE):
    """Load the base AttentionFusionAE from checkpoint."""
    z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = z_max + z_max % 2  # ensure even for n_heads=2
    model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    ).to(device)
    if not hasattr(model, '_modality_thresholds'):
        model.register_buffer('_modality_thresholds', torch.ones(4))

    ckpt_path = os.path.join(SAVE_DIR, "attn_ae_base.pt")
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"Loaded base model: {ckpt_path}")
    return model


# ----------------------------------------
# 1A. Modality Ablation (zero-masking, retrain from scratch)
# ----------------------------------------

def ablation_modality():
    """
    Zero-mask each modality's columns, retrain AttentionFusionAE from scratch,
    evaluate, and compare to the full-modality model.
    """
    print("\n" + "=" * 70)
    print("ABLATION 1A: MODALITY ABLATION (zero-masking)")
    print("=" * 70)

    set_seed()
    df, X, y, train_idx, val_idx, test_idx, scaler = load_data()
    y_test = y[test_idx]

    # Modality column ranges
    modality_ranges = {
        "audit":   (0, N_AUDIT),
        "logs":    (N_AUDIT, N_AUDIT + N_LOGS),
        "metrics": (N_AUDIT + N_LOGS, N_AUDIT + N_LOGS + N_METRICS),
        "network": (N_AUDIT + N_LOGS + N_METRICS, N_AUDIT + N_LOGS + N_METRICS + N_NETWORK),
    }
    print(f"Modality column ranges: {modality_ranges}")

    # Hyperparams same as train_all.py Phase 1a
    N_EPOCHS = 80
    LR = 1e-3
    BATCH_SIZE = 512
    PATIENCE = 12

    results = []

    # Variants: Full, then remove each modality
    variants = [("Full", None)]
    for mod_name in MODALITY_NAMES:
        variants.append((f"-{mod_name.capitalize()}", mod_name))

    for variant_name, mask_modality in variants:
        print(f"\n--- Variant: {variant_name} ---")

        # Deep copy X to apply masking
        X_variant = X.copy()
        if mask_modality is not None:
            col_start, col_end = modality_ranges[mask_modality]
            X_variant[:, col_start:col_end] = 0.0
            print(f"  Zeroed columns [{col_start}:{col_end}] ({mask_modality})")

        # Create model
        set_seed()
        model = AttentionFusionAutoencoder(
            n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
            z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
            d_attn=max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK) +
                   max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK) % 2,
            n_heads=2,
            dropout_p=0.1,
        ).to(DEVICE)

        # Datasets
        train_ds = AnomalyDatasetExt(X_variant[train_idx], y[train_idx], N_FEAT)
        val_ds = AnomalyDatasetExt(X_variant[val_idx], y[val_idx], N_FEAT)
        train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        t0 = time.time()
        for epoch in range(1, N_EPOCHS + 1):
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

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_dl:
                    x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                    recon, _, _ = model(x_a, x_l, x_m, x_n)
                    loss = model.reconstruction_loss(recon, (x_a, x_l, x_m, x_n))
                    val_loss += loss.item()
            val_loss /= len(val_dl)
            scheduler.step()

            if epoch % 20 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}: train={train_loss:.6f}  val={val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch}")
                    break

        elapsed = time.time() - t0
        print(f"  Training time: {elapsed:.1f}s")

        model.load_state_dict(best_state)
        model.to(DEVICE)

        # Evaluate — score val set for val-calibrated F1
        val_scores, _ = score_model(model, X_variant, val_idx)
        scores, attn_weights = score_model(model, X_variant, test_idx)
        metrics = evaluate_scores(variant_name, scores, y_test,
                                  val_normal_scores=val_scores)

        # Mean attention weights
        mean_attn = attn_weights.mean(axis=0)
        metrics["attn_audit"] = float(mean_attn[0])
        metrics["attn_logs"] = float(mean_attn[1])
        metrics["attn_metrics"] = float(mean_attn[2])
        metrics["attn_network"] = float(mean_attn[3])

        results.append(metrics)
        f1v = metrics.get('f1_val', float('nan'))
        print(f"  {variant_name:15s}  PR-AUC={metrics['pr_auc']:.4f}  "
              f"ROC-AUC={metrics['roc_auc']:.4f}  F1opt={metrics['f1_opt']:.4f}  "
              f"F1val={f1v:.4f}  Rec@FPR1%={metrics['rec_fpr1']:.4f}")
        print(f"  Attn weights: audit={mean_attn[0]:.4f}  logs={mean_attn[1]:.4f}  "
              f"metrics={mean_attn[2]:.4f}  network={mean_attn[3]:.4f}")

    # Save results
    results_df = pd.DataFrame(results)
    out_path = os.path.join(SAVE_DIR, "ablation_modality.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Summary
    print("\n--- Modality Ablation Summary ---")
    print(f"{'Variant':15s}  {'PR-AUC':>8s}  {'ROC-AUC':>8s}  {'F1opt':>6s}  {'F1val':>6s}  {'R@FPR1%':>8s}")
    for r in results:
        f1v = r.get('f1_val', float('nan'))
        print(f"{r['model']:15s}  {r['pr_auc']:8.4f}  {r['roc_auc']:8.4f}  "
              f"{r['f1_opt']:6.4f}  {f1v:6.4f}  {r['rec_fpr1']:8.4f}")

    return results_df


# ----------------------------------------
# 1B. Temporal Alpha Sweep
# ----------------------------------------

def ablation_alpha():
    """
    Sweep alpha in [1.0, 0.9, ..., 0.4].
    alpha=1.0 -> pure reconstruction (no prediction loss).
    Load base AttentionFusionAE, deepcopy for each alpha, train temporal model.
    """
    from src.models.temporal_prediction import (
        SequenceAnomalyDataset,
        evaluate_temporal_model,
        train_temporal_model,
    )

    print("\n" + "=" * 70)
    print("ABLATION 1B: TEMPORAL ALPHA SWEEP")
    print("=" * 70)

    set_seed()
    df, X, y, train_idx, val_idx, test_idx, scaler = load_data()
    y_test = y[test_idx]

    # Load base model
    base_model = load_base_model()

    # Build sequence datasets
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df_temporal = pd.read_parquet(data_path)
    namespaces = df_temporal["entity_namespace"].values

    seq_train = SequenceAnomalyDataset(
        X[train_idx], y[train_idx], namespaces[train_idx], N_FEAT,
    )
    seq_val = SequenceAnomalyDataset(
        X[val_idx], y[val_idx], namespaces[val_idx], N_FEAT,
    )
    seq_test = SequenceAnomalyDataset(
        X[test_idx], y[test_idx], namespaces[test_idx], N_FEAT,
    )
    print(f"Sequence pairs: train={len(seq_train)}, val={len(seq_val)}, test={len(seq_test)}")

    alphas = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    results = []

    for alpha in alphas:
        print(f"\n--- alpha={alpha:.1f} ---")
        set_seed()

        model_copy = copy.deepcopy(base_model)

        t0 = time.time()
        temporal_model, history = train_temporal_model(
            base_model=model_copy,
            dataset=seq_train,
            val_dataset=seq_val,
            device=DEVICE,
            n_epochs=50,
            lr=1e-4,
            alpha=alpha,
            patience=10,
            batch_size=128,
        )
        elapsed = time.time() - t0

        # Evaluate — also score val set for val-calibrated F1
        scores_val_seq, _ = evaluate_temporal_model(
            temporal_model, seq_val, device=DEVICE,
        )
        scores_temporal, labels_temporal = evaluate_temporal_model(
            temporal_model, seq_test, device=DEVICE,
        )

        metrics = evaluate_scores(f"alpha={alpha:.1f}", scores_temporal, labels_temporal,
                                  val_normal_scores=scores_val_seq)
        metrics["alpha"] = alpha
        metrics["train_time_s"] = elapsed
        metrics["n_epochs_actual"] = len(history["train_loss"])
        metrics["final_train_loss"] = history["train_loss"][-1]
        metrics["final_val_loss"] = history["val_loss"][-1]
        metrics["final_recon_loss"] = history["recon_loss"][-1]
        metrics["final_pred_loss"] = history["pred_loss"][-1]

        results.append(metrics)
        f1v = metrics.get('f1_val', float('nan'))
        print(f"  alpha={alpha:.1f}  PR-AUC={metrics['pr_auc']:.4f}  "
              f"ROC-AUC={metrics['roc_auc']:.4f}  F1opt={metrics['f1_opt']:.4f}  "
              f"F1val={f1v:.4f}  Rec@FPR1%={metrics['rec_fpr1']:.4f}  ({elapsed:.1f}s)")

    # Save
    results_df = pd.DataFrame(results)
    out_path = os.path.join(SAVE_DIR, "ablation_alpha.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Summary
    print("\n--- Alpha Sweep Summary ---")
    print(f"{'alpha':>6s}  {'PR-AUC':>8s}  {'ROC-AUC':>8s}  {'F1opt':>6s}  {'F1val':>6s}  "
          f"{'R@FPR1%':>8s}  {'recon_loss':>11s}  {'pred_loss':>10s}")
    for r in results:
        f1v = r.get('f1_val', float('nan'))
        print(f"{r['alpha']:6.1f}  {r['pr_auc']:8.4f}  {r['roc_auc']:8.4f}  "
              f"{r['f1_opt']:6.4f}  {f1v:6.4f}  {r['rec_fpr1']:8.4f}  "
              f"{r['final_recon_loss']:11.6f}  {r['final_pred_loss']:10.6f}")

    return results_df


# ----------------------------------------
# 1C. Fusion Method Ablation
# ----------------------------------------

def ablation_fusion():
    """
    Compare fusion strategies:
      - Attention Fusion (existing results from evaluation_summary)
      - Early Fusion AE (existing)
      - Late Fusion SUM (sum unimodal AE reconstruction errors independently)
      - Late Fusion MAX-NORM (max of normalized unimodal errors)
    """
    print("\n" + "=" * 70)
    print("ABLATION 1C: FUSION METHOD ABLATION")
    print("=" * 70)

    set_seed()
    df, X, y, train_idx, val_idx, test_idx, scaler = load_data()
    y_test = y[test_idx]

    results = []

    # --- Collect existing results from evaluation_summary ---
    summary_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        # Extract relevant models
        fusion_models = {
            "Attention Fusion (SUM)": "Attention-MFA (base, sum)",
            "Attention Fusion (MAX-NORM)": "Attention-MFA (base, MAX-NORM)",
            "Early Fusion AE": "Early Fusion AE (base)",
            "USAD (Flat Concat)": "USAD (base)",
        }
        for display_name, csv_name in fusion_models.items():
            row = existing[existing["model"] == csv_name]
            if len(row) > 0:
                r = row.iloc[0]
                results.append({
                    "model": display_name,
                    "pr_auc": r["pr_auc"],
                    "roc_auc": r["roc_auc"],
                    "f1_opt": r["f1_opt"],
                    "p_opt": r.get("p_opt", np.nan),
                    "r_opt": r.get("r_opt", np.nan),
                    "rec_fpr1": r["rec_fpr1"],
                })
                print(f"  Collected: {display_name} -> PR-AUC={r['pr_auc']:.4f}")
    else:
        print(f"  Warning: {summary_path} not found, skipping existing results")

    # --- Late Fusion: sum and max-norm of per-modality scores ---
    # We use the base Attention-MFA model, but score each modality independently
    print("\nComputing Late Fusion variants from base model...")
    model = load_base_model()

    # Score val set for val-calibrated F1
    val_total, val_per_mod, _, _ = score_model_per_modality(
        model, X, val_idx, N_FEAT,
    )
    total_scores, per_mod, attn, z_all = score_model_per_modality(
        model, X, test_idx, N_FEAT,
    )

    # Calibrate thresholds for MAX-NORM on validation normal data
    val_normal_idx = val_idx  # val is already pure normal
    val_ds = AnomalyDatasetExt(X[val_normal_idx], np.zeros(len(val_normal_idx)), N_FEAT)
    val_dl = DataLoader(val_ds, batch_size=1024, shuffle=False)
    model.calibrate_thresholds(val_dl, device=DEVICE, percentile=95.0)

    # Late Fusion SUM: just sum per-modality scores (same as total_scores)
    late_sum = per_mod["audit"] + per_mod["logs"] + per_mod["metrics"] + per_mod["network"]
    val_late_sum = val_per_mod["audit"] + val_per_mod["logs"] + val_per_mod["metrics"] + val_per_mod["network"]
    metrics_late_sum = evaluate_scores("Late Fusion SUM", late_sum, y_test,
                                       val_normal_scores=val_late_sum)
    results.append(metrics_late_sum)
    print(f"  Late Fusion SUM:      PR-AUC={metrics_late_sum['pr_auc']:.4f}  "
          f"F1opt={metrics_late_sum['f1_opt']:.4f}  F1val={metrics_late_sum.get('f1_val', float('nan')):.4f}")

    # Late Fusion MAX-NORM: normalize each modality by its threshold, take max
    thresholds = model._modality_thresholds.cpu().numpy()
    print(f"  Modality thresholds: {dict(zip(MODALITY_NAMES, thresholds))}")

    norm_scores = np.stack([
        per_mod[m] / max(thresholds[i], 1e-8)
        for i, m in enumerate(MODALITY_NAMES)
    ], axis=1)  # (N, 4)
    late_maxnorm = norm_scores.max(axis=1)

    val_norm_scores = np.stack([
        val_per_mod[m] / max(thresholds[i], 1e-8)
        for i, m in enumerate(MODALITY_NAMES)
    ], axis=1)
    val_late_maxnorm = val_norm_scores.max(axis=1)

    metrics_late_maxnorm = evaluate_scores("Late Fusion MAX-NORM", late_maxnorm, y_test,
                                            val_normal_scores=val_late_maxnorm)
    results.append(metrics_late_maxnorm)
    print(f"  Late Fusion MAX-NORM: PR-AUC={metrics_late_maxnorm['pr_auc']:.4f}  "
          f"F1opt={metrics_late_maxnorm['f1_opt']:.4f}  F1val={metrics_late_maxnorm.get('f1_val', float('nan')):.4f}")

    # Save
    results_df = pd.DataFrame(results)
    out_path = os.path.join(SAVE_DIR, "ablation_fusion.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Summary
    print("\n--- Fusion Method Ablation Summary ---")
    print(f"{'Method':30s}  {'PR-AUC':>8s}  {'ROC-AUC':>8s}  {'F1opt':>6s}  {'F1val':>6s}  {'R@FPR1%':>8s}")
    for r in results:
        f1v = r.get('f1_val', float('nan'))
        print(f"{r['model']:30s}  {r['pr_auc']:8.4f}  {r['roc_auc']:8.4f}  "
              f"{r['f1_opt']:6.4f}  {f1v:6.4f}  {r['rec_fpr1']:8.4f}")

    return results_df


# ----------------------------------------
# 1D. Scoring Method Ablation
# ----------------------------------------

def ablation_scoring():
    """
    Compare scoring methods on the same trained model (no retraining).
    Methods: SUM, MAX-NORM, Mahalanobis, Composite (multiple alphas).
    """
    print("\n" + "=" * 70)
    print("ABLATION 1D: SCORING METHOD ABLATION")
    print("=" * 70)

    set_seed()
    df, X, y, train_idx, val_idx, test_idx, scaler = load_data()
    y_test = y[test_idx]

    # Load model
    model = load_base_model()

    # Get all scores and latent vectors (val + test)
    val_total, val_per_mod, _, val_z = score_model_per_modality(
        model, X, val_idx, N_FEAT,
    )
    total_scores, per_mod, attn, z_all = score_model_per_modality(
        model, X, test_idx, N_FEAT,
    )

    # Calibrate thresholds for MAX-NORM
    val_ds = AnomalyDatasetExt(X[val_idx], np.zeros(len(val_idx)), N_FEAT)
    val_dl = DataLoader(val_ds, batch_size=1024, shuffle=False)
    model.calibrate_thresholds(val_dl, device=DEVICE, percentile=95.0)

    results = []

    # --- SUM scoring ---
    scores_sum = total_scores
    metrics_sum = evaluate_scores("SUM", scores_sum, y_test,
                                  val_normal_scores=val_total)
    results.append(metrics_sum)
    print(f"  SUM:         PR-AUC={metrics_sum['pr_auc']:.4f}  F1opt={metrics_sum['f1_opt']:.4f}  "
          f"F1val={metrics_sum.get('f1_val', float('nan')):.4f}  Rec@FPR1%={metrics_sum['rec_fpr1']:.4f}")

    # --- MAX-NORM scoring ---
    thresholds = model._modality_thresholds.cpu().numpy()
    norm_matrix = np.stack([
        per_mod[m] / max(thresholds[i], 1e-8)
        for i, m in enumerate(MODALITY_NAMES)
    ], axis=1)
    scores_maxnorm = norm_matrix.max(axis=1)

    val_norm_matrix = np.stack([
        val_per_mod[m] / max(thresholds[i], 1e-8)
        for i, m in enumerate(MODALITY_NAMES)
    ], axis=1)
    val_maxnorm = val_norm_matrix.max(axis=1)

    metrics_maxnorm = evaluate_scores("MAX-NORM", scores_maxnorm, y_test,
                                       val_normal_scores=val_maxnorm)
    results.append(metrics_maxnorm)
    print(f"  MAX-NORM:    PR-AUC={metrics_maxnorm['pr_auc']:.4f}  F1opt={metrics_maxnorm['f1_opt']:.4f}  "
          f"F1val={metrics_maxnorm.get('f1_val', float('nan')):.4f}  Rec@FPR1%={metrics_maxnorm['rec_fpr1']:.4f}")

    # --- Mahalanobis scoring ---
    # Compute normal statistics from validation set
    centroid_cov_path = os.path.join(SAVE_DIR, "deepsad_stats.pt")
    if os.path.exists(centroid_cov_path):
        stats = torch.load(centroid_cov_path, map_location="cpu", weights_only=True)
        centroid = stats["centroid"]
        cov_inv = stats["cov_inv"]
        print(f"  Loaded centroid/cov_inv from {centroid_cov_path}")
    else:
        print("  Computing normal centroid/cov_inv from validation data...")
        centroid, cov_inv = compute_normal_statistics(model, val_dl, device=DEVICE)

    scores_mahal = mahalanobis_score(z_all, centroid, cov_inv).numpy()
    val_mahal = mahalanobis_score(val_z, centroid, cov_inv).numpy()
    metrics_mahal = evaluate_scores("Mahalanobis", scores_mahal, y_test,
                                     val_normal_scores=val_mahal)
    results.append(metrics_mahal)
    print(f"  Mahalanobis: PR-AUC={metrics_mahal['pr_auc']:.4f}  F1opt={metrics_mahal['f1_opt']:.4f}  "
          f"F1val={metrics_mahal.get('f1_val', float('nan')):.4f}  Rec@FPR1%={metrics_mahal['rec_fpr1']:.4f}")

    # --- Composite scoring (alpha * MAX-NORM_norm + (1-alpha) * Mahal_norm) ---
    mn_norm = scores_maxnorm / (scores_maxnorm.max() + 1e-8)
    mh_norm = scores_mahal / (scores_mahal.max() + 1e-8)
    val_mn_norm = val_maxnorm / (scores_maxnorm.max() + 1e-8)
    val_mh_norm = val_mahal / (scores_mahal.max() + 1e-8)

    composite_alphas = [0.5, 0.6, 0.7, 0.8, 0.9]
    for ca in composite_alphas:
        scores_comp = ca * mn_norm + (1 - ca) * mh_norm
        val_comp = ca * val_mn_norm + (1 - ca) * val_mh_norm
        name = f"Composite a={ca:.1f}"
        metrics_comp = evaluate_scores(name, scores_comp, y_test,
                                       val_normal_scores=val_comp)
        results.append(metrics_comp)
        print(f"  {name:15s} PR-AUC={metrics_comp['pr_auc']:.4f}  "
              f"F1opt={metrics_comp['f1_opt']:.4f}  F1val={metrics_comp.get('f1_val', float('nan')):.4f}  "
              f"Rec@FPR1%={metrics_comp['rec_fpr1']:.4f}")

    # Save
    results_df = pd.DataFrame(results)
    out_path = os.path.join(SAVE_DIR, "ablation_scoring.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Summary
    print("\n--- Scoring Method Ablation Summary ---")
    print(f"{'Method':20s}  {'PR-AUC':>8s}  {'ROC-AUC':>8s}  {'F1opt':>6s}  {'F1val':>6s}  {'R@FPR1%':>8s}")
    for r in results:
        f1v = r.get('f1_val', float('nan'))
        print(f"{r['model']:20s}  {r['pr_auc']:8.4f}  {r['roc_auc']:8.4f}  "
              f"{r['f1_opt']:6.4f}  {f1v:6.4f}  {r['rec_fpr1']:8.4f}")

    return results_df


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ablation studies for thesis")
    parser.add_argument("--all", action="store_true", help="Run all ablation studies")
    parser.add_argument("--modality", action="store_true", help="1A: Modality ablation")
    parser.add_argument("--alpha", action="store_true", help="1B: Temporal alpha sweep")
    parser.add_argument("--fusion", action="store_true", help="1C: Fusion method ablation")
    parser.add_argument("--scoring", action="store_true", help="1D: Scoring method ablation")
    args = parser.parse_args()

    # Default: run all if nothing specified
    run_all = args.all or not any([args.modality, args.alpha, args.fusion, args.scoring])

    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"Device: {DEVICE}")
    print(f"Save dir: {SAVE_DIR}")

    if run_all or args.modality:
        ablation_modality()

    if run_all or args.alpha:
        ablation_alpha()

    if run_all or args.fusion:
        ablation_fusion()

    if run_all or args.scoring:
        ablation_scoring()

    print("\n" + "=" * 70)
    print("All ablation studies complete.")
    print("=" * 70)
    print("Output files:")
    for fname in ["ablation_modality.csv", "ablation_alpha.csv",
                   "ablation_fusion.csv", "ablation_scoring.csv"]:
        fpath = os.path.join(SAVE_DIR, fname)
        if os.path.exists(fpath):
            print(f"  -> {fpath}")


if __name__ == "__main__":
    main()
