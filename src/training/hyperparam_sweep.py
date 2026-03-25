"""
hyperparam_sweep.py -- Hyperparameter sweep experiments
===============================================================

Three experiments for the thesis:
  2A. DeepSAD grid search: lambda_margin x n_epochs (9 combos)
  2B. Attention architecture grid: n_heads x d_attn (9 combos)
  2C. USAD alpha/beta sweep: 3 inference-time combos

Usage:
    python models/hyperparam_sweep.py             # run all
    python models/hyperparam_sweep.py --exp 2a    # DeepSAD only
    python models/hyperparam_sweep.py --exp 2b    # Attention arch only
    python models/hyperparam_sweep.py --exp 2c    # USAD only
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
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
from src.training.semi_supervised import compute_normal_statistics, fine_tune_deepsad
from src.models.usad import USAD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP = 10.0
SEED = 42
N_FEAT = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
Z_FEAT = (Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)


def set_seed(seed: int = SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------
# Data loading (mirrors train_all.py)
# ----------------------------------------

def load_data():
    """Load dataset, split, scale -- same logic as train_all.load_data(base)."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")

    feature_cols = ALL_FEATURES
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # Split: 70/15/15 on normal; ALL attacks to test (unsupervised mode)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]

    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)

    train_normal_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    train_idx = train_normal_idx
    test_idx = np.concatenate([test_normal_idx, attack_idx])

    # Scale
    scaler = StandardScaler()
    X[train_idx] = scaler.fit_transform(X[train_idx])
    X[val_idx] = scaler.transform(X[val_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    print(f"  Train: {len(train_idx)} (attacks: {(y[train_idx]==1).sum()}) | "
          f"Val: {len(val_idx)} | Test: {len(test_idx)} "
          f"(attacks: {(y[test_idx]==1).sum()})")

    return X, y, train_idx, train_normal_idx, val_idx, test_idx


# ----------------------------------------
# Evaluation helper
# ----------------------------------------

def evaluate_scores(scores: np.ndarray, y_true: np.ndarray) -> dict:
    """Compute PR-AUC, ROC-AUC, F1-optimal, Recall@FPR=1%."""
    precision, recall, thresholds_pr = precision_recall_curve(y_true, scores)
    pr_auc = auc(recall, precision)
    roc_auc_val = roc_auc_score(y_true, scores)

    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_thr = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else thresholds_pr[-1]
    preds_opt = (scores >= best_thr).astype(int)
    f1_opt = f1_score(y_true, preds_opt)
    p_opt = precision_score(y_true, preds_opt, zero_division=0)
    r_opt = recall_score(y_true, preds_opt, zero_division=0)

    normal_scores = scores[y_true == 0]
    attack_scores = scores[y_true == 1]
    thr_fpr1 = np.percentile(normal_scores, 99)
    rec_fpr1 = float((attack_scores >= thr_fpr1).mean())

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc_val,
        "f1_opt": f1_opt,
        "p_opt": p_opt,
        "r_opt": r_opt,
        "rec_fpr1": rec_fpr1,
    }


def score_attn_ae_maxnorm(model, X, indices, n_features, device):
    """Score with MAX-NORM (requires calibrated thresholds)."""
    model.eval()
    ds = AnomalyDatasetExt(X[indices], np.zeros(len(indices)), n_features)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    all_scores = []

    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(device) for b in batch]
            result = model.anomaly_score_adaptive(
                x_a, x_l, x_m, x_n, per_modality=True,
            )
            all_scores.append(result["max_norm"].cpu().numpy())

    return np.concatenate(all_scores)


def score_attn_ae_sum(model, X, indices, n_features, device):
    """Score with SUM (no calibration needed)."""
    model.eval()
    ds = AnomalyDatasetExt(X[indices], np.zeros(len(indices)), n_features)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)
    all_scores = []

    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(device) for b in batch]
            result = model.anomaly_score(
                x_a, x_l, x_m, x_n, per_modality=True,
            )
            all_scores.append(result["total"].cpu().numpy())

    return np.concatenate(all_scores)


# ----------------------------------------
# 2A. DeepSAD Grid Search
# ----------------------------------------

def sweep_deepsad(X, y, train_idx, train_normal_idx, val_idx, test_idx):
    """
    Grid: lambda_margin x n_epochs (9 combinations).
    Loads pre-trained attn_ae_base.pt, deepcopy per combo,
    fine-tunes with DeepSAD, scores with MAX-NORM.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2A: DeepSAD Grid Search")
    print("=" * 70)

    base_path = os.path.join(SAVE_DIR, "attn_ae_base.pt")
    if not os.path.exists(base_path):
        print(f"ERROR: {base_path} not found. Train base model first.")
        return

    # Load base model
    z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = z_max + z_max % 2  # ensure even for n_heads=2
    base_model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    ).to(DEVICE)
    if not hasattr(base_model, "_modality_thresholds"):
        base_model.register_buffer("_modality_thresholds", torch.ones(4))
    state = torch.load(base_path, map_location=DEVICE, weights_only=True)
    base_model.load_state_dict(state, strict=False)
    print(f"Loaded base model: {base_path}")

    # Build dataloaders
    # Val-normal for calibration + centroid computation
    val_normal_ds = AnomalyDatasetExt(X[val_idx], y[val_idx], N_FEAT)
    val_normal_dl = DataLoader(val_normal_ds, batch_size=1024, shuffle=False)

    # Fine-tuning dataloader (train with labels: normal + attack)
    ft_ds = AnomalyDatasetExt(X[train_idx], y[train_idx], N_FEAT)
    ft_dl = DataLoader(ft_ds, batch_size=512, shuffle=True)

    # Compute centroid and cov_inv from normal training latents
    train_normal_ds = AnomalyDatasetExt(
        X[train_normal_idx], np.zeros(len(train_normal_idx), dtype=np.int64), N_FEAT,
    )
    train_normal_dl = DataLoader(train_normal_ds, batch_size=1024, shuffle=False)

    print("Computing normal centroid from training normals...")
    centroid, cov_inv = compute_normal_statistics(base_model, train_normal_dl, DEVICE)

    # Grid
    lambdas = [0.01, 0.05, 0.1]
    epochs_list = [10, 25, 50]
    y_test = y[test_idx]

    results = []
    total_combos = len(lambdas) * len(epochs_list)
    combo_num = 0

    for lam in lambdas:
        for n_ep in epochs_list:
            combo_num += 1
            tag = f"lambda={lam}, epochs={n_ep}"
            print(f"\n--- [{combo_num}/{total_combos}] {tag} ---")
            t0 = time.time()

            # Deep copy model
            model = copy.deepcopy(base_model)
            model.to(DEVICE)

            # Fine-tune
            history = fine_tune_deepsad(
                model, ft_dl, centroid,
                device=DEVICE,
                n_epochs=n_ep,
                lambda_margin=lam,
                freeze_encoders=True,
            )

            # Calibrate thresholds on val normal
            model.calibrate_thresholds(val_normal_dl, device=DEVICE, percentile=95.0)

            # Score with MAX-NORM
            scores = score_attn_ae_maxnorm(model, X, test_idx, N_FEAT, DEVICE)
            metrics = evaluate_scores(scores, y_test)

            elapsed = time.time() - t0
            metrics["lambda_margin"] = lam
            metrics["n_epochs"] = n_ep
            metrics["time_sec"] = round(elapsed, 1)
            metrics["final_total_loss"] = history["total_loss"][-1]
            metrics["final_recon_loss"] = history["recon_loss"][-1]
            metrics["final_margin_loss"] = history["margin_loss"][-1]
            results.append(metrics)

            print(f"  -> PR-AUC={metrics['pr_auc']:.4f}  F1={metrics['f1_opt']:.4f}  "
                  f"R@FPR1%={metrics['rec_fpr1']:.4f}  ({elapsed:.1f}s)")

            # Free memory
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Save
    df_res = pd.DataFrame(results)
    csv_path = os.path.join(SAVE_DIR, "hyperparam_deepsad.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Summary
    print("\n--- DeepSAD Grid Search Summary ---")
    cols = ["lambda_margin", "n_epochs", "pr_auc", "roc_auc", "f1_opt", "rec_fpr1", "time_sec"]
    print(df_res[cols].to_string(index=False))

    best = df_res.loc[df_res["pr_auc"].idxmax()]
    print(f"\nBest: lambda={best['lambda_margin']}, epochs={int(best['n_epochs'])} "
          f"-> PR-AUC={best['pr_auc']:.4f}")


# ----------------------------------------
# 2B. Attention Architecture Grid
# ----------------------------------------

def sweep_attention_arch(X, y, train_idx, train_normal_idx, val_idx, test_idx):
    """
    Grid: n_heads x d_attn (9 combinations).
    Full training from scratch for each architectural variant.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2B: Attention Architecture Grid Search")
    print("=" * 70)

    heads_list = [1, 2, 4]
    d_attn_list = [16, 32, 64]
    y_test = y[test_idx]

    # Dataloaders
    train_ds = AnomalyDatasetExt(X[train_idx], y[train_idx], N_FEAT)
    val_ds = AnomalyDatasetExt(X[val_idx], y[val_idx], N_FEAT)
    train_dl = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=512, shuffle=False)

    # Val-normal for calibration
    val_normal_ds = AnomalyDatasetExt(X[val_idx], y[val_idx], N_FEAT)
    val_normal_dl = DataLoader(val_normal_ds, batch_size=1024, shuffle=False)

    n_epochs = 80
    lr = 1e-3
    patience = 12

    results = []
    total_combos = len(heads_list) * len(d_attn_list)
    combo_num = 0

    for n_heads in heads_list:
        for d_attn in d_attn_list:
            # d_attn must be divisible by n_heads
            if d_attn % n_heads != 0:
                print(f"\nSkipping n_heads={n_heads}, d_attn={d_attn}: "
                      f"d_attn not divisible by n_heads")
                continue

            combo_num += 1
            tag = f"n_heads={n_heads}, d_attn={d_attn}"
            print(f"\n--- [{combo_num}/{total_combos}] {tag} ---")
            t0 = time.time()

            set_seed()

            model = AttentionFusionAutoencoder(
                n_audit=N_AUDIT, n_logs=N_LOGS,
                n_metrics=N_METRICS, n_network=N_NETWORK,
                z_audit=Z_AUDIT, z_logs=Z_LOGS,
                z_metrics=Z_METRICS, z_network=Z_NETWORK,
                d_attn=d_attn,
                n_heads=n_heads,
                dropout_p=0.1,
            ).to(DEVICE)

            n_params = model.count_parameters()
            print(f"  Parameters: {n_params:,}")

            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

            best_val_loss = float("inf")
            patience_counter = 0
            best_state = None
            actual_epochs = 0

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

                scheduler.step()
                actual_epochs = epoch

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

            # Restore best
            model.load_state_dict(best_state)
            model.to(DEVICE)

            # Calibrate MAX-NORM
            model.calibrate_thresholds(val_normal_dl, device=DEVICE, percentile=95.0)

            # Score
            scores = score_attn_ae_maxnorm(model, X, test_idx, N_FEAT, DEVICE)
            metrics = evaluate_scores(scores, y_test)

            elapsed = time.time() - t0
            metrics["n_heads"] = n_heads
            metrics["d_attn"] = d_attn
            metrics["n_params"] = n_params
            metrics["best_val_loss"] = best_val_loss
            metrics["actual_epochs"] = actual_epochs
            metrics["time_sec"] = round(elapsed, 1)
            results.append(metrics)

            print(f"  -> PR-AUC={metrics['pr_auc']:.4f}  F1={metrics['f1_opt']:.4f}  "
                  f"R@FPR1%={metrics['rec_fpr1']:.4f}  params={n_params:,}  ({elapsed:.1f}s)")

            # Free memory
            del model, best_state
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Save
    df_res = pd.DataFrame(results)
    csv_path = os.path.join(SAVE_DIR, "hyperparam_attention.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Summary
    print("\n--- Attention Architecture Grid Summary ---")
    cols = ["n_heads", "d_attn", "n_params", "pr_auc", "roc_auc", "f1_opt",
            "rec_fpr1", "best_val_loss", "actual_epochs", "time_sec"]
    print(df_res[cols].to_string(index=False))

    best = df_res.loc[df_res["pr_auc"].idxmax()]
    print(f"\nBest: n_heads={int(best['n_heads'])}, d_attn={int(best['d_attn'])} "
          f"-> PR-AUC={best['pr_auc']:.4f}  params={int(best['n_params']):,}")


# ----------------------------------------
# 2C. USAD Alpha/Beta Sweep
# ----------------------------------------

def sweep_usad(X, y, train_idx, train_normal_idx, val_idx, test_idx):
    """
    Sweep: (alpha, beta) at inference time (no re-training).
    Loads pre-trained usad_base.pt.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2C: USAD Alpha/Beta Sweep")
    print("=" * 70)

    usad_path = os.path.join(SAVE_DIR, "usad_base.pt")
    if not os.path.exists(usad_path):
        print(f"ERROR: {usad_path} not found. Train USAD model first.")
        return

    input_dim = sum(N_FEAT)
    model = USAD(input_dim=input_dim).to(DEVICE)
    state = torch.load(usad_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded USAD model: {usad_path}  (input_dim={input_dim})")

    ab_combos = [(0.3, 0.7), (0.5, 0.5), (0.7, 0.3)]
    y_test = y[test_idx]

    # Prepare test tensor
    X_test = torch.tensor(X[test_idx], dtype=torch.float32)
    test_dl = DataLoader(X_test, batch_size=1024, shuffle=False)

    results = []

    for alpha, beta in ab_combos:
        tag = f"alpha={alpha}, beta={beta}"
        print(f"\n--- {tag} ---")
        t0 = time.time()

        all_scores = []
        with torch.no_grad():
            for batch in test_dl:
                s = model.anomaly_score(batch.to(DEVICE), alpha=alpha, beta=beta)
                all_scores.append(s.cpu().numpy())
        scores = np.concatenate(all_scores)

        metrics = evaluate_scores(scores, y_test)
        elapsed = time.time() - t0

        metrics["alpha"] = alpha
        metrics["beta"] = beta
        metrics["time_sec"] = round(elapsed, 3)
        results.append(metrics)

        print(f"  -> PR-AUC={metrics['pr_auc']:.4f}  F1={metrics['f1_opt']:.4f}  "
              f"R@FPR1%={metrics['rec_fpr1']:.4f}  ({elapsed:.3f}s)")

    # Save
    df_res = pd.DataFrame(results)
    csv_path = os.path.join(SAVE_DIR, "hyperparam_usad.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Summary
    print("\n--- USAD Alpha/Beta Sweep Summary ---")
    cols = ["alpha", "beta", "pr_auc", "roc_auc", "f1_opt", "rec_fpr1", "time_sec"]
    print(df_res[cols].to_string(index=False))

    best = df_res.loc[df_res["pr_auc"].idxmax()]
    print(f"\nBest: alpha={best['alpha']}, beta={best['beta']} "
          f"-> PR-AUC={best['pr_auc']:.4f}")


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter sweep experiments for thesis",
    )
    parser.add_argument(
        "--exp", type=str, default="all",
        choices=["all", "2a", "2b", "2c"],
        help="Which experiment to run (default: all)",
    )
    args = parser.parse_args()

    set_seed()
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 70)
    print("HYPERPARAMETER SWEEP")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    t_total = time.time()

    # Load data once
    X, y, train_idx, train_normal_idx, val_idx, test_idx = load_data()

    if args.exp in ("all", "2a"):
        t0 = time.time()
        sweep_deepsad(X, y, train_idx, train_normal_idx, val_idx, test_idx)
        print(f"\n[2A] Total time: {time.time() - t0:.1f}s")

    if args.exp in ("all", "2b"):
        t0 = time.time()
        sweep_attention_arch(X, y, train_idx, train_normal_idx, val_idx, test_idx)
        print(f"\n[2B] Total time: {time.time() - t0:.1f}s")

    if args.exp in ("all", "2c"):
        t0 = time.time()
        sweep_usad(X, y, train_idx, train_normal_idx, val_idx, test_idx)
        print(f"\n[2C] Total time: {time.time() - t0:.1f}s")

    print(f"\n{'=' * 70}")
    print(f"All done. Total wall time: {time.time() - t_total:.1f}s")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
