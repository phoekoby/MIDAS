"""
evaluate_v3.py -- Evaluation for Thesis
=============================================================

Evaluates trained models with metrics required for the thesis:
  - PR-AUC, ROC-AUC, F1-optimal (per model)
  - Per-scenario recall (per attack type)
  - Recall@Precision>=90%
  - MTTD (Mean Time To Detect)
  - FP/day estimation
  - Bootstrap confidence intervals (95% CI)
  - Attention weight visualization data

Usage:
    python models/evaluate_v3.py
"""

from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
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
from src.evaluation.metrics_utils import bootstrap_ci as _bootstrap_ci
from src.evaluation.metrics_utils import compute_metrics, pr_auc_fn
from src.training.semi_supervised import mahalanobis_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP = 10.0
N_FEAT = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)


from src.evaluation.metrics_utils import compute_fp_per_day, compute_mttd, per_scenario_recall

# Re-export bootstrap_ci under expected name for local usage
bootstrap_ci = _bootstrap_ci


# Model Loading & Scoring

def load_and_score(model_path, X, indices, n_features, device, use_adaptive=False):
    """Load model and compute scores."""
    n_a, n_l, n_m, n_n = n_features
    z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = z_max + z_max % 2  # ensure even for n_heads=2 (matches train_all.py)
    model = AttentionFusionAutoencoder(
        n_audit=n_a, n_logs=n_l, n_metrics=n_m, n_network=n_n,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    ).to(device)
    # Register buffer for calibrated thresholds (may or may not be in state dict)
    if not hasattr(model, '_modality_thresholds'):
        model.register_buffer('_modality_thresholds', torch.ones(4))
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()

    ds = AnomalyDatasetExt(X[indices], np.zeros(len(indices)), n_features)
    dl = DataLoader(ds, batch_size=1024, shuffle=False)

    all_scores = []
    all_max_norm = []
    all_attn = []
    all_z = []

    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(device) for b in batch]

            if use_adaptive and hasattr(model, '_modality_thresholds'):
                result = model.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                all_scores.append(result["total"].cpu().numpy())
                all_max_norm.append(result["max_norm"].cpu().numpy())
                all_attn.append(result["attn_weights"].cpu().numpy())
            else:
                result = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
                all_scores.append(result["total"].cpu().numpy())
                all_attn.append(result["attn_weights"].cpu().numpy())

            z_fused, _, _ = model.encode(x_a, x_l, x_m, x_n)
            all_z.append(z_fused.cpu())

    scores = np.concatenate(all_scores)
    attn = np.concatenate(all_attn)
    z_all = torch.cat(all_z, dim=0)
    max_norm = np.concatenate(all_max_norm) if all_max_norm else None

    return model, scores, max_norm, attn, z_all


# Main Evaluation

def main():
    from src.data_utils import load_base

    print("=" * 70)
    print("COMPREHENSIVE EVALUATION v3  (from pre-computed scores)")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Load dataset (for scenario info and MTTD) using saved test_idx
    # ------------------------------------------------------------------
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")
    y = df["label"].values.astype(np.int64)
    scenarios = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")

    # Use saved test_idx from train_all.py (ensures exact same split)
    test_idx_path = os.path.join(SAVE_DIR, "test_idx.npy")
    if os.path.exists(test_idx_path):
        test_idx = np.load(test_idx_path)
        print(f"  Loaded test_idx.npy: {len(test_idx)} indices")
    else:
        # Fallback: reproduce split manually (attack_in_train=False)
        SEED = 42
        normal_idx = np.where(y == 0)[0]
        attack_idx = np.where(y == 1)[0]
        n_normal = len(normal_idx)
        n_train = int(n_normal * 0.70)
        n_val = int(n_normal * 0.15)
        test_normal_idx = normal_idx[n_train + n_val:]
        np.random.seed(SEED)
        perm_attack = np.random.permutation(attack_idx)
        test_idx = np.concatenate([test_normal_idx, perm_attack])
        print(f"  Computed test_idx (fallback): {len(test_idx)} indices")

    y_test_from_split = y[test_idx]
    scenarios_test = scenarios[test_idx]
    print(f"Test set: {len(test_idx)} ({(y_test_from_split == 1).sum()} attacks)")

    # ------------------------------------------------------------------
    # 2. Model definitions
    # ------------------------------------------------------------------
    # (name, test_scores_file, labels_file, val_scores_file)
    WINDOW_MODELS = [
        ("Attention-MFA (SUM)",      "scores_attn_base_test.npy",          "y_test.npy",   "scores_attn_base_val.npy"),
        ("Attention-MFA (MAX-NORM)", "scores_attn_maxnorm_test.npy",       "y_test.npy",   "scores_attn_maxnorm_val.npy"),
        ("DeepSAD (MAX-NORM)",       "scores_deepsad_maxnorm_test.npy",    "y_test.npy",   "scores_deepsad_maxnorm_val.npy"),
        ("DeepSAD (Weighted)",       "scores_deepsad_weighted_test.npy",   "y_test.npy",   "scores_deepsad_weighted_val.npy"),
        ("USAD",                     "scores_usad_base_test.npy",          "y_test.npy",   "scores_usad_base_val.npy"),
        ("Early Fusion AE",         "scores_early_fusion_test.npy",        "y_test.npy",   "scores_early_fusion_val.npy"),
        ("AnomalyTransformer",      "scores_anomaly_transformer_test.npy", "y_test.npy",   "scores_anomaly_transformer_val.npy"),
    ]

    TEMPORAL_MODELS = [
        ("Temporal Prediction",       "scores_temporal_test.npy",  "y_test_temporal.npy",  "scores_temporal_val.npy"),
        ("Multi-Step Temporal (h=3)", "scores_multistep_test.npy", "y_test_multistep.npy", "scores_multistep_val.npy"),
        ("TMFA",                      "scores_tmfa_test.npy",      "y_test_tmfa.npy",      "scores_tmfa_val.npy"),
    ]

    all_results = []

    # ------------------------------------------------------------------
    # 3. Helper: evaluate one model from .npy files
    # ------------------------------------------------------------------
    def _evaluate_model(
        model_name: str,
        scores: np.ndarray,
        y_true: np.ndarray,
        scenario_labels: np.ndarray | None,
        do_mttd: bool = False,
        val_normal_scores: np.ndarray | None = None,
    ) -> dict | None:
        """Evaluate a single model and print results. Returns metrics dict."""
        metrics = compute_metrics(y_true, scores, model_name, val_normal_scores=val_normal_scores)
        all_results.append(metrics)

        f1_val_str = f"  F1val={metrics['f1_val']:.4f}" if "f1_val" in metrics else ""
        print(f"  PR-AUC={metrics['pr_auc']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}  "
              f"F1={metrics['f1_opt']:.4f}{f1_val_str}  P={metrics['p_opt']:.4f}  R={metrics['r_opt']:.4f}  "
              f"R@P90={metrics['recall_at_p90']:.4f}  R@FPR1%={metrics['rec_fpr1']:.4f}")

        thr = metrics["thr_f1opt"]

        # Per-scenario recall (only if scenario labels available)
        if scenario_labels is not None:
            print(f"\n  Per-scenario recall (threshold={thr:.4f}):")
            per_sc = per_scenario_recall(y_true, scores, scenario_labels, thr)
            for sc, info in sorted(per_sc.items()):
                flag = " !!!" if info["recall"] < 0.70 else ""
                print(f"    {sc:25s}: {info['n_detected']:3d}/{info['n_total']:3d} "
                      f"= {info['recall']:.1%}{flag}")

        # FP/day
        fp_day = compute_fp_per_day(y_true, scores, thr)
        print(f"\n  FP/day estimate: {fp_day:.1f}")

        # MTTD (only for window models where we have df + test_idx)
        if do_mttd:
            mttd = compute_mttd(df, scores, thr, test_idx)
            if mttd:
                print("\n  MTTD (Mean Time To Detect):")
                for sc, info in sorted(mttd.items()):
                    print(f"    {sc:25s}: mean={info['mean_minutes']:.1f}min "
                          f"median={info['median_minutes']:.1f}min "
                          f"({info['n_runs_detected']}/{info['n_runs_total']} runs)")

        # Bootstrap CI
        print("\n  Bootstrap 95% CI (1000 resamples):")
        mean_pr, lo_pr, hi_pr = bootstrap_ci(y_true, scores, pr_auc_fn, n_bootstrap=1000)
        print(f"    PR-AUC: {mean_pr:.4f} [{lo_pr:.4f}, {hi_pr:.4f}]")
        mean_roc, lo_roc, hi_roc = bootstrap_ci(y_true, scores, roc_auc_score, n_bootstrap=1000)
        print(f"    ROC-AUC: {mean_roc:.4f} [{lo_roc:.4f}, {hi_roc:.4f}]")

        return metrics

    # ------------------------------------------------------------------
    # 4. Evaluate window-level models
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("WINDOW-LEVEL MODELS")
    print(f"{'='*70}")

    for model_name, score_file, label_file, val_file in WINDOW_MODELS:
        score_path = os.path.join(SAVE_DIR, score_file)
        label_path = os.path.join(SAVE_DIR, label_file)
        val_path = os.path.join(SAVE_DIR, val_file)

        if not os.path.exists(score_path):
            print(f"\n  [SKIP] {model_name}: {score_file} not found")
            continue

        print(f"\n{'-'*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'-'*60}")

        scores = np.load(score_path)

        # Use saved labels if available, otherwise derive from split
        if os.path.exists(label_path):
            y_true = np.load(label_path)
        else:
            print(f"  [WARN] {label_file} not found, using labels from split")
            y_true = y_test_from_split

        if len(scores) != len(y_true):
            print(f"  [SKIP] Length mismatch: scores={len(scores)}, labels={len(y_true)}")
            continue

        # Load val scores for val-calibrated threshold
        val_normal_scores = np.load(val_path) if os.path.exists(val_path) else None

        # Scenario labels: align with y_true length
        sc_labels = scenarios_test if len(scenarios_test) == len(y_true) else None

        _evaluate_model(model_name, scores, y_true, sc_labels, do_mttd=True,
                        val_normal_scores=val_normal_scores)

    # ------------------------------------------------------------------
    # 5. Attention weight analysis (if available)
    # ------------------------------------------------------------------
    attn_path = os.path.join(SAVE_DIR, "attn_weights_base_test.npy")
    if os.path.exists(attn_path):
        attn_weights = np.load(attn_path)
        y_attn = np.load(os.path.join(SAVE_DIR, "y_test.npy")) if os.path.exists(
            os.path.join(SAVE_DIR, "y_test.npy")) else y_test_from_split

        if len(attn_weights) == len(scenarios_test):
            print(f"\n{'-'*60}")
            print("Attention Weight Analysis (base model)")
            print(f"{'-'*60}")
            print(f"  {'scenario':25s}  {'audit':>7s}  {'logs':>7s}  {'metrics':>7s}  {'network':>7s}")
            for sc in sorted(set(scenarios_test) - {""}):
                mask = scenarios_test == sc
                if mask.sum() == 0:
                    continue
                w = attn_weights[mask].mean(axis=0)
                print(f"  {sc:25s}  {w[0]:.4f}   {w[1]:.4f}   {w[2]:.4f}   {w[3]:.4f}")
            normal_mask = y_attn == 0
            if len(normal_mask) == len(attn_weights):
                w_norm = attn_weights[normal_mask].mean(axis=0)
                print(f"  {'NORMAL':25s}  {w_norm[0]:.4f}   {w_norm[1]:.4f}   {w_norm[2]:.4f}   {w_norm[3]:.4f}")

    # ------------------------------------------------------------------
    # 6. Evaluate temporal models
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("TEMPORAL MODELS")
    print(f"{'='*70}")

    for model_name, score_file, label_file, val_file in TEMPORAL_MODELS:
        score_path = os.path.join(SAVE_DIR, score_file)
        label_path = os.path.join(SAVE_DIR, label_file)
        val_path = os.path.join(SAVE_DIR, val_file)

        if not os.path.exists(score_path):
            print(f"\n  [SKIP] {model_name}: {score_file} not found")
            continue
        if not os.path.exists(label_path):
            print(f"\n  [SKIP] {model_name}: {label_file} not found")
            continue

        print(f"\n{'-'*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'-'*60}")

        scores = np.load(score_path)
        y_true = np.load(label_path)

        if len(scores) != len(y_true):
            print(f"  [SKIP] Length mismatch: scores={len(scores)}, labels={len(y_true)}")
            continue

        # Load val scores for val-calibrated threshold
        val_normal_scores = np.load(val_path) if os.path.exists(val_path) else None

        # Temporal models have different test sets — no scenario breakdown / MTTD
        _evaluate_model(model_name, scores, y_true, scenario_labels=None, do_mttd=False,
                        val_normal_scores=val_normal_scores)

    # ------------------------------------------------------------------
    # 7. Temporal Smoothing (window=5)
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("TEMPORAL SMOOTHING (causal moving average, w=5)")
    print(f"{'='*70}")

    from src.analysis.temporal_voting import sliding_window_smooth

    smooth_results = []
    for model_name, score_file, label_file, val_file in WINDOW_MODELS + TEMPORAL_MODELS:
        score_path = os.path.join(SAVE_DIR, score_file)
        label_path = os.path.join(SAVE_DIR, label_file)
        val_path = os.path.join(SAVE_DIR, val_file)

        if not os.path.exists(score_path):
            continue
        if not os.path.exists(label_path):
            continue

        scores_raw = np.load(score_path)
        y_true = np.load(label_path)

        if len(scores_raw) != len(y_true):
            continue

        scores_smooth = sliding_window_smooth(scores_raw, window=5)
        val_normal_scores = np.load(val_path) if os.path.exists(val_path) else None

        # Smooth val scores too (same window)
        val_smooth = None
        if val_normal_scores is not None:
            val_smooth = sliding_window_smooth(val_normal_scores, window=5)

        m_raw = compute_metrics(y_true, scores_raw, model_name, val_normal_scores=val_normal_scores)
        m_smooth = compute_metrics(y_true, scores_smooth, f"{model_name} +smooth(5)",
                                   val_normal_scores=val_smooth, val_percentile=95)

        f1_val_raw = m_raw.get("f1_val", float("nan"))
        f1_val_smooth = m_smooth.get("f1_val", float("nan"))
        improvement = f1_val_smooth - f1_val_raw if not (
            f1_val_raw != f1_val_raw or f1_val_smooth != f1_val_smooth) else float("nan")

        print(f"  {model_name:30s}  F1val: {f1_val_raw:.4f} -> {f1_val_smooth:.4f}  "
              f"(+{improvement:+.4f})  PR-AUC: {m_raw['pr_auc']:.4f} -> {m_smooth['pr_auc']:.4f}")

        smooth_results.append(m_smooth)

    if smooth_results:
        smooth_df = pd.DataFrame(smooth_results)
        smooth_csv = os.path.join(SAVE_DIR, "evaluation_smooth.csv")
        smooth_df.to_csv(smooth_csv, index=False)
        print(f"\n  Saved: {smooth_csv}")

    # ------------------------------------------------------------------
    # 8. Summary table
    # ------------------------------------------------------------------
    if not all_results:
        print("\nNo models were evaluated.")
        return

    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    results_df = pd.DataFrame(all_results)
    cols_order = ["model", "pr_auc", "roc_auc", "f1_opt", "f1_val", "p_opt", "r_opt",
                  "p_val", "r_val", "recall_at_p90", "rec_fpr1"]
    cols = [c for c in cols_order if c in results_df.columns]
    print(results_df[cols].to_string(index=False))

    # Save
    csv_path = os.path.join(SAVE_DIR, "evaluation_v3.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
