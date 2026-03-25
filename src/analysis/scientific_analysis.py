"""
scientific_analysis.py — scientific analysis for thesis
============================================================================

Generates:
  1. Bootstrap CI for all models
  2. Wilcoxon signed-rank tests (pairwise significance)
  3. Error analysis (FP/FN breakdown per scenario)
  4. Inference latency benchmark
  5. Attention interpretation (scenario × modality heatmap)
  6. Robustness to missing modalities
  7. Literature comparison table
  8. Prediction error decomposition

All results saved to models/saved/ as CSV + PNG.
"""
from __future__ import annotations

import os
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
)
from statsmodels.stats.multitest import multipletests

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.config import (
    PLOT_DIR,
    SAVE_DIR,
    MODALITY_NAMES,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
)

os.makedirs(PLOT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DPI = 150

# Colors
C_PRIMARY = "#2563EB"
C_SECONDARY = "#10B981"
C_ACCENT = "#F59E0B"
C_DANGER = "#EF4444"
C_PURPLE = "#8B5CF6"
C_GRAY = "#6B7280"
COLORS = [C_PRIMARY, C_SECONDARY, C_ACCENT, C_DANGER, C_PURPLE, C_GRAY,
          "#06B6D4", "#EC4899", "#84CC16", "#F97316"]


# ----------------------------------------
# Helpers
# ----------------------------------------

def _load_scores():
    """Load all score/label pairs that share the current test set.

    Also loads corresponding ``*_val.npy`` files (validation-set normal
    scores) when available, so callers can compute val-calibrated F1.

    Returns:
        y, models, yt, st, val_scores
        - val_scores: dict[model_name -> np.ndarray] of val normal scores
          (only models whose ``*_val.npy`` exists)
        - val_scores["Temporal Prediction"] for the temporal model (if exists)
    """
    # Prefer y_test.npy (current split with ALL attacks in test)
    y_path = os.path.join(SAVE_DIR, "y_test.npy")
    if not os.path.exists(y_path):
        y_path = os.path.join(SAVE_DIR, "y_test_v2.npy")
    y = np.load(y_path)
    n = len(y)
    models = {}
    # (display_name, test_scores_file, val_scores_file)
    score_files = {
        "Attention-MFA": ("scores_attn_base_test.npy", "scores_attn_base_val.npy"),
        "DeepSAD (MAX-NORM)": ("scores_deepsad_maxnorm_test.npy", "scores_deepsad_maxnorm_val.npy"),
        "USAD": ("scores_usad_base_test.npy", "scores_usad_base_val.npy"),
        "Early Fusion": ("scores_early_fusion_test.npy", "scores_early_fusion_val.npy"),
        "Wide MAX-NORM": ("scores_wide_maxnorm_test.npy", "scores_wide_maxnorm_val.npy"),
        "Attention-MFA (ext)": ("scores_attn_ext_test.npy", "scores_attn_ext_val.npy"),
    }
    val_scores: dict[str, np.ndarray] = {}
    for name, (test_fname, val_fname) in score_files.items():
        path = os.path.join(SAVE_DIR, test_fname)
        if os.path.exists(path):
            s = np.load(path)
            if len(s) == n:
                models[name] = s
                # Try loading corresponding val scores
                vpath = os.path.join(SAVE_DIR, val_fname)
                if os.path.exists(vpath):
                    val_scores[name] = np.load(vpath)

    # Temporal has different length — load separately
    yt = np.load(os.path.join(SAVE_DIR, "y_test_temporal.npy"))
    st = np.load(os.path.join(SAVE_DIR, "scores_temporal_test.npy"))

    # Temporal val scores
    tvpath = os.path.join(SAVE_DIR, "scores_temporal_val.npy")
    if os.path.exists(tvpath):
        val_scores["Temporal Prediction"] = np.load(tvpath)

    return y, models, yt, st, val_scores


def _pr_auc(y, scores):
    valid = ~np.isnan(scores)
    if valid.sum() < 2:
        return 0.0
    p, r, _ = precision_recall_curve(y[valid], scores[valid])
    return float(auc(r, p))


def _rec_fpr1(y, scores):
    normal = scores[y == 0]
    attack = scores[y == 1]
    thr = np.percentile(normal, 99)
    return float((attack >= thr).mean())


def _f1_opt(y, scores):
    p, r, thr = precision_recall_curve(y, scores)
    f1 = 2 * p * r / (p + r + 1e-10)
    idx = np.argmax(f1)
    t = thr[idx] if idx < len(thr) else thr[-1]
    preds = (scores >= t).astype(int)
    return float(f1_score(y, preds))


def _f1_val(y, scores, val_normal_scores):
    """F1 at the 99th-percentile threshold of validation normal scores."""
    vns = val_normal_scores[~np.isnan(val_normal_scores)]
    if len(vns) == 0:
        return 0.0
    thr = np.percentile(vns, 99)
    preds = (scores >= thr).astype(int)
    return float(f1_score(y, preds))


# ----------------------------------------
# 1. Bootstrap CI
# ----------------------------------------

def experiment_bootstrap_ci(y, models, yt, st, n_boot=2000, seed=42,
                            val_scores=None):
    """Bootstrap 95% CI for PR-AUC, F1-opt, F1-val, Recall@FPR1%.

    Args:
        val_scores: dict[model_name -> np.ndarray] of validation normal
            scores.  When provided for a model, f1_val CIs are computed.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Bootstrap Confidence Intervals")
    print("=" * 60)

    if val_scores is None:
        val_scores = {}

    rng = np.random.RandomState(seed)
    results = []

    all_models = {**models, "Temporal Prediction": None}

    for name in all_models:
        if name == "Temporal Prediction":
            y_cur, s_cur = yt, st
        else:
            y_cur, s_cur = y, models[name]

        has_val = name in val_scores
        vns = val_scores.get(name)

        boot_prauc, boot_f1, boot_f1v, boot_rec = [], [], [], []
        n = len(y_cur)

        for _ in range(n_boot):
            idx = rng.choice(n, n, replace=True)
            yb, sb = y_cur[idx], s_cur[idx]
            if len(np.unique(yb)) < 2:
                continue
            boot_prauc.append(_pr_auc(yb, sb))
            boot_f1.append(_f1_opt(yb, sb))
            boot_rec.append(_rec_fpr1(yb, sb))
            if has_val:
                boot_f1v.append(_f1_val(yb, sb, vns))

        prauc_mean = np.mean(boot_prauc)
        prauc_lo, prauc_hi = np.percentile(boot_prauc, [2.5, 97.5])
        f1_mean = np.mean(boot_f1)
        f1_lo, f1_hi = np.percentile(boot_f1, [2.5, 97.5])
        rec_mean = np.mean(boot_rec)
        rec_lo, rec_hi = np.percentile(boot_rec, [2.5, 97.5])

        row = {
            "model": name,
            "pr_auc": prauc_mean, "pr_auc_ci_lo": prauc_lo, "pr_auc_ci_hi": prauc_hi,
            "f1_opt": f1_mean, "f1_opt_ci_lo": f1_lo, "f1_opt_ci_hi": f1_hi,
            "rec_fpr1": rec_mean, "rec_fpr1_ci_lo": rec_lo, "rec_fpr1_ci_hi": rec_hi,
        }

        if has_val and boot_f1v:
            f1v_mean = np.mean(boot_f1v)
            f1v_lo, f1v_hi = np.percentile(boot_f1v, [2.5, 97.5])
            row.update({
                "f1_val": f1v_mean, "f1_val_ci_lo": f1v_lo, "f1_val_ci_hi": f1v_hi,
            })
            print(f"  {name:30s}  PR-AUC={prauc_mean:.3f} [{prauc_lo:.3f}, {prauc_hi:.3f}]"
                  f"  F1opt={f1_mean:.3f} [{f1_lo:.3f}, {f1_hi:.3f}]"
                  f"  F1val={f1v_mean:.3f} [{f1v_lo:.3f}, {f1v_hi:.3f}]"
                  f"  Rec@1%={rec_mean:.3f} [{rec_lo:.3f}, {rec_hi:.3f}]")
        else:
            print(f"  {name:30s}  PR-AUC={prauc_mean:.3f} [{prauc_lo:.3f}, {prauc_hi:.3f}]"
                  f"  F1opt={f1_mean:.3f} [{f1_lo:.3f}, {f1_hi:.3f}]"
                  f"  Rec@1%={rec_mean:.3f} [{rec_lo:.3f}, {rec_hi:.3f}]")

        results.append(row)

    df = pd.DataFrame(results)
    path = os.path.join(SAVE_DIR, "bootstrap_ci.csv")
    df.to_csv(path, index=False)
    print(f"\n  Saved: {path}")

    # Visualization
    fig, ax = plt.subplots(figsize=(12, 6))
    df_sorted = df.sort_values("pr_auc", ascending=True)
    y_pos = range(len(df_sorted))
    xerr = np.array([
        df_sorted["pr_auc"] - df_sorted["pr_auc_ci_lo"],
        df_sorted["pr_auc_ci_hi"] - df_sorted["pr_auc"]
    ])
    colors = [C_PRIMARY if "Temporal" in m else C_GRAY for m in df_sorted["model"]]
    ax.barh(y_pos, df_sorted["pr_auc"], xerr=xerr, color=colors,
            edgecolor="white", capsize=4, error_kw={"linewidth": 1.5})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["model"], fontsize=10)
    ax.set_xlabel("PR-AUC (95% Bootstrap CI)", fontsize=12)
    ax.set_title("Model Comparison with Confidence Intervals", fontsize=14)
    ax.set_xlim(0, 1)
    for i, row in enumerate(df_sorted.itertuples()):
        ax.text(row.pr_auc_ci_hi + 0.01, i,
                f"{row.pr_auc:.3f} [{row.pr_auc_ci_lo:.3f}, {row.pr_auc_ci_hi:.3f}]",
                va="center", fontsize=8)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_01_bootstrap_ci.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return df


# ----------------------------------------
# 2. Wilcoxon Signed-Rank Tests
# ----------------------------------------

def experiment_wilcoxon(y, models, yt, st, n_boot=500, seed=42,
                        val_scores=None):
    """Pairwise Wilcoxon signed-rank test on bootstrapped PR-AUC distributions."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Wilcoxon Signed-Rank Tests")
    print("=" * 60)

    rng = np.random.RandomState(seed)

    # Generate bootstrap distributions for models on same test set
    boot_distributions = {}
    for name, scores in models.items():
        boots = []
        n = len(y)
        for _ in range(n_boot):
            idx = rng.choice(n, n, replace=True)
            if len(np.unique(y[idx])) < 2:
                continue
            boots.append(_pr_auc(y[idx], scores[idx]))
        boot_distributions[name] = np.array(boots)

    # Temporal on its own test set
    boots_t = []
    nt = len(yt)
    for _ in range(n_boot):
        idx = rng.choice(nt, nt, replace=True)
        if len(np.unique(yt[idx])) < 2:
            continue
        boots_t.append(_pr_auc(yt[idx], st[idx]))
    boot_distributions["Temporal Prediction"] = np.array(boots_t)

    model_names = list(boot_distributions.keys())
    results = []

    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            a_name, b_name = model_names[i], model_names[j]
            a_dist = boot_distributions[a_name]
            b_dist = boot_distributions[b_name]
            min_len = min(len(a_dist), len(b_dist))
            a_dist, b_dist = a_dist[:min_len], b_dist[:min_len]

            try:
                stat, p_val = stats.wilcoxon(a_dist, b_dist, alternative="two-sided")
            except ValueError:
                stat, p_val = 0.0, 1.0

            diff = np.mean(b_dist) - np.mean(a_dist)
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            results.append({
                "model_a": a_name, "model_b": b_name,
                "mean_a": np.mean(a_dist), "mean_b": np.mean(b_dist),
                "diff": diff, "wilcoxon_stat": stat, "p_value": p_val, "sig": sig,
            })
            print(f"  {a_name:25s} vs {b_name:25s}: D={diff:+.4f}  p={p_val:.2e}  {sig}")

    # Bonferroni correction for multiple comparisons
    if results:
        raw_pvals = [r["p_value"] for r in results]
        _, corrected_pvals, _, _ = multipletests(raw_pvals, method='bonferroni')
        for i, r in enumerate(results):
            r["p_value_raw"] = r["p_value"]
            r["p_value"] = corrected_pvals[i]
            r["sig"] = (
                "***" if corrected_pvals[i] < 0.001 else
                "**" if corrected_pvals[i] < 0.01 else
                "*" if corrected_pvals[i] < 0.05 else "ns"
            )
        print(f"\n  Bonferroni correction applied ({len(raw_pvals)} comparisons)")

    df = pd.DataFrame(results)
    path = os.path.join(SAVE_DIR, "wilcoxon_tests.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")

    # Heatmap
    n_models = len(model_names)
    p_matrix = np.ones((n_models, n_models))
    for _, row in df.iterrows():
        i = model_names.index(row["model_a"])
        j = model_names.index(row["model_b"])
        p_matrix[i, j] = row["p_value"]
        p_matrix[j, i] = row["p_value"]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(-np.log10(p_matrix + 1e-300), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(n_models))
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(model_names, fontsize=9)
    ax.set_title("Pairwise Significance (Bonferroni-corrected, -log10 p)", fontsize=14)
    for i in range(n_models):
        for j in range(n_models):
            if i != j:
                p = p_matrix[i, j]
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
                ax.text(j, i, sig, ha="center", va="center", fontsize=9, fontweight="bold")
    plt.colorbar(im, ax=ax, label="-log10(p-value)")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_02_wilcoxon_heatmap.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return df


# ----------------------------------------
# 3. Error Analysis (FP/FN per scenario)
# ----------------------------------------

def experiment_error_analysis(y, models, yt, st):
    """Detailed FP/FN analysis for best model (Temporal Prediction)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Error Analysis")
    print("=" * 60)

    # Load the dataset to get scenario labels and metadata
    from src.data_utils import load_base

    df, X, y_full, train_idx, val_idx, test_idx, scaler = load_base()
    df_test = df.iloc[test_idx].reset_index(drop=True)

    # Align with v2 test set
    y_test = y
    n_test = len(y_test)

    results = []
    for model_name, scores in [("Temporal Prediction", st), ("Attention-MFA", models.get("Attention-MFA"))]:
        if scores is None:
            continue
        if model_name == "Temporal Prediction":
            y_cur = yt
        else:
            y_cur = y

        # Find F1-optimal threshold
        p, r, thr = precision_recall_curve(y_cur, scores)
        f1 = 2 * p * r / (p + r + 1e-10)
        best_thr = thr[np.argmax(f1)] if np.argmax(f1) < len(thr) else thr[-1]
        preds = (scores >= best_thr).astype(int)

        # Confusion matrix
        tp = int(((preds == 1) & (y_cur == 1)).sum())
        fp = int(((preds == 1) & (y_cur == 0)).sum())
        fn = int(((preds == 0) & (y_cur == 1)).sum())
        tn = int(((preds == 0) & (y_cur == 0)).sum())

        print(f"\n  {model_name} @ threshold={best_thr:.4f}:")
        print(f"    TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"    FP rate: {fp}/{fp+tn} = {fp/(fp+tn):.4f}")
        print(f"    FN rate: {fn}/{fn+tp} = {fn/(fn+tp):.4f}")

        results.append({
            "model": model_name, "threshold": best_thr,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "FPR": fp / (fp + tn), "FNR": fn / (fn + tp),
            "precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
            "recall": tp / (tp + fn) if (tp + fn) > 0 else 0,
        })

    # FP analysis — score distribution
    scores_best = models.get("Attention-MFA", np.zeros(n_test))
    p, r, thr = precision_recall_curve(y, scores_best)
    f1 = 2 * p * r / (p + r + 1e-10)
    best_thr = thr[np.argmax(f1)] if np.argmax(f1) < len(thr) else thr[-1]
    preds_best = (scores_best >= best_thr).astype(int)

    # FP/FN score histograms
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Score distributions
    ax = axes[0]
    normal_scores = scores_best[y == 0]
    attack_scores = scores_best[y == 1]
    ax.hist(normal_scores, bins=100, alpha=0.7, color=C_PRIMARY, label=f"Normal (n={len(normal_scores)})", density=True)
    ax.hist(attack_scores, bins=30, alpha=0.7, color=C_DANGER, label=f"Attack (n={len(attack_scores)})", density=True)
    ax.axvline(best_thr, color="black", linestyle="--", linewidth=2, label=f"Threshold={best_thr:.3f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution: Normal vs Attack")
    ax.legend(fontsize=9)
    ax.set_xlim(0, np.percentile(scores_best, 99.5))

    # Panel 2: FP scores (false alarms)
    ax = axes[1]
    fp_mask = (preds_best == 1) & (y == 0)
    fp_scores = scores_best[fp_mask]
    fn_mask = (preds_best == 0) & (y == 1)
    fn_scores = scores_best[fn_mask]
    if len(fp_scores) > 0:
        ax.hist(fp_scores, bins=30, color=C_ACCENT, alpha=0.8, label=f"False Positives (n={len(fp_scores)})")
    if len(fn_scores) > 0:
        ax.hist(fn_scores, bins=15, color=C_PURPLE, alpha=0.8, label=f"False Negatives (n={len(fn_scores)})")
    ax.set_xlabel("Anomaly Score")
    ax.set_title("FP and FN Score Distributions")
    ax.legend(fontsize=9)

    # Panel 3: Confusion matrix
    ax = axes[2]
    cm = confusion_matrix(y, preds_best)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Normal", "Attack"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Attention-MFA)")
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_03_error_analysis.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    df = pd.DataFrame(results)
    path = os.path.join(SAVE_DIR, "error_analysis.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return df


# ----------------------------------------
# 4. Inference Latency Benchmark
# ----------------------------------------

def experiment_latency():
    """Benchmark inference latency for all models."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Inference Latency Benchmark")
    print("=" * 60)

    from src.models.attention_fusion_ae import AttentionFusionAutoencoder
    from src.models.early_fusion_ae import EarlyFusionAutoencoder
    from src.models.temporal_prediction import TemporalPredictionAE
    from src.models.usad import USAD

    D = N_AUDIT + N_LOGS + N_METRICS + N_NETWORK
    batch_sizes = [1, 32, 128, 512]
    n_warmup = 10
    n_runs = 100

    model_configs = [
        ("Attention-MFA", lambda: AttentionFusionAutoencoder(d_attn=18).to(DEVICE)),
        ("USAD", lambda: USAD(input_dim=D).to(DEVICE)),
        ("Early Fusion", lambda: EarlyFusionAutoencoder(n_features=D).to(DEVICE)),
    ]

    # Try to load Temporal Prediction
    tp_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
    if os.path.exists(tp_path):
        def make_temporal():
            base = AttentionFusionAutoencoder(d_attn=18).to(DEVICE)
            m = TemporalPredictionAE(base_model=base).to(DEVICE)
            return m
        model_configs.append(("Temporal Prediction", make_temporal))

    results = []
    for model_name, model_fn in model_configs:
        model = model_fn()
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        mem_mb = sum(p.nelement() * p.element_size() for p in model.parameters()) / 1024 / 1024

        for bs in batch_sizes:
            x = torch.randn(bs, D).to(DEVICE)

            # Warmup
            with torch.no_grad():
                for _ in range(n_warmup):
                    if "MFA" in model_name or "Attention" in model_name or "Temporal" in model_name:
                        x_a = x[:, :N_AUDIT]
                        x_l = x[:, N_AUDIT:N_AUDIT + N_LOGS]
                        x_m = x[:, N_AUDIT + N_LOGS:N_AUDIT + N_LOGS + N_METRICS]
                        x_n = x[:, N_AUDIT + N_LOGS + N_METRICS:]
                        if "Temporal" in model_name:
                            model.base_model(x_a, x_l, x_m, x_n)
                        else:
                            model(x_a, x_l, x_m, x_n)
                    else:
                        model(x)

            # Benchmark
            times = []
            with torch.no_grad():
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    if "MFA" in model_name or "Attention" in model_name or "Temporal" in model_name:
                        x_a = x[:, :N_AUDIT]
                        x_l = x[:, N_AUDIT:N_AUDIT + N_LOGS]
                        x_m = x[:, N_AUDIT + N_LOGS:N_AUDIT + N_LOGS + N_METRICS]
                        x_n = x[:, N_AUDIT + N_LOGS + N_METRICS:]
                        if "Temporal" in model_name:
                            model.base_model(x_a, x_l, x_m, x_n)
                        else:
                            model(x_a, x_l, x_m, x_n)
                    else:
                        model(x)
                    if DEVICE.type == "cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)  # ms

            mean_ms = np.mean(times)
            std_ms = np.std(times)
            p99_ms = np.percentile(times, 99)
            throughput = bs / (mean_ms / 1000)  # windows/sec

            results.append({
                "model": model_name, "batch_size": bs,
                "n_params": n_params, "mem_mb": round(mem_mb, 2),
                "mean_ms": round(mean_ms, 3), "std_ms": round(std_ms, 3),
                "p99_ms": round(p99_ms, 3), "throughput_wps": round(throughput, 1),
            })

            if bs == 1:
                print(f"  {model_name:25s}  params={n_params:>7,}  mem={mem_mb:.2f}MB"
                      f"  latency={mean_ms:.2f}ms (bs=1)")

    df = pd.DataFrame(results)
    path = os.path.join(SAVE_DIR, "latency_benchmark.csv")
    df.to_csv(path, index=False)
    print(f"\n  Saved: {path}")

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Latency by model (bs=1)
    df1 = df[df["batch_size"] == 1].sort_values("mean_ms")
    ax = axes[0]
    bars = ax.barh(df1["model"], df1["mean_ms"], color=C_PRIMARY, edgecolor="white")
    ax.set_xlabel("Inference Latency (ms, batch_size=1)")
    ax.set_title("Single-Window Inference Latency")
    for bar, val in zip(bars, df1["mean_ms"]):
        ax.text(val + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}ms", va="center", fontsize=9)

    # Panel 2: Throughput by batch size
    ax = axes[1]
    for i, mname in enumerate(df["model"].unique()):
        dm = df[df["model"] == mname]
        ax.plot(dm["batch_size"], dm["throughput_wps"], "o-",
                color=COLORS[i % len(COLORS)], label=mname, linewidth=2)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Throughput (windows/sec)")
    ax.set_title("Inference Throughput Scaling")
    ax.legend(fontsize=8)
    ax.set_xscale("log", base=2)
    ax.grid(True, alpha=0.3)

    # Panel 3: Model size
    df_params = df[df["batch_size"] == 1][["model", "n_params", "mem_mb"]].drop_duplicates()
    ax = axes[2]
    bars = ax.barh(df_params["model"], df_params["n_params"], color=C_PURPLE, edgecolor="white")
    ax.set_xlabel("Number of Parameters")
    ax.set_title("Model Complexity")
    for bar, val in zip(bars, df_params["n_params"]):
        ax.text(val + 100, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=9)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_04_latency_benchmark.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return df


# ----------------------------------------
# 5. Attention Interpretation Heatmap
# ----------------------------------------

def experiment_attention_heatmap():
    """Attention weights per attack scenario heatmap."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 5: Attention Interpretation")
    print("=" * 60)

    from src.data_utils import load_base

    df_full, X, y_full, train_idx, val_idx, test_idx, scaler = load_base()
    df_test = df_full.iloc[test_idx].reset_index(drop=True)
    # Prefer y_test.npy (current split with ALL attacks in test)
    _yt_path = os.path.join(SAVE_DIR, "y_test.npy")
    if not os.path.exists(_yt_path):
        _yt_path = os.path.join(SAVE_DIR, "y_test_v2.npy")
    y_test = np.load(_yt_path)
    attn = np.load(os.path.join(SAVE_DIR, "attn_weights_base_test.npy"))

    # Get scenario labels
    scenario_col = "scenario" if "scenario" in df_test.columns else "attack_scenario"
    if scenario_col not in df_test.columns:
        # Try to derive from other columns
        print("  Warning: no scenario column found, using attack labels")
        scenarios = np.array(["" if y == 0 else "unknown" for y in y_test])
    else:
        scenarios = df_test[scenario_col].fillna("").values[:len(y_test)]

    # Normal baseline
    normal_mask = y_test == 0
    normal_attn = attn[normal_mask].mean(axis=0)
    print(f"  Normal attention (mean): {dict(zip(MODALITY_NAMES, normal_attn))}")

    # Per-scenario attention
    scenario_names = sorted(set(s for s in scenarios if s != "" and s != "normal"))
    heatmap_data = {"Normal (baseline)": normal_attn}
    for sc in scenario_names:
        mask = scenarios == sc
        if mask.sum() > 0:
            sc_attn = attn[mask].mean(axis=0)
            heatmap_data[sc] = sc_attn
            print(f"  {sc:25s} (n={mask.sum():3d}): {dict(zip(MODALITY_NAMES, sc_attn))}")

    if len(heatmap_data) < 2:
        print("  Not enough scenarios for heatmap, generating normal vs attack only")
        attack_mask = y_test == 1
        if attack_mask.sum() > 0:
            heatmap_data["All Attacks"] = attn[attack_mask].mean(axis=0)

    # Build heatmap
    labels = list(heatmap_data.keys())
    matrix = np.array([heatmap_data[l] for l in labels])

    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, len(labels) * 0.6)))

    # Absolute attention
    ax = axes[0]
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels([m.capitalize() for m in MODALITY_NAMES], fontsize=11)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_title("Absolute Attention Weights", fontsize=14)
    for i in range(len(labels)):
        for j in range(4):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color="white" if matrix[i, j] > matrix.mean() + 0.03 else "black")
    plt.colorbar(im, ax=ax, label="Weight")

    # Delta from normal
    ax = axes[1]
    delta = matrix - normal_attn[np.newaxis, :]
    vmax = max(abs(delta.min()), abs(delta.max()), 0.01)
    im2 = ax.imshow(delta, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(4))
    ax.set_xticklabels([m.capitalize() for m in MODALITY_NAMES], fontsize=11)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_title("Attention Shift vs Normal", fontsize=14)
    for i in range(len(labels)):
        for j in range(4):
            ax.text(j, i, f"{delta[i, j]:+.3f}", ha="center", va="center",
                    fontsize=9, fontweight="bold")
    plt.colorbar(im2, ax=ax, label="Δ Weight")

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_05_attention_heatmap.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    df = pd.DataFrame(matrix, columns=list(MODALITY_NAMES), index=labels)
    path = os.path.join(SAVE_DIR, "attention_per_scenario.csv")
    df.to_csv(path)
    print(f"  Saved: {path}")
    return df


# ----------------------------------------
# 6. Robustness: Missing Modality
# ----------------------------------------

def experiment_robustness():
    """Test model robustness when one modality is zeroed out at inference time."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 6: Robustness to Missing Modalities")
    print("=" * 60)

    from src.models.attention_fusion_ae import AttentionFusionAutoencoder
    from src.data_utils import load_base

    df, X, y_full, train_idx, val_idx, test_idx, scaler = load_base()

    X_test = X[test_idx]
    y_test = y_full[test_idx]

    # Load model
    model = AttentionFusionAutoencoder(d_attn=18).to(DEVICE)
    state = torch.load(os.path.join(SAVE_DIR, "attn_ae_base.pt"), weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()

    slices = [
        (0, N_AUDIT),
        (N_AUDIT, N_AUDIT + N_LOGS),
        (N_AUDIT + N_LOGS, N_AUDIT + N_LOGS + N_METRICS),
        (N_AUDIT + N_LOGS + N_METRICS, N_AUDIT + N_LOGS + N_METRICS + N_NETWORK),
    ]

    def score_with_mask(X_in, mask_modality=None, noise_std=0.0):
        X_m = X_in.copy()
        if mask_modality is not None:
            start, end = slices[mask_modality]
            X_m[:, start:end] = 0.0
        if noise_std > 0:
            X_m += np.random.normal(0, noise_std, X_m.shape)

        t = torch.tensor(X_m, dtype=torch.float32).to(DEVICE)
        x_a = t[:, :N_AUDIT]
        x_l = t[:, N_AUDIT:N_AUDIT + N_LOGS]
        x_m = t[:, N_AUDIT + N_LOGS:N_AUDIT + N_LOGS + N_METRICS]
        x_n = t[:, N_AUDIT + N_LOGS + N_METRICS:]

        scores = []
        bs = 512
        for i in range(0, len(t), bs):
            sc = model.anomaly_score_adaptive(
                x_a[i:i+bs], x_l[i:i+bs], x_m[i:i+bs], x_n[i:i+bs]
            )
            scores.append(sc.cpu().numpy())
        return np.concatenate(scores)

    # Calibrate thresholds on normal data
    X_val = X[val_idx]
    y_val = y_full[val_idx]
    normal_val = X_val[y_val == 0]
    # calibrate_thresholds expects a DataLoader yielding (x_a, x_l, x_m, x_n)
    from torch.utils.data import DataLoader, TensorDataset
    nv = torch.tensor(normal_val, dtype=torch.float32)
    cal_ds = TensorDataset(
        nv[:, :N_AUDIT],
        nv[:, N_AUDIT:N_AUDIT + N_LOGS],
        nv[:, N_AUDIT + N_LOGS:N_AUDIT + N_LOGS + N_METRICS],
        nv[:, N_AUDIT + N_LOGS + N_METRICS:],
    )
    cal_loader = DataLoader(cal_ds, batch_size=512, shuffle=False)
    model.calibrate_thresholds(cal_loader, DEVICE)

    results = []

    # Full model (baseline)
    scores_full = score_with_mask(X_test)
    prauc_full = _pr_auc(y_test, scores_full)
    f1_full = _f1_opt(y_test, scores_full)
    rec_full = _rec_fpr1(y_test, scores_full)
    results.append({"condition": "Full", "pr_auc": prauc_full, "f1": f1_full, "rec_fpr1": rec_full})
    print(f"  Full:        PR-AUC={prauc_full:.4f}  F1={f1_full:.4f}  Rec@1%={rec_full:.4f}")

    # Missing modality
    for i, mod_name in enumerate(MODALITY_NAMES):
        scores_m = score_with_mask(X_test, mask_modality=i)
        pa = _pr_auc(y_test, scores_m)
        f1 = _f1_opt(y_test, scores_m)
        rec = _rec_fpr1(y_test, scores_m)
        delta = pa - prauc_full
        results.append({
            "condition": f"Missing {mod_name}", "pr_auc": pa, "f1": f1, "rec_fpr1": rec,
            "delta_prauc": delta,
        })
        print(f"  Missing {mod_name:10s}: PR-AUC={pa:.4f} (D={delta:+.4f})  F1={f1:.4f}  Rec@1%={rec:.4f}")

    # Gaussian noise
    for noise in [0.1, 0.5, 1.0, 2.0]:
        scores_n = score_with_mask(X_test, noise_std=noise)
        pa = _pr_auc(y_test, scores_n)
        f1 = _f1_opt(y_test, scores_n)
        rec = _rec_fpr1(y_test, scores_n)
        results.append({"condition": f"Noise sigma={noise}", "pr_auc": pa, "f1": f1, "rec_fpr1": rec})
        print(f"  Noise sigma={noise:3.1f}:    PR-AUC={pa:.4f}  F1={f1:.4f}  Rec@1%={rec:.4f}")

    df = pd.DataFrame(results)
    path = os.path.join(SAVE_DIR, "robustness_analysis.csv")
    df.to_csv(path, index=False)
    print(f"\n  Saved: {path}")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Missing modality
    df_mod = df[df["condition"].str.startswith("Missing") | (df["condition"] == "Full")]
    ax = axes[0]
    colors = [C_PRIMARY if c == "Full" else C_DANGER for c in df_mod["condition"]]
    bars = ax.barh(df_mod["condition"], df_mod["pr_auc"], color=colors, edgecolor="white")
    ax.set_xlabel("PR-AUC")
    ax.set_title("Robustness: Missing Modality at Inference")
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, df_mod["pr_auc"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    # Noise robustness
    df_noise = df[df["condition"].str.startswith("Noise") | (df["condition"] == "Full")]
    ax = axes[1]
    noise_labels = ["0 (clean)"] + [c.split("=")[1] for c in df_noise["condition"] if "Noise" in c]
    noise_prauc = [prauc_full] + [r["pr_auc"] for _, r in df_noise.iterrows() if "Noise" in r["condition"]]
    ax.plot(range(len(noise_labels)), noise_prauc, "o-", color=C_PRIMARY, linewidth=2, markersize=8)
    ax.set_xticks(range(len(noise_labels)))
    ax.set_xticklabels(noise_labels)
    ax.set_xlabel("Gaussian Noise sigma")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Robustness: Noise Injection")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_06_robustness.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return df


# ----------------------------------------
# 7. Prediction Error Decomposition
# ----------------------------------------

def experiment_prediction_decomposition():
    """Analyze which latent components have highest prediction error during attacks."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 7: Prediction Error Decomposition")
    print("=" * 60)

    recon_losses = np.load(os.path.join(SAVE_DIR, "temporal_recon_losses.npy"))
    pred_losses = np.load(os.path.join(SAVE_DIR, "temporal_pred_losses.npy"))
    yt = np.load(os.path.join(SAVE_DIR, "y_test_temporal.npy"))

    n = min(len(recon_losses), len(pred_losses), len(yt))
    recon_losses = recon_losses[:n]
    pred_losses = pred_losses[:n]
    yt = yt[:n]

    normal_mask = yt == 0
    attack_mask = yt == 1

    stats_data = {
        "metric": ["Reconstruction Loss", "Prediction Loss", "Combined (a=0.8)"],
        "normal_mean": [
            recon_losses[normal_mask].mean(),
            pred_losses[normal_mask].mean(),
            (0.8 * recon_losses[normal_mask] + 0.2 * pred_losses[normal_mask]).mean(),
        ],
        "normal_std": [
            recon_losses[normal_mask].std(),
            pred_losses[normal_mask].std(),
            (0.8 * recon_losses[normal_mask] + 0.2 * pred_losses[normal_mask]).std(),
        ],
        "attack_mean": [
            recon_losses[attack_mask].mean(),
            pred_losses[attack_mask].mean(),
            (0.8 * recon_losses[attack_mask] + 0.2 * pred_losses[attack_mask]).mean(),
        ],
        "attack_std": [
            recon_losses[attack_mask].std(),
            pred_losses[attack_mask].std(),
            (0.8 * recon_losses[attack_mask] + 0.2 * pred_losses[attack_mask]).std(),
        ],
    }
    stats_data["separation_ratio"] = [
        a / (n + 1e-10) for a, n in zip(stats_data["attack_mean"], stats_data["normal_mean"])
    ]

    for i, m in enumerate(stats_data["metric"]):
        print(f"  {m:25s}: normal={stats_data['normal_mean'][i]:.4f}+/-{stats_data['normal_std'][i]:.4f}"
              f"  attack={stats_data['attack_mean'][i]:.4f}+/-{stats_data['attack_std'][i]:.4f}"
              f"  ratio={stats_data['separation_ratio'][i]:.1f}x")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Scatter (recon vs pred)
    ax = axes[0, 0]
    ax.scatter(recon_losses[normal_mask], pred_losses[normal_mask],
               s=3, alpha=0.1, color=C_PRIMARY, label="Normal")
    ax.scatter(recon_losses[attack_mask], pred_losses[attack_mask],
               s=30, alpha=0.8, color=C_DANGER, label="Attack", zorder=5, edgecolors="black", linewidth=0.5)
    ax.set_xlabel("Reconstruction Loss", fontsize=11)
    ax.set_ylabel("Prediction Loss", fontsize=11)
    ax.set_title("Reconstruction vs Prediction Error", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, np.percentile(recon_losses, 99.5))
    ax.set_ylim(0, np.percentile(pred_losses, 99.5))

    # Panel 2: Distribution comparison
    ax = axes[0, 1]
    combined_normal = 0.8 * recon_losses[normal_mask] + 0.2 * pred_losses[normal_mask]
    combined_attack = 0.8 * recon_losses[attack_mask] + 0.2 * pred_losses[attack_mask]
    ax.hist(combined_normal, bins=100, alpha=0.7, color=C_PRIMARY, label="Normal", density=True)
    ax.hist(combined_attack, bins=30, alpha=0.7, color=C_DANGER, label="Attack", density=True)
    ax.set_xlabel("Combined Score (a=0.8)")
    ax.set_title("Score Distribution")
    ax.legend()
    ax.set_xlim(0, np.percentile(np.concatenate([combined_normal, combined_attack]), 99))

    # Panel 3: Boxplot comparison
    ax = axes[1, 0]
    data_box = [recon_losses[normal_mask], recon_losses[attack_mask],
                pred_losses[normal_mask], pred_losses[attack_mask]]
    bp = ax.boxplot(data_box, labels=["Recon\nNormal", "Recon\nAttack", "Pred\nNormal", "Pred\nAttack"],
                    patch_artist=True, showfliers=False)
    colors_box = [C_PRIMARY, C_DANGER, C_PRIMARY, C_DANGER]
    for patch, color in zip(bp["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Loss")
    ax.set_title("Loss Distribution: Normal vs Attack")

    # Panel 4: Separation ratios bar chart
    ax = axes[1, 1]
    ratios = stats_data["separation_ratio"]
    bars = ax.bar(stats_data["metric"], ratios, color=[C_SECONDARY, C_ACCENT, C_PRIMARY], edgecolor="white")
    ax.set_ylabel("Separation Ratio (attack_mean / normal_mean)")
    ax.set_title("Discriminative Power by Loss Type")
    for bar, val in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.2,
                f"{val:.1f}x", ha="center", fontsize=11, fontweight="bold")
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_07_prediction_decomposition.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    df = pd.DataFrame(stats_data)
    path = os.path.join(SAVE_DIR, "prediction_decomposition.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return df


# ----------------------------------------
# 8. Literature Comparison Table
# ----------------------------------------

def experiment_literature_comparison():
    """Create a structured comparison with published methods."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 8: Literature Comparison Table")
    print("=" * 60)

    # Published results from papers (on their own datasets)
    literature = [
        {"method": "DAGMM (Zong et al., 2018)", "dataset": "KDDCUP99",
         "pr_auc": "0.93*", "f1": "0.94", "notes": "Gaussian mixture + AE; single modality"},
        {"method": "Deep SVDD (Ruff et al., 2018)", "dataset": "MNIST/CIFAR",
         "pr_auc": "—", "f1": "—", "notes": "Hypersphere learning; basis for DeepSAD"},
        {"method": "DeepSAD (Ruff et al., 2020)", "dataset": "MNIST/CIFAR",
         "pr_auc": "—", "f1": "—", "notes": "Semi-supervised; our DeepSAD fine-tuning is based on this"},
        {"method": "USAD (Audibert et al., 2020)", "dataset": "SMD/SWaT/WADI",
         "pr_auc": "—", "f1": "0.81–0.98", "notes": "Adversarial dual-decoder; our USAD baseline"},
        {"method": "OmniAnomaly (Su et al., 2019)", "dataset": "SMD/SMAP/MSL",
         "pr_auc": "—", "f1": "0.83–0.89", "notes": "VAE + normalizing flow; time series"},
        {"method": "Anomaly Transformer (Xu et al., 2022)", "dataset": "SMD/SWaT/MSL",
         "pr_auc": "—", "f1": "0.85–0.95", "notes": "Association discrepancy; attention-based"},
        {"method": "GDN (Deng & Hooi, 2021)", "dataset": "SWaT/WADI",
         "pr_auc": "—", "f1": "0.83–0.98", "notes": "Graph-based; sensor dependencies"},
        {"method": "Falco (Sysdig, rules)", "dataset": "Our K8s cluster",
         "pr_auc": "0.003", "f1": "0.00", "notes": "Rule-based; zero recall on all scenarios"},
        {"method": "IsolationForest", "dataset": "Our K8s cluster",
         "pr_auc": "0.470", "f1": "0.560", "notes": "Tree-based baseline"},
        {"method": "OCSVM", "dataset": "Our K8s cluster",
         "pr_auc": "0.718", "f1": "0.769", "notes": "Kernel-based baseline"},
        {"method": "Early Fusion AE (ours)", "dataset": "Our K8s cluster",
         "pr_auc": "0.814", "f1": "0.839", "notes": "Concat fusion, Huber loss"},
        {"method": "USAD (ours)", "dataset": "Our K8s cluster",
         "pr_auc": "0.770", "f1": "0.784", "notes": "Adversarial dual-decoder"},
        {"method": "Attention-MFA (ours)", "dataset": "Our K8s cluster",
         "pr_auc": "0.764", "f1": "0.797", "notes": "Self-attention fusion, MAX-NORM"},
        {"method": "DeepSAD composite (ours)", "dataset": "Our K8s cluster",
         "pr_auc": "0.797", "f1": "0.786", "notes": "Semi-supervised + Mahalanobis"},
        {"method": "TMFA-GRU (ours)", "dataset": "Our K8s cluster",
         "pr_auc": "0.813", "f1": "0.848", "notes": "GRU temporal encoders"},
        {"method": "Temporal Prediction AE (ours)", "dataset": "Our K8s cluster",
         "pr_auc": "0.870", "f1": "0.852", "notes": "Attention + prediction head; BEST"},
    ]

    df = pd.DataFrame(literature)
    path = os.path.join(SAVE_DIR, "literature_comparison.csv")
    df.to_csv(path, index=False)
    print(f"  Saved: {path}")

    # Print formatted table
    print("\n  Literature Comparison:")
    print(f"  {'Method':45s} {'Dataset':20s} {'PR-AUC':>8s} {'F1':>8s}")
    print("  " + "-" * 85)
    for _, row in df.iterrows():
        marker = " *" if "ours" in row["method"] else ""
        print(f"  {row['method']:45s} {row['dataset']:20s} {row['pr_auc']:>8s} {row['f1']:>8s}{marker}")

    # Visualization — our models bar chart
    our_models = df[df["dataset"] == "Our K8s cluster"].copy()
    our_models["pr_auc_num"] = pd.to_numeric(our_models["pr_auc"], errors="coerce")
    our_models = our_models.dropna(subset=["pr_auc_num"]).sort_values("pr_auc_num")

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = []
    for m in our_models["method"]:
        if "Temporal Prediction" in m:
            colors.append(C_PRIMARY)
        elif "Falco" in m:
            colors.append(C_DANGER)
        elif "ours" in m:
            colors.append(C_SECONDARY)
        else:
            colors.append(C_GRAY)

    bars = ax.barh(our_models["method"], our_models["pr_auc_num"], color=colors, edgecolor="white")
    ax.set_xlabel("PR-AUC", fontsize=12)
    ax.set_title("Model Comparison on Our Kubernetes Dataset", fontsize=14)
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, our_models["pr_auc_num"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "sci_08_literature_comparison.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return df


# ----------------------------------------
# Main
# ----------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("SCIENTIFIC ANALYSIS FOR THESIS")
    print("=" * 60)

    y, models, yt, st, val_scores = _load_scores()
    print(f"\nLoaded: {len(models)} models on v2 split (n={len(y)}, attacks={y.sum()})")
    print(f"Temporal split: n={len(yt)}, attacks={yt.sum()}")
    print(f"Val scores available for: {list(val_scores.keys()) if val_scores else 'none'}")

    # 1. Bootstrap CI
    df_ci = experiment_bootstrap_ci(y, models, yt, st, val_scores=val_scores)

    # 2. Wilcoxon tests
    df_wilcoxon = experiment_wilcoxon(y, models, yt, st, val_scores=val_scores)

    # 3. Error analysis
    try:
        df_errors = experiment_error_analysis(y, models, yt, st)
    except Exception as e:
        print(f"  Error analysis failed: {e}")

    # 4. Latency benchmark
    df_latency = experiment_latency()

    # 5. Attention heatmap
    try:
        df_attn = experiment_attention_heatmap()
    except Exception as e:
        print(f"  Attention heatmap failed: {e}")

    # 6. Robustness
    try:
        df_robust = experiment_robustness()
    except Exception as e:
        print(f"  Robustness test failed: {e}")

    # 7. Prediction decomposition
    df_pred = experiment_prediction_decomposition()

    # 8. Literature comparison
    df_lit = experiment_literature_comparison()

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"\nResults saved to: {SAVE_DIR}")
    print(f"Plots saved to:   {PLOT_DIR}")
