"""
cross_model_ensemble.py -- Cross-Model Ensemble Detector
================================================================

Combines window-level models (Attention-MFA, DeepSAD, Early Fusion, USAD)
with the temporal prediction model into ensemble detectors.

Key challenge: score alignment.
  - Window-level models produce N_test scores (one per test window)
  - Temporal Prediction produces N_pairs scores (one per consecutive pair)
  - Pairs are created by SequenceAnomalyDataset which sorts by
    (namespace_str, original_index) and pairs consecutive windows
    within the same namespace.

Ensemble approaches:
  A. Weighted Average (sweep w_temporal)
  B. Stacking (LogisticRegression on validation scores)
  C. Voting (union / majority at F1-optimal thresholds)

Usage:
    python models/cross_model_ensemble.py
"""

from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import PLOT_DIR, SAVE_DIR, PROJECT_ROOT
from src.evaluation.metrics_utils import compute_metrics as _compute_metrics_canonical
from src.evaluation.metrics_utils import find_f1_threshold as _find_f1_threshold_canonical

SEED = 42
CLIP = 10.0


# ----------------------------------------
# Data Loading (reproduces exact train/test split from train_all.py)
# ----------------------------------------

def load_split_info():
    """Load dataset and reproduce the exact train/val/test split.

    Returns:
        df, X, y, train_idx, val_idx, test_idx, scaler, namespaces, scenarios
    """
    from src.config import ALL_FEATURES, SAVE_DIR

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

    # Reproduce split from train_all.py
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)

    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    np.random.seed(SEED)
    perm_attack = np.random.permutation(attack_idx)
    # All attacks go to test (unsupervised models, consistent with rescore_all.py)
    test_idx = np.concatenate([test_normal_idx, perm_attack])

    # Scale using saved scaler for consistency with trained models
    import joblib
    scaler_path = os.path.join(SAVE_DIR, "scaler.joblib")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    else:
        scaler = StandardScaler()
        scaler.fit(X[train_idx])
    X[train_idx] = scaler.transform(X[train_idx])
    X[val_idx] = scaler.transform(X[val_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    return df, X, y, train_idx, val_idx, test_idx, scaler, namespaces, scenarios


# ----------------------------------------
# Score Alignment: Temporal pairs -> window-level
# ----------------------------------------

def _build_pair_mapping(n_windows, y_subset, namespaces_subset):
    """Reproduce SequenceAnomalyDataset sort/pair logic.

    Returns:
        sort_order: indices mapping sorted positions back to original positions
        pairs_t:    list of sorted-space indices for the "t" window in each pair
        pairs_t1:   list of sorted-space indices for the "t+1" window in each pair
    """
    indices = np.arange(n_windows)
    ns_keys = np.array([str(ns) for ns in namespaces_subset])
    sort_order = np.lexsort((indices, ns_keys))

    ns_sorted = ns_keys[sort_order]

    pairs_t = []
    pairs_t1 = []
    for i in range(len(sort_order) - 1):
        if ns_sorted[i] == ns_sorted[i + 1]:
            pairs_t.append(i)
            pairs_t1.append(i + 1)

    return sort_order, pairs_t, pairs_t1


def align_temporal_to_windows(
    temporal_scores: np.ndarray,
    n_windows: int,
    y_subset: np.ndarray,
    namespaces_subset: np.ndarray,
    fallback: str = "median",
) -> np.ndarray:
    """Map pair-level temporal scores back to window-level scores.

    For pair (t, t+1) with score s: assign s to both windows t and t+1.
    If a window appears in multiple pairs: take max score.
    Windows without pair coverage get the median score (default) or NaN.

    Args:
        temporal_scores: (N_pairs,) scores from temporal prediction model
        n_windows:       total number of test windows
        y_subset:        (n_windows,) labels for the test subset
        namespaces_subset: (n_windows,) namespace per window
        fallback:        "nan" or "median" -- what to fill uncovered windows with

    Returns:
        aligned_scores: (n_windows,) window-level scores
    """
    sort_order, pairs_t, pairs_t1 = _build_pair_mapping(
        n_windows, y_subset, namespaces_subset,
    )

    n_pairs = len(pairs_t)
    if n_pairs != len(temporal_scores):
        print(f"  WARNING: pair count mismatch: expected {n_pairs}, got {len(temporal_scores)}")
        # Use min of the two lengths
        n_use = min(n_pairs, len(temporal_scores))
        pairs_t = pairs_t[:n_use]
        pairs_t1 = pairs_t1[:n_use]
        temporal_scores = temporal_scores[:n_use]

    # Initialize with NaN -- track max score per window in sorted space
    scores_sorted = np.full(n_windows, np.nan, dtype=np.float64)

    for i in range(len(pairs_t)):
        s = temporal_scores[i]
        idx_t = pairs_t[i]
        idx_t1 = pairs_t1[i]
        # Assign score to both windows, take max if already assigned
        if np.isnan(scores_sorted[idx_t]):
            scores_sorted[idx_t] = s
        else:
            scores_sorted[idx_t] = max(scores_sorted[idx_t], s)

        if np.isnan(scores_sorted[idx_t1]):
            scores_sorted[idx_t1] = s
        else:
            scores_sorted[idx_t1] = max(scores_sorted[idx_t1], s)

    # Map back from sorted space to original space
    aligned = np.full(n_windows, np.nan, dtype=np.float64)
    for sorted_pos, orig_pos in enumerate(sort_order):
        aligned[orig_pos] = scores_sorted[sorted_pos]

    # Handle fallback for uncovered windows
    n_nan = np.isnan(aligned).sum()
    if n_nan > 0:
        print(f"  Temporal alignment: {n_nan}/{n_windows} windows uncovered "
              f"({100*n_nan/n_windows:.1f}%), using {fallback} fallback")
        if fallback == "median":
            med = np.nanmedian(aligned)
            aligned[np.isnan(aligned)] = med
        # else leave as NaN -- caller must handle

    assert np.isnan(aligned).sum() == 0 or fallback == "nan", \
        f"NaN scores remain after alignment (fallback={fallback})"

    return aligned


# ----------------------------------------
# Score normalization
# ----------------------------------------

def percentile_normalize(scores: np.ndarray) -> np.ndarray:
    """Normalize scores to [0, 1] using percentile scaling (rank-based).

    NaN values are preserved.
    """
    result = np.full_like(scores, np.nan, dtype=np.float64)
    valid = ~np.isnan(scores)
    if valid.sum() == 0:
        return result

    from scipy.stats import rankdata
    ranks = rankdata(scores[valid], method="average")
    result[valid] = (ranks - 1) / max(ranks.max() - 1, 1)
    return result


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize scores to [0, 1]. NaN preserved."""
    result = np.full_like(scores, np.nan, dtype=np.float64)
    valid = ~np.isnan(scores)
    if valid.sum() == 0:
        return result
    lo = np.nanmin(scores)
    hi = np.nanmax(scores)
    rng = hi - lo
    if rng < 1e-12:
        result[valid] = 0.5
    else:
        result[valid] = (scores[valid] - lo) / rng
    return result


# ----------------------------------------
# Metrics computation
# ----------------------------------------

def compute_metrics(y_true, scores, method_name="", val_normal_scores=None, val_percentile=99):
    """Compute metrics via canonical metrics_utils. Adds ensemble-specific n_valid field."""
    valid = ~np.isnan(scores)
    m = _compute_metrics_canonical(y_true, scores, method_name,
                                   val_normal_scores=val_normal_scores,
                                   val_percentile=val_percentile)
    # Rename 'model' -> 'method' for ensemble compatibility
    if "model" in m:
        m["method"] = m.pop("model")
    m["n_valid"] = int(valid.sum())
    return m


def find_f1_threshold(y_true, scores):
    """Find F1-optimal threshold. Returns (threshold, f1)."""
    valid = ~np.isnan(scores)
    y_v = y_true[valid]
    s_v = scores[valid]
    if len(np.unique(y_v)) < 2:
        return 0.0, 0.0
    thr = _find_f1_threshold_canonical(y_v, s_v)
    preds = (s_v >= thr).astype(int)
    f1 = float(f1_score(y_v, preds))
    return thr, f1


# ----------------------------------------
# A. Weighted Average Ensemble
# ----------------------------------------

def weighted_ensemble(
    scores_dict: dict[str, np.ndarray],
    weights: dict[str, float],
    normalize_fn=percentile_normalize,
) -> np.ndarray:
    """Combine model scores using weighted average.

    Each model's scores are normalized to [0,1] first.
    NaN values in any model cause that model to be excluded for that window,
    and the weight is redistributed among non-NaN models.

    Args:
        scores_dict: {model_name: (N,) scores}
        weights:     {model_name: weight} (will be normalized to sum=1)
        normalize_fn: normalization function (default: percentile)

    Returns:
        ensemble_scores: (N,) combined scores
    """
    model_names = list(scores_dict.keys())
    n = len(next(iter(scores_dict.values())))

    # Normalize all scores
    normalized = {}
    for name in model_names:
        normalized[name] = normalize_fn(scores_dict[name])

    # Weighted combination with NaN handling
    ensemble = np.zeros(n, dtype=np.float64)
    weight_sum = np.zeros(n, dtype=np.float64)

    for name in model_names:
        w = weights.get(name, 0.0)
        valid = ~np.isnan(normalized[name])
        ensemble[valid] += w * normalized[name][valid]
        weight_sum[valid] += w

    # Normalize by actual weight sum per window
    mask = weight_sum > 0
    ensemble[mask] /= weight_sum[mask]
    ensemble[~mask] = np.nan

    return ensemble


# ----------------------------------------
# B. Stacking Ensemble (LogisticRegression)
# ----------------------------------------

def stacking_ensemble(
    val_scores_dict: dict[str, np.ndarray],
    val_labels: np.ndarray,
    test_scores_dict: dict[str, np.ndarray],
    normalize_fn=percentile_normalize,
) -> np.ndarray:
    """Train a LogisticRegression stacker on validation scores.

    Args:
        val_scores_dict:  {model_name: (N_val,) validation scores}
        val_labels:       (N_val,) binary labels for validation
        test_scores_dict: {model_name: (N_test,) test scores}
        normalize_fn:     normalization function

    Returns:
        ensemble_scores: (N_test,) stacker predicted probabilities
    """
    model_names = sorted(val_scores_dict.keys())

    # Build feature matrices (normalized)
    val_features = []
    test_features = []
    for name in model_names:
        val_features.append(normalize_fn(val_scores_dict[name]))
        test_features.append(normalize_fn(test_scores_dict[name]))

    X_val = np.column_stack(val_features)
    X_test = np.column_stack(test_features)

    # Handle NaN: fill with 0.5 (neutral score) for stacking
    X_val = np.nan_to_num(X_val, nan=0.5)
    X_test = np.nan_to_num(X_test, nan=0.5)

    # Only use val samples where we have labels with both classes
    valid = np.ones(len(val_labels), dtype=bool)
    if len(np.unique(val_labels[valid])) < 2:
        print("  WARNING: validation set has only one class, stacking skipped")
        return np.full(X_test.shape[0], np.nan)

    lr = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED,
    )
    lr.fit(X_val[valid], val_labels[valid])

    probs = lr.predict_proba(X_test)[:, 1]
    print(f"  Stacking LR coefficients: {dict(zip(model_names, lr.coef_[0].round(3)))}")
    return probs


def stacking_ensemble_gbm(
    val_scores_dict: dict[str, np.ndarray],
    val_labels: np.ndarray,
    test_scores_dict: dict[str, np.ndarray],
    normalize_fn=percentile_normalize,
) -> np.ndarray:
    """Train a GradientBoosting stacker on validation scores.

    GBM can capture non-linear combinations between model scores,
    potentially improving over linear LogisticRegression stacking.
    """
    from sklearn.ensemble import GradientBoostingClassifier

    model_names = sorted(val_scores_dict.keys())

    val_features = [normalize_fn(val_scores_dict[name]) for name in model_names]
    test_features = [normalize_fn(test_scores_dict[name]) for name in model_names]

    X_val = np.nan_to_num(np.column_stack(val_features), nan=0.5)
    X_test = np.nan_to_num(np.column_stack(test_features), nan=0.5)

    if len(np.unique(val_labels)) < 2:
        print("  WARNING: validation set has only one class, GBM stacking skipped")
        return np.full(X_test.shape[0], np.nan)

    gbm = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        random_state=SEED,
    )
    gbm.fit(X_val, val_labels)

    probs = gbm.predict_proba(X_test)[:, 1]
    importances = dict(zip(model_names, gbm.feature_importances_.round(3)))
    print(f"  Stacking GBM feature importance: {importances}")
    return probs


# ----------------------------------------
# C. Voting Ensemble
# ----------------------------------------

def voting_ensemble(
    scores_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    mode: str = "union",
) -> np.ndarray:
    """Threshold-based voting ensemble.

    Each model votes anomaly if score > F1-optimal threshold.
    Union: anomaly if ANY model votes (maximize recall).
    Majority: anomaly if >= ceil(n_models/2) vote.

    Args:
        scores_dict: {model_name: (N,) scores}
        y_true:      (N,) true labels (used to find F1-optimal thresholds)
        mode:        "union" or "majority"

    Returns:
        votes: (N,) number of models that vote anomaly (for scoring, use as score)
    """
    n = len(y_true)
    vote_matrix = np.zeros((n, len(scores_dict)), dtype=np.float64)

    for j, (name, scores) in enumerate(scores_dict.items()):
        thr, _ = find_f1_threshold(y_true, scores)
        valid = ~np.isnan(scores)
        preds = np.zeros(n, dtype=np.float64)
        preds[valid] = (scores[valid] >= thr).astype(np.float64)
        # Mark NaN positions as NaN in votes
        preds[~valid] = np.nan
        vote_matrix[:, j] = preds

    if mode == "union":
        # Anomaly if ANY votes (ignoring NaN)
        result = np.nanmax(vote_matrix, axis=1)
    elif mode == "majority":
        n_models = vote_matrix.shape[1]
        threshold = np.ceil(n_models / 2)
        vote_counts = np.nansum(vote_matrix, axis=1)
        result = (vote_counts >= threshold).astype(np.float64)
        # If all NaN for a window, mark NaN
        all_nan = np.all(np.isnan(vote_matrix), axis=1)
        result[all_nan] = np.nan
    else:
        raise ValueError(f"Unknown voting mode: {mode}")

    return result


# ----------------------------------------
# Per-scenario recall
# ----------------------------------------

def compute_per_scenario_recall(
    y_true: np.ndarray,
    scores: np.ndarray,
    scenarios: np.ndarray,
    threshold: float = None,
) -> dict[str, float]:
    """Compute recall per attack scenario.

    Args:
        y_true:    (N,) binary labels
        scores:    (N,) anomaly scores
        scenarios: (N,) scenario name per window
        threshold: detection threshold (if None, uses F1-optimal)

    Returns:
        {scenario_name: recall}
    """
    if threshold is None:
        threshold, _ = find_f1_threshold(y_true, scores)

    valid = ~np.isnan(scores)
    preds = np.zeros(len(y_true), dtype=int)
    preds[valid] = (scores[valid] >= threshold).astype(int)

    unique_scenarios = sorted(set(s for s in np.unique(scenarios) if s and s != ""))
    recalls = {}

    for scen in unique_scenarios:
        mask = (scenarios == scen) & (y_true == 1)
        if mask.sum() == 0:
            continue
        recalls[scen] = float(preds[mask].mean())

    return recalls


# ----------------------------------------
# Score loading helpers
# ----------------------------------------

WINDOW_SCORE_FILES = {
    "Attn-MFA": "scores_attn_base_test.npy",
    "DeepSAD": "scores_deepsad_maxnorm_test.npy",
    "EarlyFusion": "scores_early_fusion_test.npy",
    "USAD": "scores_usad_base_test.npy",
}

# Corresponding val score files for val-calibrated threshold
WINDOW_VAL_FILES = {
    "Attn-MFA": "scores_attn_base_val.npy",
    "DeepSAD": "scores_deepsad_maxnorm_val.npy",
    "EarlyFusion": "scores_early_fusion_val.npy",
    "USAD": "scores_usad_base_val.npy",
}


def load_window_scores():
    """Load all window-level model scores."""
    scores = {}
    for name, fname in WINDOW_SCORE_FILES.items():
        path = os.path.join(SAVE_DIR, fname)
        if os.path.exists(path):
            scores[name] = np.load(path)
    return scores


def load_window_val_scores():
    """Load all window-level model val scores (for val-calibrated threshold)."""
    scores = {}
    for name, fname in WINDOW_VAL_FILES.items():
        path = os.path.join(SAVE_DIR, fname)
        if os.path.exists(path):
            scores[name] = np.load(path)
    return scores


def load_temporal_scores():
    """Load temporal prediction scores and labels."""
    scores_path = os.path.join(SAVE_DIR, "scores_temporal_test.npy")
    labels_path = os.path.join(SAVE_DIR, "y_test_temporal.npy")
    if os.path.exists(scores_path) and os.path.exists(labels_path):
        return np.load(scores_path), np.load(labels_path)
    return None, None


def load_temporal_val_scores():
    """Load temporal prediction val scores."""
    path = os.path.join(SAVE_DIR, "scores_temporal_val.npy")
    if os.path.exists(path):
        return np.load(path)
    return None


def compute_val_scores_window(X, y, val_idx, test_idx):
    """Compute window-level model scores on the validation set.

    Re-runs inference using saved model checkpoints.
    Returns {model_name: (N_val,) scores}.
    """
    import torch
    from torch.utils.data import DataLoader

    from src.models.attention_fusion_ae import AnomalyDatasetExt, AttentionFusionAutoencoder
    from src.config import N_AUDIT, N_LOGS, N_METRICS, N_NETWORK, Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N_FEAT = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)

    # d_attn must match training: max(z_dims) rounded to even
    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = d_attn + d_attn % 2  # ensure even for n_heads=2

    model_checkpoints = {
        "Attn-MFA": "attn_ae_base.pt",
        "DeepSAD": "attn_ae_deepsad.pt",
        "EarlyFusion": "early_fusion_base.pt",
        "USAD": "usad_base.pt",
    }

    val_scores = {}

    for model_name, ckpt_name in model_checkpoints.items():
        ckpt_path = os.path.join(SAVE_DIR, ckpt_name)
        if not os.path.exists(ckpt_path):
            continue

        if model_name in ("Attn-MFA", "DeepSAD"):
            model = AttentionFusionAutoencoder(
                n_audit=N_AUDIT, n_logs=N_LOGS,
                n_metrics=N_METRICS, n_network=N_NETWORK,
                z_audit=Z_AUDIT, z_logs=Z_LOGS,
                z_metrics=Z_METRICS, z_network=Z_NETWORK,
                d_attn=d_attn, n_heads=2,
            ).to(DEVICE)
            if not hasattr(model, '_modality_thresholds'):
                model.register_buffer('_modality_thresholds', torch.ones(4))
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state, strict=False)
            model.eval()

            ds = AnomalyDatasetExt(X[val_idx], np.zeros(len(val_idx)), N_FEAT)
            dl = DataLoader(ds, batch_size=1024, shuffle=False)

            all_s = []
            with torch.no_grad():
                for batch in dl:
                    x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                    if model_name == "DeepSAD" and hasattr(model, '_modality_thresholds'):
                        result = model.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                        all_s.append(result["max_norm"].cpu().numpy())
                    else:
                        result = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
                        all_s.append(result["total"].cpu().numpy())
            val_scores[model_name] = np.concatenate(all_s)

        elif model_name == "EarlyFusion":
            from src.models.early_fusion_ae import EarlyFusionAutoencoder, EarlyFusionDataset
            D = X.shape[1]
            model = EarlyFusionAutoencoder(n_features=D).to(DEVICE)
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state, strict=False)
            model.eval()

            ds = EarlyFusionDataset(X[val_idx], np.zeros(len(val_idx)))
            dl = DataLoader(ds, batch_size=1024, shuffle=False)

            all_s = []
            with torch.no_grad():
                for batch in dl:
                    x_flat, _ = batch
                    x_flat = x_flat.to(DEVICE)
                    x_hat, _z = model(x_flat)
                    err = ((x_flat - x_hat) ** 2).mean(dim=1)
                    all_s.append(err.cpu().numpy())
            val_scores[model_name] = np.concatenate(all_s)

        elif model_name == "USAD":
            from src.models.usad import USAD
            D = X.shape[1]
            model = USAD(input_dim=D).to(DEVICE)
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state, strict=False)
            model.eval()

            X_val_t = torch.tensor(X[val_idx], dtype=torch.float32)
            dl = DataLoader(X_val_t, batch_size=1024, shuffle=False)

            all_s = []
            with torch.no_grad():
                for batch in dl:
                    batch = batch.to(DEVICE)
                    scores = model.anomaly_score(batch)
                    all_s.append(scores.cpu().numpy())
            val_scores[model_name] = np.concatenate(all_s)

    return val_scores


def compute_val_scores_temporal(X, y, val_idx, namespaces):
    """Compute temporal model scores on validation set.

    Returns:
        val_temporal_scores: (N_val_pairs,) or None
        val_temporal_aligned: (N_val_windows,) aligned to window level, or None
    """
    import torch

    from src.models.attention_fusion_ae import AttentionFusionAutoencoder
    from src.config import N_AUDIT, N_LOGS, N_METRICS, N_NETWORK, Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK
    from src.models.temporal_prediction import (
        SequenceAnomalyDataset,
        TemporalPredictionAE,
        evaluate_temporal_model,
    )

    ckpt_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
    if not os.path.exists(ckpt_path):
        return None, None

    # d_attn must match training: max(z_dims) rounded to even
    d_attn_t = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn_t = d_attn_t + d_attn_t % 2
    base_model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS,
        n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS,
        z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn_t, n_heads=2,
    )
    base_model.register_buffer("_modality_thresholds", torch.zeros(4))
    model = TemporalPredictionAE(base_model=base_model)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=True)
    model.eval()

    n_feat = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
    seq_val = SequenceAnomalyDataset(
        X[val_idx], y[val_idx], namespaces[val_idx], n_feat,
    )
    scores, labels = evaluate_temporal_model(model, seq_val, torch.device("cpu"))

    # Align to window level
    aligned = align_temporal_to_windows(
        scores, len(val_idx), y[val_idx], namespaces[val_idx], fallback="median",
    )
    return scores, aligned


# ----------------------------------------
# Main
# ----------------------------------------

def main():
    print("=" * 70)
    print("CROSS-MODEL ENSEMBLE DETECTOR")
    print("=" * 70)

    # ---- Load data and split ----
    print("\n[1/6] Loading data and reproducing split...")
    df, X, y, train_idx, val_idx, test_idx, scaler, namespaces, scenarios = load_split_info()

    y_test = y[test_idx]
    y_val = y[val_idx]
    scenarios_test = scenarios[test_idx]

    print(f"  Test: {len(test_idx)} windows ({y_test.sum()} attacks)")
    print(f"  Val:  {len(val_idx)} windows ({y_val.sum()} attacks)")

    # ---- Load saved test scores ----
    print("\n[2/6] Loading saved test scores...")
    window_scores = load_window_scores()
    temporal_scores_raw, temporal_labels = load_temporal_scores()

    for name, s in window_scores.items():
        print(f"  {name}: {len(s)} scores")

    if temporal_scores_raw is not None:
        print(f"  Temporal: {len(temporal_scores_raw)} pair scores")
    else:
        print("  Temporal: NOT AVAILABLE")

    # ---- Load saved val scores (for val-calibrated threshold) ----
    window_val_scores = load_window_val_scores()
    temporal_val_raw = load_temporal_val_scores()
    print(f"\n  Val scores loaded: {list(window_val_scores.keys())}"
          f"{' + Temporal' if temporal_val_raw is not None else ''}")

    # ---- Align temporal scores to window level ----
    print("\n[3/6] Aligning temporal scores to window level...")
    temporal_aligned = None
    if temporal_scores_raw is not None:
        temporal_aligned = align_temporal_to_windows(
            temporal_scores_raw,
            len(test_idx),
            y_test,
            namespaces[test_idx],
            fallback="median",
        )
        n_nan = np.isnan(temporal_aligned).sum()
        n_covered = (~np.isnan(temporal_aligned)).sum()
        print(f"  Aligned: {n_covered} covered, {n_nan} fallback (median)")

        # Quick check: metrics on aligned temporal vs raw pair-based
        m_aligned = compute_metrics(y_test, temporal_aligned, "Temporal (aligned)")
        print(f"  Aligned PR-AUC: {m_aligned['pr_auc']:.4f}, F1: {m_aligned['f1_opt']:.4f}")

    # ---- Align temporal val scores ----
    temporal_val_aligned = None
    if temporal_val_raw is not None:
        temporal_val_aligned = align_temporal_to_windows(
            temporal_val_raw,
            len(val_idx),
            y_val,
            namespaces[val_idx],
            fallback="median",
        )
        print(f"  Temporal val aligned: {len(temporal_val_aligned)} windows")

    # ---- Build combined score dicts ----
    all_test_scores = dict(window_scores)
    all_val_scores = dict(window_val_scores)
    if temporal_aligned is not None:
        all_test_scores["Temporal"] = temporal_aligned
    if temporal_val_aligned is not None:
        all_val_scores["Temporal"] = temporal_val_aligned

    # Verify lengths (remove mismatched, avoid dict mutation during iteration)
    to_remove = [name for name, s in all_test_scores.items() if len(s) != len(y_test)]
    for name in to_remove:
        print(f"  WARNING: {name} has {len(all_test_scores[name])} scores but test has {len(y_test)} -- SKIPPING")
        del all_test_scores[name]

    print(f"\n  Models for ensembling: {list(all_test_scores.keys())}")

    # ---- Individual baselines ----
    print("\n  Individual model baselines:")
    print(f"  {'Model':<15s} {'PR-AUC':>8s} {'ROC-AUC':>8s} {'F1':>8s} {'Rec@1%':>8s}")
    print(f"  {'-'*15} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for name, s in all_test_scores.items():
        m = compute_metrics(y_test, s, name)
        print(f"  {name:<15s} {m['pr_auc']:>8.4f} {m['roc_auc']:>8.4f} "
              f"{m['f1_opt']:>8.4f} {m['rec_fpr1']:>8.4f}")

    all_results = []

    # ==================================================================
    # A. Weighted Average Ensemble
    # ==================================================================
    print("\n" + "=" * 70)
    print("A. WEIGHTED AVERAGE ENSEMBLE")
    print("=" * 70)

    window_model_names = [n for n in all_test_scores if n != "Temporal"]
    has_temporal = "Temporal" in all_test_scores

    if has_temporal:
        w_temporal_range = [0.3, 0.4, 0.5, 0.6, 0.7]
    else:
        w_temporal_range = [0.0]

    print(f"\n  {'w_temp':>7s} {'w_rest':>7s} {'PR-AUC':>8s} {'ROC-AUC':>8s} "
          f"{'F1':>8s} {'Rec@1%':>8s}")
    print(f"  {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    best_wa = None
    best_wa_prauc = -1

    for w_temp in w_temporal_range:
        w_rest = 1.0 - w_temp
        n_window = len(window_model_names)
        w_per_window = w_rest / max(n_window, 1)

        weights = {}
        for name in window_model_names:
            weights[name] = w_per_window
        if has_temporal:
            weights["Temporal"] = w_temp

        ensemble_scores = weighted_ensemble(all_test_scores, weights)
        # Compute ensemble val scores with same weights for val-calibrated threshold
        ensemble_val = None
        if all_val_scores:
            val_weights = {k: v for k, v in weights.items() if k in all_val_scores}
            if val_weights:
                ensemble_val = weighted_ensemble(all_val_scores, val_weights)
        m = compute_metrics(y_test, ensemble_scores, f"WA(t={w_temp:.1f})",
                            val_normal_scores=ensemble_val)
        all_results.append(m)

        flag = ""
        if m["pr_auc"] > best_wa_prauc:
            best_wa_prauc = m["pr_auc"]
            best_wa = (w_temp, ensemble_scores, m)
            flag = " <-- best"

        print(f"  {w_temp:>7.2f} {w_rest:>7.2f} {m['pr_auc']:>8.4f} {m['roc_auc']:>8.4f} "
              f"{m['f1_opt']:>8.4f} {m['rec_fpr1']:>8.4f}{flag}")

    if best_wa is not None:
        print(f"\n  Best weighted average: w_temporal={best_wa[0]:.1f}, "
              f"PR-AUC={best_wa[2]['pr_auc']:.4f}")

    # ==================================================================
    # B. Stacking Ensemble (LogisticRegression)
    # ==================================================================
    print("\n" + "=" * 70)
    print("B. STACKING ENSEMBLE (LogisticRegression)")
    print("=" * 70)

    print("\n  Computing validation scores for all models...")
    val_window_scores = compute_val_scores_window(X, y, val_idx, test_idx)
    for name, s in val_window_scores.items():
        print(f"    {name}: {len(s)} val scores")

    val_temporal_aligned = None
    if has_temporal:
        _, val_temporal_aligned = compute_val_scores_temporal(X, y, val_idx, namespaces)
        if val_temporal_aligned is not None:
            val_window_scores["Temporal"] = val_temporal_aligned
            print(f"    Temporal: {len(val_temporal_aligned)} val scores (aligned)")

    # Only proceed if we have at least 2 models on val
    if len(val_window_scores) >= 2:
        # Ensure val has some attacks (val_idx is pure normal in train_all.py)
        # We need to use a subset that has attacks for training the stacker
        # Option: use a portion of test set as pseudo-val (risky) or use train attacks
        # Better: use the attack portion of train_idx for stacking
        attack_in_train = train_idx[y[train_idx] == 1]

        if len(attack_in_train) > 0:
            print(f"\n  Using {len(val_idx)} normal val + {len(attack_in_train)} attack train for stacker training")

            # Compute scores on attack_in_train for all models
            stacker_idx = np.concatenate([val_idx, attack_in_train])
            stacker_labels = y[stacker_idx]

            stacker_scores = {}
            stacker_val_scores_window = compute_val_scores_window(X, y, stacker_idx, test_idx)

            # Also compute temporal on stacker set
            if has_temporal:
                _, stacker_temporal_aligned = compute_val_scores_temporal(X, y, stacker_idx, namespaces)
                if stacker_temporal_aligned is not None:
                    stacker_val_scores_window["Temporal"] = stacker_temporal_aligned

            if len(stacker_val_scores_window) >= 2:
                stacker_probs = stacking_ensemble(
                    stacker_val_scores_window, stacker_labels,
                    all_test_scores,
                )
                m_stack = compute_metrics(y_test, stacker_probs, "Stacking(LR)")
                all_results.append(m_stack)
                print("\n  Stacking results:")
                print(f"    PR-AUC={m_stack['pr_auc']:.4f}  ROC-AUC={m_stack['roc_auc']:.4f}  "
                      f"F1={m_stack['f1_opt']:.4f}  Rec@1%={m_stack['rec_fpr1']:.4f}")
            else:
                print("  Not enough val model scores for stacking")

            # GBM Stacking
            if len(stacker_val_scores_window) >= 2:
                try:
                    gbm_probs = stacking_ensemble_gbm(
                        stacker_val_scores_window, stacker_labels,
                        all_test_scores,
                    )
                    m_gbm = compute_metrics(y_test, gbm_probs, "Stacking(GBM)")
                    all_results.append(m_gbm)
                    print("\n  GBM Stacking results:")
                    print(f"    PR-AUC={m_gbm['pr_auc']:.4f}  ROC-AUC={m_gbm['roc_auc']:.4f}  "
                          f"F1={m_gbm['f1_opt']:.4f}  Rec@1%={m_gbm['rec_fpr1']:.4f}")
                except Exception as e:
                    print(f"  GBM stacking error: {e}")

        else:
            print("  No attack samples in training set for stacker calibration")
    else:
        print("  Not enough models with val scores for stacking")

    # ==================================================================
    # C. Voting Ensemble
    # ==================================================================
    print("\n" + "=" * 70)
    print("C. VOTING ENSEMBLE")
    print("=" * 70)

    for mode in ["union", "majority"]:
        vote_scores = voting_ensemble(all_test_scores, y_test, mode=mode)
        # Val voting scores for val-calibrated threshold
        vote_val = None
        if all_val_scores:
            vote_val = voting_ensemble(all_val_scores, y_val, mode=mode)
        m_vote = compute_metrics(y_test, vote_scores, f"Vote({mode})",
                                 val_normal_scores=vote_val)
        all_results.append(m_vote)
        f1_val_str = f"  F1val={m_vote.get('f1_val', 0):.4f}" if 'f1_val' in m_vote else ""
        print(f"\n  {mode.upper()}:")
        print(f"    PR-AUC={m_vote['pr_auc']:.4f}  ROC-AUC={m_vote['roc_auc']:.4f}  "
              f"F1={m_vote['f1_opt']:.4f}{f1_val_str}  Rec@1%={m_vote['rec_fpr1']:.4f}")

    # ==================================================================
    # D. Smooth + Ensemble
    # ==================================================================
    print("\n" + "=" * 70)
    print("D. SMOOTH + ENSEMBLE (causal moving average, w=5)")
    print("=" * 70)

    from src.analysis.temporal_voting import sliding_window_smooth

    if best_wa is not None:
        wa_scores = best_wa[1]
        wa_smooth = sliding_window_smooth(wa_scores, window=5)
        wa_val_smooth = None
        if all_val_scores:
            val_weights = {k: v for k, v in
                          {n: (1.0 - best_wa[0]) / max(len(window_model_names), 1)
                           for n in window_model_names}.items()
                          if k in all_val_scores}
            if has_temporal and "Temporal" in all_val_scores:
                val_weights["Temporal"] = best_wa[0]
            wa_val = weighted_ensemble(all_val_scores, val_weights)
            wa_val_smooth = sliding_window_smooth(wa_val, window=5)

        m_wa_smooth = compute_metrics(
            y_test, wa_smooth, f"WA(t={best_wa[0]:.1f})+smooth(5)",
            val_normal_scores=wa_val_smooth, val_percentile=95)
        all_results.append(m_wa_smooth)

        f1v = m_wa_smooth.get('f1_val', 0)
        print(f"  WA(t={best_wa[0]:.1f})+smooth(5): PR-AUC={m_wa_smooth['pr_auc']:.4f}  "
              f"F1opt={m_wa_smooth['f1_opt']:.4f}  F1val={f1v:.4f}  "
              f"Rec@1%={m_wa_smooth['rec_fpr1']:.4f}")

    # ==================================================================
    # Per-Scenario Evaluation
    # ==================================================================
    print("\n" + "=" * 70)
    print("PER-SCENARIO RECALL BREAKDOWN")
    print("=" * 70)

    # Collect ensemble scores to evaluate per-scenario
    ensemble_candidates = {}
    # Add individual models
    for name, s in all_test_scores.items():
        ensemble_candidates[name] = s
    # Add best weighted average
    if best_wa is not None:
        ensemble_candidates[f"WA(t={best_wa[0]:.1f})"] = best_wa[1]
    # Add voting
    ensemble_candidates["Vote(union)"] = voting_ensemble(all_test_scores, y_test, mode="union")
    ensemble_candidates["Vote(majority)"] = voting_ensemble(all_test_scores, y_test, mode="majority")

    unique_scenarios = sorted(set(s for s in np.unique(scenarios_test) if s and s != ""))

    if unique_scenarios:
        # Header
        scen_short = [s[:18] for s in unique_scenarios]
        header = f"  {'Model':<20s}" + "".join(f" {s:>18s}" for s in scen_short)
        print(f"\n{header}")
        print(f"  {'-'*20}" + ("-" * 19) * len(unique_scenarios))

        per_scenario_rows = []

        for ens_name, ens_scores in ensemble_candidates.items():
            recalls = compute_per_scenario_recall(y_test, ens_scores, scenarios_test)
            row = {"method": ens_name}
            vals = []
            for scen in unique_scenarios:
                r = recalls.get(scen, float("nan"))
                row[scen] = r
                vals.append(f" {r:>17.1%}" if not np.isnan(r) else f" {'N/A':>17s}")
            per_scenario_rows.append(row)
            print(f"  {ens_name:<20s}" + "".join(vals))

        # Save per-scenario CSV
        per_scenario_df = pd.DataFrame(per_scenario_rows)
        per_scen_path = os.path.join(SAVE_DIR, "per_scenario_ensemble.csv")
        per_scenario_df.to_csv(per_scen_path, index=False)
        print(f"\n  Saved: {per_scen_path}")
    else:
        print("  No scenario labels available")

    # ==================================================================
    # Summary
    # ==================================================================
    print("\n" + "=" * 70)
    print("ENSEMBLE RESULTS SUMMARY")
    print("=" * 70)

    results_df = pd.DataFrame(all_results)
    cols = ["method", "pr_auc", "roc_auc", "f1_opt", "f1_val", "p_opt", "r_opt",
            "p_val", "r_val", "rec_fpr1"]
    cols = [c for c in cols if c in results_df.columns]

    # Sort by PR-AUC descending
    results_df = results_df.sort_values("pr_auc", ascending=False)

    print(f"\n{results_df[cols].to_string(index=False)}")

    # Save
    csv_path = os.path.join(SAVE_DIR, "ensemble_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    print("\nDone with base ensemble analysis!")

    # Continue to complementarity analysis
    complementarity_analysis(all_test_scores, y_test, scenarios_test)


# ----------------------------------------
# D. COMPLEMENTARITY ANALYSIS
# ----------------------------------------

def complementarity_analysis(
    all_test_scores: dict[str, np.ndarray],
    y_test: np.ndarray,
    scenarios_test: np.ndarray,
):
    """
    Analyse how different models complement each other:
    1. Complementarity matrix (TP overlap between model pairs)
    2. Per-scenario complementarity breakdown
    3. Strategy comparison plot
    """
    import matplotlib
    matplotlib.use("Agg")

    # PLOT_DIR imported from config
    os.makedirs(PLOT_DIR, exist_ok=True)

    print("\n" + "=" * 70)
    print("D. COMPLEMENTARITY ANALYSIS")
    print("=" * 70)

    model_names = list(all_test_scores.keys())
    n_models = len(model_names)

    # Get F1-optimal predictions per model
    model_preds = {}
    model_thresholds = {}
    for name, scores in all_test_scores.items():
        thr, f1 = find_f1_threshold(y_test, scores)
        valid = ~np.isnan(scores)
        preds = np.zeros(len(y_test), dtype=int)
        preds[valid] = (scores[valid] >= thr).astype(int)
        model_preds[name] = preds
        model_thresholds[name] = thr

    attack_mask = y_test == 1
    n_attacks = attack_mask.sum()

    # ---- 1. Complementarity matrix ----
    print(f"\n  Pairwise Complementarity (n_attacks={n_attacks}):")
    print(f"  {'':>15s}", end="")
    for name in model_names:
        print(f" {name[:10]:>10s}", end="")
    print()

    comp_rows = []
    for i, name_a in enumerate(model_names):
        preds_a = model_preds[name_a]
        tp_a = (preds_a == 1) & attack_mask
        row = {"model": name_a, "TP": int(tp_a.sum())}
        print(f"  {name_a[:15]:<15s}", end="")

        for j, name_b in enumerate(model_names):
            preds_b = model_preds[name_b]
            tp_b = (preds_b == 1) & attack_mask

            if i == j:
                val = tp_a.sum()
                print(f" {val:>10d}", end="")
                row[f"overlap_{name_b}"] = int(val)
            else:
                overlap = (tp_a & tp_b).sum()
                only_a = (tp_a & ~tp_b).sum()
                only_b = (~tp_a & tp_b).sum()
                # Jaccard-like complementarity: unique detections / union
                union = (tp_a | tp_b).sum()
                complementarity = (only_a + only_b) / max(union, 1)
                print(f" {overlap:>10d}", end="")
                row[f"overlap_{name_b}"] = int(overlap)
                row[f"only_{name_a}_vs_{name_b}"] = int(only_a)

        comp_rows.append(row)
        print()

    comp_df = pd.DataFrame(comp_rows)
    comp_path = os.path.join(SAVE_DIR, "complementarity_matrix.csv")
    comp_df.to_csv(comp_path, index=False)
    print(f"\n  Saved: {comp_path}")

    # ---- Unique detection analysis ----
    print("\n  Unique Detections (attacks caught by ONLY this model):")
    all_tp_combined = np.zeros(len(y_test), dtype=bool)
    for preds in model_preds.values():
        all_tp_combined |= (preds == 1)

    for name, preds in model_preds.items():
        tp_this = (preds == 1) & attack_mask
        others_tp = np.zeros(len(y_test), dtype=bool)
        for other_name, other_preds in model_preds.items():
            if other_name != name:
                others_tp |= (other_preds == 1) & attack_mask
        unique = (tp_this & ~others_tp).sum()
        print(f"    {name:<15s}: {unique:>3d} unique / {tp_this.sum():>3d} total TP "
              f"({unique/max(tp_this.sum(),1)*100:.1f}% unique)")

    # ---- 2. Per-scenario complementarity ----
    print("\n  Per-Scenario Complementarity:")
    unique_scenarios = sorted(set(s for s in np.unique(scenarios_test) if s and s != ""))

    scen_comp_rows = []
    for scen in unique_scenarios:
        scen_mask = (scenarios_test == scen) & attack_mask
        if scen_mask.sum() == 0:
            continue
        row = {"scenario": scen, "n_attack": int(scen_mask.sum())}
        for name in model_names:
            recall = model_preds[name][scen_mask].mean()
            row[f"{name}_recall"] = float(recall)

        # Union recall
        union_pred = np.zeros(len(y_test), dtype=bool)
        for preds in model_preds.values():
            union_pred |= (preds == 1)
        row["union_recall"] = float(union_pred[scen_mask].mean())

        scen_comp_rows.append(row)

    scen_comp_df = pd.DataFrame(scen_comp_rows)
    scen_comp_path = os.path.join(SAVE_DIR, "complementarity_per_scenario.csv")
    scen_comp_df.to_csv(scen_comp_path, index=False)
    print(f"  Saved: {scen_comp_path}")

    # Print per-scenario table
    print(f"\n  {'Scenario':<25s}", end="")
    for name in model_names:
        print(f" {name[:8]:>8s}", end="")
    print(f" {'Union':>8s}")
    for _, row in scen_comp_df.iterrows():
        print(f"  {row['scenario'][:25]:<25s}", end="")
        for name in model_names:
            print(f" {row[f'{name}_recall']:>8.1%}", end="")
        print(f" {row['union_recall']:>8.1%}")

    # ---- 3. Complementarity heatmap plot ----
    print("\n  Generating complementarity heatmap...")
    _plot_complementarity_heatmap(model_names, model_preds, attack_mask)

    # ---- 4. Strategy comparison bar chart ----
    print("\n  Generating strategy comparison plot...")
    _plot_strategy_comparison(all_test_scores, y_test)


def _plot_complementarity_heatmap(model_names, model_preds, attack_mask):
    """Plot complementarity heatmap showing unique detections between pairs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # PLOT_DIR imported from config
    n = len(model_names)

    # Build overlap matrix (Jaccard similarity)
    jaccard = np.zeros((n, n))
    for i, a in enumerate(model_names):
        tp_a = (model_preds[a] == 1) & attack_mask
        for j, b in enumerate(model_names):
            tp_b = (model_preds[b] == 1) & attack_mask
            intersection = (tp_a & tp_b).sum()
            union = (tp_a | tp_b).sum()
            jaccard[i, j] = intersection / max(union, 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(jaccard, cmap="YlGnBu", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Jaccard Similarity (TP overlap)")

    ax.set_xticks(range(n))
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(model_names, fontsize=9)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{jaccard[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if jaccard[i,j] > 0.6 else "black")

    ax.set_title("Model Complementarity: Jaccard Similarity of True Positives")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "ensemble_01_complementarity.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def _plot_strategy_comparison(all_test_scores, y_test):
    """Bar chart comparing ensemble strategies."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # PLOT_DIR imported from config

    strategies = {}

    # 1. Equal-weight mean
    n_models = len(all_test_scores)
    equal_weights = {name: 1.0 / n_models for name in all_test_scores}
    strategies["Equal Weight"] = weighted_ensemble(all_test_scores, equal_weights)

    # 2. Temporal-heavy weighted
    window_names = [n for n in all_test_scores if n != "Temporal"]
    has_temporal = "Temporal" in all_test_scores
    if has_temporal:
        opt_weights = {name: 0.1 for name in window_names}
        opt_weights["Temporal"] = 0.6
        strategies["Temporal-Heavy"] = weighted_ensemble(all_test_scores, opt_weights)

    # 3. Voting union
    strategies["Vote (Union)"] = voting_ensemble(all_test_scores, y_test, mode="union")

    # 4. Voting majority
    strategies["Vote (Majority)"] = voting_ensemble(all_test_scores, y_test, mode="majority")

    # 5. Best individual (Temporal if available)
    if has_temporal:
        strategies["Best Individual"] = all_test_scores["Temporal"]
    else:
        best_name = max(all_test_scores.keys(),
                        key=lambda k: compute_metrics(y_test, all_test_scores[k])["pr_auc"])
        strategies[f"Best ({best_name})"] = all_test_scores[best_name]

    # Compute metrics for all strategies
    metrics_list = []
    for name, scores in strategies.items():
        m = compute_metrics(y_test, scores, name)
        metrics_list.append(m)

    metrics_df = pd.DataFrame(metrics_list)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))

    metric_cols = ["pr_auc", "roc_auc", "f1_opt", "rec_fpr1"]
    metric_labels = ["PR-AUC", "ROC-AUC", "F1 (opt)", "Recall@FPR1%"]
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    x = np.arange(len(strategies))
    width = 0.18

    for i, (col, label, color) in enumerate(zip(metric_cols, metric_labels, colors)):
        vals = metrics_df[col].values
        ax.bar(x + i * width, vals, width, label=label, color=color, alpha=0.85)

    ax.set_xlabel("Ensemble Strategy")
    ax.set_ylabel("Score")
    ax.set_title("Ensemble Strategy Comparison")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(list(strategies.keys()), rotation=30, ha="right", fontsize=9)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "ensemble_02_strategy_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


if __name__ == "__main__":
    main()
