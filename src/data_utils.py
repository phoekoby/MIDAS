"""
data_utils.py — Shared data loading and splitting utilities
===================================================================

Canonical data loading for the MIDAS project.
All training, ablation, ensemble, and evaluation scripts should
use this module instead of duplicating the split logic.

Split strategy:
  - Normal data: 70% train / 15% val / 15% test (temporal order preserved)
  - Attacks: 50% to train (for DeepSAD fine-tuning) / 50% to test (evaluation)
  - Val stays pure-normal (for threshold calibration)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from src.config import (
    PROJECT_ROOT,
    ALL_FEATURES,
    ALL_FEATURES_EXT,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    SAVE_DIR,
    Z_AUDIT,
    Z_LOGS,
    Z_METRICS,
    Z_NETWORK,
)

SEED = 42
CLIP = 10.0

_PROJECT_ROOT = str(PROJECT_ROOT)
_DATA_PATH = os.path.join(_PROJECT_ROOT, "dataset", "features_labeled.parquet")


def load_and_split(
    use_extended: bool = False,
    use_wide: bool = False,
    top_k: int = 80,
    verbose: bool = True,
) -> tuple:
    """Load dataset, split into train/val/test, and scale features.

    Args:
        use_extended: Use base + rolling temporal features (legacy mode).
        use_wide: Use base + top_k selected temporal features.
        top_k: Number of temporal features to select (only when use_wide=True).
        verbose: Print progress messages.

    Returns:
        (X, y, train_idx, val_idx, test_idx, scaler, feature_cols,
         n_features_info, z_features_info)
    """
    df = pd.read_parquet(_DATA_PATH)
    if verbose:
        print(f"Loaded {len(df)} rows from {_DATA_PATH}")

    n_features_info = None
    z_features_info = None

    if use_wide:
        from src.config import compute_wide_dimensions
        from src.training.feature_engineering import add_wide_temporal_features, combined_feature_ranking

        if verbose:
            print("Adding wide temporal features (all base x 11 suffixes)...")
        df = add_wide_temporal_features(df)

        ranking = combined_feature_ranking(df, label_col="label", top_k=0)
        rank_path = os.path.join(SAVE_DIR, "feature_ranking_wide.csv")
        ranking.to_csv(rank_path, index=False)

        temporal_selected = []
        for _, row in ranking.iterrows():
            feat = row["feature"]
            if feat in ALL_FEATURES:
                continue
            temporal_selected.append(feat)
            if len(temporal_selected) >= top_k:
                break

        feature_cols = list(ALL_FEATURES) + temporal_selected
        n_features_info, z_features_info = compute_wide_dimensions(feature_cols)
        if verbose:
            print(f"  Selected: {len(ALL_FEATURES)} base + {len(temporal_selected)} temporal")
    elif use_extended:
        from feature_engineering import add_temporal_features
        if verbose:
            print("Adding rolling/delta features (legacy)...")
        df = add_temporal_features(df)
        feature_cols = ALL_FEATURES_EXT
    else:
        feature_cols = list(ALL_FEATURES)

    missing = [f for f in feature_cols if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in dataset: {missing}")

    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # --- Split ---
    train_idx, val_idx, test_idx = _split_normal_attack(y)

    if verbose:
        n_atk_test = (y[test_idx] == 1).sum()
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | "
              f"Test: {len(test_idx)} (attacks: {n_atk_test})")

    # --- Scale ---
    scaler = _scale_features(
        X, train_idx, val_idx, test_idx,
        n_base=len(ALL_FEATURES),
        use_dual=(use_extended or use_wide),
    )

    X = np.clip(X, -CLIP, CLIP)

    return (X, y, train_idx, val_idx, test_idx, scaler,
            feature_cols, n_features_info, z_features_info)


def load_base(verbose: bool = True):
    """Convenience: load base features only.

    Returns:
        (df, X, y, train_idx, val_idx, test_idx, scaler)
    """
    df = pd.read_parquet(_DATA_PATH)
    if verbose:
        print(f"Loaded {len(df)} rows")

    feature_cols = list(ALL_FEATURES)
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    train_idx, val_idx, test_idx = _split_normal_attack(y)

    scaler = StandardScaler()
    X[train_idx] = scaler.fit_transform(X[train_idx])
    X[val_idx] = scaler.transform(X[val_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    if verbose:
        n_atk = (y[test_idx] == 1).sum()
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | "
              f"Test: {len(test_idx)} (attacks: {n_atk})")

    return df, X, y, train_idx, val_idx, test_idx, scaler


def get_modality_sizes(extended: bool = False):
    """Return (n_features, z_features) tuples for 4 modalities.

    Returns:
        n: (n_audit, n_logs, n_metrics, n_network)
        z: (z_audit, z_logs, z_metrics, z_network)
    """
    if extended:
        from src.config import (
            N_AUDIT_EXT,
            N_LOGS_EXT,
            N_METRICS_EXT,
            N_NETWORK_EXT,
            Z_AUDIT_EXT,
            Z_LOGS_EXT,
            Z_METRICS_EXT,
            Z_NETWORK_EXT,
        )
        return (
            (N_AUDIT_EXT, N_LOGS_EXT, N_METRICS_EXT, N_NETWORK_EXT),
            (Z_AUDIT_EXT, Z_LOGS_EXT, Z_METRICS_EXT, Z_NETWORK_EXT),
        )
    return (
        (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK),
        (Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK),
    )


# Internal helpers

def _split_normal_attack(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices: 70/15/15 normal, ALL attacks to test (unsupervised mode)."""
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

    return train_idx, val_idx, test_idx


def _scale_features(
    X: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    n_base: int,
    use_dual: bool,
):
    """Scale features in-place. Returns scaler(s)."""
    if use_dual:
        scaler_base = StandardScaler()
        base_sl = slice(0, n_base)
        X[np.ix_(train_idx, range(n_base))] = scaler_base.fit_transform(
            X[np.ix_(train_idx, range(n_base))]
        )
        X[np.ix_(val_idx, range(n_base))] = scaler_base.transform(
            X[np.ix_(val_idx, range(n_base))]
        )
        X[np.ix_(test_idx, range(n_base))] = scaler_base.transform(
            X[np.ix_(test_idx, range(n_base))]
        )

        n_ext = X.shape[1]
        scaler_temporal = QuantileTransformer(
            output_distribution="normal",
            n_quantiles=min(1000, len(train_idx)),
            subsample=len(train_idx),
        )
        X[np.ix_(train_idx, range(n_base, n_ext))] = scaler_temporal.fit_transform(
            X[np.ix_(train_idx, range(n_base, n_ext))]
        )
        X[np.ix_(val_idx, range(n_base, n_ext))] = scaler_temporal.transform(
            X[np.ix_(val_idx, range(n_base, n_ext))]
        )
        X[np.ix_(test_idx, range(n_base, n_ext))] = scaler_temporal.transform(
            X[np.ix_(test_idx, range(n_base, n_ext))]
        )
        return (scaler_base, scaler_temporal)
    else:
        scaler = StandardScaler()
        X[train_idx] = scaler.fit_transform(X[train_idx])
        X[val_idx] = scaler.transform(X[val_idx])
        X[test_idx] = scaler.transform(X[test_idx])
        return scaler
