"""
feature_engineering.py — Wide Temporal Feature Engineering + Selection
=============================================================================

Strategy: "wide generation → smart selection":
  1. Generate temporal features for ALL base features (delta, z-score, pct_change, acceleration)
  2. Select the best via mutual information + tree-based importance
  3. Feed the selected set into the model

References:
  - tsfresh (Christ et al., 2018) — automatic generation + relevance selection
  - MTAD-GAT (Zhao et al., 2020) — rolling features as an alternative to RNN
  - In anomaly detection, z-score is often more informative than absolute values:
    "5 restarts" may be normal, but "4 more than usual" is an anomaly

Использование:
  df = pd.read_parquet("dataset/features_labeled.parquet")
  df_wide = add_wide_temporal_features(df)           # ~71 * 6 = 426 new features
  selected = select_features(df_wide, top_k=50)      # отбор лучших
  df_final = df_wide[KEY_COLS + selected]
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Constants

WINDOW = 5          # rolling window (5 * 5min = 25 min context)
WINDOW_LONG = 12    # long window (12 * 5min = 1 hour context)
EPS = 1e-8          # numerical stability


# PART 1: Wide temporal feature generation

def _compute_temporal_for_group(
    group: pd.DataFrame,
    base_features: list[str],
    window_short: int = WINDOW,
    window_long: int = WINDOW_LONG,
) -> pd.DataFrame:
    """
    Compute all temporal features for a single namespace group (sorted by time).

    For each base feature generates:
      - {feat}_delta         : x[t] - x[t-1]  (sudden change)
      - {feat}_accel         : delta[t] - delta[t-1]  (change of change)
      - {feat}_zscore        : (x[t] - rmean) / rstd  (deviation from recent norm)
      - {feat}_pct_change    : x[t] / x[t-1] - 1  (relative change)
      - {feat}_rmean{w}      : rolling mean over window_short
      - {feat}_rstd{w}       : rolling std over window_short (volatility)
      - {feat}_rmax{w}       : rolling max over window_short (peak detection)
      - {feat}_rmin{w}       : rolling min over window_short (valley detection)
      - {feat}_range{w}      : rmax - rmin (amplitude)
      - {feat}_rmean{wl}     : long-window rolling mean (baseline)
      - {feat}_trend         : rmean_short - rmean_long (short vs long trend)
    """
    result = pd.DataFrame(index=group.index)
    ws = window_short
    wl = window_long

    for feat in base_features:
        if feat not in group.columns:
            continue
        col = group[feat].astype(np.float64)

        # Point-to-point changes
        delta = col.diff().fillna(0.0)
        result[f"{feat}_delta"] = delta
        result[f"{feat}_accel"] = delta.diff().fillna(0.0)

        # Percentage change (safe division)
        prev = col.shift(1)
        pct = np.where(
            np.abs(prev) > EPS,
            (col.values - prev.values) / (np.abs(prev.values) + EPS),
            0.0,
        )
        result[f"{feat}_pct_change"] = pct

        # Short-window rolling stats
        rmean = col.rolling(ws, min_periods=1).mean()
        rstd = col.rolling(ws, min_periods=1).std().fillna(EPS)
        rmax = col.rolling(ws, min_periods=1).max()
        rmin = col.rolling(ws, min_periods=1).min()

        result[f"{feat}_rmean{ws}"] = rmean
        result[f"{feat}_rstd{ws}"] = rstd
        result[f"{feat}_rmax{ws}"] = rmax
        result[f"{feat}_rmin{ws}"] = rmin
        result[f"{feat}_range{ws}"] = rmax - rmin

        # Z-score: deviation from recent norm
        result[f"{feat}_zscore"] = np.where(
            rstd.values > EPS,
            (col.values - rmean.values) / (rstd.values + EPS),
            0.0,
        )

        # Long-window baseline + trend
        rmean_long = col.rolling(wl, min_periods=1).mean()
        result[f"{feat}_rmean{wl}"] = rmean_long
        result[f"{feat}_trend"] = rmean.values - rmean_long.values

    return result


def add_wide_temporal_features(
    df: pd.DataFrame,
    base_features: list[str] | None = None,
    window_short: int = WINDOW,
    window_long: int = WINDOW_LONG,
    namespace_col: str = "entity_namespace",
    time_col: str = "window_start",
) -> pd.DataFrame:
    """
    Add ALL temporal features for ALL base features.
    Per-namespace computation: no cross-namespace leakage.

    Returns DataFrame with ~71 * 12 = 852 new columns + originals.
    """
    if base_features is None:
        from src.config import ALL_FEATURES
        base_features = ALL_FEATURES

    existing = [f for f in base_features if f in df.columns]
    if not existing:
        raise ValueError(f"No base features found. Expected: {base_features[:3]}...")

    # Sort by namespace + time
    df = df.sort_values([namespace_col, time_col]).reset_index(drop=True)

    # Compute per namespace
    parts = []
    for _ns, group in df.groupby(namespace_col, sort=False):
        part = _compute_temporal_for_group(group, existing, window_short, window_long)
        parts.append(part)

    temporal_df = pd.concat(parts).sort_index()

    # Merge
    result = pd.concat([df, temporal_df], axis=1)
    return result


# Backward compatibility: old API
def add_temporal_features(
    df: pd.DataFrame,
    base_features: list[str] | None = None,
    window: int = WINDOW,
    namespace_col: str = "entity_namespace",
    time_col: str = "window_start",
) -> pd.DataFrame:
    """Legacy API: generates only delta/rmean/rstd for selected features."""
    if base_features is None:
        base_features = _COMPAT_ROLLING_BASE

    existing = [f for f in base_features if f in df.columns]
    if not existing:
        raise ValueError(f"No base features found. Expected: {base_features[:3]}...")

    df = df.sort_values([namespace_col, time_col]).reset_index(drop=True)

    parts = []
    for _ns, group in df.groupby(namespace_col, sort=False):
        result = pd.DataFrame(index=group.index)
        for feat in existing:
            if feat not in group.columns:
                continue
            col = group[feat]
            result[f"{feat}_delta"] = col.diff().fillna(0.0)
            result[f"{feat}_rmean{window}"] = col.rolling(window, min_periods=1).mean()
            result[f"{feat}_rstd{window}"] = col.rolling(window, min_periods=1).std().fillna(0.0)
        parts.append(result)

    temporal_df = pd.concat(parts).sort_index()
    return pd.concat([df, temporal_df], axis=1)


# Legacy base features for backward compat
_COMPAT_ROLLING_BASE = [
    "feat_exec_events_count", "feat_secrets_access_count",
    "feat_denied_count", "feat_rbac_change_count", "feat_falco_alerts",
    "feat_error_count",
    "feat_cluster_cpu_spike", "feat_cluster_net_bytes_out", "feat_deployment_deficit",
    "feat_syn_count", "feat_external_egress", "feat_lateral_flow_count",
]


# PART 2: Feature Selection

def select_features_mi(
    df: pd.DataFrame,
    label_col: str = "label",
    top_k: int = 50,
    feature_prefix: str = "feat_",
) -> pd.DataFrame:
    """
    Select top-K features by Mutual Information with the label.

    Returns DataFrame with columns: feature, mi_score, rank.
    """
    from sklearn.feature_selection import mutual_info_classif

    feat_cols = [c for c in df.columns if c.startswith(feature_prefix)]
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found")

    X = df[feat_cols].fillna(0.0).values
    y = df[label_col].values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi_scores = mutual_info_classif(X, y, random_state=42, n_neighbors=5)

    results = pd.DataFrame({
        "feature": feat_cols,
        "mi_score": mi_scores,
    }).sort_values("mi_score", ascending=False).reset_index(drop=True)
    results["rank"] = range(1, len(results) + 1)

    return results.head(top_k) if top_k else results


def select_features_tree(
    df: pd.DataFrame,
    label_col: str = "label",
    top_k: int = 50,
    feature_prefix: str = "feat_",
) -> pd.DataFrame:
    """
    Select top-K features by Random Forest feature importance.
    Handles class imbalance via class_weight='balanced'.

    Returns DataFrame with columns: feature, importance, rank.
    """
    from sklearn.ensemble import RandomForestClassifier

    feat_cols = [c for c in df.columns if c.startswith(feature_prefix)]
    X = df[feat_cols].fillna(0.0).values
    y = df[label_col].values

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X, y)

    results = pd.DataFrame({
        "feature": feat_cols,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    results["rank"] = range(1, len(results) + 1)

    return results.head(top_k) if top_k else results


def combined_feature_ranking(
    df: pd.DataFrame,
    label_col: str = "label",
    top_k: int = 50,
    feature_prefix: str = "feat_",
) -> pd.DataFrame:
    """
    Combined ranking: average of MI rank and RF rank.
    More robust than either method alone.

    Returns DataFrame: feature, mi_score, mi_rank, rf_importance, rf_rank, combined_rank.
    """
    mi = select_features_mi(df, label_col, top_k=0, feature_prefix=feature_prefix)
    rf = select_features_tree(df, label_col, top_k=0, feature_prefix=feature_prefix)

    mi = mi.rename(columns={"mi_score": "mi_score", "rank": "mi_rank"})
    rf = rf.rename(columns={"importance": "rf_importance", "rank": "rf_rank"})

    merged = mi.merge(rf[["feature", "rf_importance", "rf_rank"]], on="feature")
    merged["avg_rank"] = (merged["mi_rank"] + merged["rf_rank"]) / 2
    merged = merged.sort_values("avg_rank").reset_index(drop=True)
    merged["combined_rank"] = range(1, len(merged) + 1)

    return merged.head(top_k) if top_k else merged


def plot_feature_importance_comparison(
    ranking_df: pd.DataFrame,
    top_k: int = 40,
    output_path: str | None = None,
):
    """
    Dual-axis plot: MI score vs RF importance for top-K features.
    Great for thesis — shows which features both methods agree on.
    """
    import matplotlib.pyplot as plt

    df = ranking_df.head(top_k)

    fig, ax1 = plt.subplots(figsize=(14, max(8, top_k * 0.3)))

    # MI scores (blue bars)
    y_pos = range(len(df))
    mi_normalized = df["mi_score"] / (df["mi_score"].max() + EPS)
    ax1.barh(y_pos, mi_normalized, alpha=0.6, color="steelblue", label="MI score (normalized)")
    ax1.set_xlabel("Normalized Score")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df["feature"], fontsize=8)
    ax1.invert_yaxis()

    # RF importance (red bars, overlaid)
    rf_normalized = df["rf_importance"] / (df["rf_importance"].max() + EPS)
    ax1.barh(y_pos, -rf_normalized, alpha=0.6, color="indianred", label="RF importance (normalized)")

    ax1.axvline(x=0, color="black", linewidth=0.5)
    ax1.legend(loc="lower right")
    ax1.set_title(f"Feature Importance: MI vs Random Forest (top {top_k})")

    # Highlight temporal features
    for i, feat in enumerate(df["feature"]):
        base_suffixes = ["_delta", "_accel", "_zscore", "_pct_change",
                         "_rmean", "_rstd", "_rmax", "_rmin", "_range", "_trend"]
        if any(s in feat for s in base_suffixes):
            ax1.get_yticklabels()[i].set_color("darkgreen")
            ax1.get_yticklabels()[i].set_fontweight("bold")

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.close(fig)
    return fig


# PART 3: Per-modality temporal feature names (for config.py integration)

TEMPORAL_SUFFIXES = [
    "_delta", "_accel", "_pct_change",
    f"_rmean{WINDOW}", f"_rstd{WINDOW}", f"_rmax{WINDOW}", f"_rmin{WINDOW}",
    f"_range{WINDOW}", "_zscore",
    f"_rmean{WINDOW_LONG}", "_trend",
]


def get_wide_feature_names(base_features: list[str] | None = None) -> list[str]:
    """Return all temporal feature names for given base features."""
    if base_features is None:
        from src.config import ALL_FEATURES
        base_features = ALL_FEATURES
    return [f"{feat}{suf}" for feat in base_features for suf in TEMPORAL_SUFFIXES]


def get_wide_feature_count(base_features: list[str] | None = None) -> int:
    """Total number of temporal features."""
    return len(get_wide_feature_names(base_features))


# PART 4: Convenience — build enriched dataset pipeline

def build_enriched_dataset(
    input_path: str,
    output_path: str | None = None,
    run_selection: bool = True,
    top_k: int = 80,
    label_col: str = "label",
) -> pd.DataFrame:
    """
    Full pipeline: load parquet → add temporal features → optionally select top-K.

    Args:
        input_path: path to features_labeled.parquet
        output_path: if set, save enriched dataset
        run_selection: if True, run combined ranking and print results
        top_k: number of features to select (0 = all)
        label_col: label column name

    Returns:
        Enriched DataFrame
    """
    print(f"Loading: {input_path}")
    df = pd.read_parquet(input_path)
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")

    print("Adding wide temporal features...")
    df_wide = add_wide_temporal_features(df)
    feat_cols = [c for c in df_wide.columns if c.startswith("feat_")]
    print(f"  Total feature columns: {len(feat_cols)}")

    if run_selection and label_col in df_wide.columns:
        print(f"\nRunning combined feature ranking (top {top_k})...")
        ranking = combined_feature_ranking(df_wide, label_col, top_k=top_k)
        print("\n  Top 30 features:")
        for _, row in ranking.head(30).iterrows():
            marker = " *" if any(s in row["feature"] for s in ["_delta", "_zscore", "_trend"]) else ""
            print(f"    #{int(row['combined_rank']):2d}  {row['feature']:<45s}  "
                  f"MI={row['mi_score']:.4f}  RF={row['rf_importance']:.4f}{marker}")

        # Save ranking
        if output_path:
            rank_path = output_path.replace(".parquet", "_feature_ranking.csv")
            ranking.to_csv(rank_path, index=False)
            print(f"\n  Ranking saved: {rank_path}")

    if output_path:
        df_wide.to_parquet(output_path, index=False)
        print(f"\nSaved enriched dataset: {output_path}")
        print(f"  Rows: {len(df_wide)}, Columns: {len(df_wide.columns)}")

    return df_wide


# CLI

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Wide temporal feature engineering + selection")
    parser.add_argument("--input", default="dataset/features_labeled.parquet",
                        help="Input parquet with base features + labels")
    parser.add_argument("--output", default=None,
                        help="Output path for enriched dataset (default: input_wide.parquet)")
    parser.add_argument("--top-k", type=int, default=80,
                        help="Number of features to select (0=all)")
    parser.add_argument("--no-selection", action="store_true",
                        help="Skip feature selection (just generate)")
    parser.add_argument("--plot", default=None,
                        help="Path to save feature importance plot")
    args = parser.parse_args()

    output = args.output or args.input.replace(".parquet", "_wide.parquet")

    df_wide = build_enriched_dataset(
        input_path=args.input,
        output_path=output,
        run_selection=not args.no_selection,
        top_k=args.top_k,
    )

    if args.plot and not args.no_selection:
        ranking = combined_feature_ranking(df_wide, top_k=args.top_k)
        plot_feature_importance_comparison(ranking, top_k=min(40, args.top_k), output_path=args.plot)

    # Summary stats
    temporal_cols = [c for c in df_wide.columns
                     if any(s in c for s in ["_delta", "_zscore", "_trend", "_accel", "_pct_change"])]
    print(f"\n{'='*60}")
    print("Summary:")
    print("  Base features:     71")
    print(f"  Temporal features: {len(temporal_cols)}")
    print(f"  Total feat_ cols:  {len([c for c in df_wide.columns if c.startswith('feat_')])}")
    print(f"  Rows:              {len(df_wide)}")
