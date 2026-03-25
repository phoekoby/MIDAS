"""Build a single joined feature dataset from per-modality parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY_COLUMNS = ["window_start", "entity_namespace"]


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["entity_namespace"] = df["entity_namespace"].fillna("unknown").astype(str)
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True, errors="coerce")
    df = df.dropna(subset=["window_start"])
    df["window_start"] = df["window_start"].dt.tz_convert(None)
    return df


def load_modality(path: Path, modality: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {modality} file: {path}")

    df = pd.read_parquet(path)
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{modality}: missing key columns: {missing}")

    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    if not feat_cols:
        raise ValueError(f"{modality}: no feat_* columns in {path}")

    return normalize_keys(df[KEY_COLUMNS + feat_cols])


def merge_modalities(frames: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    joined: pd.DataFrame | None = None

    for modality, df in frames:
        if joined is None:
            joined = df
            continue

        overlap = sorted((set(joined.columns) & set(df.columns)) - set(KEY_COLUMNS))
        if overlap:
            # Keep existing names in joined and suffix only conflicting columns.
            df = df.rename(columns={c: f"{c}_{modality}" for c in overlap})

        joined = joined.merge(df, on=KEY_COLUMNS, how="outer")

    if joined is None:
        return pd.DataFrame(columns=KEY_COLUMNS)

    feat_cols = [c for c in joined.columns if c.startswith("feat_")]
    joined[feat_cols] = joined[feat_cols].fillna(0.0)

    joined = joined.sort_values(KEY_COLUMNS).drop_duplicates(KEY_COLUMNS).reset_index(drop=True)
    return joined


def resolve_audit_path(audit_arg: str) -> Path:
    primary = Path(audit_arg)
    if primary.exists():
        return primary

    legacy = Path("audit_features.parquet")
    if primary == Path("dataset/audit_features.parquet") and legacy.exists():
        return legacy

    return primary


def main() -> None:
    parser = argparse.ArgumentParser(description="Join modality feature parquet files")
    parser.add_argument("--audit", default="dataset/audit_features.parquet")
    parser.add_argument("--log", default="dataset/log_features.parquet")
    parser.add_argument("--network", default="dataset/network_features.parquet")
    parser.add_argument("--metric", default="dataset/metric_features.parquet")
    parser.add_argument("--out", default="dataset/features_joined.parquet")
    args = parser.parse_args()

    audit_path = resolve_audit_path(args.audit)
    frames = [
        ("audit", load_modality(audit_path, "audit")),
        ("logs", load_modality(Path(args.log), "logs")),
        ("network", load_modality(Path(args.network), "network")),
        ("metrics", load_modality(Path(args.metric), "metrics")),
    ]

    joined = merge_modalities(frames)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(out_path, index=False)

    print(f"Saved: {out_path}")
    print(f"Rows: {len(joined)}")
    print(f"Namespaces: {joined['entity_namespace'].nunique() if not joined.empty else 0}")
    print(f"Columns: {len(joined.columns)}")


if __name__ == "__main__":
    main()
