"""
export_dataset.py — Полный экспорт датасета для обучения модели.
=================================================================

Шаги:
  1. Экспорт 4 feature таблиц из ClickHouse → parquet
  2. Join 4 модальностей → features_joined.parquet
  3. Наложение меток из attack_labels.csv → features_labeled.parquet

Требования:
  - kubectl port-forward -n ae-monitoring svc/clickstack-clickhouse 9000:9000
  - env CLICKHOUSE_PASSWORD=<пароль>  (или --password)

Использование:
  python collect_dataset/export_dataset.py
  python collect_dataset/export_dataset.py --hours 168
  python collect_dataset/export_dataset.py --from "2026-03-01" --to "2026-03-07"
  python collect_dataset/export_dataset.py --skip-export   # только join + labels
  python collect_dataset/export_dataset.py --skip-labels   # только export + join
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

# ── Пути ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent          # MIDAS/
PARSERS_DIR = Path(__file__).parent / "parsers"
DATASET_DIR = ROOT / "dataset"
LABELS_FILE = ROOT / "attacks" / "attack_labels.csv"

PARQUET = {
    "audit":   DATASET_DIR / "audit_features.parquet",
    "logs":    DATASET_DIR / "log_features.parquet",
    "network": DATASET_DIR / "network_features.parquet",
    "metrics": DATASET_DIR / "metric_features.parquet",
}

JOINED_OUT  = DATASET_DIR / "features_joined.parquet"
LABELED_OUT = DATASET_DIR / "features_labeled.parquet"

KEY_COLUMNS = ["window_start", "entity_namespace"]


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export labeled multi-modal dataset from ClickHouse",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--host",     default="localhost",
                   help="ClickHouse host (default: localhost via port-forward)")
    p.add_argument("--password", default=os.getenv("CLICKHOUSE_PASSWORD", ""),
                   help="ClickHouse password (default: $CLICKHOUSE_PASSWORD)")
    p.add_argument("--hours",    type=int, default=168,
                   help="Глубина данных в часах (default: 168 = 7 дней)")
    p.add_argument("--from",     dest="from_dt",
                   help='Явный старт, например "2026-03-01 00:00:00"')
    p.add_argument("--to",       dest="to_dt",
                   help='Явный конец, например "2026-03-07 23:59:59"')
    p.add_argument("--skip-export", action="store_true",
                   help="Пропустить экспорт из ClickHouse, использовать готовые parquet")
    p.add_argument("--skip-labels", action="store_true",
                   help="Пропустить наложение меток, сохранить только joined датасет")
    p.add_argument("--modalities", nargs="+",
                   choices=["audit", "logs", "network", "metrics"],
                   default=["audit", "logs", "network", "metrics"],
                   help="Какие модальности экспортировать (default: все)")
    return p.parse_args()


# ── Шаг 1: Экспорт из ClickHouse ─────────────────────────────────────────────
def run_parser(script_name: str, host: str, password: str,
               hours: int, from_dt: str | None, to_dt: str | None,
               out: Path, extra: list[str] | None = None) -> None:
    script = PARSERS_DIR / script_name
    env = {**os.environ, "CLICKHOUSE_PASSWORD": password}

    cmd = [sys.executable, str(script), "--host", host, "--out", str(out)]
    if from_dt and to_dt:
        cmd += ["--from", from_dt, "--to", to_dt]
    else:
        cmd += ["--hours", str(hours)]
    if extra:
        cmd += extra

    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"Парсер завершился с ошибкой: {script_name}")


def export_all(args: argparse.Namespace) -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    parsers = {
        "audit":   ("audit_parser.py",   []),
        "logs":    ("log_parser.py",      ["--save-templates",
                                           str(DATASET_DIR / "log_templates.json")]),
        "network": ("network_parser.py",  []),
        "metrics": ("metric_parser.py",   []),
    }

    for modality in args.modalities:
        script, extra = parsers[modality]
        out = PARQUET[modality]
        print(f"\n[{modality.upper()}] → {out.name}")
        run_parser(script, args.host, args.password,
                   args.hours, args.from_dt, args.to_dt, out, extra)
        print(f"  Готово: {out}")


# ── Шаг 2: Join модальностей ──────────────────────────────────────────────────
def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["entity_namespace"] = df["entity_namespace"].fillna("unknown").astype(str)
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True, errors="coerce")
    df = df.dropna(subset=["window_start"])
    df["window_start"] = df["window_start"].dt.tz_convert(None)
    return df


def load_modality(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден ({name}): {path}")
    df = pd.read_parquet(path)
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: отсутствуют ключевые колонки: {missing}")
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    if not feat_cols:
        raise ValueError(f"{name}: нет feat_* колонок в {path}")
    return normalize_keys(df[KEY_COLUMNS + feat_cols])


def join_modalities() -> pd.DataFrame:
    joined: pd.DataFrame | None = None

    for name, path in PARQUET.items():
        if not path.exists():
            print(f"  WARN: {path.name} не найден, пропускаем {name}")
            continue

        df = load_modality(path, name)
        print(f"  {name:<8}: {len(df):>6} строк, "
              f"{df['entity_namespace'].nunique()} namespace")

        if joined is None:
            joined = df
            continue

        overlap = sorted((set(joined.columns) & set(df.columns)) - set(KEY_COLUMNS))
        if overlap:
            df = df.rename(columns={c: f"{c}_{name}" for c in overlap})

        joined = joined.merge(df, on=KEY_COLUMNS, how="outer")

    if joined is None or joined.empty:
        raise RuntimeError("Нет данных для джойна")

    feat_cols = [c for c in joined.columns if c.startswith("feat_")]
    joined[feat_cols] = joined[feat_cols].fillna(0.0)
    joined = (joined
              .sort_values(KEY_COLUMNS)
              .drop_duplicates(KEY_COLUMNS)
              .reset_index(drop=True))
    return joined


# ── Шаг 3: Наложение меток ───────────────────────────────────────────────────
def apply_labels(features: pd.DataFrame) -> pd.DataFrame:
    if not LABELS_FILE.exists():
        print(f"  WARN: {LABELS_FILE} не найден — метки не применяются")
        features["label"] = 0
        features["mitre"] = ""
        return features

    labels = pd.read_csv(LABELS_FILE, parse_dates=["start_utc", "end_utc"])
    # Убираем timezone если есть, чтобы сравнивать с features
    for col in ["start_utc", "end_utc"]:
        if labels[col].dt.tz is not None:
            labels[col] = labels[col].dt.tz_convert(None)

    features = features.copy()
    features["label"] = 0
    features["mitre"] = ""
    features["scenario"] = ""

    # Все сценарии (включая control типа OOM) — аномалии, которые модель должна обнаруживать.
    # Классификация "атака vs operational incident" — задача следующего уровня (L2/L3).
    for _, row in labels.iterrows():
        mask = (
            (features["window_start"] >= row["start_utc"]) &
            (features["window_start"] <= row["end_utc"]) &
            (features["entity_namespace"] == row["namespace"])
        )
        features.loc[mask, "label"] = 1
        features.loc[mask, "mitre"] = row["mitre_technique"]
        features.loc[mask, "scenario"] = row["scenario"]

    n_attack = features["label"].sum()
    n_normal = (features["label"] == 0).sum()
    print(f"  Аномалии: {n_attack} окон")
    print(f"  Норма:    {n_normal} окон")
    print(f"  Imbalance ratio: 1:{n_normal // max(n_attack, 1)}")

    if n_attack == 0:
        print("  WARN: ни одно окно не помечено как атака!")
        print("        Проверь временны́е метки в attack_labels.csv и данные в ClickHouse")

    mitre_dist = features[features["label"] == 1]["mitre"].value_counts()
    if not mitre_dist.empty:
        print("\n  Распределение по техникам MITRE:")
        for tech, cnt in mitre_dist.items():
            print(f"    {tech}: {cnt} окон")

    return features


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  MIDAS — Dataset Export")
    print("=" * 60)

    # ── Шаг 1: Экспорт из ClickHouse ─────────────────────────────────────────
    if not args.skip_export:
        print("\n[ШАГ 1] Экспорт из ClickHouse...")
        if not args.password:
            print("  WARN: CLICKHOUSE_PASSWORD не задан и --password не передан")
            print("        Задай: export CLICKHOUSE_PASSWORD='<пароль>'")
        export_all(args)
    else:
        print("\n[ШАГ 1] Пропускаем экспорт (--skip-export)")

    # ── Шаг 2: Join ──────────────────────────────────────────────────────────
    print("\n[ШАГ 2] Объединение модальностей...")
    joined = join_modalities()
    JOINED_OUT.parent.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(JOINED_OUT, index=False)
    print(f"\n  Сохранено: {JOINED_OUT}")
    print(f"  Итого строк:   {len(joined)}")
    print(f"  Итого колонок: {len(joined.columns)}")
    print(f"  Namespace:     {joined['entity_namespace'].nunique()}")
    period_min = joined["window_start"].min()
    period_max = joined["window_start"].max()
    print(f"  Период:        {period_min} → {period_max}")

    # ── Шаг 3: Метки ─────────────────────────────────────────────────────────
    if not args.skip_labels:
        print("\n[ШАГ 3] Наложение меток атак...")
        labeled = apply_labels(joined)
        labeled.to_parquet(LABELED_OUT, index=False)
        print(f"\n  Сохранено: {LABELED_OUT}")
    else:
        print("\n[ШАГ 3] Пропускаем наложение меток (--skip-labels)")

    print("\n" + "=" * 60)
    print("  Готово!")
    print(f"  Joined:  {JOINED_OUT}")
    if not args.skip_labels:
        print(f"  Labeled: {LABELED_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
