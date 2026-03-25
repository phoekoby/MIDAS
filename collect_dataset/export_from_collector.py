"""
export_from_collector.py — Экспорт датасета из features_* таблиц коллектора.
=============================================================================

Используется когда сырые таблицы уже протухли (TTL), но коллектор успел
посчитать и сохранить признаки в ClickHouse:
  features_audit   — audit security features
  features_logs    — log anomaly features (Drain3, без tmpl_*)
  features_metrics — k8s workload + cluster metrics
  features_network — Cilium network flow features

Шаги:
  1. Читаем 4 features_* таблицы из ClickHouse
  2. Outer join по (window_start, entity_namespace)
  3. Накладываем метки из attack_labels.csv
  4. Сохраняем dataset/features_labeled.parquet

Использование:
  python collect_dataset/export_from_collector.py
  python collect_dataset/export_from_collector.py --hours 72
  python collect_dataset/export_from_collector.py --from "2026-03-10" --to "2026-03-12"
  python collect_dataset/export_from_collector.py --skip-labels
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from clickhouse_driver import Client

# ── Пути ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATASET_DIR = ROOT / "dataset"
LABELS_FILE = ROOT / "attacks" / "attack_labels.csv"
JOINED_OUT  = DATASET_DIR / "features_joined.parquet"
LABELED_OUT = DATASET_DIR / "features_labeled.parquet"

KEY_COLS = ["window_start", "entity_namespace"]

TABLES = {
    "audit":   "features_audit",
    "logs":    "features_logs",
    "metrics": "features_metrics",
    "network": "features_network",
}


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export labeled dataset directly from collector's features_* tables",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--host",     default="localhost")
    p.add_argument("--port",     type=int, default=9000)
    p.add_argument("--user",     default=os.getenv("CLICKHOUSE_USER", "otelcollector"))
    p.add_argument("--password", default=os.getenv("CLICKHOUSE_PASSWORD", ""))
    p.add_argument("--hours",    type=int, default=168,
                   help="Глубина данных в часах (default: 168 = 7 дней)")
    p.add_argument("--from",     dest="from_dt",
                   help='Явный старт, например "2026-03-10 00:00:00"')
    p.add_argument("--to",       dest="to_dt",
                   help='Явный конец, например "2026-03-12 00:00:00"')
    p.add_argument("--skip-labels", action="store_true",
                   help="Не накладывать метки, сохранить только joined датасет")
    p.add_argument("--modalities", nargs="+",
                   choices=list(TABLES.keys()),
                   default=list(TABLES.keys()),
                   help="Какие модальности экспортировать (default: все)")
    return p.parse_args()


# ── ClickHouse ────────────────────────────────────────────────────────────────
def get_client(args: argparse.Namespace) -> Client:
    return Client(
        host=args.host, port=args.port,
        user=args.user, password=args.password,
        connect_timeout=10, send_receive_timeout=120,
    )


def read_table(client: Client, table: str,
               start: datetime, end: datetime) -> pd.DataFrame:
    query = f"""
        SELECT *
        FROM {table}
        WHERE window_start >= %(start)s
          AND window_start <  %(end)s
    """
    data, cols = client.execute(
        query,
        {"start": start.replace(tzinfo=None), "end": end.replace(tzinfo=None)},
        with_column_types=True,
    )
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(data, columns=col_names)

    if df.empty:
        return df

    # Нормализуем ключи
    df["entity_namespace"] = df["entity_namespace"].fillna("unknown").astype(str)
    df["window_start"] = pd.to_datetime(df["window_start"])
    if df["window_start"].dt.tz is not None:
        df["window_start"] = df["window_start"].dt.tz_convert(None)

    # Дедупликация (коллектор может дважды записать одно окно при рестарте)
    df = (df.sort_values(KEY_COLS)
            .drop_duplicates(KEY_COLS)
            .reset_index(drop=True))
    return df


# ── Join ──────────────────────────────────────────────────────────────────────
def join_modalities(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    joined: pd.DataFrame | None = None

    for name, df in frames.items():
        if df.empty:
            print(f"  {name:<8}: пусто, пропускаем")
            continue

        feat_cols = [c for c in df.columns if c.startswith("feat_")]
        df = df[KEY_COLS + feat_cols].copy()

        print(f"  {name:<8}: {len(df):>6} строк, "
              f"{df['entity_namespace'].nunique()} namespace, "
              f"{len(feat_cols)} feat_cols")

        if joined is None:
            joined = df
            continue

        # Переименовываем пересекающиеся feat_* колонки (кроме ключей)
        overlap = sorted(
            (set(joined.columns) & set(df.columns)) - set(KEY_COLS)
        )
        if overlap:
            df = df.rename(columns={c: f"{c}_{name}" for c in overlap})

        joined = joined.merge(df, on=KEY_COLS, how="outer")

    if joined is None or joined.empty:
        raise RuntimeError("Нет данных для объединения")

    feat_cols = [c for c in joined.columns if c.startswith("feat_")]
    joined[feat_cols] = joined[feat_cols].fillna(0.0)
    joined = (joined
              .sort_values(KEY_COLS)
              .drop_duplicates(KEY_COLS)
              .reset_index(drop=True))
    return joined


# ── Метки ─────────────────────────────────────────────────────────────────────
def apply_labels(features: pd.DataFrame) -> pd.DataFrame:
    if not LABELS_FILE.exists():
        print(f"  WARN: {LABELS_FILE} не найден — label=0 для всех строк")
        features["label"] = 0
        features["scenario"] = ""
        features["mitre"] = ""
        return features

    labels = pd.read_csv(
        LABELS_FILE,
        parse_dates=["start_utc", "end_utc"],
        skipinitialspace=True,
    )
    for col in ["start_utc", "end_utc"]:
        if labels[col].dt.tz is not None:
            labels[col] = labels[col].dt.tz_convert(None)

    features = features.copy()
    features["label"]    = 0
    features["scenario"] = ""
    features["mitre"]    = ""

    # Все сценарии (включая control типа OOM) — аномалии для L1 детектора.
    # Классификация "атака vs operational incident" — задача L2/L3.
    for _, row in labels.iterrows():
        # Interval-overlap: окно [W, W+60s) пересекается с атакой [start, end]
        # если W < end  AND  W+60s > start
        # Без этого короткие атаки (<60s) не попадают в окна, которые начались ДО атаки.
        # Пример: атака 12:16:26..12:16:41, окно 12:16:00..12:16:59 — нужно пометить!
        window_end = features["window_start"] + pd.Timedelta(minutes=1)
        mask = (
            (features["window_start"] <  row["end_utc"]) &
            (window_end               >  row["start_utc"]) &
            (features["entity_namespace"] == row["namespace"])
        )
        features.loc[mask, "label"]    = 1
        features.loc[mask, "scenario"] = row["scenario"]
        features.loc[mask, "mitre"]    = row["mitre_technique"]

    n_attack = int(features["label"].sum())
    n_normal = int((features["label"] == 0).sum())
    print(f"  Атак:    {n_attack} окон")
    print(f"  Норма:   {n_normal} окон")
    print(f"  Баланс:  1 : {n_normal // max(n_attack, 1)}")

    if n_attack == 0:
        print("  WARN: ни одно окно не помечено как атака!")
        print("        Проверь временны́е метки в attack_labels.csv")
    else:
        dist = (features[features["label"] == 1]
                .groupby("scenario")["label"].count()
                .sort_values(ascending=False))
        print("\n  Распределение по сценариям:")
        for scen, cnt in dist.items():
            print(f"    {scen}: {cnt} окон")

    return features


# ── main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  MIDAS — Export from Collector Tables")
    print("=" * 60)

    # Временной диапазон
    now = datetime.now(timezone.utc)
    if args.from_dt:
        start = datetime.fromisoformat(args.from_dt).replace(tzinfo=timezone.utc)
        end   = (datetime.fromisoformat(args.to_dt).replace(tzinfo=timezone.utc)
                 if args.to_dt else now)
    else:
        end   = now
        start = end - timedelta(hours=args.hours)

    print(f"\nПериод: {start.strftime('%Y-%m-%d %H:%M')} → "
          f"{end.strftime('%Y-%m-%d %H:%M')} UTC")

    if not args.password:
        print("WARN: CLICKHOUSE_PASSWORD не задан")

    client = get_client(args)

    # ── Шаг 1: Читаем features_* таблицы ─────────────────────────────────────
    print("\n[ШАГ 1] Чтение из features_* таблиц ClickHouse...")
    frames: dict[str, pd.DataFrame] = {}
    for name in args.modalities:
        table = TABLES[name]
        print(f"  Читаю {table}...", end=" ", flush=True)
        try:
            df = read_table(client, table, start, end)
            frames[name] = df
            print(f"{len(df)} строк")
        except Exception as e:
            print(f"ОШИБКА: {e}")
            frames[name] = pd.DataFrame()

    # ── Шаг 2: Join ───────────────────────────────────────────────────────────
    print("\n[ШАГ 2] Объединение модальностей...")
    joined = join_modalities(frames)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(JOINED_OUT, index=False)
    print(f"\n  Сохранено: {JOINED_OUT}")
    print(f"  Строк:     {len(joined)}")
    print(f"  Колонок:   {len(joined.columns)}")
    print(f"  Namespace: {joined['entity_namespace'].nunique()}")
    print(f"  Период:    {joined['window_start'].min()} → "
          f"{joined['window_start'].max()}")

    # ── Шаг 2b: Экспорт workload features (отдельная гранулярность) ──────────
    print("\n[ШАГ 2b] Экспорт workload features (per-workload granularity)...")
    try:
        df_wl = read_table(client, "features_workload", start, end)
        if not df_wl.empty:
            wl_out = DATASET_DIR / "workload_features.parquet"
            df_wl.to_parquet(wl_out, index=False)
            print(f"  Сохранено: {wl_out}")
            print(f"  Строк:     {len(df_wl)}")
            print(f"  Workloads: {df_wl['workload_name'].nunique() if 'workload_name' in df_wl.columns else '?'}")
        else:
            print("  features_workload пуста, пропускаем")
    except Exception as e:
        print(f"  Ошибка экспорта workload: {e}")

    # ── Шаг 3: Метки ─────────────────────────────────────────────────────────
    if not args.skip_labels:
        print("\n[ШАГ 3] Наложение меток атак...")
        labeled = apply_labels(joined)
        labeled.to_parquet(LABELED_OUT, index=False)
        print(f"\n  Сохранено: {LABELED_OUT}")

    print("\n" + "=" * 60)
    print("  Готово!")
    if not args.skip_labels:
        print(f"  → {LABELED_OUT}")
    else:
        print(f"  → {JOINED_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
