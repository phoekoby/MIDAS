"""
workload_parser.py — Per-workload feature extraction
=====================================================

Extracts per-workload (Deployment/StatefulSet/DaemonSet/Job) features
from OTel k8s.* metrics in ClickHouse.

Key difference from metric_parser.py:
  - metric_parser aggregates to NAMESPACE level (for model training)
  - workload_parser keeps WORKLOAD granularity (for graph analysis + drill-down)

Workload = stable entity (Deployment, StatefulSet, DaemonSet, Job).
Pods are ephemeral — we aggregate container metrics UP to their owning workload.

Output table: features_workload
  Primary key: (window_start, entity_namespace, workload_kind, workload_name)

Usage in collector:
  from parsers.workload_parser import parse_workload_features
  df = parse_workload_features(client, start, end)
  insert_df(client, "features_workload", df)

Future: used by graph_analysis.py to build workload-level interaction graphs.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd
from clickhouse_driver import Client

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.getenv("CLICKHOUSE_PORT", "9000"))
CLICKHOUSE_DB   = os.getenv("CLICKHOUSE_DB", "default")
CLICKHOUSE_USER = os.getenv("CLICKHOUSE_USER", "otelcollector")
CLICKHOUSE_PASS = os.getenv("CLICKHOUSE_PASSWORD", "")

# Workload-level metrics (have workload name in ResourceAttributes)
WORKLOAD_METRICS = [
    # Deployment
    "k8s.deployment.available",
    "k8s.deployment.desired",
    # StatefulSet
    "k8s.statefulset.ready_pods",
    "k8s.statefulset.desired_pods",
    "k8s.statefulset.current_pods",
    "k8s.statefulset.updated_pods",
    # DaemonSet
    "k8s.daemonset.ready_nodes",
    "k8s.daemonset.desired_scheduled_nodes",
    "k8s.daemonset.misscheduled_nodes",
    "k8s.daemonset.current_scheduled_nodes",
    # Job
    "k8s.job.active_pods",
    "k8s.job.failed_pods",
    "k8s.job.successful_pods",
    "k8s.job.desired_successful_pods",
    "k8s.job.max_parallel_pods",
]

# Container-level metrics (need to aggregate up to workload)
CONTAINER_METRICS = [
    "k8s.container.restarts",
    "k8s.container.ready",
    "k8s.container.cpu_request",
    "k8s.container.cpu_limit",
    "k8s.container.memory_request",
    "k8s.container.memory_limit",
]

# Map resource attribute to (workload_kind, attr_name)
WORKLOAD_ATTR_MAP = {
    "k8s.deployment.name":  "deployment",
    "k8s.statefulset.name": "statefulset",
    "k8s.daemonset.name":   "daemonset",
    "k8s.job.name":         "job",
}


def get_client(host: str) -> Client:
    return Client(host=host, port=CLICKHOUSE_PORT, database=CLICKHOUSE_DB,
                  user=CLICKHOUSE_USER, password=CLICKHOUSE_PASS,
                  connect_timeout=30, send_receive_timeout=300)


def fetch_workload_metrics(client: Client, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch workload-level k8s.* metrics with workload name attributes."""
    names_sql = ", ".join(f"'{m}'" for m in WORKLOAD_METRICS)

    query = f"""
        SELECT
            toStartOfMinute(TimeUnix)                         AS window_start,
            ResourceAttributes['k8s.namespace.name']          AS namespace,
            MetricName,
            ResourceAttributes['k8s.deployment.name']         AS deploy_name,
            ResourceAttributes['k8s.statefulset.name']        AS sts_name,
            ResourceAttributes['k8s.daemonset.name']          AS ds_name,
            ResourceAttributes['k8s.job.name']                AS job_name,
            avg(Value)                                        AS value_avg,
            max(Value)                                        AS value_max,
            sum(Value)                                        AS value_sum,
            count()                                           AS value_count
        FROM otel_metrics_gauge
        WHERE TimeUnix >= %(start)s
          AND TimeUnix <  %(end)s
          AND MetricName IN ({names_sql})
          AND ResourceAttributes['k8s.namespace.name'] != ''
        GROUP BY window_start, namespace, MetricName, deploy_name, sts_name, ds_name, job_name
        ORDER BY window_start, namespace
    """
    data, cols = client.execute(query, {"start": start, "end": end}, with_column_types=True)
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(data, columns=col_names)
    log.info(f"Workload metrics: {len(df)} rows")
    return df


def fetch_container_metrics(client: Client, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch container-level metrics with workload ownership attributes."""
    names_sql = ", ".join(f"'{m}'" for m in CONTAINER_METRICS)

    query = f"""
        SELECT
            toStartOfMinute(TimeUnix)                         AS window_start,
            ResourceAttributes['k8s.namespace.name']          AS namespace,
            MetricName,
            ResourceAttributes['k8s.deployment.name']         AS deploy_name,
            ResourceAttributes['k8s.statefulset.name']        AS sts_name,
            ResourceAttributes['k8s.daemonset.name']          AS ds_name,
            ResourceAttributes['k8s.job.name']                AS job_name,
            ResourceAttributes['k8s.container.name']          AS container_name,
            avg(Value)                                        AS value_avg,
            max(Value)                                        AS value_max,
            sum(Value)                                        AS value_sum,
            count()                                           AS value_count
        FROM otel_metrics_gauge
        WHERE TimeUnix >= %(start)s
          AND TimeUnix <  %(end)s
          AND MetricName IN ({names_sql})
          AND ResourceAttributes['k8s.namespace.name'] != ''
        GROUP BY window_start, namespace, MetricName,
                 deploy_name, sts_name, ds_name, job_name, container_name
        ORDER BY window_start, namespace
    """
    data, cols = client.execute(query, {"start": start, "end": end}, with_column_types=True)
    col_names = [c[0] for c in cols]
    df = pd.DataFrame(data, columns=col_names)
    log.info(f"Container metrics: {len(df)} rows")
    return df


def _resolve_workload(row) -> tuple[str, str]:
    """Determine workload kind and name from resource attributes."""
    if row.get("deploy_name"):
        return "deployment", row["deploy_name"]
    if row.get("sts_name"):
        return "statefulset", row["sts_name"]
    if row.get("ds_name"):
        return "daemonset", row["ds_name"]
    if row.get("job_name"):
        return "job", row["job_name"]
    return "unknown", "unknown"


def build_workload_features(df_workload: pd.DataFrame,
                            df_container: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-workload feature vectors from raw metric rows.

    Key: (window_start, namespace, workload_kind, workload_name)
    """
    # records[key] = dict of features
    records: dict[tuple, dict] = defaultdict(lambda: defaultdict(float))

    # Process workload-level metrics
    for _, row in df_workload.iterrows():
        wl_kind, wl_name = _resolve_workload(row)
        key = (str(row["window_start"]), row["namespace"], wl_kind, wl_name)
        metric = row["MetricName"]
        v = float(row["value_avg"])
        r = records[key]

        if metric == "k8s.deployment.desired":
            r["_desired"] = max(r.get("_desired", 0), v)
        elif metric == "k8s.deployment.available":
            r["_available"] = max(r.get("_available", 0), v)
        elif metric == "k8s.statefulset.desired_pods":
            r["_desired"] = max(r.get("_desired", 0), v)
        elif metric == "k8s.statefulset.ready_pods":
            r["_available"] = max(r.get("_available", 0), v)
        elif metric == "k8s.daemonset.desired_scheduled_nodes":
            r["_desired"] = max(r.get("_desired", 0), v)
        elif metric == "k8s.daemonset.ready_nodes":
            r["_available"] = max(r.get("_available", 0), v)
        elif metric == "k8s.job.active_pods":
            r["feat_wl_job_active"] = v
        elif metric == "k8s.job.failed_pods":
            r["feat_wl_job_failed"] = v
        elif metric == "k8s.job.successful_pods":
            r["feat_wl_job_succeeded"] = v

    # Process container-level metrics (aggregate to workload)
    for _, row in df_container.iterrows():
        wl_kind, wl_name = _resolve_workload(row)
        key = (str(row["window_start"]), row["namespace"], wl_kind, wl_name)
        metric = row["MetricName"]
        r = records[key]

        if metric == "k8s.container.restarts":
            r["feat_wl_container_restarts"] += float(row["value_sum"])
            r["feat_wl_container_restarts_max"] = max(
                r.get("feat_wl_container_restarts_max", 0), float(row["value_max"])
            )
        elif metric == "k8s.container.ready":
            # ready=0 means not ready
            not_ready = max(0, int(row["value_count"]) - float(row["value_sum"]))
            r["feat_wl_pods_not_ready"] += not_ready
        elif metric == "k8s.container.cpu_request":
            r["feat_wl_cpu_requests"] += float(row["value_sum"])
        elif metric == "k8s.container.cpu_limit":
            r["feat_wl_cpu_limits"] += float(row["value_sum"])
        elif metric == "k8s.container.memory_request":
            r["feat_wl_mem_requests"] += float(row["value_sum"])
        elif metric == "k8s.container.memory_limit":
            r["feat_wl_mem_limits"] += float(row["value_sum"])

    # Compute derived features and build output rows
    rows = []
    for (ws, ns, wl_kind, wl_name), r in records.items():
        desired = r.pop("_desired", 0)
        available = r.pop("_available", 0)

        r["feat_wl_replicas_desired"] = desired
        r["feat_wl_replicas_available"] = available
        r["feat_wl_replica_deficit"] = max(0, desired - available)

        # Crashloop signal
        r["feat_wl_crashloop_signal"] = (
            1.0 if r.get("feat_wl_container_restarts_max", 0) >= 5 else 0.0
        )

        # Resource pressure
        cpu_lim = r.get("feat_wl_cpu_limits", 0) or 1.0
        r["feat_wl_resource_pressure"] = round(
            r.get("feat_wl_cpu_requests", 0) / cpu_lim, 4
        )

        # Clean internal fields
        clean = {k: v for k, v in r.items() if not k.startswith("_")}
        rows.append({
            "window_start": ws,
            "entity_namespace": ns,
            "workload_kind": wl_kind,
            "workload_name": wl_name,
            **clean,
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["window_start", "entity_namespace", "workload_kind", "workload_name"]
        ).reset_index(drop=True)
        feat_cols = [c for c in result.columns if c.startswith("feat_")]
        result[feat_cols] = result[feat_cols].fillna(0.0)

    log.info(f"Workload features: {len(result)} rows, "
             f"{result['workload_name'].nunique() if not result.empty else 0} unique workloads")
    return result


def parse_workload_features(client: Client, start: datetime, end: datetime) -> pd.DataFrame:
    """Main entry point for collector integration."""
    df_wl = fetch_workload_metrics(client, start, end)
    df_ct = fetch_container_metrics(client, start, end)

    if df_wl.empty and df_ct.empty:
        log.warning("No workload metrics found")
        return pd.DataFrame()

    return build_workload_features(df_wl, df_ct)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Per-workload feature extraction")
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--out", default="dataset/workload_features.parquet")
    p.add_argument("--host", default=CLICKHOUSE_HOST)
    args = p.parse_args()

    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=args.hours)

    client = get_client(args.host)
    df = parse_workload_features(client, start, end)

    if df.empty:
        log.warning("No data"); return

    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    log.info(f"Saved {len(df)} rows → {args.out}")

    print("\n=== WORKLOAD FEATURES ===")
    print(f"Rows: {len(df)}")
    print(f"Unique workloads: {df['workload_name'].nunique()}")
    print(f"Workload kinds: {dict(df['workload_kind'].value_counts())}")
    print("\nPer-kind stats:")
    for kind in df["workload_kind"].unique():
        sub = df[df["workload_kind"] == kind]
        print(f"  {kind}: {sub['workload_name'].nunique()} workloads, "
              f"{len(sub)} rows")
    print("\nDeficit > 0:")
    if "feat_wl_replica_deficit" in df.columns:
        deficit = df[df["feat_wl_replica_deficit"] > 0]
        if not deficit.empty:
            for _, row in deficit.head(10).iterrows():
                print(f"  {row['entity_namespace']}/{row['workload_name']} "
                      f"({row['workload_kind']}): deficit={row['feat_wl_replica_deficit']}")
        else:
            print("  None (all workloads healthy)")


if __name__ == "__main__":
    main()
