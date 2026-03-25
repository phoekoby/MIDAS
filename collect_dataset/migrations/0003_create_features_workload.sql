-- Migration 0003: Create features_workload table
-- Per-workload (Deployment/StatefulSet/DaemonSet/Job) feature aggregation
-- Granularity: (window_start, namespace, workload_kind, workload_name)
-- Purpose: graph analysis + fine-grained anomaly detection
-- ============================================================

CREATE TABLE IF NOT EXISTS features_workload
(
    window_start                    DateTime,
    entity_namespace                String,
    workload_kind                   LowCardinality(String),   -- deployment/statefulset/daemonset/job
    workload_name                   String,

    -- Pod/container health
    feat_wl_replicas_desired        Float32,    -- desired replicas
    feat_wl_replicas_available      Float32,    -- available replicas
    feat_wl_replica_deficit         Float32,    -- desired - available
    feat_wl_container_restarts      Float32,    -- total container restarts in this workload
    feat_wl_container_restarts_max  Float32,    -- max single-container restarts
    feat_wl_pods_not_ready          Float32,    -- pods not in Ready state
    feat_wl_crashloop_signal        Float32,    -- any container with restarts >= 5

    -- Resource requests/limits
    feat_wl_cpu_requests            Float32,    -- sum CPU requests (cores)
    feat_wl_cpu_limits              Float32,    -- sum CPU limits (cores)
    feat_wl_mem_requests            Float32,    -- sum memory requests (bytes)
    feat_wl_mem_limits              Float32,    -- sum memory limits (bytes)
    feat_wl_resource_pressure       Float32,    -- cpu_requests / cpu_limits

    -- Jobs-specific (0 for non-Job workloads)
    feat_wl_job_active              Float32,    -- active job pods
    feat_wl_job_failed              Float32,    -- failed job pods
    feat_wl_job_succeeded           Float32,    -- succeeded job pods

    collected_at                    DateTime DEFAULT now()
)
    ENGINE = ReplacingMergeTree(collected_at)
        PARTITION BY toYYYYMMDD(window_start)
        ORDER BY (window_start, entity_namespace, workload_kind, workload_name)
        TTL window_start + INTERVAL 30 DAY;
