"""
config.py -- Central feature registry for the multimodal anomaly detector
==================================================================================

Defines the 75 features across 4 modalities and their latent dimensions.
Every model, training script, and evaluation tool imports feature lists from here.

Architecture summary (updated 2026-03-18):
  Audit(23)  -> Encoder_A -> z_a(10)  |
  Logs(6)    -> Encoder_L -> z_l(3)   |-> z(39) -> 4 Decoders -> x_hat(75)
  Metrics(31)-> Encoder_M -> z_m(18)  |
  Network(14)-> Encoder_N -> z_n(8)   |

Key exports:
  AUDIT_FEATURES, LOG_FEATURES, METRIC_FEATURES, NETWORK_FEATURES
      Per-modality feature name lists.
  N_AUDIT, N_LOGS, N_METRICS, N_NETWORK, N_TOTAL
      Feature counts (23, 6, 31, 14, 75 after v2 update).
  Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK, Z_FUSION
      Latent dimensions per modality and fused (10, 3, 18, 8, 39).
  ALL_FEATURES, ALL_FEATURES_EXT
      Ordered feature lists for base and extended (with rolling) variants.
  classify_feature_modality(), compute_wide_dimensions()
      Utilities for dynamic feature-set construction.

Changes from v1 (61 features):
  - Falco features (feat_falco_alerts, feat_falco_critical) moved from Logs to Audit
    (Falco is a runtime security detector, logically belongs with audit/security events)
  - Added 3 new audit features: feat_privileged_pod_count, feat_hostpath_mount_count,
    feat_pod_create_rate (extracted from requestObject, audit level >= Request)
  - Removed 9 NULL features from exclusion list (pod metrics fixed via pod_phase_num mapping)
  - Remaining NULL: feat_anonymous_count (audit policy), feat_dns_unique_domains (Cilium L7)
"""

# Project paths
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # -> MIDAS/
SAVE_DIR = str(PROJECT_ROOT / "models" / "saved")
PLOT_DIR = str(PROJECT_ROOT / "models" / "plots")
DATASET_DIR = str(PROJECT_ROOT / "dataset")

# Null features (always zero) — kept in modality lists but may be zero
# After metric_parser.py pod.phase fix + data recollection (2026-03-18):
# - feat_anonymous_count: still zero (audit policy filters system:anonymous)
# - feat_dns_unique_domains: still zero (Cilium L7 DNS proxy not enabled)
# These features are included in their modality for completeness but will
# effectively be ignored by the model (zero-variance after scaling).
NULL_FEATURES = [
    "feat_anonymous_count",        # audit — Always 0: K8s audit policy filters system:anonymous requests before they reach the API server
    "feat_dns_unique_domains",     # network — Always 0: Cilium L7 DNS visibility not enabled in test cluster (requires per-pod DNS proxy)
]

# Features that WERE null due to metric_parser bug (pod.phase as string vs numeric)
# Now fixed — these should have non-zero values after data recollection:
# feat_container_restarts, feat_container_restarts_max, feat_pods_running,
# feat_pods_pending, feat_pods_failed, feat_pods_succeeded,
# feat_crashloop_signal, feat_pending_ratio, feat_failed_ratio_metrics

# ── Audit (23): K8s API audit + Falco runtime security + privileged pod detection
AUDIT_FEATURES = [
    "feat_exec_events_count",      # T1609 Container Exec
    "feat_portforward_count",      # lateral movement via portforward
    "feat_secrets_access_count",   # T1552 Credential Access
    "feat_secrets_list_count",     # T1552 — mass LIST of secrets
    "feat_secrets_list_ratio",     # ratio of secrets requests
    "feat_token_request_count",    # SA token requests
    "feat_watch_sensitive",        # WATCH on sensitive resources
    "feat_rbac_change_count",      # T1098 Account Manipulation
    "feat_write_sensitive_count",  # writes to sensitive resources
    "feat_cross_namespace_access", # cross-namespace SA usage
    "feat_new_pod_count",          # T1610 Deploy Container
    "feat_failed_requests_count",  # failed API requests (401/403/404)
    "feat_denied_count",           # T1110 Brute Force signal
    "feat_failed_ratio",           # fraction of failed requests
    "feat_unique_users_count",     # number of distinct identities
    "feat_unique_source_ips",      # distinct source IPs
    "feat_unusual_agents_count",   # non-standard User-Agents
    "feat_total_events",           # overall API activity volume
    # Falco runtime security (moved from Logs — these are security alerts, not log patterns)
    "feat_falco_alerts",           # Falco security alerts (all severities)
    "feat_falco_critical",         # Falco critical severity alerts
    # NEW: T1611 Container Escape — privileged pod detection (from requestObject)
    "feat_privileged_pod_count",   # pods with privileged/hostPID/hostNetwork/runAsUser=0
    "feat_hostpath_mount_count",   # pods with hostPath volume mounts
    "feat_pod_create_rate",        # pod create events / total events (rate)
    "feat_anonymous_count",        # Always 0: K8s audit policy filters system:anonymous requests before they reach the API server
]

# Logs (6): Drain3 log templates (pure log analysis)
LOG_FEATURES = [
    "feat_unseen_templates",       # new log templates (unknown pattern)
    "feat_unseen_ratio",           # fraction of unseen templates
    "feat_error_count",            # ERROR/FATAL/CRITICAL lines
    "feat_error_ratio",            # fraction of error lines
    "feat_warn_count",             # WARN lines
    "feat_total_log_lines",        # log volume per window
]

# Metrics (22): Kubernetes workload + cluster-level metrics
METRIC_FEATURES = [
    # Workload health (NOW WORKING after metric_parser.py pod.phase fix)
    "feat_container_restarts",     # container restart delta per window
    "feat_container_restarts_max", # max restarts of single container
    "feat_pods_not_ready",         # pods not in Ready state
    "feat_pods_running",           # pods in Running phase
    "feat_pods_pending",           # pods in Pending phase (T1496 staging)
    "feat_pods_failed",            # pods in Failed phase
    "feat_pods_total",             # total pods in namespace
    "feat_deployment_deficit",     # desired - available (Deployment)
    "feat_replicaset_deficit",     # desired - available (ReplicaSet)
    "feat_statefulset_deficit",    # desired - available (StatefulSet)
    "feat_daemonset_deficit",      # desired - available (DaemonSet)
    # Resource requests/limits
    "feat_cpu_requests_cores",     # CPU requests (sum, namespace)
    "feat_mem_requests_bytes",     # memory requests
    "feat_cpu_limits_cores",       # T1496 Resource Hijacking signal
    "feat_mem_limits_bytes",       # memory limits
    # Jobs
    "feat_job_failed_pods",        # failed job pods
    "feat_job_active_pods",        # active job pods
    "feat_job_successful_pods",    # completed job pods
    # Derived instability signals
    "feat_crashloop_signal",       # restarts_max >= 5 (binary)
    "feat_pending_ratio",          # pending / total
    "feat_workload_instability",   # (deploy+rs deficit) / total pods
    "feat_resource_pressure",      # cpu_requests / cpu_limits
    # Cluster-level load
    "feat_cluster_cpu_load_avg",   # mean CPU load (1m)
    "feat_cluster_cpu_load_5m",    # 5-min CPU load
    "feat_cluster_cpu_spike",      # load_1m / load_15m ratio
    "feat_cluster_cpu_spike_abs",  # max(0, load_1m - load_15m)
    "feat_cluster_mem_used_bytes", # cluster memory usage
    "feat_cluster_net_bytes_out",  # cluster-wide outbound bytes
    "feat_cluster_disk_write",     # cluster-wide disk write rate
    # Phase-based pod counts (fixed after metric_parser.py pod.phase update)
    "feat_pods_succeeded",         # pods in Succeeded phase (completed jobs)
    "feat_failed_ratio_metrics",   # failed / total pods ratio
]

# Network (13): Cilium Hubble L3/L4 flow features
NETWORK_FEATURES = [
    "feat_total_flows",            # total network flows
    "feat_dropped_flows",          # T1046 port scan — Cilium blocks
    "feat_dropped_ratio",          # fraction of dropped flows
    "feat_external_ingress",       # incoming external traffic
    "feat_external_egress",        # T1041 Exfiltration — outbound external
    "feat_unique_external_dst",    # unique external destinations
    "feat_lateral_flow_count",     # T1210 cross-namespace flows
    "feat_dns_query_count",        # DNS query volume
    "feat_syn_count",              # T1046 Network Scan — SYN packets
    "feat_port_diversity_ratio",   # port scan breadth
    "feat_wellknown_ports_scanned",# hits on well-known ports
    "feat_suspicious_port_hits",   # T1496 — mining pool ports
    "feat_icmp_count",             # ICMP / ping sweep
    "feat_dns_unique_domains",     # Always 0: Cilium L7 DNS visibility not enabled in test cluster (requires per-pod DNS proxy)
]

# Convenience: all useful features in order
ALL_FEATURES = AUDIT_FEATURES + LOG_FEATURES + METRIC_FEATURES + NETWORK_FEATURES

# Modality names (single source of truth)
MODALITY_NAMES = ("audit", "logs", "metrics", "network")

# Modality sizes
N_AUDIT   = len(AUDIT_FEATURES)    # 24
N_LOGS    = len(LOG_FEATURES)      # 6
N_METRICS = len(METRIC_FEATURES)   # 31
N_NETWORK = len(NETWORK_FEATURES)  # 14
N_TOTAL   = len(ALL_FEATURES)      # 75

# Latent space sizes
Z_AUDIT   = 10   # 24 features → 10 latent
Z_LOGS    = 3    # 6 features → 3 latent
Z_METRICS = 18   # 31 features → 18 latent (scaled up from 16, proportional)
Z_NETWORK = 8    # 14 features → 8 latent
Z_FUSION  = Z_AUDIT + Z_LOGS + Z_METRICS + Z_NETWORK  # 39

assert N_TOTAL == 75,   f"Expected 75 features, got {N_TOTAL}"
assert Z_FUSION == 39,  f"Expected latent dim 39, got {Z_FUSION}"


# Extended features: base + rolling/delta temporal features
# Rolling stats add temporal context without LSTM overhead.
# Per-namespace rolling: no cross-namespace leakage.
# See models/feature_engineering.py for computation.

_ROLLING_WINDOW = 5
_SUFFIXES = ["_delta", f"_rmean{_ROLLING_WINDOW}", f"_rstd{_ROLLING_WINDOW}"]

# Base features selected for rolling (security-critical, per-modality)
_ROLLING_AUDIT = [
    "feat_exec_events_count",      # s5 exec_storm burst detection
    "feat_secrets_access_count",   # s2 secrets enumeration trend
    "feat_denied_count",           # s11 brute force pattern
    "feat_rbac_change_count",      # s9 RBAC escalation signal
    "feat_falco_alerts",           # security event trend (moved from logs)
]
_ROLLING_LOGS = [
    "feat_error_count",            # s8 HTTP error storm
]
_ROLLING_METRICS = [
    "feat_cluster_cpu_spike",      # s1 cryptominer ramp-up
    "feat_cluster_net_bytes_out",  # s10 exfiltration trend
    "feat_deployment_deficit",     # s3 pod deployment anomaly
]
_ROLLING_NETWORK = [
    "feat_syn_count",              # s4 sustained scan pattern
    "feat_external_egress",        # s10 exfiltration trend
    "feat_lateral_flow_count",     # s6 lateral movement pattern
]

# Extended feature lists: base + rolling features per modality
AUDIT_FEATURES_EXT = AUDIT_FEATURES + [
    f"{f}{s}" for f in _ROLLING_AUDIT for s in _SUFFIXES
]

LOG_FEATURES_EXT = LOG_FEATURES + [
    f"{f}{s}" for f in _ROLLING_LOGS for s in _SUFFIXES
]

METRIC_FEATURES_EXT = METRIC_FEATURES + [
    f"{f}{s}" for f in _ROLLING_METRICS for s in _SUFFIXES
]

NETWORK_FEATURES_EXT = NETWORK_FEATURES + [
    f"{f}{s}" for f in _ROLLING_NETWORK for s in _SUFFIXES
]

ALL_FEATURES_EXT = (
    AUDIT_FEATURES_EXT + LOG_FEATURES_EXT
    + METRIC_FEATURES_EXT + NETWORK_FEATURES_EXT
)

# Extended modality sizes
N_AUDIT_EXT   = len(AUDIT_FEATURES_EXT)
N_LOGS_EXT    = len(LOG_FEATURES_EXT)
N_METRICS_EXT = len(METRIC_FEATURES_EXT)
N_NETWORK_EXT = len(NETWORK_FEATURES_EXT)
N_TOTAL_EXT   = len(ALL_FEATURES_EXT)

# Extended latent space sizes (scaled proportionally)
Z_AUDIT_EXT   = 14
Z_LOGS_EXT    = 4
Z_METRICS_EXT = 22
Z_NETWORK_EXT = 12
Z_FUSION_EXT  = Z_AUDIT_EXT + Z_LOGS_EXT + Z_METRICS_EXT + Z_NETWORK_EXT


# Per-workload features (features_workload table)
# Granularity: (window_start, namespace, workload_kind, workload_name)
# Used for graph analysis + fine-grained drill-down, NOT directly in MFA model.

WORKLOAD_FEATURES = [
    "feat_wl_replicas_desired",
    "feat_wl_replicas_available",
    "feat_wl_replica_deficit",
    "feat_wl_container_restarts",
    "feat_wl_container_restarts_max",
    "feat_wl_pods_not_ready",
    "feat_wl_crashloop_signal",
    "feat_wl_cpu_requests",
    "feat_wl_cpu_limits",
    "feat_wl_mem_requests",
    "feat_wl_mem_limits",
    "feat_wl_resource_pressure",
    "feat_wl_job_active",
    "feat_wl_job_failed",
    "feat_wl_job_succeeded",
]


# Wide feature set: base + ALL temporal features (for feature selection)
# Generated by feature_engineering.add_wide_temporal_features()
# ~71 base * 11 temporal suffixes = ~781 temporal + 71 base = ~852 candidates
# Use combined_feature_ranking() to select top-K before training.
#
# Temporal suffixes per base feature:
#   _delta, _accel, _pct_change,
#   _rmean5, _rstd5, _rmax5, _rmin5, _range5, _zscore,
#   _rmean12, _trend
WIDE_TEMPORAL_SUFFIXES = [
    "_delta", "_accel", "_pct_change",
    "_rmean5", "_rstd5", "_rmax5", "_rmin5", "_range5", "_zscore",
    "_rmean12", "_trend",
]
N_TEMPORAL_PER_FEATURE = len(WIDE_TEMPORAL_SUFFIXES)  # 11
N_TOTAL_WIDE = N_TOTAL + N_TOTAL * N_TEMPORAL_PER_FEATURE  # 75 + 825 = 900


def classify_feature_modality(feature_name: str) -> str:
    """Determine which modality a feature belongs to (base or temporal).

    For temporal features (e.g. feat_syn_count_zscore), strips the suffix
    and looks up the base feature's modality.
    """
    base = feature_name
    for suf in WIDE_TEMPORAL_SUFFIXES:
        if feature_name.endswith(suf):
            base = feature_name[: -len(suf)]
            break

    if base in AUDIT_FEATURES:
        return "audit"
    if base in LOG_FEATURES:
        return "logs"
    if base in METRIC_FEATURES:
        return "metrics"
    if base in NETWORK_FEATURES:
        return "network"
    return "unknown"


def compute_wide_dimensions(
    selected_features: list[str],
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """
    Compute per-modality input and latent dimensions for a selected feature set.

    Args:
        selected_features: list of feature names (base + temporal)

    Returns:
        (n_features, z_features) — tuples of (audit, logs, metrics, network)
        z = max(3, round(n * 0.4))
    """
    counts = {"audit": 0, "logs": 0, "metrics": 0, "network": 0}
    for f in selected_features:
        mod = classify_feature_modality(f)
        if mod in counts:
            counts[mod] += 1

    n = (counts["audit"], counts["logs"], counts["metrics"], counts["network"])
    # Ensure even latent dims (required by MultiheadAttention n_heads=2)
    z = tuple(max(4, round(x * 0.4) + round(x * 0.4) % 2) for x in n)
    return n, z
