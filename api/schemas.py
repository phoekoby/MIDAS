"""
api/schemas.py -- Pydantic models for request/response validation
=================================================================

Defines the API contract for the MIDAS inference service.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FeatureWindow(BaseModel):
    """A single telemetry feature window to score.

    Must include entity_namespace and window_start for context.
    Feature values default to 0.0 if not provided.
    """

    entity_namespace: str = Field(..., description="Kubernetes namespace (e.g., 'victim-app')")
    window_start: str = Field(..., description="Window start timestamp (ISO 8601)")

    # Audit features (24)
    feat_exec_events_count: float = 0.0
    feat_portforward_count: float = 0.0
    feat_secrets_access_count: float = 0.0
    feat_secrets_list_count: float = 0.0
    feat_secrets_list_ratio: float = 0.0
    feat_token_request_count: float = 0.0
    feat_watch_sensitive: float = 0.0
    feat_rbac_change_count: float = 0.0
    feat_write_sensitive_count: float = 0.0
    feat_cross_namespace_access: float = 0.0
    feat_new_pod_count: float = 0.0
    feat_failed_requests_count: float = 0.0
    feat_denied_count: float = 0.0
    feat_failed_ratio: float = 0.0
    feat_unique_users_count: float = 0.0
    feat_unique_source_ips: float = 0.0
    feat_unusual_agents_count: float = 0.0
    feat_total_events: float = 0.0
    feat_falco_alerts: float = 0.0
    feat_falco_critical: float = 0.0
    feat_privileged_pod_count: float = 0.0
    feat_hostpath_mount_count: float = 0.0
    feat_pod_create_rate: float = 0.0
    feat_anonymous_count: float = 0.0

    # Log features (6)
    feat_log_count: float = 0.0
    feat_error_count: float = 0.0
    feat_error_ratio: float = 0.0
    feat_template_count: float = 0.0
    feat_unseen_templates: float = 0.0
    feat_template_entropy: float = 0.0

    # Metric features (31) — just a few key ones shown, rest default to 0
    feat_cluster_cpu_spike: float = 0.0
    feat_cluster_cpu_spike_abs: float = 0.0
    feat_cluster_mem_used_bytes: float = 0.0
    feat_cluster_net_bytes_in: float = 0.0
    feat_cluster_net_bytes_out: float = 0.0
    feat_container_restarts_max: float = 0.0
    feat_crashloop_signal: float = 0.0
    feat_pods_running: float = 0.0
    feat_pods_pending: float = 0.0
    feat_pods_not_ready: float = 0.0

    # Network features (14)
    feat_dropped_flows: float = 0.0
    feat_dropped_ratio: float = 0.0
    feat_external_ingress: float = 0.0
    feat_external_egress: float = 0.0
    feat_unique_external_dst: float = 0.0
    feat_lateral_flow_count: float = 0.0
    feat_dns_query_count: float = 0.0
    feat_syn_count: float = 0.0
    feat_port_diversity_ratio: float = 0.0
    feat_wellknown_ports_scanned: float = 0.0
    feat_suspicious_port_hits: float = 0.0
    feat_icmp_count: float = 0.0
    feat_total_flows: float = 0.0
    feat_dns_unique_domains: float = 0.0

    model_config = {"extra": "allow"}  # Allow additional metric features not listed


class ScoringRequest(BaseModel):
    """Request body for POST /api/v1/score."""

    windows: list[FeatureWindow] = Field(..., min_length=1, max_length=1000)


class WindowScore(BaseModel):
    """Scoring result for a single window."""

    entity_namespace: str
    window_start: str
    anomaly_score: float
    is_anomaly: bool
    dominant_modality: str = "unknown"
    attn_audit: float = 0.0
    attn_logs: float = 0.0
    attn_metrics: float = 0.0
    attn_network: float = 0.0
    score_audit: float = 0.0
    score_logs: float = 0.0
    score_metrics: float = 0.0
    score_network: float = 0.0


class ScoringResponse(BaseModel):
    """Response body for POST /api/v1/score."""

    results: list[WindowScore]
    n_windows: int
    n_anomalies: int
    model_name: str = "AttentionFusionAutoencoder"


class AlertItem(BaseModel):
    """A single security alert."""

    entity_namespace: str
    window_start: str
    anomaly_score: float
    severity: str = "MEDIUM"
    dominant_modality: str
    classification: str = "unknown"
    top_features: list[dict] = []


class AlertsResponse(BaseModel):
    """Response body for GET /api/v1/alerts."""

    alerts: list[AlertItem]
    total: int


class HealthResponse(BaseModel):
    """Response for health check endpoints."""

    status: str = "ok"
    model_loaded: bool = False
    model_name: str = ""
    device: str = "cpu"
    uptime_seconds: float = 0.0


class DriftStatus(BaseModel):
    """Response for GET /api/v1/drift/status."""

    is_drifted: bool = False
    drift_score: float = 0.0
    n_windows_scored: int = 0
    message: str = "No drift detected"
