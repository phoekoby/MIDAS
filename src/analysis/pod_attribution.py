"""
pod_attribution.py -- Pod-Level Anomaly Attribution
============================================================

Two-level anomaly detection:
  Level 1: MFA/Attention-AE detects anomaly at namespace level
           + per-modality scores + attention weights
  Level 2: SQL drill-down in raw ClickHouse tables -> concrete pod + event

Scientific basis:
  - Root cause analysis in AIOps (Meng et al., 2020)
  - Multi-level anomaly detection (DeepTraLog, Yu et al., 2021)

Usage:
    attributor = PodAttributor(clickhouse_client)
    alert = attributor.attribute(
        namespace="victim-app",
        window_start=datetime(2025, 3, 14, 12, 30),
        modality_scores={"audit": 0.8, "logs": 0.1, "metrics": 0.05, "network": 0.05},
        attention_weights=[0.6, 0.1, 0.15, 0.15],
    )
    print(alert)
    # -> AnomalyAlert(
    #      namespace="victim-app",
    #      dominant_modality="audit",
    #      suspicious_pods=[
    #        PodSuspicion(pod="attacker-abc123", reason="47 exec events in 1 min")
    #      ],
    #      recommended_action="Investigate exec activity in pod attacker-abc123"
    #    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from src.config import MODALITY_NAMES


@dataclass
class PodSuspicion:
    """A suspicious pod with evidence."""
    pod: str
    reason: str
    score: float = 0.0
    details: dict = field(default_factory=dict)


@dataclass
class AnomalyAlert:
    """Structured anomaly alert with pod-level attribution."""
    namespace: str
    window_start: datetime
    anomaly_score: float
    dominant_modality: str
    attention_weights: dict[str, float]
    modality_scores: dict[str, float]
    suspicious_pods: list[PodSuspicion]
    recommended_action: str


class PodAttributor:
    """
    Attributes namespace-level anomalies to specific pods
    using SQL drill-down in raw ClickHouse tables.

    Args:
        client: ClickHouse client (clickhouse_driver.Client or similar)
                Must support client.execute(query, params) -> list[tuple]
    """

    def __init__(self, client=None):
        self.client = client

    def attribute(
        self,
        namespace: str,
        window_start: datetime,
        modality_scores: dict[str, float],
        attention_weights: list[float] | None = None,
        top_k: int = 5,
    ) -> AnomalyAlert:
        """
        Attribute anomaly to specific pods.

        Args:
            namespace: anomalous namespace
            window_start: start of 1-min anomaly window
            modality_scores: per-modality anomaly scores
            attention_weights: [audit, logs, metrics, network] weights
            top_k: max suspicious pods to return

        Returns:
            AnomalyAlert with pod-level attribution
        """
        # Determine dominant modality
        if attention_weights:
            attn_dict = dict(zip(MODALITY_NAMES, attention_weights))
        else:
            attn_dict = {m: 0.25 for m in MODALITY_NAMES}

        # Use combined signal: score * attention weight
        combined = {
            m: modality_scores.get(m, 0) * attn_dict.get(m, 0.25)
            for m in MODALITY_NAMES
        }
        dominant = max(combined, key=combined.get)

        # Drill down to pods using the dominant modality
        window_end = window_start + timedelta(minutes=1)
        suspicious_pods = []

        if self.client is not None:
            if dominant == "audit":
                suspicious_pods = self._drill_audit(
                    namespace, window_start, window_end, top_k
                )
            elif dominant == "network":
                suspicious_pods = self._drill_network(
                    namespace, window_start, window_end, top_k
                )
            elif dominant == "metrics":
                suspicious_pods = self._drill_metrics(
                    namespace, window_start, window_end, top_k
                )
            elif dominant == "logs":
                suspicious_pods = self._drill_logs(
                    namespace, window_start, window_end, top_k
                )

        # Generate recommendation
        if suspicious_pods:
            top_pod = suspicious_pods[0]
            action = f"Investigate {dominant} activity in pod {top_pod.pod}: {top_pod.reason}"
        else:
            action = f"Investigate {dominant} anomaly in namespace {namespace}"

        total_score = sum(modality_scores.values())

        return AnomalyAlert(
            namespace=namespace,
            window_start=window_start,
            anomaly_score=total_score,
            dominant_modality=dominant,
            attention_weights=attn_dict,
            modality_scores=modality_scores,
            suspicious_pods=suspicious_pods,
            recommended_action=action,
        )

    # Modality-specific drill-down queries

    def _drill_audit(
        self, ns: str, t_start: datetime, t_end: datetime, top_k: int
    ) -> list[PodSuspicion]:
        """Drill down via K8s audit logs."""
        query = """
        SELECT
            JSONExtractString(Body, 'objectRef', 'name') AS pod,
            JSONExtractString(Body, 'verb') AS verb,
            JSONExtractString(Body, 'objectRef', 'resource') AS resource,
            count(*) AS cnt
        FROM k8s_audit_logs
        WHERE Timestamp >= %(t_start)s AND Timestamp < %(t_end)s
          AND JSONExtractString(Body, 'objectRef', 'namespace') = %(ns)s
          AND JSONExtractString(Body, 'verb') IN (
              'create', 'delete', 'patch', 'update', 'exec', 'attach'
          )
        GROUP BY pod, verb, resource
        ORDER BY cnt DESC
        LIMIT %(top_k)s
        """
        rows = self.client.execute(
            query, {"t_start": t_start, "t_end": t_end, "ns": ns, "top_k": top_k}
        )
        return [
            PodSuspicion(
                pod=row[0] or "unknown",
                reason=f"{row[3]} {row[1]} events on {row[2]}",
                score=float(row[3]),
                details={"verb": row[1], "resource": row[2], "count": row[3]},
            )
            for row in rows
        ]

    def _drill_network(
        self, ns: str, t_start: datetime, t_end: datetime, top_k: int
    ) -> list[PodSuspicion]:
        """Drill down via Cilium network flows."""
        query = """
        SELECT
            JSONExtractString(Body, 'flow', 'source', 'pod_name') AS src_pod,
            JSONExtractString(Body, 'flow', 'destination', 'pod_name') AS dst_pod,
            count(*) AS flow_count,
            sum(IF(JSONExtractString(Body, 'flow', 'verdict') = 'DROPPED', 1, 0)) AS dropped
        FROM cilium_netflow_raw
        WHERE Timestamp >= %(t_start)s AND Timestamp < %(t_end)s
          AND (JSONExtractString(Body, 'flow', 'source', 'namespace') = %(ns)s
               OR JSONExtractString(Body, 'flow', 'destination', 'namespace') = %(ns)s)
        GROUP BY src_pod, dst_pod
        ORDER BY flow_count DESC
        LIMIT %(top_k)s
        """
        rows = self.client.execute(
            query, {"t_start": t_start, "t_end": t_end, "ns": ns, "top_k": top_k}
        )
        results = []
        for row in rows:
            src, dst, flows, drops = row
            pod_name = src or dst or "unknown"
            reason = f"{flows} flows"
            if drops > 0:
                reason += f" ({drops} dropped)"
            results.append(PodSuspicion(
                pod=pod_name, reason=reason, score=float(flows),
                details={"src": src, "dst": dst, "flows": flows, "dropped": drops},
            ))
        return results

    def _drill_metrics(
        self, ns: str, t_start: datetime, t_end: datetime, top_k: int
    ) -> list[PodSuspicion]:
        """Drill down via OTel metrics."""
        query = """
        SELECT
            ResourceAttributes['k8s.pod.name'] AS pod_name,
            MetricName,
            max(Value) AS max_value,
            avg(Value) AS avg_value
        FROM otel_metrics_gauge
        WHERE TimeUnix >= %(t_start)s AND TimeUnix < %(t_end)s
          AND ResourceAttributes['k8s.namespace.name'] = %(ns)s
          AND MetricName IN (
              'k8s.container.restarts', 'k8s.pod.phase',
              'k8s.deployment.desired', 'k8s.deployment.available'
          )
        GROUP BY pod_name, MetricName
        ORDER BY max_value DESC
        LIMIT %(top_k)s
        """
        rows = self.client.execute(
            query, {"t_start": t_start, "t_end": t_end, "ns": ns, "top_k": top_k}
        )
        return [
            PodSuspicion(
                pod=row[0] or "unknown",
                reason=f"{row[1]}={row[2]:.1f} (avg={row[3]:.1f})",
                score=float(row[2]),
                details={"metric": row[1], "max": row[2], "avg": row[3]},
            )
            for row in rows
        ]

    def _drill_logs(
        self, ns: str, t_start: datetime, t_end: datetime, top_k: int
    ) -> list[PodSuspicion]:
        """Drill down via OTel logs."""
        query = """
        SELECT
            ResourceAttributes['k8s.pod.name'] AS pod_name,
            SeverityText,
            count(*) AS cnt
        FROM otel_cluster_logs
        WHERE Timestamp >= %(t_start)s AND Timestamp < %(t_end)s
          AND ResourceAttributes['k8s.namespace.name'] = %(ns)s
          AND SeverityText IN ('ERROR', 'FATAL', 'CRITICAL', 'WARNING')
        GROUP BY pod_name, SeverityText
        ORDER BY cnt DESC
        LIMIT %(top_k)s
        """
        rows = self.client.execute(
            query, {"t_start": t_start, "t_end": t_end, "ns": ns, "top_k": top_k}
        )
        return [
            PodSuspicion(
                pod=row[0] or "unknown",
                reason=f"{row[2]} {row[1]} log entries",
                score=float(row[2]),
                details={"severity": row[1], "count": row[2]},
            )
            for row in rows
        ]


# Offline demo (no ClickHouse needed)

def demo_attribution():
    """Demonstrate pod attribution with simulated data (no DB needed)."""
    print("=== Pod Attribution Demo (offline) ===\n")

    # Simulate: model detected anomaly in namespace "victim-app"
    attributor = PodAttributor(client=None)

    # Scenario s2: secrets enumeration
    alert = attributor.attribute(
        namespace="victim-app",
        window_start=datetime(2025, 3, 14, 12, 30),
        modality_scores={"audit": 0.85, "logs": 0.12, "metrics": 0.05, "network": 0.08},
        attention_weights=[0.62, 0.15, 0.10, 0.13],
    )
    print("Scenario: s2 Secrets Enumeration")
    print(f"  Namespace: {alert.namespace}")
    print(f"  Score: {alert.anomaly_score:.3f}")
    print(f"  Dominant: {alert.dominant_modality}")
    print(f"  Attention: {alert.attention_weights}")
    print(f"  Action: {alert.recommended_action}")

    # Scenario s4: network scan
    alert2 = attributor.attribute(
        namespace="default",
        window_start=datetime(2025, 3, 14, 14, 15),
        modality_scores={"audit": 0.10, "logs": 0.05, "metrics": 0.15, "network": 0.90},
        attention_weights=[0.08, 0.05, 0.12, 0.75],
    )
    print("\nScenario: s4 Network Scan")
    print(f"  Dominant: {alert2.dominant_modality}")
    print(f"  Attention: {alert2.attention_weights}")
    print(f"  Action: {alert2.recommended_action}")

    # Scenario s9: RBAC escalation (audit-only)
    alert3 = attributor.attribute(
        namespace="kube-system",
        window_start=datetime(2025, 3, 14, 16, 45),
        modality_scores={"audit": 0.70, "logs": 0.02, "metrics": 0.01, "network": 0.03},
        attention_weights=[0.85, 0.05, 0.05, 0.05],
    )
    print("\nScenario: s9 RBAC Escalation")
    print(f"  Dominant: {alert3.dominant_modality}")
    print(f"  Attention: {alert3.attention_weights}")
    print(f"  Action: {alert3.recommended_action}")

    print("\nDemo complete!")


if __name__ == "__main__":
    demo_attribution()
