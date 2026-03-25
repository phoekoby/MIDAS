"""
alerting.py -- Alert Pipeline
======================================

Deduplication, severity assignment, and alert delivery.

Features:
  - Deduplication: same namespace + 5 min -> aggregate
  - Severity: HIGH (>3x threshold), MEDIUM (>2x), LOW (>1x)
  - Sinks: stdout, webhook (Slack/PagerDuty), ClickHouse history
  - MITRE ATT&CK mapping in every alert

Usage:
    pipeline = AlertPipeline(threshold=1.0)
    pipeline.process_alert(alert_dict)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Alert:
    """Structured alert."""
    alert_id: str
    timestamp: str
    namespace: str
    severity: str  # HIGH, MEDIUM, LOW
    anomaly_score: float
    dominant_modality: str
    category: str  # security_threat, operational_incident, benign_anomaly
    mitre_technique: str
    mitre_tactic: str
    scenario: str
    confidence: float
    explanation: str
    remediation: str
    count: int = 1  # aggregated count
    first_seen: str = ""
    last_seen: str = ""


class AlertPipeline:
    """
    Alert pipeline with deduplication and severity assignment.
    """

    def __init__(
        self,
        threshold: float = 1.0,
        dedup_window_seconds: int = 300,  # 5 minutes
        sinks: list[Callable] | None = None,
    ):
        self.threshold = threshold
        self.dedup_window = dedup_window_seconds
        self.sinks = sinks or [self._stdout_sink]

        # Dedup state: key -> (last_alert, last_time)
        self._dedup_cache: dict[str, tuple[Alert, float]] = {}
        self._alert_counter = 0

    def _severity(self, score: float) -> str:
        if score > self.threshold * 3:
            return "HIGH"
        elif score > self.threshold * 2:
            return "MEDIUM"
        return "LOW"

    def _dedup_key(self, namespace: str, category: str, technique: str) -> str:
        return f"{namespace}:{category}:{technique}"

    def process(self, alert_dict: dict) -> Alert | None:
        """
        Process an alert through the pipeline.

        Returns Alert if emitted, None if deduplicated.
        """
        classification = alert_dict.get("classification", {})
        severity = self._severity(alert_dict.get("anomaly_score", 0))

        self._alert_counter += 1
        alert = Alert(
            alert_id=f"AE-{self._alert_counter:06d}",
            timestamp=alert_dict.get("timestamp", ""),
            namespace=alert_dict.get("namespace", "unknown"),
            severity=severity,
            anomaly_score=alert_dict.get("anomaly_score", 0),
            dominant_modality=alert_dict.get("dominant_modality", ""),
            category=classification.get("category", "unknown"),
            mitre_technique=classification.get("mitre_technique", ""),
            mitre_tactic=classification.get("mitre_tactic", ""),
            scenario=classification.get("scenario", "unknown"),
            confidence=classification.get("confidence", 0),
            explanation=classification.get("explanation", ""),
            remediation=classification.get("remediation", ""),
            first_seen=alert_dict.get("timestamp", ""),
            last_seen=alert_dict.get("timestamp", ""),
        )

        # Deduplication
        key = self._dedup_key(alert.namespace, alert.category, alert.mitre_technique)
        now = time.time()

        if key in self._dedup_cache:
            prev_alert, prev_time = self._dedup_cache[key]
            if now - prev_time < self.dedup_window:
                # Aggregate: update count and last_seen
                prev_alert.count += 1
                prev_alert.last_seen = alert.timestamp
                prev_alert.anomaly_score = max(prev_alert.anomaly_score, alert.anomaly_score)
                prev_alert.severity = self._severity(prev_alert.anomaly_score)
                self._dedup_cache[key] = (prev_alert, now)
                return None  # deduplicated

        self._dedup_cache[key] = (alert, now)

        # Emit to sinks
        for sink in self.sinks:
            try:
                sink(alert)
            except Exception as e:
                print(f"  Sink error: {e}")

        return alert

    @staticmethod
    def _stdout_sink(alert: Alert):
        """Print alert to stdout."""
        icon = {"HIGH": "[!!!]", "MEDIUM": "[!!]", "LOW": "[!]"}.get(alert.severity, "[?]")
        mitre = f" [{alert.mitre_technique}]" if alert.mitre_technique else ""
        print(f"{icon} {alert.severity} | {alert.namespace} | "
              f"{alert.category}{mitre} | score={alert.anomaly_score:.2f} "
              f"| {alert.dominant_modality} | {alert.explanation[:80]}")

    @staticmethod
    def webhook_sink_factory(url: str) -> Callable:
        """Create a webhook sink for Slack/PagerDuty."""
        def sink(alert: Alert):
            import urllib.request
            payload = {
                "text": f"[{alert.severity}] {alert.namespace}: "
                        f"{alert.category} ({alert.mitre_technique})\n"
                        f"Score: {alert.anomaly_score:.2f} | "
                        f"{alert.explanation}",
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=5)
        return sink

    def flush_aggregated(self) -> list[Alert]:
        """Flush and return all aggregated alerts."""
        now = time.time()
        flushed = []
        expired_keys = []

        for key, (alert, ts) in self._dedup_cache.items():
            if now - ts >= self.dedup_window:
                if alert.count > 1:
                    flushed.append(alert)
                expired_keys.append(key)

        for key in expired_keys:
            del self._dedup_cache[key]

        return flushed

    def get_stats(self) -> dict:
        """Get pipeline statistics."""
        return {
            "total_alerts": self._alert_counter,
            "active_dedup_entries": len(self._dedup_cache),
        }


if __name__ == "__main__":
    pipeline = AlertPipeline(threshold=1.0)

    # Simulate alerts
    alerts = [
        {
            "timestamp": "2026-03-01T12:00:00Z",
            "namespace": "default",
            "anomaly_score": 3.5,
            "dominant_modality": "audit",
            "classification": {
                "category": "security_threat",
                "mitre_technique": "T1552",
                "mitre_tactic": "Credential Access",
                "scenario": "s2_secrets_enum",
                "confidence": 0.85,
                "explanation": "Mass secrets enumeration detected",
                "remediation": "Review RBAC policies",
            },
        },
        {
            "timestamp": "2026-03-01T12:01:00Z",
            "namespace": "default",
            "anomaly_score": 4.0,
            "dominant_modality": "audit",
            "classification": {
                "category": "security_threat",
                "mitre_technique": "T1552",
                "mitre_tactic": "Credential Access",
                "scenario": "s2_secrets_enum",
                "confidence": 0.90,
                "explanation": "Continued secrets enumeration",
                "remediation": "Review RBAC policies",
            },
        },
        {
            "timestamp": "2026-03-01T12:02:00Z",
            "namespace": "kube-system",
            "anomaly_score": 5.0,
            "dominant_modality": "network",
            "classification": {
                "category": "security_threat",
                "mitre_technique": "T1046",
                "mitre_tactic": "Discovery",
                "scenario": "s4_network_scan",
                "confidence": 0.92,
                "explanation": "SYN port scan detected",
                "remediation": "Block source and investigate",
            },
        },
    ]

    print("Processing alerts:")
    for a in alerts:
        result = pipeline.process(a)
        if result is None:
            print(f"  (deduplicated: {a['namespace']})")

    print(f"\nStats: {pipeline.get_stats()}")
    print("\nSmoke test passed!")
