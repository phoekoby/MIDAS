"""
llm_classifier.py -- L3 LLM-Based Anomaly Classifier
=============================================================

Classifies detected anomalies into categories using an LLM:
  - security_threat: real attack requiring incident response
  - operational_incident: infrastructure issue (OOM, misconfiguration)
  - benign_anomaly: expected spike (deployment, scaling event)

Also provides:
  - MITRE ATT&CK technique mapping (T1496, T1552, etc.)
  - Human-readable explanation
  - Confidence score
  - Remediation suggestion

Scientific basis:
  - Lin et al. (2022) — RAPID: alert triage with ML
  - Brown et al. (2020) — Few-shot learning with LLMs (GPT-3)
  - Wei et al. (2022) — Chain-of-Thought prompting

Architecture:
  L1/L2 detect anomaly → L3 enriches with context → structured output

The LLM is NOT on the critical detection path:
  L1+L2 detect and alert independently; L3 enriches asynchronously.

Usage:
    classifier = LLMClassifier()
    result = classifier.classify(anomaly_context)
    # Falls back to rule-based if LLM unavailable
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

# Data structures

@dataclass
class AnomalyContext:
    """Input context for LLM classification."""
    namespace: str
    window_start: str
    anomaly_score: float
    dominant_modality: str
    attention_weights: dict[str, float]
    per_modality_scores: dict[str, float]
    top_features: list[dict]  # [{name, value, z_score, modality}]
    # Optional raw event samples for richer context
    raw_audit_events: list[str] = field(default_factory=list)
    raw_log_entries: list[str] = field(default_factory=list)
    raw_network_flows: list[str] = field(default_factory=list)


@dataclass
class ClassificationResult:
    """Output of LLM classification."""
    category: str  # security_threat | operational_incident | benign_anomaly
    scenario: str  # predicted scenario (s1_cryptominer, ..., unknown)
    mitre_tactic: str
    mitre_technique: str
    confidence: float
    explanation: str
    remediation: str
    method: str  # "llm" or "rule_based"

    def to_dict(self) -> dict:
        return asdict(self)


# MITRE ATT&CK Knowledge Base

MITRE_KB = {
    "T1496": {
        "name": "Resource Hijacking",
        "tactic": "Impact",
        "indicators": ["high CPU", "mining", "outbound traffic", "crypto"],
        "key_features": ["feat_container_cpu_usage_mean", "feat_external_egress",
                         "feat_total_flows"],
    },
    "T1552": {
        "name": "Unsecured Credentials",
        "tactic": "Credential Access",
        "indicators": ["secrets access", "list secrets", "token request"],
        "key_features": ["feat_secrets_access_count", "feat_secrets_list_count",
                         "feat_token_request_count", "feat_secrets_list_ratio"],
    },
    "T1611": {
        "name": "Escape to Host",
        "tactic": "Privilege Escalation",
        "indicators": ["privileged pod", "hostPID", "hostPath", "hostNetwork"],
        "key_features": ["feat_new_pod_count", "feat_write_sensitive_count"],
    },
    "T1046": {
        "name": "Network Service Discovery",
        "tactic": "Discovery",
        "indicators": ["port scan", "SYN scan", "nmap", "many ports"],
        "key_features": ["feat_syn_count", "feat_port_diversity_ratio",
                         "feat_wellknown_ports_scanned", "feat_suspicious_port_hits"],
    },
    "T1609": {
        "name": "Container Administration Command",
        "tactic": "Execution",
        "indicators": ["exec", "kubectl exec", "storm", "many pods"],
        "key_features": ["feat_exec_events_count", "feat_portforward_count"],
    },
    "T1210": {
        "name": "Exploitation of Remote Services",
        "tactic": "Lateral Movement",
        "indicators": ["cross-namespace", "service probe", "lateral"],
        "key_features": ["feat_cross_namespace_access", "feat_lateral_flow_count",
                         "feat_unique_external_dst"],
    },
    "T1190": {
        "name": "Exploit Public-Facing Application",
        "tactic": "Initial Access",
        "indicators": ["HTTP error", "4xx", "5xx", "path fuzzing"],
        "key_features": ["feat_error_count", "feat_error_ratio",
                         "feat_unseen_templates"],
    },
    "T1098": {
        "name": "Account Manipulation",
        "tactic": "Persistence",
        "indicators": ["RBAC", "ClusterRoleBinding", "cluster-admin"],
        "key_features": ["feat_rbac_change_count", "feat_write_sensitive_count"],
    },
    "T1041": {
        "name": "Exfiltration Over C2 Channel",
        "tactic": "Exfiltration",
        "indicators": ["large outbound", "DNS fan-out", "exfiltration"],
        "key_features": ["feat_external_egress", "feat_dns_unique_domains",
                         "feat_dns_query_count", "feat_total_flows"],
    },
    "T1110": {
        "name": "Brute Force",
        "tactic": "Credential Access",
        "indicators": ["failed auth", "invalid auth", "denied", "anonymous"],
        "key_features": ["feat_failed_requests_count", "feat_denied_count",
                         "feat_failed_ratio", "feat_anonymous_count"],
    },
}


# Rule-based fallback classifier

class RuleBasedClassifier:
    """
    Deterministic fallback classifier using feature heuristics.

    Used when LLM is unavailable or for latency-critical paths.
    """

    def classify(self, ctx: AnomalyContext) -> ClassificationResult:
        """Classify anomaly using rule-based logic."""
        top_feat_names = {f["name"] for f in ctx.top_features}
        top_feat_map = {f["name"]: f for f in ctx.top_features}

        best_technique = None
        best_score = 0.0

        for tech_id, tech_info in MITRE_KB.items():
            # Count how many key features are in top anomalous features
            matched = sum(1 for f in tech_info["key_features"] if f in top_feat_names)
            if matched == 0:
                continue

            # Score = matched features / total key features * modality alignment
            coverage = matched / len(tech_info["key_features"])

            # Boost if dominant modality aligns
            modality_boost = 1.0
            if ctx.dominant_modality == "audit" and tech_id in ("T1552", "T1609", "T1098", "T1110"):
                modality_boost = 1.3
            elif ctx.dominant_modality == "network" and tech_id in ("T1046", "T1210", "T1041"):
                modality_boost = 1.3
            elif ctx.dominant_modality == "metrics" and tech_id in ("T1496", "T1611"):
                modality_boost = 1.3

            score = coverage * modality_boost
            if score > best_score:
                best_score = score
                best_technique = tech_id

        if best_technique and best_score >= 0.3:
            tech = MITRE_KB[best_technique]
            confidence = min(0.95, best_score * 0.7 + 0.2)

            # Map technique to scenario
            tech_to_scenario = {
                "T1496": "s1_cryptominer", "T1552": "s2_secrets_enum",
                "T1611": "s3_privileged_pod", "T1046": "s4_network_scan",
                "T1609": "s5_exec_storm", "T1210": "s6_lateral_move",
                "T1190": "s8_http_error_storm", "T1098": "s9_rbac_escalation",
                "T1041": "s10_exfiltration", "T1110": "s11_brute_force",
            }

            matched_features = [
                f for f in ctx.top_features
                if f["name"] in tech["key_features"]
            ]
            feat_desc = ", ".join(
                f"{f['name']}={f['value']:.2f} (z={f['z_score']:.1f})"
                for f in matched_features[:3]
            )

            return ClassificationResult(
                category="security_threat",
                scenario=tech_to_scenario.get(best_technique, "unknown"),
                mitre_tactic=tech["tactic"],
                mitre_technique=best_technique,
                confidence=confidence,
                explanation=f"Detected {tech['name']} ({best_technique}). "
                            f"Key indicators: {feat_desc}. "
                            f"Dominant modality: {ctx.dominant_modality} "
                            f"(attention={ctx.attention_weights.get(ctx.dominant_modality, 0):.2f}).",
                remediation=f"Investigate {ctx.namespace} for {tech['name']}. "
                            f"Check {ctx.dominant_modality} telemetry.",
                method="rule_based",
            )

        # Check for operational incident patterns
        ops_features = {
            "feat_container_restarts_delta", "feat_container_waiting_count",
            "feat_oom_kill_count", "feat_pod_crash_count",
        }
        if top_feat_names & ops_features:
            return ClassificationResult(
                category="operational_incident",
                scenario="operational",
                mitre_tactic="",
                mitre_technique="",
                confidence=0.6,
                explanation=f"Operational anomaly in {ctx.namespace}. "
                            f"Indicators: container restarts, OOM kills, or pod crashes.",
                remediation=f"Check pod health in {ctx.namespace}. "
                            f"Review resource limits and recent deployments.",
                method="rule_based",
            )

        return ClassificationResult(
            category="benign_anomaly",
            scenario="unknown",
            mitre_tactic="",
            mitre_technique="",
            confidence=0.4,
            explanation=f"Anomaly detected in {ctx.namespace} but no known attack pattern matched. "
                        f"Dominant modality: {ctx.dominant_modality}.",
            remediation=f"Review anomalous features in {ctx.namespace} manually.",
            method="rule_based",
        )


# LLM Classifier

SYSTEM_PROMPT = """You are a Kubernetes security analyst specializing in threat detection.
You analyze anomaly detection results from a multimodal telemetry system monitoring a Kubernetes cluster.

The system processes 4 telemetry channels:
- audit: Kubernetes API audit logs (RBAC, exec, secrets access, pod creation)
- logs: Application and system logs (error rates, Falco alerts, log templates)
- metrics: Resource metrics (CPU, memory, pod health, deployments)
- network: Network flows (connections, DNS, port scans, lateral movement)

Your task: classify each anomaly into one of three categories:
1. security_threat — real attack requiring incident response
2. operational_incident — infrastructure issue (OOM, deployment failure)
3. benign_anomaly — expected behavior (scaling event, periodic job)

For security threats, map to MITRE ATT&CK for Containers.

Respond ONLY with valid JSON matching this schema:
{
  "category": "security_threat|operational_incident|benign_anomaly",
  "scenario": "descriptive name or 'unknown'",
  "mitre_tactic": "MITRE tactic name or empty",
  "mitre_technique": "T-number or empty",
  "confidence": 0.0-1.0,
  "explanation": "2-3 sentence analysis",
  "remediation": "1-2 sentence recommendation"
}"""


def _build_user_prompt(ctx: AnomalyContext) -> str:
    """Build the user prompt from anomaly context."""
    lines = [
        f"Anomaly detected in namespace '{ctx.namespace}' at {ctx.window_start}.",
        f"Overall anomaly score: {ctx.anomaly_score:.3f}",
        f"Dominant modality: {ctx.dominant_modality}",
        "",
        "Attention weights (higher = more anomalous):",
    ]
    for mod, w in sorted(ctx.attention_weights.items(), key=lambda x: -x[1]):
        lines.append(f"  {mod}: {w:.4f}")

    lines.append("")
    lines.append("Per-modality anomaly scores:")
    for mod, s in sorted(ctx.per_modality_scores.items(), key=lambda x: -x[1]):
        lines.append(f"  {mod}: {s:.4f}")

    lines.append("")
    lines.append("Top anomalous features (sorted by z-score):")
    for f in ctx.top_features[:10]:
        lines.append(f"  [{f['modality']}] {f['name']} = {f['value']:.4f} (z-score: {f['z_score']:.2f})")

    if ctx.raw_audit_events:
        lines.append("")
        lines.append("Sample audit events:")
        for e in ctx.raw_audit_events[:5]:
            lines.append(f"  {e}")

    if ctx.raw_log_entries:
        lines.append("")
        lines.append("Sample log entries:")
        for e in ctx.raw_log_entries[:5]:
            lines.append(f"  {e}")

    if ctx.raw_network_flows:
        lines.append("")
        lines.append("Sample network flows:")
        for e in ctx.raw_network_flows[:5]:
            lines.append(f"  {e}")

    return "\n".join(lines)


class LLMClassifier:
    """
    LLM-based anomaly classifier with rule-based fallback.

    Uses Claude Sonnet for classification. Falls back to deterministic
    rules if the API is unavailable or returns invalid response.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-6-20250514",
        api_key: str | None = None,
        max_tokens: int = 500,
        temperature: float = 0.1,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.fallback = RuleBasedClassifier()

        # Try to initialize Anthropic client
        self._client = None
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=api_key)
            except ImportError:
                pass

    def classify(self, ctx: AnomalyContext) -> ClassificationResult:
        """Classify anomaly. Uses LLM if available, otherwise rule-based."""
        if self._client is None:
            return self.fallback.classify(ctx)

        try:
            return self._classify_llm(ctx)
        except Exception as e:
            print(f"  LLM classification failed ({e}), using fallback")
            return self.fallback.classify(ctx)

    def _classify_llm(self, ctx: AnomalyContext) -> ClassificationResult:
        """Classify using LLM API."""
        user_prompt = _build_user_prompt(ctx)

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )

        text = response.content[0].text.strip()

        # Extract JSON from response
        if text.startswith("```"):
            # Strip markdown code block
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]

        result = json.loads(text)

        return ClassificationResult(
            category=result.get("category", "benign_anomaly"),
            scenario=result.get("scenario", "unknown"),
            mitre_tactic=result.get("mitre_tactic", ""),
            mitre_technique=result.get("mitre_technique", ""),
            confidence=float(result.get("confidence", 0.5)),
            explanation=result.get("explanation", ""),
            remediation=result.get("remediation", ""),
            method="llm",
        )

    def classify_batch(
        self,
        contexts: list[AnomalyContext],
        use_llm: bool = True,
    ) -> list[ClassificationResult]:
        """Classify a batch of anomalies."""
        results = []
        for ctx in contexts:
            if use_llm and self._client is not None:
                result = self.classify(ctx)
            else:
                result = self.fallback.classify(ctx)
            results.append(result)
        return results


# Smoke test

if __name__ == "__main__":
    # Test rule-based classifier
    ctx = AnomalyContext(
        namespace="default",
        window_start="2026-03-01T12:00:00Z",
        anomaly_score=3.5,
        dominant_modality="audit",
        attention_weights={"audit": 0.65, "logs": 0.10, "metrics": 0.15, "network": 0.10},
        per_modality_scores={"audit": 5.2, "logs": 0.3, "metrics": 0.8, "network": 0.4},
        top_features=[
            {"name": "feat_secrets_access_count", "value": 45.0, "z_score": 8.5, "modality": "audit"},
            {"name": "feat_secrets_list_count", "value": 30.0, "z_score": 7.2, "modality": "audit"},
            {"name": "feat_token_request_count", "value": 12.0, "z_score": 5.1, "modality": "audit"},
            {"name": "feat_total_events", "value": 150.0, "z_score": 3.0, "modality": "audit"},
        ],
    )

    classifier = RuleBasedClassifier()
    result = classifier.classify(ctx)
    print(f"Category: {result.category}")
    print(f"Scenario: {result.scenario}")
    print(f"MITRE: {result.mitre_technique} ({result.mitre_tactic})")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Explanation: {result.explanation}")
    print(f"Method: {result.method}")

    # Test network scan
    ctx2 = AnomalyContext(
        namespace="kube-system",
        window_start="2026-03-01T12:05:00Z",
        anomaly_score=4.1,
        dominant_modality="network",
        attention_weights={"audit": 0.08, "logs": 0.05, "metrics": 0.07, "network": 0.80},
        per_modality_scores={"audit": 0.2, "logs": 0.1, "metrics": 0.3, "network": 8.5},
        top_features=[
            {"name": "feat_syn_count", "value": 2000.0, "z_score": 12.0, "modality": "network"},
            {"name": "feat_port_diversity_ratio", "value": 0.95, "z_score": 9.0, "modality": "network"},
            {"name": "feat_wellknown_ports_scanned", "value": 100.0, "z_score": 8.0, "modality": "network"},
            {"name": "feat_suspicious_port_hits", "value": 50.0, "z_score": 7.0, "modality": "network"},
        ],
    )

    result2 = classifier.classify(ctx2)
    print("\nNetwork scan test:")
    print(f"Category: {result2.category}")
    print(f"MITRE: {result2.mitre_technique} = {result2.scenario}")
    assert result2.mitre_technique == "T1046", f"Expected T1046, got {result2.mitre_technique}"

    # Test operational incident
    ctx3 = AnomalyContext(
        namespace="monitoring",
        window_start="2026-03-01T12:10:00Z",
        anomaly_score=2.0,
        dominant_modality="metrics",
        attention_weights={"audit": 0.10, "logs": 0.20, "metrics": 0.60, "network": 0.10},
        per_modality_scores={"audit": 0.1, "logs": 0.5, "metrics": 3.0, "network": 0.2},
        top_features=[
            {"name": "feat_container_restarts_delta", "value": 15.0, "z_score": 6.0, "modality": "metrics"},
            {"name": "feat_container_waiting_count", "value": 5.0, "z_score": 4.0, "modality": "metrics"},
        ],
    )

    result3 = classifier.classify(ctx3)
    print("\nOperational incident test:")
    print(f"Category: {result3.category}")
    assert result3.category == "operational_incident", f"Expected operational, got {result3.category}"

    print("\nSmoke test passed!")
