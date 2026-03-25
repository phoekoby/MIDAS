# Critical Review: MIDAS
## Threats to Validity & Limitations Analysis

**Date**: 2026-03-14
**Reviewer**: Automated code review (ML pipeline + cybersecurity)

---

## 1. Internal Validity Threats

### 1.1 Data Leakage in DeepSAD Fine-Tuning (FIXED)

**Severity**: CRITICAL
**File**: `models/train_all.py`
**Description**: All attack samples (including test set) were used in DeepSAD fine-tuning, causing test data leakage. The model saw test attacks during training, artificially inflating PR-AUC and recall metrics.
**Fix applied**: Filter attacks to train+val splits only: `np.intersect1d(attack_idx, np.concatenate([train_idx, val_idx]))`
**Impact on results**: Previous DeepSAD metrics (PR-AUC=0.730, composite a=0.9) may be overestimated. Retrain required.

### 1.2 Scaler Not Saved for Extended/Wide Models (FIXED)

**Severity**: HIGH
**File**: `models/train_all.py`
**Description**: Only base scaler was serialized. Extended and wide model inference would fail due to missing QuantileTransformer.
**Fix applied**: Save `scaler_extended.joblib`, `scaler_wide.joblib`, `wide_feature_cols.joblib`.

### 1.3 Feature Engineering NaN Propagation (FIXED)

**Severity**: HIGH
**File**: `models/feature_engineering.py`
**Description**: Rolling standard deviation filled NaN with 0.0 instead of epsilon. When dividing by std=0 in z-score computation, produced 0/0=NaN for constant-value windows, then silently filled with 0. This hides potentially anomalous constant-signal patterns.
**Fix applied**: `fillna(EPS)` instead of `fillna(0.0)`.

### 1.4 Temporal Split Assumptions

**Severity**: MEDIUM
**Description**: The 70/15/15 temporal split assumes time-ordered data. If attacks are clustered at the end of the collection period, the test set is disproportionately attack-heavy relative to real-world prevalence.
**Mitigation**: All attacks forced to test set by design (unsupervised evaluation).

---

## 2. External Validity Threats

### 2.1 Single Cluster Evaluation

All experiments run on a single 3-node kubeadm cluster. Results may not generalize to:
- Managed Kubernetes (EKS, GKE, AKS) with different audit policies
- Large-scale clusters (100+ nodes) with higher baseline noise
- Clusters with service mesh (Istio/Linkerd) that alters network telemetry

### 2.2 Synthetic Attack Scenarios

Attack scenarios (s1-s11) are scripted, producing deterministic signals. Real-world APT campaigns:
- Use evasion techniques (slow-and-low, living-off-the-land)
- Generate weaker signals spread over longer time windows
- May not trigger Falco/audit alerts at all

### 2.3 Class Imbalance (1:290)

Extreme imbalance means PR-AUC is the appropriate metric (not ROC-AUC). However:
- SMOTE augmentation in DeepSAD may introduce unrealistic attack patterns
- Small attack count (671 windows) limits per-scenario statistical significance

---

## 3. Cybersecurity Detection Gaps

### 3.1 T1611 Container Escape — Incomplete Detection (FIXED)

**Previously missed**:
- `capabilities.add: [SYS_ADMIN]` without `privileged=true`
- `allowPrivilegeEscalation: true`
- Dangerous hostPath mounts (`/var/run/docker.sock`, `/proc`, `/sys`)
- `procMount: Unmasked`
- Disabled AppArmor/Seccomp annotations

**Fix applied**: Extended audit_parser with capability checks, dangerous path detection.

### 3.2 T1210 Lateral Movement — Service Mesh Blind Spot

Cilium Hubble captures L3/L4 flows but:
- Service mesh encrypted traffic (mTLS) may hide actual cross-namespace communication
- DNS-based lateral movement (resolve internal service → connect) appears as external DNS query
- `cross_ns_flow_count` only detects direct pod-to-pod flows, not proxy-mediated

### 3.3 DNS Tunneling Detection

`feat_dns_unique_domains` is permanently 0 (Cilium L7 DNS proxy disabled). Even if enabled:
- No domain entropy analysis (high entropy = potential C2)
- No base domain aggregation (b1.c2.com, b2.c2.com counted separately)
- No temporal DNS frequency analysis

### 3.4 Log Evasion

Drain3 template mining with `MIN_TEMPLATE_COUNT=5` means:
- Single-occurrence attack logs are classified as "unseen" (good)
- But if attacker crafts unique payloads for each action, `feat_unseen_templates` increments slowly
- Falco events skip Drain3 entirely, losing attack signatures in template space

---

## 4. Architectural Limitations

### 4.1 Loss Weight Justification

Current weights `(1.0, 1.0, 1.0, 2.0)` give metrics modality 2x importance. This is:
- Not derived from data (e.g., signal-to-noise ratio per modality)
- Not adaptive (doesn't change with training progress)
- Potentially suboptimal if network modality has stronger attack signals

**Recommendation**: Ablation study over weight configurations, or adaptive weighting.

### 4.2 Latent Dimension Selection

Z-dimensions chosen heuristically:
- Base: Z_AUDIT=10, Z_LOGS=3, Z_METRICS=16, Z_NETWORK=8 (compression 43-55%)
- Wide: `z = max(3, round(n * 0.4))` — uniform 40% compression

No information-theoretic justification (e.g., PCA explained variance, VAE ELBO analysis).

### 4.3 Window Size Fixed at 1 Minute

1-minute windows may be too coarse for:
- s11_brute_force (40s duration — fits in single window)
- s9_rbac_escalation (15s — barely detectable)

And too fine for:
- s1_cryptominer (5-6 min — signal diluted across 5-6 windows)

Multi-scale windowing (30s + 1m + 5m) could improve detection across all scenarios.

---

## 5. Reproducibility

### 5.1 Missing Requirements File

No `requirements.txt` or `pyproject.toml` in project root. Dependencies hardcoded in Dockerfile only.

### 5.2 Git State

Large portions of code not committed:
- `models/` directory (all model implementations)
- `notebooks/` directory (all experiments)
- New documentation files

### 5.3 Random Seeds

`SEED=42` set in `train_all.py` but:
- ClickHouse data ordering is non-deterministic
- SMOTE augmentation uses seed but k-neighbors depend on data order
- CosineAnnealingLR + early stopping makes exact reproduction difficult

---

## 6. Summary of Fixes Applied (2026-03-14)

| Issue | Severity | Status | File |
|-------|----------|--------|------|
| DeepSAD data leakage | CRITICAL | FIXED | train_all.py |
| Scaler serialization | HIGH | FIXED | train_all.py |
| T1611 capabilities detection | HIGH | FIXED | audit_parser.py |
| Z-score NaN propagation | HIGH | FIXED | feature_engineering.py |
| Window size mismatch (5m→1m) | HIGH | FIXED | workload_parser.py |
| Shape assertions missing | MEDIUM | FIXED | attention_fusion_ae.py |

**All fixes require dataset recollection and model retraining to validate.**
