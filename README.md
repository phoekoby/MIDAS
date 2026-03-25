# MIDAS

**Multimodal Deep Learning for Kubernetes Security Threat Detection**

A research framework for detecting security threats in Kubernetes clusters using multimodal telemetry analysis. Combines audit logs, application logs, cluster metrics, and network flows through attention-based fusion with temporal prediction.

![Architecture](models/saved/plots/architecture_diagram.png)

## Key Results

<!-- AUTO:key_results -->
| Model | PR-AUC | 95% CI | F1 (oracle) | F1 (val) | Recall@FPR=1% | Params |
|-------|--------|--------|-------------|----------|---------------|--------|
| **Temporal Prediction** | **0.788** | [0.753, 0.821] | **0.731** | **0.443** | **0.868** | 43,458 |
| Attention-MFA | 0.662 | [0.669, 0.746] | 0.697 | 0.442 | 0.813 | 34,203 |
| USAD | 0.672 | [0.626, 0.712] | 0.692 | 0.452 | 0.789 | 17,510 |
| DeepSAD Weighted | 0.623 | [0.578, 0.670] | 0.702 | 0.434 | 0.791 | 34,203 |
| AnomalyTransformer | 0.658 | -- | 0.682 | 0.371 | 0.715 | 141,075 |
<!-- /AUTO:key_results -->

### Temporal Voting (Post-Processing)

Score smoothing (causal moving average, w=5) dramatically improves detection:

<!-- AUTO:temporal_voting -->
| Model | Baseline F1 | Smooth(w=5) F1 | Improvement |
|-------|-------------|----------------|-------------|
| Temporal Prediction | 0.731 | **0.933** | +0.203 |
| Attention-MFA | 0.700 | **0.972** | +0.272 |
| Early Fusion | 0.743 | **0.960** | +0.218 |
| USAD | 0.692 | **0.950** | +0.259 |
<!-- /AUTO:temporal_voting -->

### Statistical Significance

All model pairs show statistically significant differences (Wilcoxon signed-rank test, Bonferroni-corrected, p < 0.05). Temporal Prediction AE vs all others: p < 10^-60.

### Ablation Studies

| Experiment | Key Finding |
|------------|-------------|
| Modality robustness | Metrics most critical (-47.5% PR-AUC when removed), Network second (-45.6%) |
| Alpha sweep | Prediction head essential: alpha=1.0 (no prediction) drops PR-AUC 6.6x |
| Fusion method | Self-attention + MAX-NORM best; early fusion loses 9% |
| Scoring method | MAX-NORM > Mahalanobis > SUM |
| Cross-model ensemble | Vote(union) achieves 100% Recall@FPR=1% on 8/10 scenarios |
| Noise robustness | Stable at sigma=0.1 (-5% PR-AUC), degrades at sigma>=0.5 |

### Error Analysis

| Model | TP | FP | FN | FPR | FNR |
|-------|----|----|----|----|-----|
| Temporal Prediction | 69 | 9 | 15 | 0.04% | 17.9% |
| Attention-MFA | 57 | 2 | 27 | 0.01% | 32.1% |

### Inference Latency

| Model | Parameters | Memory | Latency (bs=512) | Throughput |
|-------|-----------|--------|-------------------|------------|
| Early Fusion AE | 40,555 | 0.15 MB | 0.55 ms | 931K w/s |
| USAD | 17,510 | 0.07 MB | 0.99 ms | 519K w/s |
| Temporal Prediction | 43,458 | 0.17 MB | 2.70 ms | 190K w/s |
| Attention-MFA | 34,203 | 0.13 MB | 2.76 ms | 186K w/s |

All models meet real-time requirements (< 3 ms per batch of 512 windows).

---

## Visualizations

<details>
<summary>Bootstrap Confidence Intervals</summary>

![Bootstrap CI](models/saved/plots/sci_01_bootstrap_ci.png)
</details>

<details>
<summary>Wilcoxon Significance Heatmap (Bonferroni-corrected)</summary>

![Wilcoxon](models/saved/plots/sci_02_wilcoxon_heatmap.png)
</details>

<details>
<summary>Error Analysis (Confusion Matrices)</summary>

![Error Analysis](models/saved/plots/sci_03_error_analysis.png)
</details>

<details>
<summary>Inference Latency Benchmark</summary>

![Latency](models/saved/plots/sci_04_latency_benchmark.png)
</details>

<details>
<summary>Attention Weights per Attack Scenario</summary>

![Attention Heatmap](models/saved/plots/sci_05_attention_heatmap.png)
</details>

<details>
<summary>Robustness to Missing Modalities & Noise</summary>

![Robustness](models/saved/plots/sci_06_robustness.png)
</details>

<details>
<summary>Prediction Error Decomposition</summary>

![Prediction Decomposition](models/saved/plots/sci_07_prediction_decomposition.png)
</details>

<details>
<summary>Literature Comparison</summary>

![Literature](models/saved/plots/sci_08_literature_comparison.png)
</details>

<details>
<summary>PR-AUC Comparison</summary>

![PR-AUC Bars](models/saved/plots/01_prauc_bars.png)
</details>

<details>
<summary>Per-Scenario Recall Heatmap</summary>

![Per-Scenario](models/saved/plots/07_per_scenario_recall.png)
</details>

<details>
<summary>Per-Scenario Confusion Matrices</summary>

![Confusion Heatmap](models/saved/plots/per_scenario_confusion_heatmap.png)
</details>

<details>
<summary>t-SNE Latent Space (Normal vs Attack)</summary>

![t-SNE](models/saved/plots/showcase_tsne_latent.png)
</details>

<details>
<summary>Temporal Prediction: Reconstruction vs Prediction Error</summary>

![Temporal Scatter](models/saved/plots/showcase_temporal_scatter.png)
</details>

<details>
<summary>MITRE ATT&CK Coverage</summary>

![MITRE Coverage](models/saved/plots/showcase_mitre_coverage.png)
</details>

<details>
<summary>Falco vs ML Models</summary>

![Falco vs ML](models/saved/plots/showcase_falco_vs_ml.png)
</details>

<details>
<summary>Modality Ablation</summary>

![Modality Ablation](models/saved/plots/abl_01_modality.png)
</details>

<details>
<summary>Alpha Sweep (Prediction Head Impact)</summary>

![Alpha Sweep](models/saved/plots/abl_02_alpha_sweep.png)
</details>

<details>
<summary>Training Loss Curves</summary>

![Training Losses](models/saved/plots/showcase_training_losses.png)
</details>

<details>
<summary>Score Timeline</summary>

![Score Timeline](models/saved/plots/showcase_score_timeline.png)
</details>

<details>
<summary>Threshold Optimization (per-scenario)</summary>

![Threshold](models/saved/plots/threshold_01_per_scenario.png)
</details>

<details>
<summary>Temporal Voting Comparison</summary>

![Voting](models/saved/plots/voting_01_comparison.png)
</details>

---

## Architecture

```
K8s API Audit  -->  Audit Parser (24 feat)  -->  Encoder_A --> z_a (10)  |
App Logs       -->  Log Parser (6 feat)     -->  Encoder_L --> z_l (3)   |--> Self-Attention
Prometheus     -->  Metric Parser (31 feat) -->  Encoder_M --> z_m (18)  |    (2 heads, 18-dim)
Cilium Flows   -->  Network Parser (14 feat)-->  Encoder_N --> z_n (8)   |        |
                                                                                  v
                                                                           z_fusion (39-dim)
                                                                          +-------+-------+
                                                                          v               v
                                                                     4 Decoders    Prediction Head
                                                                     (reconstruct)  (z[t] -> z[t+1])
                                                                          |               |
                                                                          v               v
                                                                     L_recon          L_pred
                                                                          +-------+-------+
                                                                     Score = max(L_recon, L_pred)
```

### Model Zoo

| Model | Type | File | Description |
|-------|------|------|-------------|
| AttentionFusionAutoencoder | Reconstruction | `attention_fusion_ae.py` | Per-modality encoders + multi-head attention fusion |
| TemporalPredictionAE | Prediction | `temporal_prediction.py` | Next-step latent forecasting z[t] -> z_pred[t+1] |
| EarlyFusionAutoencoder | Reconstruction | `early_fusion_ae.py` | Baseline: flat concatenation, no modality structure |
| USAD | Reconstruction | `usad.py` | Dual-decoder adversarial autoencoder (Audibert et al., 2020) |
| AnomalyTransformer | Association | `anomaly_transformer.py` | Transformer with association discrepancy (Xu et al., 2022) |
| TemporalFusionAutoencoder | Reconstruction | `temporal_fusion_ae.py` | LSTM/GRU per-modality temporal encoders |
| TwoStageDetector | Cascade | `two_stage_detector.py` | IsolationForest/OCSVM -> AttentionAE refinement |
| DeepSAD | Semi-supervised | `semi_supervised.py` | Margin loss fine-tuning (Ruff et al., 2020) |

---

## Attack Scenarios (MITRE ATT&CK for Containers)

| ID | MITRE Technique | Scenario | Primary Signal | Test Recall* |
|----|----------------|----------|----------------|-------------|
| s1 | T1496 Resource Hijacking | Cryptominer Deployment | Metrics (CPU) + Network | 69.2% |
| s2 | T1552 Credential Access | Secrets Enumeration | Audit (secrets GET/LIST) | 87.5% |
| s3 | T1611 Container Escape | Privileged Pod Abuse | Audit (privileged + caps) | 30.0% |
| s4 | T1046 Network Discovery | Network Scan (nmap) | Network (SYN count) | **100%** |
| s5 | T1609 Container Execution | Exec Storm (kubectl exec) | Audit (exec count) | 83.3% |
| s6 | T1210 Lateral Movement | Cross-NS Access | Network + Audit | **100%** |
| s8 | T1190 Exploit Public App | HTTP Error Flood | Logs (error rate) | **100%** |
| s9 | T1098 Account Manipulation | RBAC Privilege Escalation | Audit (CRB create) | **100%** |
| s10 | T1041 Exfiltration | Data Exfiltration via C2 | Network (bytes out) | 83.3% |
| s11 | T1110 Brute Force | SSH Brute Force | Audit (denied count) | 91.7% |

*Recall values for Temporal Prediction at F1-optimal threshold.

### Attention Interpretation

The self-attention mechanism provides interpretable per-scenario modality focus:

| Scenario | Audit | Logs | Metrics | Network | Dominant Signal |
|----------|-------|------|---------|---------|-----------------|
| s4 Network Scan | 0.186 | 0.162 | 0.205 | **0.447** | Network (2x baseline) |
| s9 RBAC Escalation | **0.419** | 0.141 | 0.229 | 0.212 | Audit |
| s6 Lateral Movement | **0.390** | 0.143 | 0.250 | 0.218 | Audit |
| s11 Brute Force | **0.346** | 0.158 | 0.243 | 0.253 | Audit |
| Normal (baseline) | 0.273 | 0.229 | 0.271 | 0.226 | Uniform |

---

## Dataset

- **168,407 windows** (1-minute granularity) across 40 Kubernetes namespaces
- **75 features** from 4 modalities (audit: 24, logs: 6, metrics: 31, network: 14)
- **168 attack windows** from 10 MITRE ATT&CK scenarios (imbalance ratio 1:1002)
- **3 days** of continuous monitoring data

### Data Split

| Split | Normal | Attacks | Total | Purpose |
|-------|--------|---------|-------|---------|
| Train | 117,767 | 84 | 117,851 | Model training |
| Validation | 25,235 | 0 | 25,235 | Threshold calibration |
| Test | 25,153 | 84 | 25,321 | Final evaluation |

### Feature Modalities

| Modality | Source | Features | Latent Dim | Examples |
|----------|--------|----------|------------|---------|
| **Audit** | K8s API Audit + Falco | 24 | 10 | API verb counts, RBAC errors, privileged pod creation |
| **Logs** | Application logs (Drain3) | 6 | 3 | Log template frequencies, error rates |
| **Metrics** | K8s & cluster metrics | 31 | 18 | CPU/memory, pod restarts, OOM events |
| **Network** | Cilium Hubble L3/L4 | 14 | 8 | Flow counts, bytes, dropped packets, port entropy |

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional, speeds up training ~10x)
- ~4 GB disk space for dataset and model checkpoints

### Installation

```bash
git clone https://github.com/<your-username>/MIDAS.git
cd MIDAS

# Create virtual environment
python -m venv venv
source venv/bin/activate       # Linux/Mac
# or: venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA (if GPU available)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify installation
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
python models/anomaly_transformer.py   # smoke test
```

---

## Reproducibility Guide

This section describes how to reproduce all results from scratch.

### Step 1: Full Training Pipeline (~40 min on RTX 3060)

```bash
python models/train_all.py
```

This executes 10 phases:

| Phase | Description | Output |
|-------|-------------|--------|
| 1 | Attention-MFA (base 75 features) | `attn_ae_base.pt` |
| 1b | DeepSAD semi-supervised fine-tuning | `attn_ae_deepsad.pt` |
| 1b+ | DeepSAD with class-weighted margin loss | `attn_ae_deepsad_weighted.pt` |
| 1c | Two-stage cascade (IF/OCSVM -> AE) | (scores only) |
| 1d | TMFA temporal ablation (LSTM vs GRU) | `tmfa_lstm.pt`, `tmfa_gru.pt` |
| 2 | Extended features (97 with rolling stats) | `attn_ae_ext.pt` |
| 3-4 | Wide features (155 selected from 900+) | `attn_ae_wide.pt` |
| 5 | Temporal Prediction (next-step forecasting) | `temporal_prediction.pt` |
| 6 | Falco standalone baseline | `falco_evaluation.json` |
| 7 | AnomalyTransformer baseline | `anomaly_transformer.pt` |

**Output files:**
- Model checkpoints: `models/saved/*.pt`
- Anomaly scores: `models/saved/scores_*_test.npy`
- Labels: `models/saved/y_test_v2.npy`, `y_test_temporal.npy`
- Summary table: `models/saved/evaluation_summary_v3.csv`

### Step 2: Scientific Analysis

```bash
# Statistical tests (Wilcoxon + Bonferroni, bootstrap CI, robustness, etc.)
python models/scientific_analysis.py

# Per-scenario confusion matrices and recall heatmap
python models/per_scenario_confusion.py

# Ablation study (modality, fusion, scoring, DeepSAD, ensemble)
python models/ablation_study.py --all

# Hyperparameter sweep (optional, ~2 hours)
python models/hyperparam_sweep.py --exp all
```

### Step 3: Deep Model Analysis

```bash
# Attention interpretability (per-scenario attention weights)
python models/attention_interpretability.py

# Temporal Prediction analysis (recon vs prediction, early detection)
python models/temporal_analysis.py

# Cross-model ensemble + complementarity
python models/cross_model_ensemble.py
```

### Step 4: Advanced Post-Processing

```bash
# Adaptive threshold optimization (5 strategies x 5 models)
python models/threshold_optimizer.py

# Temporal voting (sliding window majority vote, 11 configurations)
python models/temporal_voting.py
```

### Step 5: Visualization

```bash
# Main evaluation plots (10 plots)
python models/visualize_results.py

# Ablation plots (8 plots)
python models/visualize_ablation.py

# Showcase plots for thesis presentation (7 plots)
python models/visualize_showcase.py
```

### Quick Verification (for Reviewers)

If you just want to verify the results without retraining:

```bash
# 1. Verify dataset shape
python -c "
import pandas as pd
df = pd.read_parquet('dataset/features_labeled.parquet')
print(f'Windows: {len(df):,}')
print(f'Features: {len([c for c in df.columns if c.startswith(\"feat_\")])}')
print(f'Normal: {(df.label==0).sum():,}, Attack: {(df.label==1).sum()}')
print(f'Scenarios: {df[df.scenario!=\"\"].scenario.nunique()}')
"

# 2. Verify saved model loads correctly
python -c "
import torch
from models.attention_fusion_ae import AttentionFusionAutoencoder
from models.config import *
d = max(Z_AUDIT,Z_LOGS,Z_METRICS,Z_NETWORK); d += d%2
m = AttentionFusionAutoencoder(N_AUDIT,N_LOGS,N_METRICS,N_NETWORK,Z_AUDIT,Z_LOGS,Z_METRICS,Z_NETWORK,d_attn=d,n_heads=2)
m.load_state_dict(torch.load('models/saved/attn_ae_base.pt',map_location='cpu',weights_only=True),strict=False)
print(f'Attention-MFA: {m.count_parameters():,} params loaded')
"

# 3. Re-evaluate saved scores (instant, no GPU needed)
python -c "
import numpy as np
from sklearn.metrics import precision_recall_curve, auc, f1_score
for name, sf, lf in [
    ('Temporal Prediction', 'scores_temporal_test.npy', 'y_test_temporal.npy'),
    ('Attention-MFA', 'scores_attn_base_test.npy', 'y_test_v2.npy'),
    ('USAD', 'scores_usad_base_test.npy', 'y_test_v2.npy'),
    ('Early Fusion', 'scores_early_fusion_test.npy', 'y_test_v2.npy'),
    ('AnomalyTransformer', 'scores_anomaly_transformer_test.npy', 'y_test_v2.npy'),
]:
    s = np.load(f'models/saved/{sf}')
    y = np.load(f'models/saved/{lf}')
    if len(s) != len(y): continue
    p, r, t = precision_recall_curve(y, s)
    pr = auc(r, p)
    f1s = 2*p*r/(p+r+1e-10)
    f1 = f1s.max()
    print(f'{name:25s}  PR-AUC={pr:.4f}  F1={f1:.4f}  (N={len(y)}, attacks={int(y.sum())})')
"

# 4. Re-run per-scenario analysis on saved scores
python models/per_scenario_confusion.py

# 5. Re-run threshold optimization on saved scores
python models/threshold_optimizer.py

# 6. Re-run temporal voting on saved scores
python models/temporal_voting.py
```

---

## Project Structure

```
MIDAS/
|
|-- collect_dataset/              # Data collection pipeline
|   |-- collector.py              # Real-time telemetry collector
|   |-- parsers/
|   |   |-- audit_parser.py       # K8s audit log feature extraction
|   |   |-- log_parser.py         # Drain3 log template parsing
|   |   |-- metric_parser.py      # Kubernetes metrics extraction
|   |   |-- network_parser.py     # Cilium Hubble flow features
|   |   +-- workload_parser.py    # Workload metadata
|   |-- build_joined_dataset.py   # Join all modalities into single dataset
|   +-- export_dataset.py         # Export from ClickHouse to parquet
|
|-- dataset/                      # Processed dataset (parquet files)
|   |-- features_labeled.parquet  # Final labeled dataset (168K windows, 75 features)
|   |-- audit_features.parquet    # Raw audit features
|   |-- log_features.parquet      # Raw log features
|   |-- metric_features.parquet   # Raw metric features
|   +-- network_features.parquet  # Raw network features
|
|-- attacks/                      # Attack injection framework
|   |-- run_attack.py             # Attack runner/orchestrator
|   |-- attack_labels.csv         # Ground truth timestamps per attack
|   |-- setup_victim_ns.yaml      # Victim namespace K8s manifest
|   +-- scenarios/                # 11 attack scenario scripts
|       |-- s1_cryptominer.py
|       |-- s2_secrets_enum.py
|       |-- s3_privileged_pod.py
|       |-- s4_network_scan.py
|       |-- s5_exec_storm.py
|       |-- s6_lateral_move.py
|       |-- s8_http_error_storm.py
|       |-- s9_rbac_escalation.py
|       |-- s10_exfiltration.py
|       +-- s11_brute_force.py
|
|-- models/                       # ML models, training, analysis
|   |-- config.py                 # Feature lists, latent dimensions
|   |-- _blocks.py                # Shared encoder/decoder building blocks
|   |-- train_all.py              # Full training pipeline (10 phases)
|   |-- evaluate_v3.py            # Comprehensive evaluation
|   |
|   |-- # --- Model architectures ---
|   |-- attention_fusion_ae.py    # Attention-MFA (main architecture)
|   |-- temporal_prediction.py    # Temporal Prediction AE (best model)
|   |-- early_fusion_ae.py        # Early Fusion baseline
|   |-- usad.py                   # USAD baseline
|   |-- anomaly_transformer.py    # AnomalyTransformer baseline
|   |-- temporal_fusion_ae.py     # TMFA (LSTM/GRU variants)
|   |-- two_stage_detector.py     # IsolationForest/OCSVM cascade
|   |-- semi_supervised.py        # DeepSAD (standard + class-weighted)
|   |-- ensemble_detector.py      # Modality-level ensemble strategies
|   |
|   |-- # --- Analysis scripts ---
|   |-- scientific_analysis.py    # Wilcoxon, bootstrap CI, robustness
|   |-- ablation_study.py         # Modality/fusion/scoring ablations
|   |-- attention_interpretability.py  # Per-scenario attention analysis
|   |-- temporal_analysis.py      # Recon vs prediction decomposition
|   |-- cross_model_ensemble.py   # Cross-model ensemble (LR + GBM stacking)
|   |-- per_scenario_confusion.py # Per-attack recall matrices
|   |-- threshold_optimizer.py    # Adaptive threshold optimization
|   |-- temporal_voting.py        # Sliding window majority voting
|   |-- hyperparam_sweep.py       # Hyperparameter grid search
|   |
|   |-- # --- Visualization ---
|   |-- visualize_results.py      # 10 evaluation plots
|   |-- visualize_ablation.py     # 8 ablation plots
|   |-- visualize_showcase.py     # 7 showcase/presentation plots
|   |
|   |-- # --- Utilities ---
|   |-- feature_engineering.py    # Rolling/temporal feature generation
|   |-- augmentation.py           # SMOTE + Gaussian noise augmentation
|   |-- data_utils.py             # Data loading helpers
|   |-- inference_service.py      # FastAPI inference endpoint
|   |-- falco_baseline.py         # Falco rule-based baseline evaluation
|   |
|   +-- saved/                    # Checkpoints, scores, results
|       |-- *.pt                  # 16 model checkpoints
|       |-- *.npy                 # 15 anomaly score arrays + labels
|       |-- *.csv                 # 32 result tables
|       +-- plots/                # 45 PNG visualizations
|
|-- otel-collector/               # OpenTelemetry Collector config
|-- notebooks/                    # 5 Jupyter notebooks (EDA -> Evaluation)
+-- requirements.txt              # Python dependencies
```

---

## Configuration

Feature definitions and model hyperparameters are in `models/config.py`:

```python
# Latent dimensions per modality
Z_AUDIT   = 10   # 24 audit features -> 10-dim latent
Z_LOGS    = 3    # 6 log features -> 3-dim latent
Z_METRICS = 18   # 31 metric features -> 18-dim latent
Z_NETWORK = 8    # 14 network features -> 8-dim latent
Z_FUSION  = 39   # Fused: sum of all Z_*
```

### Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Loss function | Huber (delta=1.0) |
| Optimizer | Adam (lr=1e-3, wd=1e-5) |
| Scheduler | CosineAnnealingLR |
| Batch size | 512 (train) / 1024 (eval) |
| Epochs | 80 (patience=12) |
| Gradient clipping | 1.0 |
| Augmentation | Gaussian noise sigma ~ U(0.05, 0.25), 2x copies |
| DeepSAD lr | 5e-5, lambda=0.01 (standard) / 0.02 (weighted) |

---

## Data Collection (for Live Clusters)

### Prerequisites
- Kubernetes 1.28+ cluster
- Audit logging enabled (RequestResponse level)
- Falco deployed (runtime security)
- Cilium CNI with Hubble (network observability)
- ClickHouse (telemetry storage)

### Deploy & Collect

```bash
# Deploy OpenTelemetry Collector
kubectl apply -f otel-collector/

# Start data collection
python collect_dataset/collector.py --clickhouse-host <CH_HOST>

# Set up victim namespace and run attacks
kubectl apply -f attacks/setup_victim_ns.yaml
python attacks/run_attack.py --scenario s1_cryptominer --duration 120

# Export and build dataset
python collect_dataset/export_dataset.py --output dataset/
python collect_dataset/build_joined_dataset.py
```

---

## Result Files Reference

### CSV Tables (in `models/saved/`)

| File | Description |
|------|-------------|
| `evaluation_summary_v3.csv` | Main results: 30 model variants, 8 metrics each |
| `bootstrap_ci.csv` | 95% confidence intervals (7 models) |
| `wilcoxon_tests.csv` | 21 pairwise significance tests (Bonferroni-corrected) |
| `per_scenario_confusion.csv` | Per-attack TP/FN/recall for all models |
| `threshold_optimization.csv` | 5 threshold strategies x 5 models |
| `temporal_voting.csv` | 11 voting configurations x 5 models |
| `complementarity_matrix.csv` | Jaccard similarity of model True Positives |
| `attention_interpretability.csv` | Per-scenario attention weights |
| `temporal_recon_vs_pred.csv` | Reconstruction vs prediction error decomposition |
| `temporal_early_detection.csv` | Early detection analysis |
| `ablation_*.csv` | 5 ablation study result files |
| `hyperparam_*.csv` | 3 hyperparameter sweep files |
| `latency_benchmark.csv` | Inference throughput (4 models x 4 batch sizes) |
| `literature_comparison.csv` | Comparison with published methods |
| `error_analysis.csv` | TP/FP/FN/TN per model |
| `robustness_analysis.csv` | Noise + missing modality robustness |

### Model Checkpoints (in `models/saved/`)

| File | Model | Size |
|------|-------|------|
| `attn_ae_base.pt` | Attention-MFA (base) | 170 KB |
| `temporal_prediction.pt` | Temporal Prediction AE | 215 KB |
| `early_fusion_base.pt` | Early Fusion AE | 167 KB |
| `usad_base.pt` | USAD | 18 KB |
| `anomaly_transformer.pt` | AnomalyTransformer | 575 KB |
| `attn_ae_deepsad.pt` | DeepSAD fine-tuned | 170 KB |
| `attn_ae_deepsad_weighted.pt` | DeepSAD weighted | 170 KB |
| `tmfa_lstm.pt` / `tmfa_gru.pt` | TMFA variants | 180 KB |
| `attn_ae_ext.pt` / `attn_ae_wide.pt` | Extended/Wide variants | 213-287 KB |

### Visualizations (45 plots in `models/saved/plots/`)

| Category | Count | Files | Description |
|----------|-------|-------|-------------|
| Core evaluation | 10 | `01_prauc_bars.png` -- `10_summary_dashboard.png` | Main metrics comparison |
| Scientific analysis | 8 | `sci_01_*.png` -- `sci_08_*.png` | Bootstrap CI, Wilcoxon, robustness |
| Ablation study | 8 | `abl_01_*.png` -- `abl_08_*.png` | Modality, fusion, scoring ablations |
| Showcase | 7 | `showcase_*.png` | t-SNE, MITRE, Falco comparison |
| Confusion matrices | 7 | `confusion_*.png` | Per-model confusion at F1-optimal |
| Post-processing | 3 | `threshold_*.png`, `voting_*.png` | Adaptive thresholds, temporal voting |
| Architecture | 1 | `architecture_diagram.png` | System overview |
| Per-scenario | 1 | `per_scenario_confusion_heatmap.png` | Recall heatmap (models x scenarios) |

---

## Technical Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11 |
| Deep Learning | PyTorch 2.5.1 (CUDA 11.8) |
| ML | scikit-learn 1.3+ |
| Data | pandas 2.2, numpy 1.26, pyarrow 23.0 |
| Statistics | scipy 1.14, statsmodels 0.14 |
| Visualization | matplotlib 3.10, seaborn 0.13 |
| Telemetry | OpenTelemetry, ClickHouse |
| Runtime Security | Falco |
| CNI | Cilium + Hubble |
| Orchestration | Kubernetes 1.28+ |

---

## Citation

```bibtex
@mastersthesis{MIDAS2026,
  title={Method for Detecting Security Threats in Kubernetes Cluster
         Infrastructure Based on Multimodal Telemetry Analysis
         Using Deep Neural Networks},
  author={ITMO University},
  year={2026},
  school={ITMO University, Saint Petersburg},
}
```

## License

This project is licensed under the MIT License -- see the [LICENSE](LICENSE) file for details.
