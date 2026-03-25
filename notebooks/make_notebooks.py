"""
make_notebooks.py — Generates notebooks 02, 03, 04 for MIDAS thesis.
Run from project root: python notebooks/make_notebooks.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import nbformat as nbf

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def new_nb():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.0"}
    return nb


def md(text): return nbf.v4.new_markdown_cell(text)
def code(text): return nbf.v4.new_code_cell(text)


def save(nb, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 02_train_baseline.ipynb
# ═══════════════════════════════════════════════════════════════════════════════

def make_nb02():
    nb = new_nb()
    cells = [

    md("""# 02. Baseline Models: Isolation Forest + One-Class SVM
**Project**: MIDAS — ITMO thesis
**Goal**: Train unsupervised baseline models on normal-only data.

| Model | Complexity | Expected PR-AUC |
|-------|------------|----------------|
| Isolation Forest | O(n log n) | 0.05–0.25 |
| One-Class SVM | O(n²) | similar to IF |
| **MFA (nb03)** | O(n) inference | target 0.30–0.60 |

Dataset imbalance 1:290 — PR-AUC is the primary metric.
Threshold: 95th percentile of anomaly score on validation normal set.
"""),

    code("""\
import sys, os
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["font.size"] = 11

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, f1_score,
)
import joblib
import warnings
warnings.filterwarnings("ignore")

from models.config import ALL_FEATURES
print("Imports OK")
"""),

    md("## 1. Load Dataset"),

    code("""\
df = pd.read_parquet("../dataset/features_labeled.parquet")
print(f"Shape: {df.shape}")
print(f"Normal: {(df.label==0).sum():,}  Attack: {(df.label==1).sum():,}  "
      f"Ratio 1:{(df.label==0).sum() // (df.label==1).sum()}")

# Verify features
missing = [f for f in ALL_FEATURES if f not in df.columns]
print(f"Missing features: {missing}" if missing else f"All {len(ALL_FEATURES)} features present")

X = df[ALL_FEATURES].values.astype("float32")
y = df["label"].values
"""),

    md("## 2. Temporal Train/Val/Test Split"),

    code("""\
# Sort chronologically — no random shuffle (prevents data leakage from future)
df_s = df.sort_values("window_start").reset_index(drop=True)
X_s  = df_s[ALL_FEATURES].values.astype("float32")
y_s  = df_s["label"].values

normal_idx = np.where(y_s == 0)[0]
attack_idx = np.where(y_s == 1)[0]

n = len(normal_idx)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

train_idx       = normal_idx[:n_train]
val_idx         = normal_idx[n_train:n_train + n_val]
test_normal_idx = normal_idx[n_train + n_val:]
test_idx        = np.concatenate([test_normal_idx, attack_idx])
# sort test by time
test_idx = test_idx[np.argsort(
    df_s["window_start"].iloc[test_idx].values
)]

X_train = X_s[train_idx]
X_val   = X_s[val_idx]
X_test  = X_s[test_idx]
y_test  = y_s[test_idx]

print(f"Train (normal): {len(X_train):,}")
print(f"Val   (normal): {len(X_val):,}")
print(f"Test  (normal+attack): {len(X_test):,}  (attacks: {y_test.sum()})")
"""),

    md("## 3. Scaling"),

    code("""\
# Fit StandardScaler on train_normal only
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

# Clip to [-10, 10] sigma (extreme outliers from attacks don't distort scaler)
CLIP = 10.0
X_train_sc = np.clip(X_train_sc, -CLIP, CLIP)
X_val_sc   = np.clip(X_val_sc,   -CLIP, CLIP)
X_test_sc  = np.clip(X_test_sc,  -CLIP, CLIP)

os.makedirs("../models/saved", exist_ok=True)
joblib.dump(scaler, "../models/saved/scaler.pkl")
print(f"Scaler saved. Train mean[0]: {scaler.mean_[0]:.4f}")
"""),

    md("## 4. Helper Functions"),

    code("""\
def threshold_at_pct(val_scores: np.ndarray, pct: float = 95.0) -> float:
    \"\"\"95th pct on val_normal => ~5% FPR on normal data.\"\"\"
    return float(np.percentile(val_scores, pct))


def evaluate(name: str, scores: np.ndarray, y_true: np.ndarray, thr: float) -> dict:
    \"\"\"Compute PR-AUC, ROC-AUC, F1, Precision, Recall at threshold.\"\"\"
    y_pred = (scores > thr).astype(int)
    pr_auc  = average_precision_score(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    prec    = float(y_pred[y_true==1].sum()) / y_pred.sum() if y_pred.sum() > 0 else 0.0
    rec     = float(y_pred[y_true==1].sum()) / float(y_true.sum())
    print(f"  [{name}]  PR-AUC={pr_auc:.3f}  ROC-AUC={roc_auc:.3f}  "
          f"F1={f1:.3f}  P={prec:.3f}  R={rec:.3f}  thr={thr:.4f}")
    return dict(model=name, pr_auc=pr_auc, roc_auc=roc_auc,
                f1=f1, precision=prec, recall=rec, threshold=thr)
"""),

    md("## 5. Isolation Forest"),

    code("""\
print("Training Isolation Forest...")
iforest = IsolationForest(
    n_estimators=200,
    max_samples=0.8,
    contamination=0.01,
    random_state=42,
    n_jobs=-1,
)
iforest.fit(X_train_sc)

# Negate: IF returns higher score for inliers, we want higher = more anomalous
scores_if_val  = -iforest.score_samples(X_val_sc)
scores_if_test = -iforest.score_samples(X_test_sc)

thr_if    = threshold_at_pct(scores_if_val)
result_if = evaluate("IsolationForest", scores_if_test, y_test, thr_if)

joblib.dump(iforest, "../models/saved/iforest.pkl")
print("  Saved: models/saved/iforest.pkl")
"""),

    md("## 6. One-Class SVM"),

    code("""\
print("Training One-Class SVM (subsample 20k for speed)...")
rng    = np.random.default_rng(42)
n_svm  = min(20_000, len(X_train_sc))
idx_sv = rng.choice(len(X_train_sc), n_svm, replace=False)

ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
ocsvm.fit(X_train_sc[idx_sv])

# Negate decision_function: higher = more anomalous
scores_svm_val  = -ocsvm.decision_function(X_val_sc)
scores_svm_test = -ocsvm.decision_function(X_test_sc)

thr_svm    = threshold_at_pct(scores_svm_val)
result_svm = evaluate("OneClassSVM", scores_svm_test, y_test, thr_svm)

joblib.dump(ocsvm, "../models/saved/ocsvm.pkl")
print("  Saved: models/saved/ocsvm.pkl")
"""),

    md("## 7. PR Curves"),

    code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
baseline_rate = y_test.mean()

for ax, (name, sc, res) in zip(axes, [
    ("Isolation Forest", scores_if_test,  result_if),
    ("One-Class SVM",    scores_svm_test, result_svm),
]):
    prec_c, rec_c, _ = precision_recall_curve(y_test, sc)
    ax.plot(rec_c, prec_c, lw=2, label=f"PR-AUC={res['pr_auc']:.3f}")
    ax.axhline(baseline_rate, color="gray", ls="--", alpha=0.7, label="Random baseline")
    ax.set_title(f"{name}", fontsize=13)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    ax.legend(); ax.grid(alpha=0.3)

plt.suptitle("Baseline Models -- Precision-Recall Curves", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_08_pr_baselines.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: fig_08_pr_baselines.png")
"""),

    md("## 8. Per-Scenario Breakdown"),

    code("""\
test_df = df_s.iloc[test_idx].copy().reset_index(drop=True)
test_df["score_if"]  = scores_if_test
test_df["score_svm"] = scores_svm_test
test_df["pred_if"]   = (scores_if_test  > thr_if).astype(int)
test_df["pred_svm"]  = (scores_svm_test > thr_svm).astype(int)

print(f"{'Scenario':<26} {'N':>5}  {'IF':>6}  {'SVM':>6}")
print("-" * 50)

atk = test_df[test_df.label == 1]
for scen in sorted(atk["scenario"].unique()):
    sub = atk[atk["scenario"] == scen]
    print(f"  {scen:<24} {len(sub):>5}  {sub.pred_if.mean():>5.0%}  {sub.pred_svm.mean():>5.0%}")
"""),

    md("## 9. Summary"),

    code("""\
results = pd.DataFrame([result_if, result_svm]).set_index("model")
results.columns = [c.upper().replace("_", "-") if c != "model" else c
                   for c in results.columns]
print("=== Baseline Results ===")
print(results.to_string(float_format="{:.3f}".format))

print("\\nNext: 03_train_fusion_ae.ipynb -- Multimodal Fusion Autoencoder")
"""),

    ]
    nb.cells = cells
    return nb


# ═══════════════════════════════════════════════════════════════════════════════
# 03_train_fusion_ae.ipynb
# ═══════════════════════════════════════════════════════════════════════════════

def make_nb03():
    nb = new_nb()
    cells = [

    md("""# 03. Multimodal Fusion Autoencoder — Training
**Project**: MIDAS — ITMO thesis

Architecture:
```
Audit(18)  -> Encoder_A(18->32->8)  -> z_a(8)  --+
Logs(8)    -> Encoder_L(8->8->4)    -> z_l(4)  --+--> z(36) -> 4 Decoders -> x_hat(61)
Metrics(22)-> Encoder_M(22->32->16) -> z_m(16) --+
Network(13)-> Encoder_N(13->16->8)  -> z_n(8)  --+
```
Anomaly score = sum of per-modality MSE(x, x_hat).
Threshold: 95th percentile on validation normal set.
"""),

    code("""\
import sys, os
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["font.size"] = 11

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import warnings
warnings.filterwarnings("ignore")

from models.fusion_autoencoder import MultimodalFusionAutoencoder, AnomalyDataset
from models.config import ALL_FEATURES, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Torch: {torch.__version__}")
"""),

    md("## 1. Load Data"),

    code("""\
df = pd.read_parquet("../dataset/features_labeled.parquet")
scaler = joblib.load("../models/saved/scaler.pkl")

# Temporal sort
df_s = df.sort_values("window_start").reset_index(drop=True)
X_s  = df_s[ALL_FEATURES].values.astype("float32")
y_s  = df_s["label"].values

normal_idx = np.where(y_s == 0)[0]
attack_idx = np.where(y_s == 1)[0]
n = len(normal_idx)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

train_idx       = normal_idx[:n_train]
val_idx         = normal_idx[n_train:n_train + n_val]
test_normal_idx = normal_idx[n_train + n_val:]
test_idx        = np.concatenate([test_normal_idx, attack_idx])
test_idx        = test_idx[np.argsort(
    df_s["window_start"].iloc[test_idx].values
)]

# Scale (same scaler from nb02)
CLIP = 10.0
X_train_sc = np.clip(scaler.transform(X_s[train_idx]),   -CLIP, CLIP)
X_val_sc   = np.clip(scaler.transform(X_s[val_idx]),     -CLIP, CLIP)
X_test_sc  = np.clip(scaler.transform(X_s[test_idx]),    -CLIP, CLIP)
y_test     = y_s[test_idx]

print(f"Train: {len(X_train_sc):,}  Val: {len(X_val_sc):,}  Test: {len(X_test_sc):,} (attacks: {y_test.sum()})")
"""),

    md("## 2. DataLoaders"),

    code("""\
def to_tensors(X: np.ndarray):
    \"\"\"Split X (N, 61) into 4 modality tensors.\"\"\"
    t = torch.tensor(X, dtype=torch.float32)
    a_end = N_AUDIT
    l_end = N_AUDIT + N_LOGS
    m_end = N_AUDIT + N_LOGS + N_METRICS
    return t[:, :a_end], t[:, a_end:l_end], t[:, l_end:m_end], t[:, m_end:]


BATCH_SIZE = 512

# Training DataLoader — normal only, shuffle=True
train_ds = TensorDataset(*to_tensors(X_train_sc))
val_ds   = TensorDataset(*to_tensors(X_val_sc))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train batches: {len(train_loader)}")
print(f"Val   batches: {len(val_loader)}")
"""),

    md("## 3. Model Initialization"),

    code("""\
model = MultimodalFusionAutoencoder(dropout_p=0.1).to(DEVICE)
print(model)
print(f"\\nTrainable parameters: {model.count_parameters():,}")
"""),

    md("## 4. Training Loop"),

    code("""\
LR         = 1e-3
N_EPOCHS   = 60
PATIENCE   = 10       # early stopping patience
WEIGHTS    = (1.0, 2.0, 1.0, 2.0)   # audit, logs, metrics, network
                                     # upweight sparse modalities

optimizer  = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

train_losses = []
val_losses   = []
best_val     = float("inf")
best_epoch   = 0
patience_cnt = 0

os.makedirs("../models/saved", exist_ok=True)

for epoch in range(1, N_EPOCHS + 1):
    # ── Train ──
    model.train()
    epoch_loss = 0.0
    for batch in train_loader:
        x_a, x_l, x_m, x_n = [b.to(DEVICE) for b in batch]
        optimizer.zero_grad()
        recon, _ = model(x_a, x_l, x_m, x_n)
        loss = MultimodalFusionAutoencoder.reconstruction_loss(
            recon, (x_a, x_l, x_m, x_n), weights=WEIGHTS
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item() * len(x_a)
    train_losses.append(epoch_loss / len(X_train_sc))

    # ── Val ──
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            x_a, x_l, x_m, x_n = [b.to(DEVICE) for b in batch]
            recon, _ = model(x_a, x_l, x_m, x_n)
            loss = MultimodalFusionAutoencoder.reconstruction_loss(
                recon, (x_a, x_l, x_m, x_n), weights=WEIGHTS
            )
            val_loss += loss.item() * len(x_a)
    val_losses.append(val_loss / len(X_val_sc))

    scheduler.step()

    # ── Early stopping ──
    if val_losses[-1] < best_val:
        best_val   = val_losses[-1]
        best_epoch = epoch
        torch.save(model.state_dict(), "../models/saved/mfa_best.pt")
        patience_cnt = 0
    else:
        patience_cnt += 1

    if epoch % 5 == 0 or patience_cnt >= PATIENCE:
        print(f"Epoch {epoch:3d} | train={train_losses[-1]:.4f} | val={val_losses[-1]:.4f} "
              f"| best_val={best_val:.4f} @ ep{best_epoch} | patience={patience_cnt}/{PATIENCE}")

    if patience_cnt >= PATIENCE:
        print(f"Early stopping at epoch {epoch}")
        break

print(f"\\nBest model: epoch {best_epoch}, val_loss={best_val:.4f}")
print("Saved: models/saved/mfa_best.pt")
"""),

    md("## 5. Loss Curves"),

    code("""\
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(train_losses, label="Train loss")
ax.plot(val_losses,   label="Val loss")
ax.axvline(best_epoch - 1, color="red", ls="--", alpha=0.6, label=f"Best epoch {best_epoch}")
ax.set_xlabel("Epoch")
ax.set_ylabel("Reconstruction Loss (MSE)")
ax.set_title("MFA Training Curve")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig_09_mfa_loss_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: fig_09_mfa_loss_curve.png")
"""),

    md("## 6. Compute Anomaly Scores"),

    code("""\
# Load best checkpoint
model.load_state_dict(torch.load("../models/saved/mfa_best.pt", map_location=DEVICE))
model.eval()

def score_array(X_sc: np.ndarray) -> np.ndarray:
    \"\"\"Compute per-sample anomaly scores for a numpy array.\"\"\"
    x_a, x_l, x_m, x_n = [t.to(DEVICE) for t in to_tensors(X_sc)]
    return model.anomaly_score(x_a, x_l, x_m, x_n).cpu().numpy()

scores_mfa_val  = score_array(X_val_sc)
scores_mfa_test = score_array(X_test_sc)

print(f"Val scores  | mean={scores_mfa_val.mean():.4f}  std={scores_mfa_val.std():.4f}")
print(f"Test scores | mean={scores_mfa_test.mean():.4f}  std={scores_mfa_test.std():.4f}")
"""),

    md("## 7. Threshold Selection"),

    code("""\
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

thr_mfa = float(np.percentile(scores_mfa_val, 95))
y_pred  = (scores_mfa_test > thr_mfa).astype(int)

pr_auc  = average_precision_score(y_test, scores_mfa_test)
roc_auc = roc_auc_score(y_test, scores_mfa_test)
f1      = f1_score(y_test, y_pred, zero_division=0)
prec    = (y_pred[y_test==1].sum() / y_pred.sum()) if y_pred.sum() > 0 else 0.0
rec     = y_pred[y_test==1].sum() / float(y_test.sum())

print(f"Threshold (95th pct on val_normal): {thr_mfa:.4f}")
print(f"MFA  PR-AUC={pr_auc:.3f}  ROC-AUC={roc_auc:.3f}  F1={f1:.3f}  P={prec:.3f}  R={rec:.3f}")

# Save threshold
np.save("../models/saved/mfa_threshold.npy", np.array(thr_mfa))
print(f"Threshold saved: models/saved/mfa_threshold.npy")
"""),

    md("## 8. Score Distribution"),

    code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: histogram
ax = axes[0]
normal_scores = scores_mfa_test[y_test == 0]
attack_scores = scores_mfa_test[y_test == 1]
bins = np.linspace(0, min(np.percentile(scores_mfa_test, 99), 10), 100)
ax.hist(normal_scores, bins=bins, alpha=0.6, color="steelblue", label=f"Normal ({len(normal_scores):,})", density=True)
ax.hist(attack_scores, bins=bins, alpha=0.7, color="tomato",    label=f"Attack ({len(attack_scores):,})", density=True)
ax.axvline(thr_mfa, color="black", ls="--", lw=1.5, label=f"Threshold={thr_mfa:.3f}")
ax.set_xlabel("Anomaly Score")
ax.set_ylabel("Density")
ax.set_title("MFA Score Distribution")
ax.legend(); ax.grid(alpha=0.3)

# Right: PR curve
from sklearn.metrics import precision_recall_curve
ax = axes[1]
prec_c, rec_c, _ = precision_recall_curve(y_test, scores_mfa_test)
ax.plot(rec_c, prec_c, lw=2, color="darkorange", label=f"MFA  PR-AUC={pr_auc:.3f}")
ax.axhline(y_test.mean(), color="gray", ls="--", alpha=0.7, label="Random baseline")
ax.scatter([rec], [prec], s=80, color="black", zorder=5, label=f"@threshold (P={prec:.2f}, R={rec:.2f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("MFA Precision-Recall Curve")
ax.set_xlim([0,1]); ax.set_ylim([0,1])
ax.legend(); ax.grid(alpha=0.3)

plt.suptitle("Multimodal Fusion Autoencoder -- Detection Results", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_10_mfa_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: fig_10_mfa_results.png")
"""),

    md("## 9. Per-Scenario Results"),

    code("""\
test_df = df_s.iloc[test_idx].copy().reset_index(drop=True)
test_df["score_mfa"] = scores_mfa_test
test_df["pred_mfa"]  = (scores_mfa_test > thr_mfa).astype(int)

print(f"{'Scenario':<26} {'N':>5}  {'MFA recall':>11}  {'Mean score':>11}  {'Normal mean':>12}")
print("-" * 72)

atk = test_df[test_df.label == 1]
norm_mean = test_df[test_df.label == 0]["score_mfa"].mean()
for scen in sorted(atk["scenario"].unique()):
    sub = atk[atk["scenario"] == scen]
    print(f"  {scen:<24} {len(sub):>5}  {sub.pred_mfa.mean():>10.0%}  "
          f"{sub.score_mfa.mean():>11.4f}  {norm_mean:>11.4f}")
"""),

    md("## 10. Per-Modality Scores (What drives detection?)"),

    code("""\
# For test attacks: which modality contributed most to anomaly score?
x_a, x_l, x_m, x_n = [t.to(DEVICE) for t in to_tensors(X_test_sc)]
scores_per_mod = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
score_names = ["audit", "logs", "metrics", "network"]

test_df["score_audit"]   = scores_per_mod["audit"].cpu().numpy()
test_df["score_logs"]    = scores_per_mod["logs"].cpu().numpy()
test_df["score_metrics"] = scores_per_mod["metrics"].cpu().numpy()
test_df["score_network"] = scores_per_mod["network"].cpu().numpy()

atk_mean = test_df[test_df.label == 1][
    ["scenario"] + [f"score_{m}" for m in score_names]
].groupby("scenario").mean()

print("Attack windows mean per-modality score:\\n")
print(atk_mean.to_string(float_format="{:.4f}".format))

# Save scores for notebook 04
np.save("../models/saved/scores_mfa_test.npy", scores_mfa_test)
np.save("../models/saved/y_test.npy", y_test)
print("\\nScores saved for nb04")
print("Next: 04_evaluation.ipynb -- Full comparison + thesis plots")
"""),

    ]
    nb.cells = cells
    return nb


# ═══════════════════════════════════════════════════════════════════════════════
# 04_evaluation.ipynb
# ═══════════════════════════════════════════════════════════════════════════════

def make_nb04():
    nb = new_nb()
    cells = [

    md("""# 04. Evaluation: Comparison of All Models
**Project**: MIDAS — ITMO thesis

Full comparison:
- **Isolation Forest** (baseline)
- **One-Class SVM** (baseline)
- **Multimodal Fusion Autoencoder** (main model)

Metrics: PR-AUC, ROC-AUC, F1@threshold, Per-scenario recall.
Plots: ROC/PR curves, confusion matrix, per-scenario heatmap.
"""),

    code("""\
import sys, os
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["figure.dpi"] = 120
matplotlib.rcParams["font.size"] = 11

import torch
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_recall_curve, roc_curve, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)

from models.fusion_autoencoder import MultimodalFusionAutoencoder
from models.config import ALL_FEATURES, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
"""),

    md("## 1. Load Dataset & Models"),

    code("""\
df = pd.read_parquet("../dataset/features_labeled.parquet")
scaler = joblib.load("../models/saved/scaler.pkl")
iforest = joblib.load("../models/saved/iforest.pkl")
ocsvm   = joblib.load("../models/saved/ocsvm.pkl")

# Temporal sort + split (same as nb02/03)
df_s = df.sort_values("window_start").reset_index(drop=True)
X_s  = df_s[ALL_FEATURES].values.astype("float32")
y_s  = df_s["label"].values

normal_idx = np.where(y_s == 0)[0]
attack_idx = np.where(y_s == 1)[0]
n = len(normal_idx)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)
test_normal_idx = normal_idx[n_train + n_val:]
test_idx = np.concatenate([test_normal_idx, attack_idx])
test_idx = test_idx[np.argsort(df_s["window_start"].iloc[test_idx].values)]

CLIP = 10.0
X_test_sc = np.clip(scaler.transform(X_s[test_idx]), -CLIP, CLIP)
y_test    = y_s[test_idx]

# Val set for thresholds
val_idx   = normal_idx[n_train:n_train + n_val]
X_val_sc  = np.clip(scaler.transform(X_s[val_idx]), -CLIP, CLIP)

print(f"Test: {len(X_test_sc):,} samples ({y_test.sum()} attacks)")
"""),

    code("""\
# ── MFA model ─────────────────────────────────────────────────────────────────
mfa = MultimodalFusionAutoencoder(dropout_p=0.1).to(DEVICE)
mfa.load_state_dict(torch.load("../models/saved/mfa_best.pt", map_location=DEVICE))
mfa.eval()

def split_modalities(X_sc):
    t = torch.tensor(X_sc, dtype=torch.float32)
    a = N_AUDIT; l = a + N_LOGS; m = l + N_METRICS
    return t[:, :a].to(DEVICE), t[:, a:l].to(DEVICE), t[:, l:m].to(DEVICE), t[:, m:].to(DEVICE)

# ── Scores ─────────────────────────────────────────────────────────────────────
scores_if  = -iforest.score_samples(X_test_sc)
scores_svm = -ocsvm.decision_function(X_test_sc)
scores_mfa = mfa.anomaly_score(*split_modalities(X_test_sc)).cpu().numpy()

# ── Val scores for thresholds ──────────────────────────────────────────────────
val_if  = -iforest.score_samples(X_val_sc)
val_svm = -ocsvm.decision_function(X_val_sc)
val_mfa = mfa.anomaly_score(*split_modalities(X_val_sc)).cpu().numpy()

thr_if  = float(np.percentile(val_if,  95))
thr_svm = float(np.percentile(val_svm, 95))
thr_mfa = float(np.load("../models/saved/mfa_threshold.npy"))

print(f"Thresholds | IF={thr_if:.4f}  SVM={thr_svm:.4f}  MFA={thr_mfa:.4f}")
"""),

    md("## 2. Metrics Summary"),

    code("""\
def compute_metrics(name, scores, y_true, thr):
    y_pred  = (scores > thr).astype(int)
    pr_auc  = average_precision_score(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    prec    = float(y_pred[y_true==1].sum()) / y_pred.sum() if y_pred.sum() > 0 else 0.0
    rec     = float(y_pred[y_true==1].sum()) / float(y_true.sum())
    fp      = int(((y_pred==1) & (y_true==0)).sum())
    tp      = int(((y_pred==1) & (y_true==1)).sum())
    return dict(model=name, pr_auc=pr_auc, roc_auc=roc_auc, f1=f1,
                precision=prec, recall=rec, tp=tp, fp=fp, threshold=thr)

results = [
    compute_metrics("IsolationForest", scores_if,  y_test, thr_if),
    compute_metrics("OneClassSVM",     scores_svm, y_test, thr_svm),
    compute_metrics("MFA (ours)",      scores_mfa, y_test, thr_mfa),
]
res_df = pd.DataFrame(results).set_index("model")

print("=== Model Comparison ===")
show_cols = ["pr_auc","roc_auc","f1","precision","recall","tp","fp"]
print(res_df[show_cols].to_string(float_format="{:.3f}".format))
"""),

    md("## 3. ROC and PR Curves"),

    code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

colors = {"IsolationForest": "steelblue", "OneClassSVM": "seagreen", "MFA (ours)": "darkorange"}

for ax_idx, (ax, metric_fn, xlabel, ylabel, diag_label) in enumerate([
    (axes[0], roc_curve,               "FPR",    "TPR",       "Random (AUC=0.5)"),
    (axes[1], precision_recall_curve,  "Recall", "Precision", "Random baseline"),
]):
    for name, sc, thr in [
        ("IsolationForest", scores_if,  thr_if),
        ("OneClassSVM",     scores_svm, thr_svm),
        ("MFA (ours)",      scores_mfa, thr_mfa),
    ]:
        r = compute_metrics(name, sc, y_test, thr)
        if ax_idx == 0:
            fpr, tpr, _ = roc_curve(y_test, sc)
            ax.plot(fpr, tpr, lw=2, color=colors[name], label=f"{name} (AUC={r['roc_auc']:.3f})")
            ax.plot([0,1],[0,1], "k--", alpha=0.4, label=diag_label if name=="IsolationForest" else "")
        else:
            p, rc, _ = precision_recall_curve(y_test, sc)
            ax.plot(rc, p, lw=2, color=colors[name], label=f"{name} (PR-AUC={r['pr_auc']:.3f})")
            ax.axhline(y_test.mean(), color="gray", ls="--", alpha=0.5,
                       label=diag_label if name=="IsolationForest" else "")
            # Mark threshold point
            ax.scatter([r["recall"]], [r["precision"]], color=colors[name], s=60, zorder=5)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(["ROC Curve", "Precision-Recall Curve"][ax_idx])
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    if ax_idx == 1:
        ax.set_xlim([0,1]); ax.set_ylim([0,1])

plt.suptitle("Anomaly Detection -- Model Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_11_roc_pr_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: fig_11_roc_pr_comparison.png")
"""),

    md("## 4. Confusion Matrices"),

    code("""\
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (name, sc, thr) in zip(axes, [
    ("Isolation Forest", scores_if,  thr_if),
    ("One-Class SVM",    scores_svm, thr_svm),
    ("MFA (ours)",       scores_mfa, thr_mfa),
]):
    y_pred = (sc > thr).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    r = compute_metrics(name, sc, y_test, thr)
    ax.set_title(f"{name}\\nF1={r['f1']:.3f}  P={r['precision']:.3f}  R={r['recall']:.3f}", fontsize=11)

plt.suptitle("Confusion Matrices @ 95th Percentile Threshold", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fig_12_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: fig_12_confusion_matrices.png")
"""),

    md("## 5. Per-Scenario Recall Heatmap"),

    code("""\
test_df = df_s.iloc[test_idx].copy().reset_index(drop=True)
test_df["score_if"]  = scores_if
test_df["score_svm"] = scores_svm
test_df["score_mfa"] = scores_mfa
test_df["pred_if"]   = (scores_if  > thr_if).astype(int)
test_df["pred_svm"]  = (scores_svm > thr_svm).astype(int)
test_df["pred_mfa"]  = (scores_mfa > thr_mfa).astype(int)

atk = test_df[test_df.label == 1]
scenarios = sorted(atk["scenario"].unique())
models = ["pred_if", "pred_svm", "pred_mfa"]
model_labels = ["Isolation\\nForest", "One-Class\\nSVM", "MFA\\n(ours)"]

heatmap = np.zeros((len(scenarios), len(models)))
annot   = np.zeros((len(scenarios), len(models)), dtype=object)
counts  = {}
for i, scen in enumerate(scenarios):
    sub = atk[atk["scenario"] == scen]
    counts[scen] = len(sub)
    for j, col in enumerate(models):
        r = sub[col].mean()
        heatmap[i, j] = r
        annot[i, j]   = f"{r:.0%}"

fig, ax = plt.subplots(figsize=(8, len(scenarios) * 0.65 + 1.5))
im = ax.imshow(heatmap, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

for i in range(len(scenarios)):
    for j in range(len(models)):
        ax.text(j, i, annot[i, j], ha="center", va="center", fontsize=11, fontweight="bold",
                color="white" if heatmap[i,j] < 0.3 or heatmap[i,j] > 0.7 else "black")

ax.set_xticks(range(len(models)))
ax.set_xticklabels(model_labels, fontsize=11)
ax.set_yticks(range(len(scenarios)))
ax.set_yticklabels([f"{s} (n={counts[s]})" for s in scenarios], fontsize=10)
ax.set_title("Per-Scenario Recall @ 95th Pct Threshold", fontsize=13, fontweight="bold", pad=12)

plt.colorbar(im, ax=ax, label="Recall", fraction=0.03, pad=0.04)
plt.tight_layout()
plt.savefig("fig_13_per_scenario_recall.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: fig_13_per_scenario_recall.png")
"""),

    md("## 6. Recall @ 90% Precision (thesis metric)"),

    code("""\
print("=== Recall @ Precision >= 90% ===\\n")
for name, sc in [
    ("IsolationForest", scores_if),
    ("OneClassSVM",     scores_svm),
    ("MFA (ours)",      scores_mfa),
]:
    prec_c, rec_c, thr_c = precision_recall_curve(y_test, sc)
    # Find thresholds where precision >= 0.90
    mask = prec_c[:-1] >= 0.90   # prec_c has 1 more element than thr_c
    if mask.any():
        best_rec = rec_c[:-1][mask].max()
        best_thr = thr_c[mask][np.argmax(rec_c[:-1][mask])]
        print(f"  {name:<20} Recall@P90 = {best_rec:.3f}  (thr={best_thr:.4f})")
    else:
        print(f"  {name:<20} Recall@P90 = N/A (precision never reaches 90%)")
"""),

    md("## 7. Final Summary Table"),

    code("""\
print("=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)
summary = res_df[["pr_auc","roc_auc","f1","precision","recall"]].copy()
summary.columns = ["PR-AUC", "ROC-AUC", "F1", "Precision@Thr", "Recall@Thr"]
print(summary.to_string(float_format="{:.3f}".format))
print()
print("Note:")
print("  - Threshold = 95th percentile of anomaly score on validation normal set")
print("  - Imbalance ratio: 1:290 (normal:attack) -> PR-AUC is primary metric")
print("  - Test set: chronologically last 15% normal + ALL attack windows")
print()
print("Thesis conclusion:")
mfa_pr   = res_df.loc["MFA (ours)",      "pr_auc"]
if_pr    = res_df.loc["IsolationForest", "pr_auc"]
svm_pr   = res_df.loc["OneClassSVM",     "pr_auc"]
gain_if  = (mfa_pr - if_pr)  / if_pr  * 100
gain_svm = (mfa_pr - svm_pr) / svm_pr * 100
print(f"  MFA PR-AUC = {mfa_pr:.3f}")
print(f"  vs IF:  {'+' if gain_if>0 else ''}{gain_if:.1f}%")
print(f"  vs SVM: {'+' if gain_svm>0 else ''}{gain_svm:.1f}%")
"""),

    ]
    nb.cells = cells
    return nb


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nb_dir = os.path.join(base, "notebooks")

    save(make_nb02(), os.path.join(nb_dir, "02_train_baseline.ipynb"))
    save(make_nb03(), os.path.join(nb_dir, "03_train_fusion_ae.ipynb"))
    save(make_nb04(), os.path.join(nb_dir, "04_evaluation.ipynb"))

    print("\nAll notebooks created successfully.")
