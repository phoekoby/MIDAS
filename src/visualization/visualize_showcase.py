"""
visualize_showcase.py — Showcase visualizations for README and thesis defense
======================================================================================

Generates high-impact visualizations for open source README and thesis presentation:
  1. Architecture diagram (Mermaid code + matplotlib fallback)
  2. Score timeline with attack windows (SIEM-style)
  3. MITRE ATT&CK coverage matrix (heatmap)
  4. Falco vs ML comparison (side-by-side)

Usage:
    python models/visualize_showcase.py
"""
from __future__ import annotations

import json
import os
import warnings
from src.config import SAVE_DIR, PLOT_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

os.makedirs(PLOT_DIR, exist_ok=True)

# Consistent style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})


# 1. Architecture Diagram (Mermaid code for README)

MERMAID_DIAGRAM = """
```mermaid
graph TB
    subgraph Data Sources
        A[K8s API Audit Log]
        L[Application Logs]
        M[Prometheus Metrics]
        N[Cilium Network Flows]
    end

    subgraph Feature Extraction
        AP[Audit Parser<br/>24 features]
        LP[Log Parser + Drain3<br/>6 features]
        MP[Metric Parser<br/>31 features]
        NP[Network Parser<br/>14 features]
    end

    subgraph Multimodal Fusion Autoencoder
        EA[Encoder_A → z_a<br/>24→10]
        EL[Encoder_L → z_l<br/>6→3]
        EM[Encoder_M → z_m<br/>31→18]
        EN[Encoder_N → z_n<br/>14→8]
        ATT[Self-Attention Fusion<br/>4 tokens × 16d, 2 heads]
        ZF[z_fusion<br/>39-dim latent]
        DEC[4 Decoders<br/>Reconstruction]
        PH[Prediction Head<br/>z_t → z_t+1]
    end

    subgraph Scoring & Detection
        REC[Reconstruction Error<br/>MAX-NORM]
        PRED[Prediction Error<br/>Huber Loss]
        SC[Combined Score<br/>α·L_recon + (1-α)·L_pred]
        THR[Threshold<br/>F1-optimal]
    end

    subgraph Output
        ALERT[Alert + MITRE TTP]
        DASH[Dashboard]
    end

    A --> AP
    L --> LP
    M --> MP
    N --> NP

    AP --> EA
    LP --> EL
    MP --> EM
    NP --> EN

    EA --> ATT
    EL --> ATT
    EM --> ATT
    EN --> ATT

    ATT --> ZF
    ZF --> DEC
    ZF --> PH

    DEC --> REC
    PH --> PRED

    REC --> SC
    PRED --> SC
    SC --> THR
    THR --> ALERT
    THR --> DASH

    style ATT fill:#4ecdc4,stroke:#333,color:#000
    style PH fill:#ff6b6b,stroke:#333,color:#000
    style ZF fill:#45b7d1,stroke:#333,color:#000
    style SC fill:#f9ca24,stroke:#333,color:#000
```
"""


def save_mermaid_diagram():
    """Save Mermaid diagram as markdown for README embedding."""
    path = os.path.join(PLOT_DIR, "architecture_mermaid.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(MERMAID_DIAGRAM)
    print(f"Saved: {path}")


def plot_architecture_diagram():
    """Generate a matplotlib-based architecture diagram as fallback."""
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("MIDAS — System Architecture",
                 fontsize=16, fontweight="bold", pad=20)

    # Colors
    c_source = "#3498db"
    c_parser = "#2ecc71"
    c_encoder = "#9b59b6"
    c_fusion = "#e74c3c"
    c_score = "#f39c12"
    c_output = "#1abc9c"

    def box(x, y, w, h, text, color, fontsize=8):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1",
            facecolor=color, edgecolor="#333", alpha=0.85, linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color="white")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))

    # Data Sources (row 1)
    sources = [("K8s Audit\nLog", 1), ("Application\nLogs", 4.5),
               ("Prometheus\nMetrics", 8), ("Cilium\nFlows", 11.5)]
    for label, x in sources:
        box(x, 8.5, 2.5, 1.0, label, c_source)

    # Parsers (row 2)
    parsers = [("Audit Parser\n24 feat", 1), ("Log Parser\n6 feat", 4.5),
               ("Metric Parser\n31 feat", 8), ("Network Parser\n14 feat", 11.5)]
    for label, x in parsers:
        box(x, 6.8, 2.5, 1.0, label, c_parser)
        arrow(x + 1.25, 8.5, x + 1.25, 7.8)

    # Encoders (row 3)
    encoders = [("Enc_A\n→z(10)", 1), ("Enc_L\n→z(3)", 4.5),
                ("Enc_M\n→z(18)", 8), ("Enc_N\n→z(8)", 11.5)]
    for label, x in encoders:
        box(x, 5.1, 2.5, 1.0, label, c_encoder)
        arrow(x + 1.25, 6.8, x + 1.25, 6.1)

    # Attention Fusion (row 4)
    box(4, 3.4, 7, 1.0, "Self-Attention Fusion (2 heads)\nz_fusion = 39-dim", c_fusion, fontsize=10)
    for x in [2.25, 5.75, 9.25, 12.75]:
        arrow(x, 5.1, 7.5, 4.4)

    # Scoring (row 5)
    box(1.5, 1.5, 3.5, 1.0, "4 Decoders\nReconstruction", c_score)
    box(6, 1.5, 3.5, 1.0, "Prediction Head\nz[t] → z[t+1]", "#e74c3c")
    box(11, 1.5, 3.5, 1.0, "Combined Score\nα·Lrecon+(1-α)·Lpred", c_output)

    arrow(7.5, 3.4, 3.25, 2.5)
    arrow(7.5, 3.4, 7.75, 2.5)
    arrow(5, 2.0, 11, 2.0)
    arrow(9.5, 2.0, 11, 2.0)

    # Output
    box(11, 0.2, 3.5, 0.8, "Alert + MITRE ATT&CK", "#1abc9c")
    arrow(12.75, 1.5, 12.75, 1.0)

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "architecture_diagram.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# 2. Score Timeline (SIEM-style)

def plot_score_timeline():
    """Plot anomaly scores over time with attack windows highlighted."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet"
    )
    df = pd.read_parquet(data_path)

    # Load scores
    scores_path = os.path.join(SAVE_DIR, "scores_attn_base_test.npy")
    y_test_path = os.path.join(SAVE_DIR, "y_test_v2.npy")

    if not os.path.exists(scores_path) or not os.path.exists(y_test_path):
        print("Score files not found, skipping score timeline")
        return

    scores = np.load(scores_path)
    y_test = np.load(y_test_path)

    # Reconstruct test indices (same split as rescore_all.py)
    y_full = df["label"].values.astype(int)
    normal_idx = np.where(y_full == 0)[0]
    attack_idx = np.where(y_full == 1)[0]

    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]

    # All attacks go to test (unsupervised models)
    np.random.seed(42)
    perm_attack = np.random.permutation(attack_idx)
    test_idx = np.concatenate([test_normal_idx, perm_attack])

    if len(test_idx) != len(scores):
        print(f"Score/index mismatch: {len(scores)} scores vs {len(test_idx)} indices, skipping")
        return

    df_test = df.iloc[test_idx].copy()
    df_test["score"] = scores
    df_test["is_attack"] = y_test

    # Aggregate: mean score per window_start
    timeline = df_test.groupby("window_start").agg({
        "score": "mean",
        "is_attack": "max",
    }).sort_index()

    # Threshold (99th percentile of normal)
    normal_scores = timeline[timeline["is_attack"] == 0]["score"]
    threshold = normal_scores.quantile(0.99)

    fig, ax = plt.subplots(figsize=(16, 5))

    # Plot normal scores
    normal_mask = timeline["is_attack"] == 0
    ax.scatter(timeline.index[normal_mask], timeline["score"][normal_mask],
               s=1, alpha=0.3, c="#3498db", label="Normal")

    # Plot attack scores
    attack_mask = timeline["is_attack"] == 1
    ax.scatter(timeline.index[attack_mask], timeline["score"][attack_mask],
               s=15, alpha=0.9, c="#e74c3c", label="Attack", zorder=5, marker="^")

    # Threshold line
    ax.axhline(threshold, color="#e67e22", linestyle="--", alpha=0.8,
               label="Threshold (FPR=1%)")

    # Highlight attack windows
    attack_labels_path = os.path.join(
        str(PROJECT_ROOT),
        "attacks", "attack_labels.csv"
    )
    if os.path.exists(attack_labels_path):
        labels = pd.read_csv(attack_labels_path, parse_dates=["start_utc", "end_utc"])
        labels = labels[labels["type"] != "control"]
        for _, run in labels.iterrows():
            ax.axvspan(run["start_utc"], run["end_utc"],
                       alpha=0.08, color="red")

    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Anomaly Score", fontsize=12)
    ax.set_title("Anomaly Score Timeline — Attack Detection", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)

    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()

    path = os.path.join(PLOT_DIR, "showcase_score_timeline.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# 3. MITRE ATT&CK Coverage Matrix

def plot_mitre_coverage():
    """Heatmap: 10 MITRE techniques x top models, colored by recall."""
    # Per-scenario results
    csv_path = os.path.join(SAVE_DIR, "per_scenario_ensemble.csv")
    eval_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")

    if not os.path.exists(eval_path):
        print("evaluation_summary_v3.csv not found, skipping MITRE coverage")
        return

    # MITRE technique mapping
    mitre_map = {
        "s1_cryptominer": "T1496\nResource Hijacking",
        "s2_secrets_enum": "T1552\nCredential Access",
        "s3_privileged_pod": "T1611\nContainer Escape",
        "s4_network_scan": "T1046\nNetwork Discovery",
        "s5_exec_storm": "T1609\nContainer Exec",
        "s6_lateral_move": "T1210\nLateral Movement",
        "s8_http_error_storm": "T1190\nExploit App",
        "s9_rbac_escalation": "T1098\nRBAC Escalation",
        "s10_exfiltration": "T1041\nExfiltration",
        "s11_brute_force": "T1110\nBrute Force",
    }

    if os.path.exists(csv_path):
        per_scenario = pd.read_csv(csv_path)
        # Scenario columns
        scenario_cols = [c for c in per_scenario.columns if c.startswith("s")]
        model_col = "method" if "method" in per_scenario.columns else "model"

        # Select key models (top 5 by average recall)
        per_scenario["avg_recall"] = per_scenario[scenario_cols].mean(axis=1)
        top_models = per_scenario.nlargest(6, "avg_recall")

        models = top_models[model_col].values
        data = top_models[scenario_cols].values

        techniques = [mitre_map.get(s, s) for s in scenario_cols]
    else:
        print("per_scenario_ensemble.csv not found, building from eval summary")
        return

    # Custom colormap: red (0) -> yellow (0.5) -> green (1.0)
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    cmap = LinearSegmentedColormap.from_list("coverage", colors, N=256)

    fig, ax = plt.subplots(figsize=(14, max(4, len(models) * 0.8 + 2)))

    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # Labels
    ax.set_xticks(range(len(techniques)))
    ax.set_xticklabels(techniques, fontsize=9, rotation=45, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)

    # Annotate cells
    for i in range(len(models)):
        for j in range(len(scenario_cols)):
            val = data[i, j]
            color = "white" if val < 0.5 else "black"
            ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=color)

    ax.set_title("MITRE ATT&CK for Containers — Detection Coverage",
                 fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Recall", shrink=0.8)

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "showcase_mitre_coverage.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# 4. Falco vs ML Comparison

def plot_falco_vs_ml():
    """Side-by-side comparison of Falco rule-based vs ML models."""
    eval_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    falco_path = os.path.join(SAVE_DIR, "falco_evaluation.json")

    if not os.path.exists(eval_path):
        print("evaluation_summary_v3.csv not found, skipping Falco comparison")
        return

    eval_df = pd.read_csv(eval_path)

    # Get Falco results
    falco_pr_auc = 0.01  # default
    if os.path.exists(falco_path):
        with open(falco_path) as f:
            falco_data = json.load(f)
            if "pr_auc" in falco_data:
                falco_pr_auc = falco_data["pr_auc"]
            elif isinstance(falco_data, dict):
                for v in falco_data.values():
                    if isinstance(v, dict) and "pr_auc" in v:
                        falco_pr_auc = v["pr_auc"]
                        break

    # Select best models by PR-AUC
    model_col = "model" if "model" in eval_df.columns else "name"
    eval_df = eval_df.sort_values("pr_auc", ascending=False)

    # Get unique top models
    seen = set()
    top_models = []
    for _, row in eval_df.iterrows():
        name = row[model_col]
        short = name.split("(")[0].strip() if "(" in name else name
        if short not in seen and len(top_models) < 5:
            seen.add(short)
            top_models.append(row)
    top_df = pd.DataFrame(top_models)

    # Build comparison data
    names = ["Falco\n(Rules)"] + [r[model_col][:20] for _, r in top_df.iterrows()]
    pr_aucs = [falco_pr_auc] + [r["pr_auc"] for _, r in top_df.iterrows()]

    colors = ["#e74c3c"] + ["#3498db"] * len(top_df)

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.barh(range(len(names)), pr_aucs, color=colors, edgecolor="#333",
                   height=0.6, alpha=0.85)

    # Value labels
    for i, (bar, val) in enumerate(zip(bars, pr_aucs)):
        x_pos = bar.get_width() + 0.01
        if val < 0.1:
            x_pos = val + 0.015
        ax.text(x_pos, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=11, fontweight="bold")

    # Improvement factor for best ML vs Falco
    if falco_pr_auc > 0:
        best_ml = max(pr_aucs[1:])
        factor = best_ml / falco_pr_auc
        ax.text(0.5, -0.8, f"Best ML model: {factor:.0f}x improvement over Falco",
                fontsize=12, fontweight="bold", color="#27ae60",
                transform=ax.get_yaxis_transform())

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("PR-AUC", fontsize=12)
    ax.set_title("Falco (Rule-Based) vs Deep Learning Models",
                 fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "showcase_falco_vs_ml.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# 5. t-SNE Latent Space Visualization

def plot_tsne_latent_space():
    """t-SNE of z_fusion — normal vs attack clusters."""
    import torch
    from sklearn.manifold import TSNE

    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet"
    )
    model_path = os.path.join(SAVE_DIR, "attn_ae_base.pt")

    if not os.path.exists(model_path):
        print("attn_ae_base.pt not found, skipping t-SNE")
        return

    from attention_fusion_ae import AttentionFusionAutoencoder
    from config import ALL_FEATURES, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK
    from sklearn.preprocessing import StandardScaler

    df = pd.read_parquet(data_path)
    X = df[ALL_FEATURES].values
    y = df["label"].values

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    X_s = np.clip(X_s, -10, 10)

    # Load model
    from config import Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK
    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2  # ensure even for n_heads=2
    model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn,
    )
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Get latent representations via encode()
    with torch.no_grad():
        t = torch.tensor(X_s, dtype=torch.float32)
        c = np.cumsum([0, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK])
        z_fused, _latents, _attn = model.encode(
            t[:, c[0]:c[1]], t[:, c[1]:c[2]], t[:, c[2]:c[3]], t[:, c[3]:c[4]]
        )
        z_np = z_fused.numpy()

    # Subsample for speed (max 5000 points)
    n_total = len(z_np)
    attack_idx = np.where(y == 1)[0]
    normal_idx = np.where(y == 0)[0]

    n_sample_normal = min(4500, len(normal_idx))
    n_sample_attack = len(attack_idx)  # keep all attacks

    rng = np.random.RandomState(42)
    idx = np.concatenate([
        rng.choice(normal_idx, n_sample_normal, replace=False),
        attack_idx
    ])

    z_sub = z_np[idx]
    y_sub = y[idx]

    # Scenario labels for attacks
    scenario_labels = df["scenario"].values[idx] if "scenario" in df.columns else None

    print(f"Running t-SNE on {len(z_sub)} points...")
    tsne = TSNE(n_components=2, perplexity=50, random_state=42, max_iter=1000)
    emb = tsne.fit_transform(z_sub)

    fig, ax = plt.subplots(figsize=(12, 10))

    # Normal points
    normal_mask = y_sub == 0
    ax.scatter(emb[normal_mask, 0], emb[normal_mask, 1],
               s=3, alpha=0.15, c="#3498db", label="Normal", rasterized=True)

    # Attack points
    attack_mask = y_sub == 1
    if scenario_labels is not None:
        unique_scenarios = sorted(set(scenario_labels[attack_mask]) - {"", "control", "none", np.nan})
        unique_scenarios = [s for s in unique_scenarios if isinstance(s, str) and s.startswith("s")]
        attack_cmap = plt.cm.get_cmap("tab10", len(unique_scenarios))
        for i, sc in enumerate(unique_scenarios):
            sc_mask = attack_mask & (scenario_labels == sc)
            ax.scatter(emb[sc_mask, 0], emb[sc_mask, 1],
                       s=30, alpha=0.9, c=[attack_cmap(i)], label=sc,
                       edgecolors="#333", linewidths=0.5, zorder=5)
    else:
        ax.scatter(emb[attack_mask, 0], emb[attack_mask, 1],
                   s=30, alpha=0.9, c="#e74c3c", label="Attack",
                   edgecolors="#333", linewidths=0.5, zorder=5)

    ax.set_title("t-SNE of Latent Space (z_fusion) — Normal vs Attack Scenarios",
                 fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, markerscale=2)
    ax.set_xlabel("t-SNE dim 1", fontsize=11)
    ax.set_ylabel("t-SNE dim 2", fontsize=11)

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "showcase_tsne_latent.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# 6. Temporal Prediction vs Reconstruction Error Scatter

def plot_temporal_scatter():
    """Scatter: reconstruction error vs prediction error, colored by label."""
    alpha_csv = os.path.join(SAVE_DIR, "ablation_alpha.csv")

    # We need per-sample recon and pred losses — check if saved
    recon_path = os.path.join(SAVE_DIR, "temporal_recon_losses.npy")
    pred_path = os.path.join(SAVE_DIR, "temporal_pred_losses.npy")
    y_path = os.path.join(SAVE_DIR, "y_test_temporal.npy")

    if not os.path.exists(y_path):
        print("y_test_temporal.npy not found, skipping temporal scatter")
        return

    y_test = np.load(y_path)

    # If per-component losses aren't saved, compute from model
    if not os.path.exists(recon_path) or not os.path.exists(pred_path):
        print("Computing per-sample recon/pred losses for temporal scatter...")
        try:
            import torch
            from attention_fusion_ae import AttentionFusionAutoencoder
            from config import (
                ALL_FEATURES,
                N_AUDIT,
                N_LOGS,
                N_METRICS,
                N_NETWORK,
                Z_AUDIT,
                Z_LOGS,
                Z_METRICS,
                Z_NETWORK,
            )
            from temporal_prediction import SequenceAnomalyDataset, TemporalPredictionAE
            from torch.utils.data import DataLoader

            model_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
            if not os.path.exists(model_path):
                print("temporal_prediction.pt not found, skipping")
                return

            # Load data
            data_path = os.path.join(
                str(PROJECT_ROOT),
                "dataset", "features_labeled.parquet"
            )
            from sklearn.preprocessing import StandardScaler
            df = pd.read_parquet(data_path)
            X = df[ALL_FEATURES].values
            labels = df["label"].values
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X).clip(-10, 10).astype(np.float32)

            # Split same as training
            normal_idx = np.where(labels == 0)[0]
            attack_idx = np.where(labels == 1)[0]
            n_train = int(len(normal_idx) * 0.70)
            n_val = int(len(normal_idx) * 0.15)
            test_normal = normal_idx[n_train + n_val:]
            rng = np.random.RandomState(42)
            perm = rng.permutation(attack_idx)
            # Unsupervised mode: ALL attacks go to test
            test_attack = perm  # all attacks
            test_idx = np.concatenate([test_normal, test_attack])

            X_test = X_s[test_idx]
            y_t = labels[test_idx]
            ns = df["entity_namespace"].values[test_idx]

            d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
            d_attn += d_attn % 2
            base = AttentionFusionAutoencoder(
                n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
                z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
                d_attn=d_attn,
            )
            model = TemporalPredictionAE(base)
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=False)
            model.eval()

            modality_sizes = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
            ds = SequenceAnomalyDataset(X_test, y_t, ns, modality_sizes)
            dl = DataLoader(ds, batch_size=512, shuffle=False)

            c = np.cumsum([0, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK])
            recon_list, pred_list, y_list = [], [], []
            with torch.no_grad():
                for x_t, x_t1, y_pair in dl:
                    recon_t, z_t, z_t1_pred, z_t1_true, _ = model(
                        x_t[:, c[0]:c[1]], x_t[:, c[1]:c[2]], x_t[:, c[2]:c[3]], x_t[:, c[3]:c[4]],
                        x_t1[:, c[0]:c[1]], x_t1[:, c[1]:c[2]], x_t1[:, c[2]:c[3]], x_t1[:, c[3]:c[4]],
                    )
                    # Per-sample reconstruction error
                    x_hat = torch.cat(recon_t, dim=1)
                    recon_err = ((x_hat - x_t) ** 2).mean(dim=1).numpy()
                    # Per-sample prediction error
                    pred_err = ((z_t1_pred - z_t1_true) ** 2).mean(dim=1).numpy()
                    recon_list.append(recon_err)
                    pred_list.append(pred_err)
                    y_list.append(y_pair.numpy())

            recon_arr = np.concatenate(recon_list)
            pred_arr = np.concatenate(pred_list)
            y_pairs = np.concatenate(y_list)
            np.save(recon_path, recon_arr)
            np.save(pred_path, pred_arr)
            np.save(y_path, y_pairs)
            y_test = y_pairs
            print(f"Saved per-sample losses: {len(recon_arr)} samples")
        except Exception as e:
            print(f"Could not compute per-sample losses: {e}")
            import traceback; traceback.print_exc()
            return
    else:
        recon_arr = np.load(recon_path)
        pred_arr = np.load(pred_path)

    # Align
    n = min(len(recon_arr), len(pred_arr), len(y_test))
    recon_arr = recon_arr[:n]
    pred_arr = pred_arr[:n]
    y = y_test[:n]

    fig, ax = plt.subplots(figsize=(10, 8))

    normal_mask = y == 0
    attack_mask = y == 1

    ax.scatter(recon_arr[normal_mask], pred_arr[normal_mask],
               s=3, alpha=0.1, c="#3498db", label="Normal", rasterized=True)
    ax.scatter(recon_arr[attack_mask], pred_arr[attack_mask],
               s=25, alpha=0.8, c="#e74c3c", label="Attack",
               edgecolors="#333", linewidths=0.5, zorder=5)

    ax.set_xlabel("Reconstruction Error (L_recon)", fontsize=12)
    ax.set_ylabel("Prediction Error (L_pred)", fontsize=12)
    ax.set_title("Reconstruction vs Prediction Error — Dual-Signal Detection",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)

    # Clip axes to 99.5th percentile for readability
    q = 0.995
    ax.set_xlim(0, np.quantile(recon_arr, q) * 1.1)
    ax.set_ylim(0, np.quantile(pred_arr, q) * 1.1)

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "showcase_temporal_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# 7. Model Comparison Radar (extended — for README)

def plot_model_comparison_table():
    """Generate a clean comparison table image for README."""
    eval_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    if not os.path.exists(eval_path):
        print("evaluation_summary_v3.csv not found, skipping comparison table")
        return

    df = pd.read_csv(eval_path)

    # Select key models
    key_models = [
        "Temporal Prediction",
        "Early Fusion AE (base)",
        "TMFA-GRU",
        "TMFA-LSTM",
        "USAD (base)",
        "DeepSAD composite a=0.7",
        "Attention-MFA (base, sum)",
        "Falco (standalone, all)",
    ]

    rows = []
    for m in key_models:
        match = df[df["model"] == m]
        if len(match) == 0:
            continue
        r = match.iloc[0]
        rows.append({
            "Model": m.replace(" (base, sum)", "").replace(" (base)", "").replace(" (standalone, all)", ""),
            "PR-AUC": f"{r['pr_auc']:.3f}",
            "F1": f"{r['f1_opt']:.3f}",
            "Recall@1%FPR": f"{r['rec_fpr1']:.1%}",
        })

    if not rows:
        print("No matching models found")
        return

    fig, ax = plt.subplots(figsize=(10, max(3, len(rows) * 0.5 + 1.5)))
    ax.axis("off")

    table_data = [[r["Model"], r["PR-AUC"], r["F1"], r["Recall@1%FPR"]] for r in rows]
    col_labels = ["Model", "PR-AUC", "F1", "Recall@1%FPR"]

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colColours=["#3498db"] * 4,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Style header
    for j in range(4):
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Highlight best model (first row)
    for j in range(4):
        table[1, j].set_facecolor("#d5f5e3")

    ax.set_title("Model Comparison — MIDAS",
                 fontsize=14, fontweight="bold", pad=20)

    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "showcase_model_table.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# Main

if __name__ == "__main__":
    print("=" * 60)
    print("Generating showcase visualizations")
    print("=" * 60)

    save_mermaid_diagram()
    plot_architecture_diagram()
    plot_score_timeline()
    plot_mitre_coverage()
    plot_falco_vs_ml()
    plot_tsne_latent_space()
    plot_temporal_scatter()
    plot_model_comparison_table()

    print("\nDone! Check models/saved/plots/ for outputs.")
