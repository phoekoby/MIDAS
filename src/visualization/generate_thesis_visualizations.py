#!/usr/bin/env python3
"""
Generate thesis-quality visualizations for MIDAS.

Plots saved to models/saved/plots/thesis_analysis/
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# paths
BASE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.join(BASE, "saved")
OUT = os.path.join(SAVED, "plots", "thesis_analysis")
os.makedirs(OUT, exist_ok=True)

# style
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})
PAL = sns.color_palette("colorblind")

# scenario display order & labels
SCENARIO_ORDER = [
    "s1_cryptominer", "s2_secrets_enum", "s3_privileged_pod",
    "s4_network_scan", "s5_exec_storm", "s6_lateral_move",
    "s7_oom_control", "s8_http_error_storm", "s9_rbac_escalation",
    "s10_exfiltration", "s11_brute_force", "s12_sql_injection",
    "s13_cronjob_persistence", "s14_masquerading", "s15_resource_discovery",
]

SCENARIO_LABELS = {
    "s1_cryptominer": "S1 Cryptominer",
    "s2_secrets_enum": "S2 Secrets Enum",
    "s3_privileged_pod": "S3 Container Escape",
    "s4_network_scan": "S4 Network Scan",
    "s5_exec_storm": "S5 Exec Storm",
    "s6_lateral_move": "S6 Lateral Move",
    "s7_oom_control": "S7 OOM Control",
    "s8_http_error_storm": "S8 HTTP Errors",
    "s9_rbac_escalation": "S9 RBAC Escalation",
    "s10_exfiltration": "S10 Exfiltration",
    "s11_brute_force": "S11 Brute Force",
    "s12_sql_injection": "S12 SQL Injection",
    "s13_cronjob_persistence": "S13 CronJob Persist.",
    "s14_masquerading": "S14 Masquerading",
    "s15_resource_discovery": "S15 Resource Disc.",
}

# load data

# 1. per_scenario_ensemble.csv — wide format (method, s1.., s2.., ...)
ens_wide = pd.read_csv(os.path.join(SAVED, "per_scenario_ensemble.csv"))
# already in wide form: method + scenario columns

# 2. per_scenario_confusion.csv — long format (model, scenario, ..., recall)
conf_long = pd.read_csv(os.path.join(SAVED, "per_scenario_confusion.csv"))
# drop TOTAL rows
conf_long = conf_long[conf_long["scenario"] != "TOTAL"].copy()
# pivot to wide
conf_wide = conf_long.pivot(index="model", columns="scenario", values="recall").reset_index()
conf_wide.rename(columns={"model": "method"}, inplace=True)

# 3. evaluation_summary_v3.csv — overall metrics per model
eval_summary = pd.read_csv(os.path.join(SAVED, "evaluation_summary_v3.csv"))

# 4. ensemble_results.csv — overall metrics per ensemble
ens_results = pd.read_csv(os.path.join(SAVED, "ensemble_results.csv"))

# merge per-scenario recall into one table
# Combine ens_wide and conf_wide; prefer ens_wide where overlap exists
all_scenario_cols = [c for c in SCENARIO_ORDER if c in ens_wide.columns or c in conf_wide.columns]

# Ensure both have same scenario columns (fill missing with NaN)
for c in all_scenario_cols:
    if c not in ens_wide.columns:
        ens_wide[c] = np.nan
    if c not in conf_wide.columns:
        conf_wide[c] = np.nan

combined = pd.concat([ens_wide[["method"] + all_scenario_cols],
                       conf_wide[["method"] + all_scenario_cols]], ignore_index=True)
# drop duplicate methods (keep first = ens_wide which has the ensemble-recalculated values)
combined = combined.drop_duplicates(subset="method", keep="first")
combined = combined.set_index("method")

# filter to only scenarios that exist
scenario_cols = [c for c in SCENARIO_ORDER if c in combined.columns]
combined = combined[scenario_cols]

# merge overall metrics
# Standardize column names
eval_summary_std = eval_summary.rename(columns={"model": "method"}).copy()
ens_results_std = ens_results.copy()

# pick common metric columns
metric_cols_eval = ["method", "pr_auc", "roc_auc", "f1_opt", "f1_val", "r_opt", "rec_fpr1"]
metric_cols_ens = ["method", "pr_auc", "roc_auc", "f1_opt", "f1_val", "r_opt", "rec_fpr1"]

eval_sub = eval_summary_std[[c for c in metric_cols_eval if c in eval_summary_std.columns]].copy()
ens_sub = ens_results_std[[c for c in metric_cols_ens if c in ens_results_std.columns]].copy()

all_metrics = pd.concat([eval_sub, ens_sub], ignore_index=True)
all_metrics = all_metrics.drop_duplicates(subset="method", keep="first")

saved_count = 0

# PLOT 1: Heatmap all models × scenarios
def plot_heatmap_all():
    global saved_count
    df = combined.copy()
    # rename index and columns for display
    df.index = [m.strip('"') for m in df.index]
    df.columns = [SCENARIO_LABELS.get(c, c) for c in df.columns]

    fig, ax = plt.subplots(figsize=(max(16, len(df.columns) * 1.2), max(8, len(df) * 0.55)))
    sns.heatmap(df.astype(float), annot=True, fmt=".2f", cmap="RdYlGn",
                vmin=0, vmax=1, linewidths=0.5, ax=ax,
                cbar_kws={"label": "Recall"})
    ax.set_title("Recall по сценариям для всех моделей", fontsize=14, fontweight="bold")
    ax.set_ylabel("Модель")
    ax.set_xlabel("Сценарий атаки")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    path = os.path.join(OUT, "heatmap_all_models_per_scenario.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [1/6] {path}")
    saved_count += 1

# PLOT 2: Grouped bar — overall metrics comparison
def plot_bar_overall():
    global saved_count
    df = all_metrics.copy()
    # clean method names
    df["method"] = df["method"].str.strip('"')
    # filter out clearly bad models (Falco standalone, extended features with very low PR-AUC)
    df = df[df["pr_auc"] > 0.1].copy()
    df = df.sort_values("pr_auc", ascending=False).reset_index(drop=True)

    metrics_to_plot = []
    labels_ru = {}
    if "pr_auc" in df.columns:
        metrics_to_plot.append("pr_auc")
        labels_ru["pr_auc"] = "PR-AUC"
    if "f1_opt" in df.columns:
        metrics_to_plot.append("f1_opt")
        labels_ru["f1_opt"] = "F1 (oracle)"
    if "f1_val" in df.columns:
        metrics_to_plot.append("f1_val")
        labels_ru["f1_val"] = "F1 (val)"
    if "rec_fpr1" in df.columns:
        metrics_to_plot.append("rec_fpr1")
        labels_ru["rec_fpr1"] = "Recall@FPR1%"

    n_models = len(df)
    n_metrics = len(metrics_to_plot)
    x = np.arange(n_models)
    width = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(max(14, n_models * 0.7), 7))
    for i, m in enumerate(metrics_to_plot):
        offset = (i - n_metrics / 2 + 0.5) * width
        bars = ax.bar(x + offset, df[m], width, label=labels_ru[m], color=PAL[i], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(df["method"], rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение метрик качества моделей", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT, "bar_overall_metrics_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [2/6] {path}")
    saved_count += 1

# PLOT 3: Radar chart — top 5 models
def plot_radar_top5():
    global saved_count
    df = all_metrics.copy()
    df["method"] = df["method"].str.strip('"')

    # Determine which radar axes we can use
    radar_candidates = ["pr_auc", "roc_auc", "f1_opt", "f1_val", "rec_fpr1", "r_opt"]
    radar_labels_ru = {
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "f1_opt": "F1 (oracle)",
        "f1_val": "F1 (val)",
        "rec_fpr1": "Recall@FPR1%",
        "r_opt": "Recall (opt)",
    }
    radar_axes = [c for c in radar_candidates if c in df.columns]
    if len(radar_axes) < 3:
        print("  [3/6] SKIPPED — not enough metrics for radar")
        return

    df = df.dropna(subset=radar_axes)
    df = df[df["pr_auc"] > 0.1]
    top5 = df.nlargest(5, "pr_auc")

    angles = np.linspace(0, 2 * np.pi, len(radar_axes), endpoint=False).tolist()
    angles += angles[:1]  # close

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = PAL[:5]
    for idx, (_, row) in enumerate(top5.iterrows()):
        vals = [row[c] for c in radar_axes]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2, label=row["method"], color=colors[idx])
        ax.fill(angles, vals, alpha=0.08, color=colors[idx])

    ax.set_thetagrids(np.degrees(angles[:-1]), [radar_labels_ru.get(c, c) for c in radar_axes])
    ax.set_ylim(0, 1.05)
    ax.set_title("Радарная диаграмма топ-5 моделей", fontsize=14, fontweight="bold", y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUT, "radar_top5_models.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [3/6] {path}")
    saved_count += 1

# PLOT 4: Scenario difficulty heatmap
def plot_scenario_difficulty():
    global saved_count
    df = combined.copy()
    avg_recall = df.mean(axis=0).sort_values()

    fig, ax = plt.subplots(figsize=(max(14, len(avg_recall) * 1.0), 2.5))
    data = avg_recall.values.reshape(1, -1)
    labels_display = [SCENARIO_LABELS.get(c, c) for c in avg_recall.index]

    sns.heatmap(data, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                xticklabels=labels_display, yticklabels=["Средний recall"],
                linewidths=1, ax=ax, cbar_kws={"label": "Recall"})
    ax.set_title("Сложность сценариев (средний recall по всем моделям)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    path = os.path.join(OUT, "heatmap_scenario_difficulty.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [4/6] {path}")
    saved_count += 1

# PLOT 5: Best individual vs best ensemble per scenario
def plot_individual_vs_ensemble():
    global saved_count
    # Identify ensemble methods (from ens_wide)
    ensemble_methods = set(ens_wide["method"]) - {"Attn-MFA", "DeepSAD", "EarlyFusion", "USAD", "Temporal"}
    individual_methods_ens = {"Attn-MFA", "DeepSAD", "EarlyFusion", "USAD", "Temporal"}
    # Also include models from conf_wide as individual
    individual_from_conf = set(conf_wide["method"])

    df = combined.copy()
    df.index = [m.strip('"') for m in df.index]

    ens_names = [m.strip('"') for m in ensemble_methods]
    ind_names = [m.strip('"') for m in (individual_methods_ens | individual_from_conf)]

    # Separate
    ens_df = df.loc[df.index.isin(ens_names)]
    ind_df = df.loc[~df.index.isin(ens_names)]

    if ens_df.empty or ind_df.empty:
        print("  [5/6] SKIPPED — cannot separate individual/ensemble")
        return

    best_ens = ens_df.max(axis=0)
    best_ind = ind_df.max(axis=0)

    scenarios = [c for c in scenario_cols if c in best_ens.index]
    labels = [SCENARIO_LABELS.get(s, s) for s in scenarios]

    x = np.arange(len(scenarios))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(12, len(scenarios) * 0.9), 6))
    ax.bar(x - w / 2, [best_ind[s] for s in scenarios], w, label="Лучшая индивид. модель", color=PAL[0])
    ax.bar(x + w / 2, [best_ens[s] for s in scenarios], w, label="Лучший ансамбль", color=PAL[2])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.1)
    ax.set_title("Лучшая индивидуальная модель vs лучший ансамбль по сценариям",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT, "bar_ensemble_vs_individual.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [5/6] {path}")
    saved_count += 1

# PLOT 6: S3 Container Escape — recall by model
def plot_s3_focus():
    global saved_count
    col = "s3_privileged_pod"
    if col not in combined.columns:
        print("  [6/6] SKIPPED — s3_privileged_pod not found")
        return

    s3 = combined[col].dropna().sort_values(ascending=True)
    s3.index = [m.strip('"') for m in s3.index]

    colors = [PAL[2] if v == s3.max() else PAL[0] for v in s3.values]

    fig, ax = plt.subplots(figsize=(10, max(5, len(s3) * 0.4)))
    bars = ax.barh(range(len(s3)), s3.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(s3)))
    ax.set_yticklabels(s3.index, fontsize=9)
    ax.set_xlabel("Recall")
    ax.set_xlim(0, 1.1)
    ax.set_title("s3 Container Escape (T1611): recall по моделям", fontsize=13, fontweight="bold")
    # annotate values
    for i, (v, name) in enumerate(zip(s3.values, s3.index)):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT, "bar_s3_all_models.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [6/6] {path}")
    saved_count += 1


# PLOT 7: Scatter — PR-AUC vs Parameters (baselines vs proposed)
def plot_prauc_vs_params():
    global saved_count

    # Try loading from the SOTA comparison CSV (generated by generate_thesis_tables.py)
    sota_path = os.path.join(SAVED, "thesis_sota_comparison.csv")
    if os.path.exists(sota_path):
        df = pd.read_csv(sota_path)
    else:
        # Fallback: build inline from evaluation_v3.csv + hardcoded params
        eval_path = os.path.join(SAVED, "evaluation_v3.csv")
        if not os.path.exists(eval_path):
            print("  [7] SKIPPED — evaluation_v3.csv not found")
            return
        ev = pd.read_csv(eval_path)

        baselines = {"Early Fusion AE", "USAD", "AnomalyTransformer",
                      "DeepSAD (MAX-NORM)", "DeepSAD (Weighted)"}
        default_params = {
            "Early Fusion AE": 40555, "USAD": 17510, "AnomalyTransformer": 28427,
            "DeepSAD (MAX-NORM)": 34203, "DeepSAD (Weighted)": 34203,
            "Attention-MFA (SUM)": 34203, "Attention-MFA (MAX-NORM)": 34203,
            "Temporal Prediction": 43458, "Multi-Step Temporal (h=3)": 47267,
            "TMFA": 59634,
        }
        rows = []
        for _, r in ev.iterrows():
            name = r["model"]
            rows.append({
                "Model": name,
                "Type": "Baseline" if name in baselines else "Proposed",
                "PR-AUC": r["pr_auc"],
                "Params": default_params.get(name, np.nan),
            })
        df = pd.DataFrame(rows)

    df = df.dropna(subset=["Params", "PR-AUC"])
    if df.empty:
        print("  [7] SKIPPED — no data for scatter plot")
        return

    bl = df[df["Type"] == "Baseline"]
    pr = df[df["Type"] == "Proposed"]

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(bl["Params"], bl["PR-AUC"], c="#1f77b4", s=120, zorder=5,
               label="Baseline", edgecolors="black", linewidths=0.5)
    ax.scatter(pr["Params"], pr["PR-AUC"], c="#d62728", s=120, zorder=5,
               label="Proposed", edgecolors="black", linewidths=0.5, marker="D")

    # Label each point
    for _, r in df.iterrows():
        ax.annotate(r["Model"], (r["Params"], r["PR-AUC"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8,
                    ha="left", va="bottom")

    # Dashed line at best baseline PR-AUC
    if not bl.empty:
        best_bl = bl["PR-AUC"].max()
        ax.axhline(best_bl, color="#1f77b4", linestyle="--", linewidth=1, alpha=0.6,
                    label=f"Best baseline PR-AUC = {best_bl:.3f}")

    ax.set_xscale("log")
    ax.set_xlabel("Число параметров (log)")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Сравнение PR-AUC и сложности моделей", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUT, "scatter_prauc_vs_params.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  [7] {path}")
    saved_count += 1


# main
if __name__ == "__main__":
    print(f"Output directory: {OUT}")
    print(f"Models in per-scenario data: {list(combined.index)}")
    print(f"Scenarios: {scenario_cols}")
    print(f"Overall metrics for {len(all_metrics)} models")
    print()

    plot_heatmap_all()
    plot_bar_overall()
    plot_radar_top5()
    plot_scenario_difficulty()
    plot_individual_vs_ensemble()
    plot_s3_focus()
    plot_prauc_vs_params()

    print(f"\nSaved {saved_count} plots to {OUT}")
