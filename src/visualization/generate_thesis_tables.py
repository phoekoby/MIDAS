"""
generate_thesis_tables.py — Generate thesis-ready result tables
======================================================================

Produces:
  1. Main comparison table with Bootstrap CI
  2. MTTD per scenario table
  3. FP/day table
  4. Per-scenario recall heatmap data

Usage:
    python models/generate_thesis_tables.py
"""
from __future__ import annotations

import os
import warnings
from src.config import SAVE_DIR, PROJECT_ROOT

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.evaluation.metrics_utils import (
    bootstrap_ci,
    compute_fp_per_day,
    compute_metrics,
    compute_mttd,
    find_f1_threshold,
    pr_auc_fn,
)

PROJECT_ROOT = str(PROJECT_ROOT)


def load_test_data():
    """Load test set data and scores for all saved models."""
    data_path = os.path.join(PROJECT_ROOT, "dataset", "features_labeled.parquet")
    df = pd.read_parquet(data_path)

    # Reconstruct test indices (same split as training)
    y = df["label"].values
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]

    n_normal = len(normal_idx)
    n_train = int(n_normal * 0.70)
    n_val = int(n_normal * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx = np.concatenate([test_normal_idx, attack_idx])

    y_test = y[test_idx]
    scenarios = df["scenario"].values[test_idx] if "scenario" in df.columns else None

    return df, test_idx, y_test, scenarios


def generate_main_table():
    """Generate main comparison table with Bootstrap CI."""
    print("\n=== Main Comparison Table with Bootstrap CI ===\n")

    eval_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    if not os.path.exists(eval_path):
        print("evaluation_summary_v3.csv not found, skipping")
        return

    eval_df = pd.read_csv(eval_path)
    model_col = "model" if "model" in eval_df.columns else "name"

    # Key models to include (select representative ones)
    key_keywords = [
        "Attn-MFA (base, sum)",
        "Attn-MFA (base, max-norm)",
        "DeepSAD (base, sum)",
        "Early Fusion",
        "USAD (base)",
        "Temporal Pred",
        "TMFA",
        "Isolation Forest",
        "OCSVM",
    ]

    rows = []
    for _, row in eval_df.iterrows():
        name = row[model_col]
        # Check if this model matches any key keyword
        for kw in key_keywords:
            if kw.lower() in name.lower():
                rows.append(row)
                break

    if not rows:
        # Fallback: top 8 by PR-AUC
        rows = eval_df.nlargest(8, "pr_auc").to_dict("records")

    results = pd.DataFrame(rows)

    # Try to compute Bootstrap CI for models with saved scores
    ci_data = []
    for _, row in results.iterrows():
        name = row[model_col]
        pr_auc = row.get("pr_auc", 0)

        # Try to find matching score file
        score_files = {
            "attn": "scores_attn_base_test.npy",
            "deepsad": "scores_deepsad_maxnorm_test.npy",
            "early": "scores_early_fusion_test.npy",
            "usad": "scores_usad_base_test.npy",
            "temporal": "scores_temporal_test.npy",
        }

        ci_lower, ci_upper = None, None
        for key, fname in score_files.items():
            if key in name.lower():
                spath = os.path.join(SAVE_DIR, fname)
                ypath = os.path.join(SAVE_DIR, "y_test_v2.npy")
                if os.path.exists(spath) and os.path.exists(ypath):
                    scores = np.load(spath)
                    y_test = np.load(ypath)
                    if len(scores) == len(y_test):
                        mean, ci_lower, ci_upper = bootstrap_ci(y_test, scores, pr_auc_fn, n_bootstrap=500)
                break

        ci_data.append({
            "Model": name,
            "PR-AUC": f"{pr_auc:.3f}",
            "PR-AUC CI": f"[{ci_lower:.3f}, {ci_upper:.3f}]" if ci_lower is not None else "—",
            "ROC-AUC": f"{row.get('roc_auc', 0):.3f}",
            "F1 (oracle)": f"{row.get('f1_opt', 0):.3f}",
            "F1 (val)": f"{row.get('f1_val', 0):.3f}" if pd.notna(row.get('f1_val')) else "—",
            "Recall@FPR=1%": f"{row.get('rec_fpr1', 0):.3f}",
        })

    ci_df = pd.DataFrame(ci_data)
    print(ci_df.to_string(index=False))

    out_path = os.path.join(SAVE_DIR, "thesis_main_table.csv")
    ci_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


def generate_mttd_table():
    """Generate MTTD table per scenario."""
    print("\n=== MTTD (Mean Time To Detect) per Scenario ===\n")

    df, test_idx, y_test, scenarios = load_test_data()

    # Models to evaluate
    score_files = {
        "Attn-MFA": "scores_attn_base_test.npy",
        "DeepSAD": "scores_deepsad_maxnorm_test.npy",
        "Temporal Pred": "scores_temporal_test.npy",
    }

    all_mttd = []
    for model_name, fname in score_files.items():
        spath = os.path.join(SAVE_DIR, fname)
        ypath = os.path.join(SAVE_DIR, "y_test_v2.npy")

        if not os.path.exists(spath) or not os.path.exists(ypath):
            continue

        scores = np.load(spath)
        y_s = np.load(ypath)

        if len(scores) != len(test_idx):
            print(f"  {model_name}: score/index mismatch ({len(scores)} vs {len(test_idx)}), skipping")
            continue

        threshold = find_f1_threshold(y_s, scores)
        mttd = compute_mttd(df, scores, threshold, test_idx)

        for scenario, data in mttd.items():
            all_mttd.append({
                "Model": model_name,
                "Scenario": scenario,
                "MTTD (mean, min)": f"{data['mean_minutes']:.1f}",
                "MTTD (median, min)": f"{data['median_minutes']:.1f}",
                "Detected/Total": f"{data['n_runs_detected']}/{data['n_runs_total']}",
            })

    if all_mttd:
        mttd_df = pd.DataFrame(all_mttd)
        print(mttd_df.to_string(index=False))

        out_path = os.path.join(SAVE_DIR, "thesis_mttd_table.csv")
        mttd_df.to_csv(out_path, index=False)
        print(f"\nSaved: {out_path}")
    else:
        print("No MTTD data available")


def generate_fpday_table():
    """Generate FP/day table."""
    print("\n=== FP/day at F1-optimal Threshold ===\n")

    score_files = {
        "Attn-MFA (base)": ("scores_attn_base_test.npy", "y_test_v2.npy"),
        "DeepSAD": ("scores_deepsad_maxnorm_test.npy", "y_test_v2.npy"),
        "Early Fusion": ("scores_early_fusion_test.npy", "y_test_v2.npy"),
        "USAD": ("scores_usad_base_test.npy", "y_test_v2.npy"),
        "Temporal Pred": ("scores_temporal_test.npy", "y_test_temporal.npy"),
    }

    rows = []
    for name, (sfname, yfname) in score_files.items():
        spath = os.path.join(SAVE_DIR, sfname)
        ypath = os.path.join(SAVE_DIR, yfname)
        if not os.path.exists(spath) or not os.path.exists(ypath):
            continue

        scores = np.load(spath)
        y_test = np.load(ypath)
        if len(scores) != len(y_test):
            continue

        threshold = find_f1_threshold(y_test, scores)
        fp_day = compute_fp_per_day(y_test, scores, threshold)
        metrics = compute_metrics(y_test, scores, name)

        rows.append({
            "Model": name,
            "F1-opt Threshold": f"{threshold:.4f}",
            "FP/day": f"{fp_day:.1f}",
            "Precision": f"{metrics['p_opt']:.3f}",
            "Recall": f"{metrics['r_opt']:.3f}",
        })

    if rows:
        fpday_df = pd.DataFrame(rows)
        print(fpday_df.to_string(index=False))

        out_path = os.path.join(SAVE_DIR, "thesis_fpday_table.csv")
        fpday_df.to_csv(out_path, index=False)
        print(f"\nSaved: {out_path}")


def generate_sota_comparison_table():
    """Generate SOTA comparison table: baselines vs proposed methods."""
    print("\n=== SOTA Comparison Table ===\n")

    eval_path = os.path.join(SAVE_DIR, "evaluation_v3.csv")
    if not os.path.exists(eval_path):
        print("evaluation_v3.csv not found, skipping")
        return

    eval_df = pd.read_csv(eval_path)

    # Model grouping
    baselines = {
        "Early Fusion AE": "Vanilla AE",
        "USAD": "USAD",
        "AnomalyTransformer": "AnomalyTransformer",
        "DeepSAD (MAX-NORM)": "DeepSAD (MAX-NORM)",
        "DeepSAD (Weighted)": "DeepSAD (Weighted)",
    }
    proposed = {
        "Attention-MFA (SUM)": "Attention-MFA (SUM)",
        "Attention-MFA (MAX-NORM)": "Attention-MFA (MAX-NORM)",
        "Temporal Prediction": "Temporal Prediction",
        "Multi-Step Temporal (h=3)": "Multi-Step Temporal (h=3)",
        "TMFA": "TMFA",
    }

    # Hardcoded param counts (used if model_params.csv is absent)
    default_params = {
        "Early Fusion AE": 40555,
        "USAD": 17510,
        "AnomalyTransformer": 28427,
        "DeepSAD (MAX-NORM)": 34203,
        "DeepSAD (Weighted)": 34203,
        "Attention-MFA (SUM)": 34203,
        "Attention-MFA (MAX-NORM)": 34203,
        "Temporal Prediction": 43458,
        "Multi-Step Temporal (h=3)": 47267,
        "TMFA": 59634,
    }

    # Try loading param counts from CSV
    params_path = os.path.join(SAVE_DIR, "model_params.csv")
    if os.path.exists(params_path):
        params_df = pd.read_csv(params_path)
        param_map = dict(zip(params_df["model"], params_df["params"]))
    else:
        param_map = default_params

    rows = []
    for group_name, group_dict, type_label in [
        ("Baselines", baselines, "Baseline"),
        ("Proposed", proposed, "Proposed"),
    ]:
        for raw_name, display_name in group_dict.items():
            match = eval_df[eval_df["model"] == raw_name]
            if match.empty:
                continue
            row = match.iloc[0]
            params = param_map.get(raw_name, "—")
            rows.append({
                "Model": display_name,
                "Type": type_label,
                "PR-AUC": row.get("pr_auc", 0),
                "F1(oracle)": row.get("f1_opt", 0),
                "F1(val)": row.get("f1_val", 0),
                "R@FPR1%": row.get("rec_fpr1", 0),
                "Params": params,
                "_raw_name": raw_name,
            })

    if not rows:
        print("No matching models found in evaluation_v3.csv")
        return

    df = pd.DataFrame(rows)

    # Identify best values per numeric column
    metric_cols = ["PR-AUC", "F1(oracle)", "F1(val)", "R@FPR1%"]
    best = {col: df[col].max() for col in metric_cols}

    # Markdown output
    md_lines = []
    md_lines.append("| Model | Type | PR-AUC | F1(oracle) | F1(val) | R@FPR1% | Params |")
    md_lines.append("|-------|------|--------|------------|---------|---------|--------|")

    prev_type = None
    for _, r in df.iterrows():
        if prev_type == "Baseline" and r["Type"] == "Proposed":
            md_lines.append("|-------|------|--------|------------|---------|---------|--------|")
        cells = [r["Model"], r["Type"]]
        for col in metric_cols:
            val = f"{r[col]:.3f}"
            if abs(r[col] - best[col]) < 1e-6:
                val = f"**{val}**"
            cells.append(val)
        params_str = f"{r['Params']:,}" if isinstance(r["Params"], (int, float)) else str(r["Params"])
        cells.append(params_str)
        md_lines.append("| " + " | ".join(cells) + " |")
        prev_type = r["Type"]

    md_text = "\n".join(md_lines)
    print(md_text)

    # LaTeX output
    latex_lines = []
    latex_lines.append(r"\begin{table}[htbp]")
    latex_lines.append(r"\centering")
    latex_lines.append(r"\caption{Comparison of baseline and proposed anomaly detection methods}")
    latex_lines.append(r"\label{tab:sota_comparison}")
    latex_lines.append(r"\begin{tabular}{llccccr}")
    latex_lines.append(r"\toprule")
    latex_lines.append(r"Model & Type & PR-AUC & F1(oracle) & F1(val) & R@FPR1\% & Params \\")
    latex_lines.append(r"\midrule")

    prev_type = None
    for _, r in df.iterrows():
        if prev_type == "Baseline" and r["Type"] == "Proposed":
            latex_lines.append(r"\midrule")
        cells = [r["Model"].replace("_", r"\_"), r["Type"]]
        for col in metric_cols:
            val = f"{r[col]:.3f}"
            if abs(r[col] - best[col]) < 1e-6:
                val = r"\textbf{" + val + "}"
            cells.append(val)
        params_str = f"{r['Params']:,}" if isinstance(r["Params"], (int, float)) else str(r["Params"])
        cells.append(params_str)
        latex_lines.append(" & ".join(cells) + r" \\")
        prev_type = r["Type"]

    latex_lines.append(r"\bottomrule")
    latex_lines.append(r"\end{tabular}")
    latex_lines.append(r"\end{table}")

    latex_text = "\n".join(latex_lines)

    # Save outputs
    md_path = os.path.join(SAVE_DIR, "thesis_sota_comparison.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"\nSaved Markdown: {md_path}")

    latex_path = os.path.join(SAVE_DIR, "thesis_sota_comparison.tex")
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex_text)
    print(f"Saved LaTeX: {latex_path}")

    # Also save CSV for downstream use (e.g., scatter plot)
    csv_path = os.path.join(SAVE_DIR, "thesis_sota_comparison.csv")
    df.drop(columns=["_raw_name"]).to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("Generating thesis tables")
    print("=" * 60)

    generate_main_table()
    generate_mttd_table()
    generate_fpday_table()
    generate_sota_comparison_table()

    print("\nDone!")
