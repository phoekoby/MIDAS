"""
scripts/update_readme.py -- Auto-update README tables from evaluation CSVs
==========================================================================

Reads CSV files from models/saved/ and replaces tables in README.md between
<!-- AUTO:section_name --> markers. Idempotent: running twice gives the same
result.

Supported sections:
  - key_results     : Main model comparison (PR-AUC, F1, CI, Params)
  - temporal_voting : Temporal voting post-processing results

Usage:
    python scripts/update_readme.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED = PROJECT_ROOT / "models" / "saved"
README = PROJECT_ROOT / "README.md"

# ---------------------------------------------------------------------------
# Model display names and ordering for the Key Results table
# ---------------------------------------------------------------------------
MODEL_ORDER = [
    "Temporal Prediction",
    "DeepSAD composite",
    "Early Fusion",
    "TMFA-LSTM",
    "Attention-MFA",
    "USAD",
    "DeepSAD Weighted",
    "AnomalyTransformer",
    "OCSVM",
    "Isolation Forest",
    "Falco (rules)",
]

# Map CSV model names -> display names
NAME_MAP = {
    "Temporal Prediction (MAX-NORM)": "Temporal Prediction",
    "TemporalPrediction (MAX-NORM)": "Temporal Prediction",
    "Attention-MFA (base, MAX-NORM)": "Attention-MFA",
    "Attention-MFA (base, sum)": "Attention-MFA (sum)",
    "Attention-MFA": "Attention-MFA",
    "DeepSAD-Mahal (a=0.7)": "DeepSAD composite",
    "DeepSAD composite (a=0.7)": "DeepSAD composite",
    "Early Fusion": "Early Fusion",
    "EarlyFusion (MAX-NORM)": "Early Fusion",
    "USAD (MAX-NORM)": "USAD",
    "USAD": "USAD",
    "USAD (base)": "USAD",
    "DeepSAD (MAX-NORM)": "DeepSAD Weighted",
    "AnomalyTransformer": "AnomalyTransformer",
    "TMFA-LSTM": "TMFA-LSTM",
    "TMFA-LSTM (MAX-NORM)": "TMFA-LSTM",
    "OCSVM (base)": "OCSVM",
    "IsolationForest (base)": "Isolation Forest",
    "Falco (binary)": "Falco (rules)",
}

# Known parameter counts per model
PARAM_MAP = {
    "Temporal Prediction": 43_458,
    "DeepSAD composite": 34_203,
    "Early Fusion": 40_555,
    "TMFA-LSTM": 43_121,
    "Attention-MFA": 34_203,
    "USAD": 17_510,
    "DeepSAD Weighted": 34_203,
    "AnomalyTransformer": 141_075,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fmt(v, digits: int = 3) -> str:
    """Format a numeric value to fixed decimal places, or '--' if missing."""
    if pd.isna(v) or v is None:
        return "--"
    return f"{v:.{digits}f}"


def replace_auto_section(readme_text: str, section_name: str, new_content: str) -> str:
    """Replace content between <!-- AUTO:name --> and <!-- /AUTO:name --> markers.

    Returns the updated text. Prints a warning if the marker is not found.
    """
    pattern = rf"(<!-- AUTO:{section_name} -->\n).*?(\n<!-- /AUTO:{section_name} -->)"
    result, count = re.subn(pattern, rf"\1{new_content}\2", readme_text, flags=re.DOTALL)
    if count == 0:
        print(f"  WARNING: marker <!-- AUTO:{section_name} --> not found in README.md")
    else:
        print(f"  Updated: {section_name} ({count} replacement)")
    return result


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------
def build_key_results_table() -> str:
    """Build the Key Results markdown table from evaluation_summary_v3.csv
    and bootstrap_ci.csv.

    Returns empty string if the main CSV is missing.
    """
    eval_csv = SAVED / "evaluation_summary_v3.csv"
    ci_csv = SAVED / "bootstrap_ci.csv"

    if not eval_csv.exists():
        print(f"  WARNING: {eval_csv.name} not found, skipping key_results table")
        return ""

    df_eval = pd.read_csv(eval_csv)
    df_eval["display_name"] = df_eval["model"].map(NAME_MAP).fillna(df_eval["model"])

    # Load bootstrap confidence intervals (optional)
    ci_map: dict[str, str] = {}
    if ci_csv.exists():
        df_ci = pd.read_csv(ci_csv)
        df_ci["display_name"] = df_ci["model"].map(NAME_MAP).fillna(df_ci["model"])
        for _, row in df_ci.iterrows():
            ci_map[row["display_name"]] = (
                f"[{row['pr_auc_ci_lo']:.3f}, {row['pr_auc_ci_hi']:.3f}]"
            )

    # Deduplicate: keep best PR-AUC per display name
    best = df_eval.sort_values("pr_auc", ascending=False).drop_duplicates("display_name")

    has_f1_val = "f1_val" in best.columns

    if has_f1_val:
        lines = [
            "| Model | PR-AUC | 95% CI | F1 (oracle) | F1 (val) | Recall@FPR=1% | Params |",
            "|-------|--------|--------|-------------|----------|---------------|--------|",
        ]
    else:
        lines = [
            "| Model | PR-AUC | 95% CI | F1 | Recall@FPR=1% | Params |",
            "|-------|--------|--------|----|---------------|--------|",
        ]

    for name in MODEL_ORDER:
        row = best[best["display_name"] == name]
        if row.empty:
            continue
        r = row.iloc[0]
        ci = ci_map.get(name, "--")
        params = PARAM_MAP.get(name)
        params_str = f"{params:,}" if params is not None else "--"

        # Bold the best model (Temporal Prediction) for emphasis
        bold = "**" if name == "Temporal Prediction" else ""
        if has_f1_val:
            f1_val_str = fmt(r.get('f1_val', None))
            lines.append(
                f"| {bold}{name}{bold} "
                f"| {bold}{fmt(r['pr_auc'])}{bold} "
                f"| {ci} "
                f"| {bold}{fmt(r['f1_opt'])}{bold} "
                f"| {bold}{f1_val_str}{bold} "
                f"| {bold}{fmt(r.get('rec_fpr1', None))}{bold} "
                f"| {params_str} |"
            )
        else:
            lines.append(
                f"| {bold}{name}{bold} "
                f"| {bold}{fmt(r['pr_auc'])}{bold} "
                f"| {ci} "
                f"| {bold}{fmt(r['f1_opt'])}{bold} "
                f"| {bold}{fmt(r.get('rec_fpr1', None))}{bold} "
                f"| {params_str} |"
            )

    return "\n".join(lines)


def build_temporal_voting_table() -> str:
    """Build Temporal Voting table from temporal_voting.csv.

    Shows baseline F1 vs smooth(w=5) F1 and the improvement for each model.
    Returns empty string if the CSV is missing.
    """
    csv_path = SAVED / "temporal_voting.csv"
    if not csv_path.exists():
        print(f"  WARNING: {csv_path.name} not found, skipping temporal_voting table")
        return ""

    df = pd.read_csv(csv_path)
    df["display_name"] = df["model"].map(NAME_MAP).fillna(df["model"])

    lines = [
        "| Model | Baseline F1 | Smooth(w=5) F1 | Improvement |",
        "|-------|-------------|----------------|-------------|",
    ]

    for model_name in ["Temporal Prediction", "Attention-MFA", "Early Fusion", "USAD"]:
        baseline = df[
            (df["display_name"] == model_name)
            & (df["strategy"] == "Baseline (no voting)")
        ]
        smooth5 = df[
            (df["display_name"] == model_name)
            & (df["window"] == 5)
            & (df["strategy"].str.contains("Smooth", na=False))
        ]

        if baseline.empty or smooth5.empty:
            continue

        f1_base = baseline.iloc[0]["F1"]
        f1_smooth = smooth5.iloc[0]["F1"]
        improvement = f1_smooth - f1_base

        lines.append(
            f"| {model_name} "
            f"| {fmt(f1_base)} "
            f"| **{fmt(f1_smooth)}** "
            f"| +{fmt(improvement)} |"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Marker injection (first-run safety)
# ---------------------------------------------------------------------------
def ensure_markers(readme_text: str) -> str:
    """If AUTO markers are missing, inject them around existing tables.

    This handles the first run where README.md doesn't yet have markers.
    On subsequent runs this is a no-op because markers already exist.
    """
    if "<!-- AUTO:key_results -->" not in readme_text:
        print("  Adding <!-- AUTO:key_results --> markers (first run)...")
        # Try new header format first, then legacy
        header_new = "| Model | PR-AUC | 95% CI | F1 (oracle) | F1 (val) | Recall@FPR=1% | Params |"
        header_old = "| Model | PR-AUC | 95% CI | F1 | Recall@FPR=1% | Params |"
        target_header = header_new if header_new in readme_text else header_old
        readme_text = readme_text.replace(
            target_header,
            "<!-- AUTO:key_results -->\n" + target_header,
            1,
        )
        readme_text = readme_text.replace(
            "\n\n### Temporal Voting",
            "\n<!-- /AUTO:key_results -->\n\n### Temporal Voting",
            1,
        )

    if "<!-- AUTO:temporal_voting -->" not in readme_text:
        print("  Adding <!-- AUTO:temporal_voting --> markers (first run)...")
        readme_text = readme_text.replace(
            "| Model | Baseline F1 | Smooth(w=5) F1 | Improvement |",
            "<!-- AUTO:temporal_voting -->\n"
            "| Model | Baseline F1 | Smooth(w=5) F1 | Improvement |",
            1,
        )
        readme_text = readme_text.replace(
            "\n\n### Statistical Significance",
            "\n<!-- /AUTO:temporal_voting -->\n\n### Statistical Significance",
            1,
        )

    return readme_text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    print("update_readme.py -- Updating README.md from evaluation CSVs\n")

    if not README.exists():
        print(f"  ERROR: {README} not found")
        return 1

    readme_text = README.read_text(encoding="utf-8")

    # Ensure markers exist (idempotent)
    readme_text = ensure_markers(readme_text)

    # Build tables from CSVs
    sections_updated = 0

    key_results = build_key_results_table()
    if key_results:
        readme_text = replace_auto_section(readme_text, "key_results", key_results)
        sections_updated += 1

    voting_table = build_temporal_voting_table()
    if voting_table:
        readme_text = replace_auto_section(readme_text, "temporal_voting", voting_table)
        sections_updated += 1

    # Write back
    README.write_text(readme_text, encoding="utf-8")

    if sections_updated > 0:
        print(f"\nREADME.md updated ({sections_updated} section(s)).")
    else:
        print("\nNo sections updated (CSV files may be missing).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
