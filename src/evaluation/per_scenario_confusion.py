"""
per_scenario_confusion.py — Per-scenario confusion matrices
===================================================================

Generates per-scenario (per attack type) confusion matrices for any
combination of trained models. Produces:
  - CSV with TP/FP/FN/recall per scenario per model
  - Heatmap visualization (scenarios x models)
  - Individual confusion matrix grids

Usage:
  # All available models (default)
  python models/per_scenario_confusion.py

  # Specific models
  python models/per_scenario_confusion.py --models "Temporal Prediction" "Attention-MFA" "USAD"

  # List available models
  python models/per_scenario_confusion.py --list
"""
from __future__ import annotations

import argparse
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import ALL_FEATURES, SAVE_DIR, PLOT_DIR, PROJECT_ROOT

os.makedirs(PLOT_DIR, exist_ok=True)

SEED = 42
DPI = 150

# Mapping: display name -> score file, split type
# split_type: "v2" = standard test (25321), "temporal" = temporal test (25282)
MODEL_REGISTRY = {
    "Temporal Prediction": ("scores_temporal_test.npy", "temporal"),
    "Attention-MFA": ("scores_attn_base_test.npy", "v2"),
    "DeepSAD (MAX-NORM)": ("scores_deepsad_maxnorm_test.npy", "v2"),
    "USAD": ("scores_usad_base_test.npy", "v2"),
    "Early Fusion": ("scores_early_fusion_test.npy", "v2"),
    "Wide MAX-NORM": ("scores_wide_maxnorm_test.npy", "v2"),
    "Attention-MFA (ext)": ("scores_attn_ext_test.npy", "v2"),
    "TMFA": ("scores_tmfa_test.npy", "v2"),
}

SCENARIO_LABELS = {
    "s1_cryptominer": "s1: Cryptominer (T1496)",
    "s2_secrets_enum": "s2: Secrets Enum (T1552)",
    "s3_privileged_pod": "s3: Privileged Pod (T1611)",
    "s4_network_scan": "s4: Network Scan (T1046)",
    "s5_exec_storm": "s5: Exec Storm (T1609)",
    "s6_lateral_move": "s6: Lateral Move (T1210)",
    "s7_oom_control": "s7: OOM Control",
    "s8_http_error_storm": "s8: HTTP Errors (T1190)",
    "s9_rbac_escalation": "s9: RBAC Escalation (T1098)",
    "s10_exfiltration": "s10: Exfiltration (T1041)",
    "s11_brute_force": "s11: Brute Force (T1110)",
    "s12_sql_injection": "s12: SQL Injection (T1190)",
    "s13_cronjob_persistence": "s13: CronJob Persist. (T1053.007)",
    "s14_masquerading": "s14: Masquerading (T1036)",
    "s15_resource_discovery": "s15: Resource Discovery (T1613)",
}


def _load_test_split():
    """Reconstruct v2 and temporal test splits with scenario labels."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    y = df["label"].values.astype(int)
    scenarios = df["scenario"].values if "scenario" in df.columns else np.full(len(df), "")

    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)
    test_normal_idx = normal_idx[n_train + n_val:]

    # ALL attacks go to test (unsupervised mode: attack_in_train=False)
    test_idx_v2 = np.concatenate([test_normal_idx, attack_idx])

    y_v2 = y[test_idx_v2]
    sc_v2 = scenarios[test_idx_v2]

    # Temporal split — reconstruct by building the same SequenceAnomalyDataset
    y_temporal = np.load(os.path.join(SAVE_DIR, "y_test_temporal.npy"))
    sc_temporal = _build_temporal_scenarios(df, y, scenarios, test_idx_v2)

    return {
        "v2": {"y": y_v2, "scenarios": sc_v2},
        "temporal": {"y": y_temporal, "scenarios": sc_temporal},
    }


def _build_temporal_scenarios(df, y, scenarios, test_idx):
    """Reconstruct scenario labels for temporal test split.

    SequenceAnomalyDataset creates (x[t], x[t+1]) pairs within namespaces.
    A pair is labelled 1 if EITHER window is attack.
    We assign the scenario of the attack window(s) in the pair.
    """

    X_test = df[ALL_FEATURES].values[test_idx].astype(np.float32)
    y_test = y[test_idx]
    namespaces = df["entity_namespace"].values[test_idx]
    sc_test = scenarios[test_idx]

    # Reproduce the sort and pairing logic from SequenceAnomalyDataset
    indices = np.arange(len(X_test))
    ns_keys = np.array([str(ns) for ns in namespaces])
    sort_order = np.lexsort((indices, ns_keys))

    y_sorted = y_test[sort_order]
    sc_sorted = sc_test[sort_order]
    ns_sorted = ns_keys[sort_order]

    pair_labels = []
    pair_scenarios = []

    for i in range(len(y_sorted) - 1):
        if ns_sorted[i] == ns_sorted[i + 1]:
            label = int(y_sorted[i] == 1 or y_sorted[i + 1] == 1)
            pair_labels.append(label)
            # Assign scenario: prefer the attack window's scenario
            if sc_sorted[i] and sc_sorted[i] != "":
                pair_scenarios.append(sc_sorted[i])
            elif sc_sorted[i + 1] and sc_sorted[i + 1] != "":
                pair_scenarios.append(sc_sorted[i + 1])
            else:
                pair_scenarios.append("")

    pair_labels = np.array(pair_labels)
    pair_scenarios = np.array(pair_scenarios)

    # Verify alignment with saved labels
    y_saved = np.load(os.path.join(SAVE_DIR, "y_test_temporal.npy"))
    if len(pair_labels) == len(y_saved) and np.array_equal(pair_labels, y_saved):
        return pair_scenarios
    else:
        # Fallback: mismatch (different scaler state), use empty
        print(f"  Warning: temporal scenario reconstruction mismatch "
              f"(got {len(pair_labels)}, expected {len(y_saved)}). "
              f"Skipping temporal per-scenario.")
        return np.array([""] * len(y_saved))


def _find_threshold(y, scores):
    """Find F1-optimal threshold."""
    p, r, thr = precision_recall_curve(y, scores)
    f1 = 2 * p * r / (p + r + 1e-10)
    idx = np.argmax(f1)
    return float(thr[idx]) if idx < len(thr) else float(thr[-1])


def _compute_per_scenario(y, scores, scenarios, threshold):
    """Compute per-scenario TP, FN, total, recall."""
    preds = (scores >= threshold).astype(int)
    unique_scenarios = sorted(set(s for s in scenarios if s != ""))

    results = []
    for sc in unique_scenarios:
        mask = scenarios == sc
        n_total = int(mask.sum())
        if n_total == 0:
            continue
        tp = int(((preds[mask] == 1) & (y[mask] == 1)).sum())
        fn = int(((preds[mask] == 0) & (y[mask] == 1)).sum())
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        results.append({
            "scenario": sc,
            "n_total": n_total,
            "n_attacks": int(y[mask].sum()),
            "TP": tp,
            "FN": fn,
            "recall": recall,
        })

    # Global FP count (normal windows misclassified)
    normal_mask = y == 0
    fp_total = int(preds[normal_mask].sum())
    tn_total = int((1 - preds[normal_mask]).sum())

    return results, fp_total, tn_total


def run_analysis(model_names: list[str] | None = None):
    """Run per-scenario confusion matrix analysis."""
    splits = _load_test_split()

    # Discover available models
    available = {}
    for name, (fname, split_type) in MODEL_REGISTRY.items():
        path = os.path.join(SAVE_DIR, fname)
        if os.path.exists(path):
            scores = np.load(path)
            split = splits[split_type]
            if len(scores) == len(split["y"]):
                available[name] = {
                    "scores": scores,
                    "y": split["y"],
                    "scenarios": split["scenarios"],
                    "split": split_type,
                }

    if model_names:
        selected = {k: v for k, v in available.items() if k in model_names}
        missing = [m for m in model_names if m not in available]
        if missing:
            print(f"  Warning: models not found: {missing}")
    else:
        selected = available

    if not selected:
        print("No models found!")
        return

    print(f"\nAnalyzing {len(selected)} models:")
    for name in selected:
        n_attacks = int(selected[name]["y"].sum())
        print(f"  {name} (split={selected[name]['split']}, attacks={n_attacks})")

    # Compute per-scenario results for each model
    all_rows = []
    model_results = {}

    for model_name, data in selected.items():
        thr = _find_threshold(data["y"], data["scores"])
        per_sc, fp_total, tn_total = _compute_per_scenario(
            data["y"], data["scores"], data["scenarios"], thr
        )
        model_results[model_name] = {
            "per_scenario": per_sc,
            "threshold": thr,
            "fp_total": fp_total,
            "tn_total": tn_total,
        }

        for row in per_sc:
            all_rows.append({
                "model": model_name,
                "scenario": row["scenario"],
                "scenario_label": SCENARIO_LABELS.get(row["scenario"], row["scenario"]),
                "n_attacks": row["n_attacks"],
                "TP": row["TP"],
                "FN": row["FN"],
                "recall": row["recall"],
                "threshold": thr,
            })

        # Global summary row
        total_tp = sum(r["TP"] for r in per_sc)
        total_fn = sum(r["FN"] for r in per_sc)
        total_attacks = sum(r["n_attacks"] for r in per_sc)
        all_rows.append({
            "model": model_name,
            "scenario": "TOTAL",
            "scenario_label": "TOTAL",
            "n_attacks": total_attacks,
            "TP": total_tp,
            "FN": total_fn,
            "recall": total_tp / total_attacks if total_attacks > 0 else 0,
            "threshold": thr,
            "FP": fp_total,
            "TN": tn_total,
        })

    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(SAVE_DIR, "per_scenario_confusion.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # Print table
    scenarios_order = sorted(set(r["scenario"] for r in all_rows if r["scenario"] != "TOTAL"))
    model_names_ordered = list(selected.keys())

    print(f"\n  {'Scenario':30s}", end="")
    for m in model_names_ordered:
        print(f" | {m:>20s}", end="")
    print("\n  " + "-" * (30 + 23 * len(model_names_ordered)))

    for sc in scenarios_order:
        label = SCENARIO_LABELS.get(sc, sc)
        print(f"  {label:30s}", end="")
        for m in model_names_ordered:
            row = df[(df["model"] == m) & (df["scenario"] == sc)]
            if len(row) == 0:
                print(f" | {'N/A':>20s}", end="")
            else:
                r = row.iloc[0]
                print(f" | {r['TP']:>2d}/{r['n_attacks']:>2d} (R={r['recall']:.0%})", end="")
                # Pad to 20 chars
                s = f"{r['TP']:>2d}/{r['n_attacks']:>2d} (R={r['recall']:.0%})"
                pad = 20 - len(s)
                if pad > 0:
                    print(" " * pad, end="")
        print()

    # TOTAL row
    print(f"  {'TOTAL':30s}", end="")
    for m in model_names_ordered:
        row = df[(df["model"] == m) & (df["scenario"] == "TOTAL")]
        if len(row) == 0:
            print(f" | {'N/A':>20s}", end="")
        else:
            r = row.iloc[0]
            s = f"{r['TP']:>2d}/{r['n_attacks']:>2d} (R={r['recall']:.0%})"
            print(f" | {s:>20s}", end="")
        print()

    # FP row
    print(f"  {'FP (normal windows)':30s}", end="")
    for m in model_names_ordered:
        res = model_results[m]
        fp = res["fp_total"]
        print(f" | {fp:>20d}", end="")
    print()

    # =========================================================================
    # Visualization 1: Recall heatmap (scenarios x models)
    # =========================================================================
    _plot_recall_heatmap(df, scenarios_order, model_names_ordered)

    # =========================================================================
    # Visualization 2: Per-model confusion matrix grids
    # =========================================================================
    _plot_confusion_grids(df, model_results, scenarios_order, model_names_ordered)

    return df


def _plot_recall_heatmap(df, scenarios_order, model_names):
    """Heatmap: rows=scenarios, cols=models, values=recall."""
    n_sc = len(scenarios_order)
    n_mod = len(model_names)

    recall_matrix = np.zeros((n_sc, n_mod))
    tp_matrix = np.zeros((n_sc, n_mod), dtype=int)
    total_matrix = np.zeros((n_sc, n_mod), dtype=int)

    for j, m in enumerate(model_names):
        for i, sc in enumerate(scenarios_order):
            row = df[(df["model"] == m) & (df["scenario"] == sc)]
            if len(row) > 0:
                recall_matrix[i, j] = row.iloc[0]["recall"]
                tp_matrix[i, j] = int(row.iloc[0]["TP"])
                total_matrix[i, j] = int(row.iloc[0]["n_attacks"])

    fig, ax = plt.subplots(figsize=(max(10, 2.5 * n_mod), max(6, 0.6 * n_sc)))

    cmap = LinearSegmentedColormap.from_list("rg", ["#EF4444", "#FCD34D", "#10B981"])
    im = ax.imshow(recall_matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # Annotate cells
    for i in range(n_sc):
        for j in range(n_mod):
            r = recall_matrix[i, j]
            tp = tp_matrix[i, j]
            tot = total_matrix[i, j]
            text_color = "white" if r < 0.4 or r > 0.85 else "black"
            ax.text(j, i, f"{tp}/{tot}\n{r:.0%}",
                    ha="center", va="center", fontsize=9, fontweight="bold",
                    color=text_color)

    y_labels = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios_order]
    ax.set_xticks(range(n_mod))
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(n_sc))
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.set_title("Per-Scenario Recall by Model", fontsize=14, fontweight="bold", pad=15)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Recall", fontsize=11)

    plt.tight_layout()
    out = os.path.join(PLOT_DIR, "per_scenario_confusion_heatmap.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def _plot_confusion_grids(df, model_results, scenarios_order, model_names):
    """Per-model grid of mini confusion matrices (2x2 per scenario)."""
    for model_name in model_names:
        res = model_results[model_name]
        per_sc = res["per_scenario"]
        fp_total = res["fp_total"]
        tn_total = res["tn_total"]

        sc_data = {r["scenario"]: r for r in per_sc}
        n_sc = len(scenarios_order)
        if n_sc == 0:
            return
        ncols = min(5, n_sc)
        nrows = (n_sc + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes[np.newaxis, :]
        elif ncols == 1:
            axes = axes[:, np.newaxis]

        for idx, sc in enumerate(scenarios_order):
            r = idx // ncols
            c = idx % ncols
            ax = axes[r, c]

            data = sc_data.get(sc)
            if data is None:
                ax.set_visible(False)
                continue

            tp = data["TP"]
            fn = data["FN"]
            n_att = data["n_attacks"]

            # Mini 2x2: [[TP, FN], [FP_share, TN_share]]
            # FP/TN are global, so we show only per-scenario attack results
            cm = np.array([[tp, fn]])
            colors = np.array([["#10B981" if tp > 0 else "#F3F4F6",
                                "#EF4444" if fn > 0 else "#F3F4F6"]])

            for ci in range(2):
                color = colors[0, ci]
                ax.add_patch(plt.Rectangle((ci, 0), 1, 1, fill=True,
                                           facecolor=color, alpha=0.3, edgecolor="gray"))
                val = cm[0, ci]
                ax.text(ci + 0.5, 0.5, str(val), ha="center", va="center",
                        fontsize=16, fontweight="bold",
                        color="#065F46" if ci == 0 else "#991B1B")

            ax.set_xlim(0, 2)
            ax.set_ylim(0, 1)
            ax.set_xticks([0.5, 1.5])
            ax.set_xticklabels(["TP", "FN"], fontsize=10)
            ax.set_yticks([])

            label = SCENARIO_LABELS.get(sc, sc)
            recall = data["recall"]
            ax.set_title(f"{label}\nRecall={recall:.0%} ({tp}/{n_att})",
                         fontsize=9, fontweight="bold")

        # Hide unused subplots
        for idx in range(len(scenarios_order), nrows * ncols):
            r = idx // ncols
            c = idx % ncols
            axes[r, c].set_visible(False)

        fig.suptitle(f"{model_name} -- Per-Scenario Detection\n"
                     f"(FP={fp_total}, TN={tn_total}, thr={res['threshold']:.4f})",
                     fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()

        safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        out = os.path.join(PLOT_DIR, f"confusion_{safe_name}.png")
        fig.savefig(out, dpi=DPI, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out}")


def list_models():
    """Print available models."""
    print("\nAvailable models:")
    for name, (fname, split_type) in MODEL_REGISTRY.items():
        path = os.path.join(SAVE_DIR, fname)
        exists = os.path.exists(path)
        status = "OK" if exists else "MISSING"
        print(f"  [{status:7s}] {name:30s} -> {fname} ({split_type})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Per-scenario confusion matrices")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Model names to analyze (default: all available)")
    parser.add_argument("--list", action="store_true",
                        help="List available models and exit")
    args = parser.parse_args()

    if args.list:
        list_models()
    else:
        print("=" * 60)
        print("PER-SCENARIO CONFUSION MATRIX ANALYSIS")
        print("=" * 60)
        run_analysis(args.models)
