"""
falco_baseline.py — Falco Standalone Detector Baseline
=============================================================

Evaluates Falco as a standalone binary anomaly detector for comparison
with ML-based approaches. Required by thesis ablation study.

Detection rule: window is anomalous if feat_falco_alerts > 0.

This is intentionally trivial — demonstrates the gap between rule-based
detection (Falco) and multimodal ML fusion approaches.

Metrics computed:
  - PR-AUC, ROC-AUC
  - Per-scenario recall
  - Precision, Recall, F1 at threshold=0.5
  - MTTD (Mean Time To Detect)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class FalcoDetector:
    """
    Rule-based detector: anomaly if any Falco alert fired in the window.

    Can also use feat_falco_critical for high-severity-only detection.
    """

    def __init__(self, use_critical_only: bool = False):
        self.use_critical_only = use_critical_only
        self.feature_name = (
            "feat_falco_critical" if use_critical_only else "feat_falco_alerts"
        )

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Return continuous scores (just the raw Falco count)."""
        if self.feature_name not in df.columns:
            raise ValueError(f"Column '{self.feature_name}' not found in dataframe")
        return df[self.feature_name].values.astype(np.float64)

    def predict_binary(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions (1 if Falco alerts > threshold)."""
        return (self.predict_scores(df) > threshold).astype(int)


def evaluate_falco(
    df: pd.DataFrame,
    label_col: str = "label",
    scenario_col: str = "scenario",
    window_col: str = "window_start",
    use_critical_only: bool = False,
) -> dict:
    """
    Full evaluation of Falco as standalone detector.

    Args:
        df: DataFrame with feat_falco_alerts, label, scenario columns
        label_col: name of binary label column
        scenario_col: name of scenario column
        window_col: name of window_start column
        use_critical_only: use only critical-severity Falco alerts

    Returns:
        dict with all evaluation metrics
    """
    detector = FalcoDetector(use_critical_only=use_critical_only)
    y_true = df[label_col].values
    scores = detector.predict_scores(df)
    y_pred = (scores > 0).astype(int)

    results = {
        "detector": f"Falco ({'critical' if use_critical_only else 'all'})",
        "feature": detector.feature_name,
    }

    # PR-AUC and ROC-AUC
    if y_true.sum() > 0 and y_true.sum() < len(y_true):
        results["pr_auc"] = float(average_precision_score(y_true, scores))
        results["roc_auc"] = float(roc_auc_score(y_true, scores))
    else:
        results["pr_auc"] = 0.0
        results["roc_auc"] = 0.0

    # Binary metrics at threshold=0
    results["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    results["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    results["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

    # Per-scenario recall
    attack_mask = y_true == 1
    if attack_mask.any() and scenario_col in df.columns:
        scenarios = df.loc[attack_mask, scenario_col].unique()
        per_scenario = {}
        for scen in sorted(scenarios):
            if not scen:
                continue
            scen_mask = (df[scenario_col] == scen) & attack_mask
            scen_total = scen_mask.sum()
            scen_detected = (y_pred[scen_mask.values] == 1).sum()
            per_scenario[scen] = {
                "recall": float(scen_detected / max(scen_total, 1)),
                "detected": int(scen_detected),
                "total": int(scen_total),
            }
        results["per_scenario"] = per_scenario

    # MTTD
    if attack_mask.any() and window_col in df.columns:
        mttd_values = []
        attack_df = df[attack_mask].copy()
        for scen in attack_df[scenario_col].unique():
            if not scen:
                continue
            scen_df = attack_df[attack_df[scenario_col] == scen].sort_values(window_col)
            first_attack = scen_df[window_col].iloc[0]
            detected = scen_df[scores[attack_mask][attack_df[scenario_col] == scen] > 0]
            if len(detected) > 0:
                first_detect = detected[window_col].iloc[0]
                delay_sec = (first_detect - first_attack).total_seconds()
                mttd_values.append(max(0, delay_sec))
        if mttd_values:
            results["mttd_mean_sec"] = float(np.mean(mttd_values))
            results["mttd_median_sec"] = float(np.median(mttd_values))

    # Coverage summary
    results["n_total"] = int(len(y_true))
    results["n_attack"] = int(y_true.sum())
    results["n_falco_triggered"] = int((scores > 0).sum())
    results["n_true_positive"] = int((y_pred & y_true).sum())
    results["n_false_positive"] = int((y_pred & ~y_true.astype(bool)).sum())

    return results


def print_falco_report(results: dict) -> None:
    """Pretty-print Falco evaluation results."""
    print(f"\n{'='*60}")
    print(f"  {results['detector']} — Standalone Evaluation")
    print(f"{'='*60}")
    print(f"  Feature:    {results['feature']}")
    print(f"  Samples:    {results['n_total']} (attack: {results['n_attack']})")
    print(f"  Triggered:  {results['n_falco_triggered']} windows")
    print(f"  TP: {results['n_true_positive']}  FP: {results['n_false_positive']}")
    print(f"\n  PR-AUC:     {results.get('pr_auc', 0):.4f}")
    print(f"  ROC-AUC:    {results.get('roc_auc', 0):.4f}")
    print(f"  Precision:  {results['precision']:.4f}")
    print(f"  Recall:     {results['recall']:.4f}")
    print(f"  F1:         {results['f1']:.4f}")

    if "mttd_mean_sec" in results:
        print(f"\n  MTTD mean:   {results['mttd_mean_sec']:.0f}s")
        print(f"  MTTD median: {results['mttd_median_sec']:.0f}s")

    if "per_scenario" in results:
        print("\n  Per-scenario recall:")
        for scen, info in results["per_scenario"].items():
            bar = "#" * int(info["recall"] * 20)
            print(f"    {scen:<20} {info['recall']:.2f}  "
                  f"({info['detected']}/{info['total']})  {bar}")


if __name__ == "__main__":
    # Quick test with synthetic data
    np.random.seed(42)
    N = 1000
    df = pd.DataFrame({
        "feat_falco_alerts": np.random.poisson(0.02, N),
        "feat_falco_critical": np.random.poisson(0.005, N),
        "label": np.zeros(N, dtype=int),
        "scenario": [""] * N,
        "window_start": pd.date_range("2026-03-10", periods=N, freq="1min"),
    })
    # Inject attack windows
    df.loc[500:520, "label"] = 1
    df.loc[500:520, "scenario"] = "s5_exec_storm"
    df.loc[500:510, "feat_falco_alerts"] = 3  # Falco catches some

    results = evaluate_falco(df)
    print_falco_report(results)
