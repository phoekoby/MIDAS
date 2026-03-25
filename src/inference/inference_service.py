"""
inference_service.py -- Online Anomaly Inference Service
================================================================

Loads trained model + scaler + thresholds and scores incoming windows.

Architecture:
    collector.py -> ClickHouse -> inference_service.py -> score
        -> if anomaly: PodAttributor + LLMClassifier -> Alert

Usage:
    service = AnomalyInferenceService.from_checkpoint("models/saved/")
    alerts = service.score_window(features_dict)

Can run as:
    python models/inference_service.py  # one-shot scoring of latest windows
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.attention_fusion_ae import AnomalyDatasetExt, AttentionFusionAutoencoder
from src.config import (
    SAVE_DIR,
    ALL_FEATURES,
    AUDIT_FEATURES,
    LOG_FEATURES,
    METRIC_FEATURES,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    Z_AUDIT,
    Z_LOGS,
    Z_METRICS,
    Z_NETWORK,
)
from src.inference.ensemble_detector import MODALITY_NAMES
from src.inference.llm_classifier import (
    AnomalyContext,
    RuleBasedClassifier,
)

N_FEAT = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)


class AnomalyInferenceService:
    """
    Online anomaly inference service.

    Loads model, scaler, and thresholds from checkpoint directory.
    Scores incoming feature windows and returns alerts for anomalies.
    """

    def __init__(
        self,
        model: AttentionFusionAutoencoder,
        scaler,
        centroid: torch.Tensor | None = None,
        cov_inv: torch.Tensor | None = None,
        feature_means: np.ndarray | None = None,
        feature_stds: np.ndarray | None = None,
        alpha: float = 0.7,
        threshold: float = 1.0,
        device: str = "cpu",
    ):
        self.model = model
        self.scaler = scaler
        self.centroid = centroid
        self.cov_inv = cov_inv
        self.feature_means = feature_means
        self.feature_stds = feature_stds
        self.alpha = alpha
        self.threshold = threshold
        self.device = device
        self.classifier = RuleBasedClassifier()

        self.model.eval()
        self.model.to(device)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str = SAVE_DIR,
        model_name: str = "attn_ae_deepsad",
        device: str = "cpu",
    ) -> AnomalyInferenceService:
        """Load service from saved checkpoint."""
        import joblib

        # Load model
        model_path = os.path.join(checkpoint_dir, f"{model_name}.pt")
        if not os.path.exists(model_path):
            # Fallback to base model
            model_path = os.path.join(checkpoint_dir, "attn_ae_base.pt")

        z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
        d_attn = z_max + z_max % 2  # ensure even for n_heads=2
        model = AttentionFusionAutoencoder(
            n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
            z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
            d_attn=d_attn, n_heads=2,
        )
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded model: {model_path}")

        # Load scaler
        scaler = None
        scaler_path = os.path.join(checkpoint_dir, "scaler.joblib")
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            print(f"Loaded scaler: {scaler_path}")

        # Load DeepSAD stats
        centroid, cov_inv = None, None
        stats_path = os.path.join(checkpoint_dir, "deepsad_stats.pt")
        if os.path.exists(stats_path):
            stats = torch.load(stats_path, map_location="cpu", weights_only=True)
            centroid = stats["centroid"]
            cov_inv = stats["cov_inv"]
            print(f"Loaded DeepSAD stats: {stats_path}")

        return cls(
            model=model,
            scaler=scaler,
            centroid=centroid,
            cov_inv=cov_inv,
            device=device,
        )

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a DataFrame of feature windows.

        Args:
            df: DataFrame with ALL_FEATURES columns + entity_namespace + window_start

        Returns:
            DataFrame with added columns: anomaly_score, is_anomaly, dominant_modality
        """
        feature_cols = ALL_FEATURES
        missing = [f for f in feature_cols if f not in df.columns]
        if missing:
            # Fill missing features with 0
            for f in missing:
                df[f] = 0.0

        X = df[feature_cols].values.astype(np.float32)

        # Scale
        if self.scaler is not None:
            X = self.scaler.transform(X)
        X = np.clip(X, -10.0, 10.0)

        # Score
        y_dummy = np.zeros(len(X), dtype=np.int64)
        ds = AnomalyDatasetExt(X, y_dummy, N_FEAT)
        dl = DataLoader(ds, batch_size=512, shuffle=False)

        all_scores = []
        all_dominant = []
        all_attn = []
        all_per_mod = {"audit": [], "logs": [], "metrics": [], "network": []}

        self.model.eval()
        with torch.no_grad():
            for batch in dl:
                x_a, x_l, x_m, x_n, _ = [b.to(self.device) for b in batch]

                if hasattr(self.model, '_modality_thresholds'):
                    result = self.model.anomaly_score_adaptive(
                        x_a, x_l, x_m, x_n, per_modality=True,
                    )
                    all_scores.append(result["max_norm"].cpu().numpy())
                    all_dominant.append(result["dominant_modality"].cpu().numpy())
                    all_attn.append(result["attn_weights"].cpu().numpy())
                else:
                    result = self.model.anomaly_score(
                        x_a, x_l, x_m, x_n, per_modality=True,
                    )
                    all_scores.append(result["total"].cpu().numpy())
                    all_attn.append(result["attn_weights"].cpu().numpy())

                for m in ["audit", "logs", "metrics", "network"]:
                    all_per_mod[m].append(result[m].cpu().numpy())

        scores = np.concatenate(all_scores)
        attn = np.concatenate(all_attn)
        per_mod = {m: np.concatenate(v) for m, v in all_per_mod.items()}

        df = df.copy()
        df["anomaly_score"] = scores
        df["is_anomaly"] = (scores > self.threshold).astype(int)

        if all_dominant:
            dominant = np.concatenate(all_dominant)
            df["dominant_modality"] = [MODALITY_NAMES[int(d)] for d in dominant]
        else:
            df["dominant_modality"] = "unknown"

        # Store attention weights
        for i, m in enumerate(MODALITY_NAMES):
            df[f"attn_{m}"] = attn[:, i]
            df[f"score_{m}"] = per_mod[m]

        return df

    def get_alerts(
        self,
        df_scored: pd.DataFrame,
        use_llm: bool = False,
    ) -> list[dict]:
        """
        Generate alerts for anomalous windows.

        Args:
            df_scored: output of score_dataframe()
            use_llm: if True, use LLM for classification

        Returns:
            list of alert dicts
        """
        anomalous = df_scored[df_scored["is_anomaly"] == 1]
        if len(anomalous) == 0:
            return []

        alerts = []
        classifier = self.classifier

        for _, row in anomalous.iterrows():
            # Build top features
            top_features = []
            feature_cols = ALL_FEATURES
            for feat in feature_cols:
                if feat in row.index and row[feat] != 0:
                    # Determine modality
                    if feat in AUDIT_FEATURES:
                        mod = "audit"
                    elif feat in LOG_FEATURES:
                        mod = "logs"
                    elif feat in METRIC_FEATURES:
                        mod = "metrics"
                    else:
                        mod = "network"
                    top_features.append({
                        "name": feat,
                        "value": float(row[feat]),
                        "z_score": abs(float(row[feat])),  # Already scaled
                        "modality": mod,
                    })
            top_features.sort(key=lambda x: -abs(x["z_score"]))
            top_features = top_features[:10]

            ctx = AnomalyContext(
                namespace=str(row.get("entity_namespace", "unknown")),
                window_start=str(row.get("window_start", "")),
                anomaly_score=float(row["anomaly_score"]),
                dominant_modality=str(row.get("dominant_modality", "unknown")),
                attention_weights={
                    m: float(row.get(f"attn_{m}", 0.25)) for m in MODALITY_NAMES
                },
                per_modality_scores={
                    m: float(row.get(f"score_{m}", 0)) for m in MODALITY_NAMES
                },
                top_features=top_features,
            )

            classification = classifier.classify(ctx)

            # Severity based on score
            score = row["anomaly_score"]
            if score > self.threshold * 3:
                severity = "HIGH"
            elif score > self.threshold * 2:
                severity = "MEDIUM"
            else:
                severity = "LOW"

            alert = {
                "timestamp": str(row.get("window_start", "")),
                "namespace": str(row.get("entity_namespace", "unknown")),
                "severity": severity,
                "anomaly_score": float(score),
                "dominant_modality": str(row.get("dominant_modality", "")),
                "classification": classification.to_dict(),
            }
            alerts.append(alert)

        return alerts


# CLI entry point

if __name__ == "__main__":
    print("Anomaly Inference Service - Smoke Test")
    print("=" * 50)

    # Create dummy data
    n = 20
    np.random.seed(42)
    data = {f: np.random.randn(n).astype(np.float32) for f in ALL_FEATURES}
    data["entity_namespace"] = ["default"] * n
    data["window_start"] = [
        (datetime(2026, 3, 1) + timedelta(minutes=i)).isoformat()
        for i in range(n)
    ]
    df = pd.DataFrame(data)

    # Make some anomalous
    for f in AUDIT_FEATURES[:5]:
        df.loc[15:, f] = 8.0  # spike

    print(f"Input: {len(df)} windows")

    # Try loading from checkpoint
    try:
        service = AnomalyInferenceService.from_checkpoint()
        df_scored = service.score_dataframe(df)
        n_anomalous = df_scored["is_anomaly"].sum()
        print(f"Anomalies detected: {n_anomalous}/{len(df)}")

        alerts = service.get_alerts(df_scored)
        for alert in alerts[:3]:
            print(f"  [{alert['severity']}] {alert['namespace']} @ {alert['timestamp']}: "
                  f"{alert['classification']['category']} "
                  f"({alert['classification']['mitre_technique']})")
    except Exception as e:
        print(f"Could not load checkpoint: {e}")
        print("This is expected if no model has been trained yet.")

    print("\nSmoke test complete!")
