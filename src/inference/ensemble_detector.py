"""
ensemble_detector.py -- Ensemble / Per-Modality Anomaly Detection
=========================================================================

Uses per-modality anomaly scores from a trained MFA/AttentionFusion
model to improve recall on unimodal attacks.

Strategies:
  MAX-NORM:    score = max(score_m / threshold_m) — normalized maximum
  ANY-K:       anomaly if >= K modalities > threshold (K=1,2)
  WEIGHTED:    score = max(w_m * score_m / threshold_m), w from attention

References:
  Multi-criteria anomaly detection (Aggarwal, 2017)
  Ensemble approach (DeepAnT, Munir et al., 2019)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import MODALITY_NAMES


@dataclass
class EnsembleResult:
    """Result of ensemble anomaly detection."""
    scores: np.ndarray          # (N,) final anomaly scores
    predictions: np.ndarray     # (N,) binary predictions
    dominant_modality: np.ndarray  # (N,) index of dominant modality


class EnsembleAnomalyDetector:
    """
    Ensemble detector using per-modality anomaly scores.

    Args:
        modality_thresholds: dict {modality_name: float} --
            95th percentile threshold per modality on validation normal data
        strategy: "max_norm", "any_1", "any_2", "weighted_max"
        attention_weights: optional (N, 4) array for weighted strategy
    """

    def __init__(
        self,
        modality_thresholds: dict[str, float],
        strategy: str = "max_norm",
    ):
        self.thresholds = modality_thresholds
        self.strategy = strategy
        self._thr_array = np.array(
            [modality_thresholds[m] for m in MODALITY_NAMES]
        )

    def predict(
        self,
        modality_scores: dict[str, np.ndarray],
        attention_weights: np.ndarray | None = None,
        global_threshold: float = 1.0,
    ) -> EnsembleResult:
        """
        Predict anomalies using ensemble strategy.

        Args:
            modality_scores: dict {modality_name: (N,) scores}
            attention_weights: (N, 4) optional, for weighted strategy
            global_threshold: threshold for final score (default 1.0 for MAX-NORM)

        Returns:
            EnsembleResult with scores, predictions, dominant_modality
        """
        # Stack scores: (N, 4)
        score_matrix = np.column_stack(
            [modality_scores[m] for m in MODALITY_NAMES]
        )
        N = score_matrix.shape[0]

        # Normalize by per-modality thresholds: ratio > 1.0 = anomalous
        norm_scores = score_matrix / self._thr_array[None, :]

        if self.strategy == "max_norm":
            # Max normalized score across modalities
            final_scores = norm_scores.max(axis=1)
            predictions = (final_scores > global_threshold).astype(int)

        elif self.strategy == "any_1":
            # Anomaly if ANY modality exceeds threshold
            flags = (norm_scores > 1.0).astype(int)
            final_scores = norm_scores.max(axis=1)
            predictions = (flags.sum(axis=1) >= 1).astype(int)

        elif self.strategy == "any_2":
            # Anomaly if >= 2 modalities exceed threshold
            flags = (norm_scores > 1.0).astype(int)
            final_scores = norm_scores.max(axis=1)
            predictions = (flags.sum(axis=1) >= 2).astype(int)

        elif self.strategy == "weighted_max":
            if attention_weights is None:
                raise ValueError("weighted_max requires attention_weights")
            # Weight normalized scores by attention importance
            weighted = norm_scores * attention_weights
            final_scores = weighted.max(axis=1)
            predictions = (final_scores > global_threshold).astype(int)

        elif self.strategy == "calibrated_max":
            # Calibrated MAX with optional attention weighting.
            # Uses attention weights to amplify modality signals
            # dynamically per-sample, then takes max.
            if attention_weights is not None:
                # Normalize attention weights to sum=1 per sample,
                # then scale so max weight → 1.0 (preserve magnitude)
                attn_norm = attention_weights / (
                    attention_weights.max(axis=1, keepdims=True) + 1e-8
                )
                weighted = norm_scores * (0.5 + 0.5 * attn_norm)
            else:
                weighted = norm_scores
            final_scores = weighted.max(axis=1)
            predictions = (final_scores > global_threshold).astype(int)

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        dominant = norm_scores.argmax(axis=1)

        return EnsembleResult(
            scores=final_scores,
            predictions=predictions,
            dominant_modality=dominant,
        )

    @staticmethod
    def compute_modality_thresholds(
        modality_scores_val: dict[str, np.ndarray],
        percentile: float = 95.0,
    ) -> dict[str, float]:
        """
        Compute per-modality thresholds from validation normal data.

        Args:
            modality_scores_val: dict {modality: (N_val,) scores on normal data}
            percentile: threshold percentile (default 95)

        Returns:
            dict {modality: threshold}
        """
        return {
            m: float(np.percentile(scores, percentile))
            for m, scores in modality_scores_val.items()
            if m in MODALITY_NAMES
        }

    @staticmethod
    def dominant_modality_name(idx: int) -> str:
        """Convert modality index to name."""
        return MODALITY_NAMES[idx]


# Smoke test

if __name__ == "__main__":
    np.random.seed(42)
    N = 100

    # Simulate per-modality scores
    scores = {
        "audit": np.random.exponential(0.1, N),
        "logs": np.random.exponential(0.05, N),
        "metrics": np.random.exponential(0.15, N),
        "network": np.random.exponential(0.08, N),
    }
    # Make some anomalous in specific modalities
    scores["audit"][90:] = np.random.exponential(1.0, 10)  # audit anomaly
    scores["network"][85:90] = np.random.exponential(0.8, 5)  # network anomaly

    # Compute thresholds on "normal" data (first 80 samples)
    val_scores = {m: s[:80] for m, s in scores.items()}
    thresholds = EnsembleAnomalyDetector.compute_modality_thresholds(val_scores)
    print(f"Thresholds: {thresholds}")

    for strategy in ["max_norm", "any_1", "any_2"]:
        det = EnsembleAnomalyDetector(thresholds, strategy=strategy)
        result = det.predict(scores)
        n_detected = result.predictions.sum()
        print(f"{strategy:12s}: detected {n_detected}/{N} anomalies")

        # Show dominant modalities for detected anomalies
        detected_idx = np.where(result.predictions == 1)[0]
        if len(detected_idx) > 0:
            dom_counts = {}
            for i in detected_idx:
                m = EnsembleAnomalyDetector.dominant_modality_name(result.dominant_modality[i])
                dom_counts[m] = dom_counts.get(m, 0) + 1
            print(f"             dominant modalities: {dom_counts}")

    print("\nSmoke test passed!")
