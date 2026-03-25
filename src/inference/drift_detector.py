"""
drift_detector.py -- Distribution Drift Detection
==========================================================

Monitors anomaly score distributions over time and alerts when
the model's behavior drifts significantly from calibration baseline.

Methods:
  - Page-Hinkley test for mean shift detection
  - EWMA for smoothed monitoring
  - Per-modality distribution tracking

Scientific basis:
  Page (1954) — "Continuous Inspection Schemes"
  Gama et al. (2014) — "A Survey on Concept Drift Adaptation"

Usage:
    detector = DriftDetector(baseline_scores)
    for window_scores in stream:
        drift = detector.update(window_scores)
        if drift.is_drifted:
            alert("Model retraining needed")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class DriftStatus:
    """Result of drift check."""
    is_drifted: bool
    drift_score: float
    message: str
    per_modality: dict[str, float]


class PageHinkleyTest:
    """
    Page-Hinkley test for detecting mean shifts in a stream.

    Accumulates the deviation from the running mean and signals
    when the cumulative sum exceeds a threshold.
    """

    def __init__(self, delta: float = 0.01, threshold: float = 50.0, alpha: float = 0.9999):
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self._sum = 0.0
        self._min_sum = 0.0
        self._mean = 0.0
        self._n = 0

    def update(self, value: float) -> bool:
        """Update with new observation. Returns True if drift detected."""
        self._n += 1
        self._mean = self._mean * self.alpha + value * (1 - self.alpha)
        self._sum += value - self._mean - self.delta
        self._min_sum = min(self._min_sum, self._sum)

        return (self._sum - self._min_sum) > self.threshold

    def reset(self):
        self._sum = 0.0
        self._min_sum = 0.0
        self._mean = 0.0
        self._n = 0


class DriftDetector:
    """
    Monitors anomaly score distributions for concept drift.

    Tracks overall and per-modality score distributions using
    EWMA and Page-Hinkley tests.
    """

    def __init__(
        self,
        baseline_mean: float = 0.0,
        baseline_std: float = 1.0,
        window_size: int = 1440,  # 1 day of 1-minute windows
        ewma_span: int = 1440,
        ph_threshold: float = 50.0,
        sigma_threshold: float = 2.0,
    ):
        self.baseline_mean = baseline_mean
        self.baseline_std = baseline_std
        self.window_size = window_size
        self.sigma_threshold = sigma_threshold

        # EWMA alpha from span
        self._ewma_alpha = 2.0 / (ewma_span + 1)
        self._ewma = baseline_mean

        # Page-Hinkley test
        self._ph_test = PageHinkleyTest(threshold=ph_threshold)

        # Circular buffer for recent scores
        self._buffer = deque(maxlen=window_size)

        # Per-modality tracking
        self._modality_means = {}
        self._modality_buffers = {}

    @classmethod
    def from_baseline(
        cls,
        baseline_scores: np.ndarray,
        modality_scores: dict[str, np.ndarray] | None = None,
        **kwargs,
    ) -> DriftDetector:
        """Create detector calibrated from baseline normal scores."""
        detector = cls(
            baseline_mean=float(np.mean(baseline_scores)),
            baseline_std=float(np.std(baseline_scores)) + 1e-8,
            **kwargs,
        )

        if modality_scores:
            for m, scores in modality_scores.items():
                detector._modality_means[m] = float(np.mean(scores))
                detector._modality_buffers[m] = deque(maxlen=detector.window_size)

        return detector

    def update(self, score: float, modality_scores: dict[str, float] | None = None) -> DriftStatus:
        """
        Update with new observation and check for drift.

        Args:
            score: overall anomaly score
            modality_scores: optional per-modality scores

        Returns:
            DriftStatus with drift information
        """
        self._buffer.append(score)

        # Update EWMA
        self._ewma = self._ewma_alpha * score + (1 - self._ewma_alpha) * self._ewma

        # Page-Hinkley test
        ph_drift = self._ph_test.update(score)

        # Check if EWMA has drifted > sigma_threshold standard deviations
        ewma_deviation = abs(self._ewma - self.baseline_mean) / self.baseline_std
        ewma_drift = ewma_deviation > self.sigma_threshold

        # Per-modality drift
        per_mod_drift = {}
        if modality_scores:
            for m, s in modality_scores.items():
                if m in self._modality_buffers:
                    self._modality_buffers[m].append(s)
                if m in self._modality_means and len(self._modality_buffers.get(m, [])) > 100:
                    buf = np.array(self._modality_buffers[m])
                    current_mean = np.mean(buf[-100:])
                    baseline_m = self._modality_means[m]
                    per_mod_drift[m] = abs(current_mean - baseline_m) / (baseline_m + 1e-8)

        is_drifted = ph_drift or ewma_drift
        drift_score = ewma_deviation

        if is_drifted:
            msg = f"Drift detected: EWMA deviation={ewma_deviation:.2f}sigma"
            if ph_drift:
                msg += ", Page-Hinkley triggered"
        else:
            msg = f"No drift (deviation={ewma_deviation:.2f}sigma)"

        return DriftStatus(
            is_drifted=is_drifted,
            drift_score=drift_score,
            message=msg,
            per_modality=per_mod_drift,
        )

    def get_current_stats(self) -> dict:
        """Get current monitoring statistics."""
        buf = np.array(self._buffer) if self._buffer else np.array([0.0])
        return {
            "ewma": self._ewma,
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
            "buffer_mean": float(np.mean(buf)),
            "buffer_std": float(np.std(buf)),
            "buffer_size": len(self._buffer),
            "deviation_sigma": abs(self._ewma - self.baseline_mean) / self.baseline_std,
        }


# Adaptive Thresholding

class AdaptiveThreshold:
    """
    Adaptive threshold based on rolling normal score distribution.

    Maintains a circular buffer of recent normal scores and periodically
    recomputes the threshold as the Nth percentile.
    """

    def __init__(
        self,
        initial_threshold: float = 1.0,
        buffer_size: int = 10080,  # 7 days of 1-minute windows
        percentile: float = 95.0,
        update_interval: int = 1440,  # recompute daily
    ):
        self.threshold = initial_threshold
        self.percentile = percentile
        self.update_interval = update_interval
        self._buffer = deque(maxlen=buffer_size)
        self._counter = 0

    def update(self, score: float, is_normal: bool = True) -> float:
        """
        Add a score observation. Only normal scores update the threshold.

        Returns current threshold.
        """
        if is_normal:
            self._buffer.append(score)

        self._counter += 1
        if self._counter >= self.update_interval and len(self._buffer) >= 100:
            self._counter = 0
            self.threshold = float(np.percentile(list(self._buffer), self.percentile))

        return self.threshold


if __name__ == "__main__":
    np.random.seed(42)

    # Simulate baseline
    baseline = np.random.exponential(0.5, 1000)
    detector = DriftDetector.from_baseline(baseline)

    # Normal stream
    for _ in range(500):
        s = np.random.exponential(0.5)
        status = detector.update(s)
    print(f"After normal stream: {status.message}")

    # Drifted stream
    for _ in range(500):
        s = np.random.exponential(2.0)  # shifted
        status = detector.update(s)
    print(f"After drift: {status.message}")
    print(f"Drift detected: {status.is_drifted}")

    # Adaptive threshold
    at = AdaptiveThreshold(initial_threshold=1.0)
    for _ in range(2000):
        s = np.random.exponential(0.5)
        at.update(s, is_normal=True)
    print(f"Adaptive threshold: {at.threshold:.4f}")

    print("\nSmoke test passed!")
