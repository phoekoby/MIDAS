"""
two_stage_detector.py — Two-Stage L1→L2 Cascade Detector
================================================================

Implements the two-contour architecture required by the thesis:
  L1 (lightweight) → filters top-K% candidates → L2 (deep) → final scores

Architecture:
  Stage 1 (L1): IsolationForest or OCSVM — fast, unsupervised screening
    - Runs on ALL windows
    - Selects top-K% most anomalous as candidates
    - Remaining windows: score = 0 (normal)

  Stage 2 (L2): AttentionFusionAE (or any deep model) — detailed analysis
    - Runs ONLY on L1 candidates
    - Produces final anomaly scores

Benefits:
  - Computational efficiency: L2 processes only K% of data
  - Reduced FP: L1 pre-filters obvious normals
  - Better recall: L1 is tuned for high recall (low threshold)

Usage:
    from src.inference.two_stage_detector import TwoStageDetector

    detector = TwoStageDetector(
        l1_model=isolation_forest,
        l2_model=attention_ae,
        l1_top_k_percent=10.0,
    )
    scores = detector.predict(X, feature_cols, modality_dims)
"""

from __future__ import annotations

import numpy as np
import torch


class TwoStageDetector:
    """
    L1 → L2 cascade detector.

    L1 is a sklearn-style anomaly detector (IF or OCSVM) with decision_function().
    L2 is a PyTorch autoencoder with anomaly_score_adaptive() or anomaly_score().

    Args:
        l1_model: sklearn estimator with decision_function() (lower = more anomalous)
        l2_model: PyTorch model with anomaly scoring
        l1_top_k_percent: percentage of windows L1 passes to L2 (default: 10%)
        l1_threshold: explicit L1 score threshold (overrides top_k_percent if set)
        device: torch device for L2 inference
    """

    def __init__(
        self,
        l1_model,
        l2_model: torch.nn.Module,
        l1_top_k_percent: float = 10.0,
        l1_threshold: float | None = None,
        device: str = "cpu",
    ):
        self.l1_model = l1_model
        self.l2_model = l2_model
        self.l1_top_k_percent = l1_top_k_percent
        self.l1_threshold = l1_threshold
        self.device = device

    def l1_filter(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run L1 screening and return candidate indices.

        Args:
            X: (N, D) feature matrix (scaled)

        Returns:
            candidate_idx: indices of windows passed to L2
            l1_scores: raw L1 scores for all windows (lower = more anomalous)
        """
        # sklearn decision_function: lower score = more anomalous for IF/OCSVM
        l1_scores = self.l1_model.decision_function(X)

        if self.l1_threshold is not None:
            # Explicit threshold
            candidate_idx = np.where(l1_scores <= self.l1_threshold)[0]
        else:
            # Top-K% most anomalous (lowest scores)
            k = max(1, int(len(X) * self.l1_top_k_percent / 100.0))
            # argsort ascending → first k are most anomalous
            sorted_idx = np.argsort(l1_scores)
            candidate_idx = sorted_idx[:k]

        return candidate_idx, l1_scores

    def l2_score(
        self,
        X_candidates: np.ndarray,
        modality_dims: tuple[int, int, int, int],
        use_adaptive: bool = True,
    ) -> np.ndarray:
        """
        Run L2 deep model on candidate windows.

        Args:
            X_candidates: (K, D) feature matrix for candidates
            modality_dims: (n_audit, n_logs, n_metrics, n_network)
            use_adaptive: use MAX-NORM scoring if available

        Returns:
            l2_scores: (K,) anomaly scores
        """
        self.l2_model.eval()
        n_a, n_l, n_m, n_n = modality_dims

        with torch.no_grad():
            X_t = torch.tensor(X_candidates, dtype=torch.float32, device=self.device)
            x_a = X_t[:, :n_a]
            x_l = X_t[:, n_a:n_a + n_l]
            x_m = X_t[:, n_a + n_l:n_a + n_l + n_m]
            x_n = X_t[:, n_a + n_l + n_m:]

            if use_adaptive and hasattr(self.l2_model, "anomaly_score_adaptive"):
                try:
                    scores = self.l2_model.anomaly_score_adaptive(x_a, x_l, x_m, x_n)
                except RuntimeError:
                    scores = self.l2_model.anomaly_score(x_a, x_l, x_m, x_n)
            else:
                scores = self.l2_model.anomaly_score(x_a, x_l, x_m, x_n)

            if isinstance(scores, dict):
                scores = scores.get("max_norm", scores.get("total"))

            return scores.cpu().numpy()

    def predict(
        self,
        X: np.ndarray,
        modality_dims: tuple[int, int, int, int],
        use_adaptive: bool = True,
        return_details: bool = False,
    ) -> np.ndarray | dict:
        """
        Full L1→L2 cascade prediction.

        Args:
            X: (N, D) scaled feature matrix
            modality_dims: per-modality input dimensions
            use_adaptive: use MAX-NORM scoring for L2
            return_details: return dict with L1/L2 breakdown

        Returns:
            scores: (N,) final anomaly scores
                    Non-candidates get score = 0.0
            If return_details: dict with scores, l1_scores, candidate_idx, l2_scores
        """
        N = len(X)

        # Stage 1: L1 filtering
        candidate_idx, l1_scores = self.l1_filter(X)

        # Stage 2: L2 on candidates only
        final_scores = np.zeros(N, dtype=np.float64)

        if len(candidate_idx) > 0:
            X_candidates = X[candidate_idx]
            l2_scores = self.l2_score(X_candidates, modality_dims, use_adaptive)
            final_scores[candidate_idx] = l2_scores

        if return_details:
            return {
                "scores": final_scores,
                "l1_scores": l1_scores,
                "candidate_idx": candidate_idx,
                "l2_scores": l2_scores if len(candidate_idx) > 0 else np.array([]),
                "n_candidates": len(candidate_idx),
                "n_total": N,
                "filter_ratio": len(candidate_idx) / N,
            }

        return final_scores

    def calibrate_l1_threshold(
        self,
        X_train: np.ndarray,
        target_recall: float = 0.99,
        y_val: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
    ) -> float:
        """
        Calibrate L1 threshold to achieve target recall on validation set.

        If validation labels are provided, finds the threshold that catches
        at least target_recall fraction of attack windows.
        Otherwise, uses percentile-based threshold on training data.

        Returns:
            calibrated threshold value
        """
        if X_val is not None and y_val is not None and y_val.sum() > 0:
            # Use validation attacks to calibrate
            val_scores = self.l1_model.decision_function(X_val)
            attack_scores = val_scores[y_val == 1]
            # Find threshold that captures target_recall of attacks
            # Lower score = more anomalous, so we want percentile from below
            threshold = float(np.percentile(
                attack_scores,
                (1.0 - target_recall) * 100
            ))
        else:
            # Percentile on training (normal) data
            train_scores = self.l1_model.decision_function(X_train)
            threshold = float(np.percentile(train_scores, self.l1_top_k_percent))

        self.l1_threshold = threshold
        return threshold

    def summary(self) -> str:
        """Return summary string."""
        l1_type = type(self.l1_model).__name__
        l2_type = type(self.l2_model).__name__
        l2_params = sum(
            p.numel() for p in self.l2_model.parameters() if p.requires_grad
        )
        return (
            f"TwoStageDetector(\n"
            f"  L1: {l1_type} (top_k={self.l1_top_k_percent}%, "
            f"threshold={'auto' if self.l1_threshold is None else f'{self.l1_threshold:.4f}'})\n"
            f"  L2: {l2_type} ({l2_params:,} params)\n"
            f"  device: {self.device}\n"
            f")"
        )


if __name__ == "__main__":
    from sklearn.ensemble import IsolationForest

    from src.models.attention_fusion_ae import AttentionFusionAutoencoder

    np.random.seed(42)
    N, D = 1000, 71
    X = np.random.randn(N, D).astype(np.float32)
    X[950:, :5] += 3.0  # inject anomalies

    # L1: IsolationForest
    l1 = IsolationForest(n_estimators=100, random_state=42)
    l1.fit(X[:900])

    # L2: AttentionFusionAE
    from src.config import Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK
    z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = z_max + z_max % 2  # ensure even for n_heads=2
    l2 = AttentionFusionAutoencoder(d_attn=d_attn, n_heads=2)

    detector = TwoStageDetector(l1, l2, l1_top_k_percent=15.0)
    print(detector.summary())

    result = detector.predict(X, (23, 6, 29, 13), use_adaptive=False, return_details=True)
    print(f"\nTotal windows: {result['n_total']}")
    print(f"L1 candidates: {result['n_candidates']} ({result['filter_ratio']:.1%})")
    print(f"Max score: {result['scores'].max():.4f}")
    print(f"Non-zero scores: {(result['scores'] > 0).sum()}")

    print("\nSmoke test passed!")
