"""
temporal_prediction.py — Temporal Prediction Module for Anomaly Detection
=================================================================================

Adds a temporal prediction head on top of AttentionFusionAutoencoder.
The prediction head learns to predict z[t+1] from z[t] in latent space.
Combined training loss:

    L = alpha * L_recon(x[t], x_hat[t]) + (1-alpha) * L_pred(z[t+1], z_pred[t+1])

The intuition: normal behaviour is temporally smooth in latent space,
so anomalies cause large prediction errors even when reconstruction
errors alone are insufficient.

References:
  - OmniAnomaly (Su et al., KDD 2019) — stochastic RNN for temporal modelling
  - USAD (Audibert et al., KDD 2020) — adversarial training with temporal windows
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ----------------------------------------
# 1. PredictionHead
# ----------------------------------------

class PredictionHead(nn.Module):
    """
    MLP that predicts the next latent vector z[t+1] from the current z[t].

    Architecture:
        z_dim -> hidden -> ReLU -> Dropout(0.1) -> hidden -> ReLU -> z_dim

    Args:
        z_dim:  Dimensionality of the fused latent space.
        hidden: Hidden layer size (default 64).
    """

    def __init__(self, z_dim: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, z_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Predict the next-step latent vector.

        Args:
            z: (B, z_dim) current latent vector.

        Returns:
            z_pred: (B, z_dim) predicted next latent vector.
        """
        return self.mlp(z)


# ----------------------------------------
# 2. TemporalPredictionAE
# ----------------------------------------

class TemporalPredictionAE(nn.Module):
    """
    Wraps an existing AttentionFusionAutoencoder and augments it with a
    temporal prediction head for next-step latent forecasting.

    The base autoencoder is NOT inherited — it is passed in the constructor
    and used via composition.

    Args:
        base_model: A pre-initialised AttentionFusionAutoencoder instance.
        pred_hidden: Hidden size for the PredictionHead (default 64).
        huber_delta: Delta for Huber loss (default 1.0).
    """

    def __init__(
        self,
        base_model: nn.Module,
        pred_hidden: int = 64,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.z_dim = base_model.z_fusion
        self.huber_delta = huber_delta
        self.pred_head = PredictionHead(self.z_dim, hidden=pred_hidden)

    def forward(
        self,
        x_audit_t: torch.Tensor,
        x_logs_t: torch.Tensor,
        x_metrics_t: torch.Tensor,
        x_network_t: torch.Tensor,
        x_audit_t1: torch.Tensor | None = None,
        x_logs_t1: torch.Tensor | None = None,
        x_metrics_t1: torch.Tensor | None = None,
        x_network_t1: torch.Tensor | None = None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """
        Forward pass with optional temporal prediction.

        Args:
            x_audit_t .. x_network_t:   Modality inputs at time t.
            x_audit_t1 .. x_network_t1: Modality inputs at time t+1 (optional).

        Returns:
            recon_t:    (x_hat_audit, x_hat_logs, x_hat_metrics, x_hat_network) for t.
            z_t:        (B, z_dim) fused latent at time t.
            z_t1_pred:  (B, z_dim) predicted latent for t+1, or None if t+1 not given.
            z_t1_true:  (B, z_dim) true latent for t+1, or None if t+1 not given.
            attn_w:     (B, 4) attention weights from the base model.
        """
        # Encode and reconstruct x[t]
        z_t, _latents_t, attn_w = self.base_model.encode(
            x_audit_t, x_logs_t, x_metrics_t, x_network_t,
        )
        recon_t = self.base_model.decode(z_t)

        z_t1_pred: torch.Tensor | None = None
        z_t1_true: torch.Tensor | None = None

        if x_audit_t1 is not None:
            # Predict z[t+1] from z[t]
            z_t1_pred = self.pred_head(z_t)

            # Encode x[t+1] to get the ground truth z[t+1]
            z_t1_true, _latents_t1, _attn_w1 = self.base_model.encode(
                x_audit_t1, x_logs_t1, x_metrics_t1, x_network_t1,
            )

        return recon_t, z_t, z_t1_pred, z_t1_true, attn_w

    def anomaly_score_temporal(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
        x_audit_next: torch.Tensor,
        x_logs_next: torch.Tensor,
        x_metrics_next: torch.Tensor,
        x_network_next: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute temporal anomaly score as max(recon_error, pred_error).

        Both errors are computed with Huber loss (sample-level mean).

        Args:
            x_audit .. x_network:         Modality inputs at time t.
            x_audit_next .. x_network_next: Modality inputs at time t+1.

        Returns:
            scores: (B,) anomaly scores.
        """
        self.eval()
        with torch.no_grad():
            recon_t, z_t, z_t1_pred, z_t1_true, _ = self.forward(
                x_audit, x_logs, x_metrics, x_network,
                x_audit_next, x_logs_next, x_metrics_next, x_network_next,
            )

            # Reconstruction error: mean Huber over all modalities
            inputs_t = (x_audit, x_logs, x_metrics, x_network)
            recon_error = torch.zeros(x_audit.shape[0], device=x_audit.device)
            for x_hat, x in zip(recon_t, inputs_t):
                recon_error = recon_error + F.huber_loss(
                    x_hat, x, delta=self.huber_delta, reduction="none",
                ).mean(dim=1)

            # Prediction error in latent space
            pred_error = F.huber_loss(
                z_t1_pred, z_t1_true, delta=self.huber_delta, reduction="none",
            ).mean(dim=1)

            # Combined score: max of the two signals
            scores = torch.max(recon_error, pred_error)

        return scores


# ----------------------------------------
# 2b. MultiStepPredictionHead
# ----------------------------------------

class MultiStepPredictionHead(nn.Module):
    """
    Predicts z[t+1], z[t+2], ..., z[t+k] from z[t] for multi-horizon forecasting.

    For each horizon step, a separate prediction head is used.
    This helps detect gradual attacks (like exec_storm) that develop over
    multiple time windows, where single-step prediction may miss them.

    Args:
        z_dim:   Fused latent dimension.
        hidden:  Hidden layer size per head.
        horizons: Number of prediction steps (default 3 = predict t+1, t+2, t+3).
    """

    def __init__(self, z_dim: int, hidden: int = 64, horizons: int = 3):
        super().__init__()
        self.horizons = horizons
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(z_dim, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, z_dim),
            )
            for _ in range(horizons)
        ])

    def forward(self, z: torch.Tensor) -> list[torch.Tensor]:
        """
        Predict z[t+1], z[t+2], ..., z[t+k].

        Args:
            z: (B, z_dim) current latent at time t.

        Returns:
            predictions: list of k tensors, each (B, z_dim).
        """
        return [head(z) for head in self.heads]


# ----------------------------------------
# 2c. TemporalPredictionAE_MultiStep
# ----------------------------------------

class TemporalPredictionAE_MultiStep(nn.Module):
    """
    Multi-step temporal prediction: predicts z[t+1..t+k] from z[t].

    Requires SequenceAnomalyDataset_MultiStep to provide longer sequences.
    Combines reconstruction loss + mean prediction loss across all horizons.

    This variant is designed to improve recall on gradual attacks
    (s5_exec_storm, s3_privileged_pod) by detecting anomalies that develop
    over 2-5 time windows.
    """

    def __init__(
        self,
        base_model: nn.Module,
        pred_hidden: int = 64,
        horizons: int = 3,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.base_model = base_model
        self.z_dim = base_model.z_fusion
        self.horizons = horizons
        self.huber_delta = huber_delta
        self.pred_head = MultiStepPredictionHead(self.z_dim, pred_hidden, horizons)

    def forward(
        self,
        x_audit_t: torch.Tensor,
        x_logs_t: torch.Tensor,
        x_metrics_t: torch.Tensor,
        x_network_t: torch.Tensor,
        future_audits: list[torch.Tensor] | None = None,
        future_logs: list[torch.Tensor] | None = None,
        future_metrics: list[torch.Tensor] | None = None,
        future_networks: list[torch.Tensor] | None = None,
    ):
        """
        Forward pass with multi-step prediction.

        Returns:
            recon_t:       Reconstructed modality tensors for time t.
            z_t:           (B, z_dim) latent at time t.
            z_preds:       List of k predicted latents [z_pred[t+1], ..., z_pred[t+k]].
            z_trues:       List of k true latents [z_true[t+1], ..., z_true[t+k]], or None.
            attn_w:        (B, 4) attention weights.
        """
        z_t, _, attn_w = self.base_model.encode(
            x_audit_t, x_logs_t, x_metrics_t, x_network_t,
        )
        recon_t = self.base_model.decode(z_t)

        z_preds = self.pred_head(z_t)  # list of k predictions

        z_trues = None
        if future_audits is not None:
            z_trues = []
            for i in range(min(self.horizons, len(future_audits))):
                z_future, _, _ = self.base_model.encode(
                    future_audits[i], future_logs[i],
                    future_metrics[i], future_networks[i],
                )
                z_trues.append(z_future)

        return recon_t, z_t, z_preds, z_trues, attn_w

    def anomaly_score_multistep(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
        future_audits: list[torch.Tensor],
        future_logs: list[torch.Tensor],
        future_metrics: list[torch.Tensor],
        future_networks: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        Multi-step anomaly score: max across all prediction horizons.

        score = max(recon_error, max_k(pred_error_k))

        Returns:
            scores: (B,) anomaly scores.
        """
        self.eval()
        with torch.no_grad():
            recon_t, z_t, z_preds, z_trues, _ = self.forward(
                x_audit, x_logs, x_metrics, x_network,
                future_audits, future_logs, future_metrics, future_networks,
            )

            # Reconstruction error
            inputs_t = (x_audit, x_logs, x_metrics, x_network)
            recon_error = torch.zeros(x_audit.shape[0], device=x_audit.device)
            for x_hat, x in zip(recon_t, inputs_t):
                recon_error += F.huber_loss(
                    x_hat, x, delta=self.huber_delta, reduction="none",
                ).mean(dim=1)

            # Max prediction error across all horizons
            max_pred_error = torch.zeros(x_audit.shape[0], device=x_audit.device)
            if z_trues is not None:
                for z_pred, z_true in zip(z_preds, z_trues):
                    pred_err = F.huber_loss(
                        z_pred, z_true, delta=self.huber_delta, reduction="none",
                    ).mean(dim=1)
                    max_pred_error = torch.max(max_pred_error, pred_err)

            return torch.max(recon_error, max_pred_error)


# ----------------------------------------
# 2d. Adaptive Temporal Score (post-processing)
# ----------------------------------------

def adaptive_temporal_score(
    raw_scores: np.ndarray,
    velocity_weight: float = 0.3,
    smooth_window: int = 5,
) -> np.ndarray:
    """
    Enhance temporal anomaly scores with velocity (rate-of-change) component.

    score_enhanced[t] = (1 - velocity_weight) * smooth(raw[t])
                       + velocity_weight * |raw[t] - raw[t-1]|

    This helps detect:
    - s5_exec_storm: gradual increase in anomaly score (high velocity)
    - s3_privileged_pod: sudden spike (very high velocity at onset)

    Args:
        raw_scores: (N,) raw anomaly scores from model.
        velocity_weight: Weight for velocity component (0-1).
        smooth_window: Window size for causal moving average.

    Returns:
        enhanced: (N,) enhanced scores.
    """
    # Causal moving average
    kernel = np.ones(smooth_window) / smooth_window
    padded = np.pad(raw_scores, (smooth_window - 1, 0), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")

    # Velocity: |score[t] - score[t-1]|
    velocity = np.zeros_like(raw_scores)
    velocity[1:] = np.abs(raw_scores[1:] - raw_scores[:-1])

    # Combine
    enhanced = (1 - velocity_weight) * smoothed + velocity_weight * velocity
    return enhanced


# ----------------------------------------
# 3. SequenceAnomalyDataset
# ----------------------------------------

class SequenceAnomalyDataset(Dataset):
    """
    Dataset that creates consecutive (x[t], x[t+1]) pairs within
    the same namespace for temporal prediction training.

    Sorts windows by (namespace, original_index) to recover temporal order,
    then creates pairs of adjacent windows within each namespace.

    A pair is labelled anomalous (y=1) if EITHER window is an attack.

    Optionally applies Gaussian noise augmentation to normal pairs,
    preserving temporal connectivity (both x[t] and x[t+1] are perturbed
    with the same sigma but independent noise vectors).

    Args:
        X:              (N, D) feature matrix.
        y:              (N,) binary labels (0=normal, 1=attack).
        namespaces:     (N,) namespace identifier per window (str or int).
        modality_sizes: (n_audit, n_logs, n_metrics, n_network) feature split.
        noise_sigma:    If > 0, max sigma for Gaussian noise augmentation.
        noise_copies:   Number of noisy copies per normal pair.
        clip:           Clip augmented features to [-clip, clip].
        seed:           Random seed for noise generation.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        namespaces: np.ndarray,
        modality_sizes: tuple[int, int, int, int],
        noise_sigma: float = 0.0,
        noise_copies: int = 0,
        clip: float = 10.0,
        seed: int = 42,
    ):
        self.modality_sizes = modality_sizes

        # Sort by (namespace, original index) to get temporal order
        indices = np.arange(len(X))
        # Create sortable namespace keys (handles both str and int)
        ns_keys = np.array([str(ns) for ns in namespaces])
        sort_order = np.lexsort((indices, ns_keys))

        X_sorted = X[sort_order]
        y_sorted = y[sort_order]
        ns_sorted = ns_keys[sort_order]

        # Build consecutive pairs within the same namespace
        pairs_t: list[int] = []
        pairs_t1: list[int] = []
        pair_labels: list[int] = []

        for i in range(len(X_sorted) - 1):
            if ns_sorted[i] == ns_sorted[i + 1]:
                pairs_t.append(i)
                pairs_t1.append(i + 1)
                # Anomalous if either window is attack
                label = int(y_sorted[i] == 1 or y_sorted[i + 1] == 1)
                pair_labels.append(label)

        # --- Gaussian noise augmentation for normal pairs ---
        if noise_sigma > 0.0 and noise_copies > 0:
            rng = np.random.RandomState(seed)
            normal_pair_indices = [i for i, l in enumerate(pair_labels) if l == 0]
            n_normal_pairs = len(normal_pair_indices)
            n_features = X_sorted.shape[1]

            new_pairs_t: list[int] = []
            new_pairs_t1: list[int] = []
            new_labels: list[int] = []
            noisy_vectors: list[np.ndarray] = []

            for _ in range(noise_copies):
                sigma = rng.uniform(0.05, noise_sigma)
                for pi in normal_pair_indices:
                    t_idx = pairs_t[pi]
                    t1_idx = pairs_t1[pi]

                    x_t_noisy = np.clip(
                        X_sorted[t_idx] + rng.randn(n_features) * sigma,
                        -clip, clip,
                    )
                    x_t1_noisy = np.clip(
                        X_sorted[t1_idx] + rng.randn(n_features) * sigma,
                        -clip, clip,
                    )

                    base_offset = len(X_sorted) + len(noisy_vectors)
                    noisy_vectors.append(x_t_noisy)
                    noisy_vectors.append(x_t1_noisy)
                    new_pairs_t.append(base_offset)
                    new_pairs_t1.append(base_offset + 1)
                    new_labels.append(0)

            if noisy_vectors:
                noisy_matrix = np.array(noisy_vectors, dtype=X_sorted.dtype)
                X_sorted = np.vstack([X_sorted, noisy_matrix])
                pairs_t.extend(new_pairs_t)
                pairs_t1.extend(new_pairs_t1)
                pair_labels.extend(new_labels)
                print(f"  Temporal noise augmentation: {n_normal_pairs} normal pairs "
                      f"-> +{len(new_labels)} noisy pairs "
                      f"(sigma ~ U(0.05, {noise_sigma:.2f}), copies={noise_copies})")

        # Store sort_order for inverse mapping (pair indices -> original indices)
        self.sort_order = sort_order

        self.X = torch.tensor(X_sorted, dtype=torch.float32)
        self.pairs_t = pairs_t
        self.pairs_t1 = pairs_t1
        self.pair_labels = torch.tensor(pair_labels, dtype=torch.long)

        # Precompute modality split indices
        self._splits: list[tuple[int, int]] = []
        acc = 0
        for d in modality_sizes:
            self._splits.append((acc, acc + d))
            acc += d

    def __len__(self) -> int:
        return len(self.pairs_t)

    def _split_modalities(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split a flat feature vector into modality-specific parts."""
        return tuple(x[s:e] for s, e in self._splits)

    def __getitem__(self, idx: int):
        """
        Returns:
            x_t:   Flat feature vector at time t   (D,)
            x_t1:  Flat feature vector at time t+1 (D,)
            y_pair: Binary label for the pair (0 or 1)
        """
        x_t = self.X[self.pairs_t[idx]]
        x_t1 = self.X[self.pairs_t1[idx]]
        y_pair = self.pair_labels[idx]
        return x_t, x_t1, y_pair


# ----------------------------------------
# 3b. SequenceAnomalyDataset_MultiStep
# ----------------------------------------

class SequenceAnomalyDataset_MultiStep(Dataset):
    """
    Dataset for multi-step temporal prediction: creates (x[t], [x[t+1], ..., x[t+k]])
    tuples within the same namespace.

    Similar to SequenceAnomalyDataset but provides k future windows instead of 1.
    A tuple is labelled anomalous if ANY window in the sequence is an attack.

    Args:
        X:              (N, D) feature matrix.
        y:              (N,) binary labels.
        namespaces:     (N,) namespace per window.
        modality_sizes: (n_audit, n_logs, n_metrics, n_network).
        horizons:       Number of future steps to predict (default 3).
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        namespaces: np.ndarray,
        modality_sizes: tuple[int, int, int, int],
        horizons: int = 3,
    ):
        self.modality_sizes = modality_sizes
        self.horizons = horizons

        # Sort by (namespace, original index) for temporal order
        indices = np.arange(len(X))
        ns_keys = np.array([str(ns) for ns in namespaces])
        sort_order = np.lexsort((indices, ns_keys))

        X_sorted = X[sort_order]
        y_sorted = y[sort_order]
        ns_sorted = ns_keys[sort_order]

        # Build sequences: x[t] + [x[t+1], ..., x[t+k]] within same namespace
        self.anchors: list[int] = []          # index of x[t]
        self.futures: list[list[int]] = []    # indices of [x[t+1], ..., x[t+k]]
        self.labels: list[int] = []           # 1 if any window is attack

        for i in range(len(X_sorted) - horizons):
            # Check all k+1 windows belong to same namespace
            all_same_ns = all(ns_sorted[i] == ns_sorted[i + j] for j in range(1, horizons + 1))
            if not all_same_ns:
                continue

            self.anchors.append(i)
            self.futures.append([i + j for j in range(1, horizons + 1)])
            # Anomalous if any window in the sequence is attack
            label = int(any(y_sorted[i + j] == 1 for j in range(horizons + 1)))
            self.labels.append(label)

        self.X = torch.from_numpy(X_sorted).float()
        self.labels = np.array(self.labels, dtype=np.int64)

        n_attack = (self.labels == 1).sum()
        print(f"    MultiStep pairs: {len(self.anchors)} ({n_attack} anomalous, horizons={horizons})")

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, idx: int):
        """
        Returns:
            x_t:      (D,) anchor feature vector at time t
            futures:  list of k tensors, each (D,) for t+1..t+k
            y_label:  int, 1 if any window is anomalous
        """
        x_t = self.X[self.anchors[idx]]
        future_list = [self.X[fi] for fi in self.futures[idx]]
        return x_t, future_list, self.labels[idx]


# ----------------------------------------
# 3c. Training function for multi-step temporal model
# ----------------------------------------

def train_temporal_model_multistep(
    base_model: nn.Module,
    dataset: SequenceAnomalyDataset_MultiStep,
    val_dataset: SequenceAnomalyDataset_MultiStep,
    device: torch.device,
    n_epochs: int = 30,
    lr: float = 1e-4,
    alpha: float = 0.7,
    patience: int = 8,
    batch_size: int = 128,
    huber_delta: float = 1.0,
    horizons: int = 3,
) -> tuple[TemporalPredictionAE_MultiStep, dict]:
    """
    Train a TemporalPredictionAE_MultiStep with multi-horizon prediction loss.

    Loss = alpha * L_recon + (1-alpha) * mean(L_pred_k for k in 1..horizons)

    Args:
        base_model:   Pre-trained AttentionFusionAutoencoder.
        dataset:      Training multi-step dataset.
        val_dataset:  Validation multi-step dataset.
        horizons:     Number of prediction horizons (must match dataset).

    Returns:
        model:   Trained TemporalPredictionAE_MultiStep.
        history: Dict with 'train_loss', 'val_loss'.
    """
    modality_sizes = dataset.modality_sizes

    model = TemporalPredictionAE_MultiStep(
        base_model=base_model,
        horizons=horizons,
        huber_delta=huber_delta,
    ).to(device)

    print(f"  MultiStep params: {sum(p.numel() for p in model.parameters()):,}")

    # Custom collate: handle list of futures
    def collate_fn(batch):
        x_ts = torch.stack([b[0] for b in batch])
        # futures: list of lists -> list of stacked tensors
        n_horizons = len(batch[0][1])
        futures_stacked = [torch.stack([b[1][h] for b in batch]) for h in range(n_horizons)]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return x_ts, futures_stacked, labels

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    def split_modalities(x_flat):
        s = modality_sizes
        return (x_flat[:, :s[0]], x_flat[:, s[0]:s[0]+s[1]],
                x_flat[:, s[0]+s[1]:s[0]+s[1]+s[2]], x_flat[:, s[0]+s[1]+s[2]:])

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0

        for x_t, futures, labels in train_loader:
            x_t = x_t.to(device)
            futures = [f.to(device) for f in futures]

            x_a, x_l, x_m, x_n = split_modalities(x_t)
            future_a = [split_modalities(f)[0] for f in futures]
            future_l = [split_modalities(f)[1] for f in futures]
            future_m = [split_modalities(f)[2] for f in futures]
            future_n = [split_modalities(f)[3] for f in futures]

            recon_t, z_t, z_preds, z_trues, _ = model(
                x_a, x_l, x_m, x_n,
                future_a, future_l, future_m, future_n,
            )

            # Reconstruction loss
            inputs_t = (x_a, x_l, x_m, x_n)
            recon_loss = sum(
                F.huber_loss(x_hat, x_in, delta=huber_delta)
                for x_hat, x_in in zip(recon_t, inputs_t)
            )

            # Prediction loss: mean across all horizons
            pred_loss = torch.tensor(0.0, device=device)
            if z_trues is not None:
                for z_pred, z_true in zip(z_preds, z_trues):
                    pred_loss += F.huber_loss(z_pred, z_true.detach(), delta=huber_delta)
                pred_loss /= len(z_trues)

            loss = alpha * recon_loss + (1 - alpha) * pred_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(len(train_loader), 1)
        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_t, futures, labels in val_loader:
                x_t = x_t.to(device)
                futures = [f.to(device) for f in futures]

                x_a, x_l, x_m, x_n = split_modalities(x_t)
                future_a = [split_modalities(f)[0] for f in futures]
                future_l = [split_modalities(f)[1] for f in futures]
                future_m = [split_modalities(f)[2] for f in futures]
                future_n = [split_modalities(f)[3] for f in futures]

                recon_t, z_t, z_preds, z_trues, _ = model(
                    x_a, x_l, x_m, x_n,
                    future_a, future_l, future_m, future_n,
                )

                inputs_t = (x_a, x_l, x_m, x_n)
                r_loss = sum(F.huber_loss(x_hat, x_in, delta=huber_delta)
                             for x_hat, x_in in zip(recon_t, inputs_t))
                p_loss = torch.tensor(0.0, device=device)
                if z_trues is not None:
                    for z_pred, z_true in zip(z_preds, z_trues):
                        p_loss += F.huber_loss(z_pred, z_true, delta=huber_delta)
                    p_loss /= len(z_trues)
                val_loss += (alpha * r_loss + (1 - alpha) * p_loss).item()

        avg_val = val_loss / max(len(val_loader), 1)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}: train={avg_train:.6f}  val={avg_val:.6f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return model, history


def evaluate_multistep_model(
    model: TemporalPredictionAE_MultiStep,
    dataset: SequenceAnomalyDataset_MultiStep,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate multi-step model and return scores + labels."""
    modality_sizes = dataset.modality_sizes

    def collate_fn(batch):
        x_ts = torch.stack([b[0] for b in batch])
        n_horizons = len(batch[0][1])
        futures_stacked = [torch.stack([b[1][h] for b in batch]) for h in range(n_horizons)]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return x_ts, futures_stacked, labels

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    def split_modalities(x_flat):
        s = modality_sizes
        return (x_flat[:, :s[0]], x_flat[:, s[0]:s[0]+s[1]],
                x_flat[:, s[0]+s[1]:s[0]+s[1]+s[2]], x_flat[:, s[0]+s[1]+s[2]:])

    model.eval()
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for x_t, futures, labels in loader:
            x_t = x_t.to(device)
            futures = [f.to(device) for f in futures]

            x_a, x_l, x_m, x_n = split_modalities(x_t)
            future_a = [split_modalities(f)[0] for f in futures]
            future_l = [split_modalities(f)[1] for f in futures]
            future_m = [split_modalities(f)[2] for f in futures]
            future_n = [split_modalities(f)[3] for f in futures]

            scores = model.anomaly_score_multistep(
                x_a, x_l, x_m, x_n,
                future_a, future_l, future_m, future_n,
            )
            all_scores.append(scores.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_scores), np.concatenate(all_labels)


# ----------------------------------------
# 4. Training function (single-step)
# ----------------------------------------

def train_temporal_model(
    base_model: nn.Module,
    dataset: SequenceAnomalyDataset,
    val_dataset: SequenceAnomalyDataset,
    device: torch.device,
    n_epochs: int = 20,
    lr: float = 1e-4,
    alpha: float = 0.8,
    patience: int = 5,
    batch_size: int = 128,
    huber_delta: float = 1.0,
) -> tuple[TemporalPredictionAE, dict[str, list[float]]]:
    """
    Train a TemporalPredictionAE with combined reconstruction + prediction loss.

    Loss = alpha * L_recon + (1 - alpha) * L_pred

    Uses early stopping on validation loss.

    Args:
        base_model:   Pre-trained AttentionFusionAutoencoder.
        dataset:      Training SequenceAnomalyDataset.
        val_dataset:  Validation SequenceAnomalyDataset.
        device:       Torch device (cpu / cuda).
        n_epochs:     Maximum number of training epochs.
        lr:           Learning rate.
        alpha:        Weight for reconstruction loss (prediction gets 1-alpha).
        patience:     Early stopping patience (epochs without improvement).
        batch_size:   Mini-batch size.
        huber_delta:  Delta parameter for Huber loss.

    Returns:
        model:   Trained TemporalPredictionAE.
        history: Dict with keys 'train_loss', 'val_loss', 'recon_loss', 'pred_loss'.
    """
    modality_sizes = dataset.modality_sizes

    model = TemporalPredictionAE(
        base_model=base_model,
        huber_delta=huber_delta,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "recon_loss": [],
        "pred_loss": [],
    }

    best_val_loss = float("inf")
    best_state = None
    wait = 0

    def _split_modalities(x_flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split a batch of flat feature vectors into modality tensors."""
        parts = []
        acc = 0
        for d in modality_sizes:
            parts.append(x_flat[:, acc : acc + d])
            acc += d
        return tuple(parts)

    def _compute_loss(
        batch: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute combined loss for a batch. Returns (total, recon, pred)."""
        x_t_flat, x_t1_flat, _ = batch
        x_t_flat = x_t_flat.to(device)
        x_t1_flat = x_t1_flat.to(device)

        x_a_t, x_l_t, x_m_t, x_n_t = _split_modalities(x_t_flat)
        x_a_t1, x_l_t1, x_m_t1, x_n_t1 = _split_modalities(x_t1_flat)

        recon_t, z_t, z_t1_pred, z_t1_true, _ = model(
            x_a_t, x_l_t, x_m_t, x_n_t,
            x_a_t1, x_l_t1, x_m_t1, x_n_t1,
        )

        # Reconstruction loss (Huber, sum over modalities)
        inputs_t = (x_a_t, x_l_t, x_m_t, x_n_t)
        recon_loss = torch.tensor(0.0, device=device)
        for x_hat, x in zip(recon_t, inputs_t):
            recon_loss = recon_loss + F.huber_loss(x_hat, x, delta=huber_delta)

        # Prediction loss in latent space
        pred_loss = F.huber_loss(z_t1_pred, z_t1_true, delta=huber_delta)

        total_loss = alpha * recon_loss + (1 - alpha) * pred_loss
        return total_loss, recon_loss, pred_loss

    for epoch in range(n_epochs):
        # ---- Training ----
        model.train()
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_pred = 0.0
        n_batches = 0

        for batch in train_loader:
            total_loss, recon_loss, pred_loss = _compute_loss(batch)

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()
            epoch_recon += recon_loss.item()
            epoch_pred += pred_loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(n_batches, 1)
        avg_recon = epoch_recon / max(n_batches, 1)
        avg_pred = epoch_pred / max(n_batches, 1)

        # ---- Validation ----
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                total_loss, _, _ = _compute_loss(batch)
                val_loss_sum += total_loss.item()
                val_batches += 1

        avg_val = val_loss_sum / max(val_batches, 1)

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["recon_loss"].append(avg_recon)
        history["pred_loss"].append(avg_pred)

        print(
            f"  Epoch {epoch+1:3d}/{n_epochs}  "
            f"train={avg_train:.6f}  val={avg_val:.6f}  "
            f"recon={avg_recon:.6f}  pred={avg_pred:.6f}"
        )

        # ---- Early stopping ----
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch+1} (patience={patience})")
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    return model, history


# ----------------------------------------
# 5. Evaluation function
# ----------------------------------------

def evaluate_temporal_model(
    model: TemporalPredictionAE,
    test_dataset: SequenceAnomalyDataset,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute temporal anomaly scores for all pairs in the test dataset.

    Args:
        model:        Trained TemporalPredictionAE.
        test_dataset: SequenceAnomalyDataset for testing.
        device:       Torch device.
        batch_size:   Batch size for inference.

    Returns:
        scores: (N_pairs,) anomaly scores (float).
        labels: (N_pairs,) binary labels (0=normal, 1=anomalous).
    """
    modality_sizes = test_dataset.modality_sizes
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    def _split_modalities(x_flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        parts = []
        acc = 0
        for d in modality_sizes:
            parts.append(x_flat[:, acc : acc + d])
            acc += d
        return tuple(parts)

    all_scores: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for x_t_flat, x_t1_flat, y_pair in loader:
            x_t_flat = x_t_flat.to(device)
            x_t1_flat = x_t1_flat.to(device)

            x_a, x_l, x_m, x_n = _split_modalities(x_t_flat)
            x_a1, x_l1, x_m1, x_n1 = _split_modalities(x_t1_flat)

            scores = model.anomaly_score_temporal(
                x_a, x_l, x_m, x_n,
                x_a1, x_l1, x_m1, x_n1,
            )
            all_scores.append(scores.cpu())
            all_labels.append(y_pair)

    scores_np = torch.cat(all_scores).numpy()
    labels_np = torch.cat(all_labels).numpy()

    return scores_np, labels_np


# ----------------------------------------
# Smoke test
# ----------------------------------------

if __name__ == "__main__":
    from src.models.attention_fusion_ae import AttentionFusionAutoencoder

    B = 16
    N_AUDIT, N_LOGS, N_METRICS, N_NETWORK = 18, 8, 22, 13
    D = N_AUDIT + N_LOGS + N_METRICS + N_NETWORK  # 61

    print("=== PredictionHead ===")
    Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK = 10, 3, 18, 8
    z_max = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn = z_max + z_max % 2  # ensure even for n_heads=2
    base = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS,
        n_metrics=N_METRICS, n_network=N_NETWORK,
        d_attn=d_attn, n_heads=2,
    )
    head = PredictionHead(base.z_fusion)
    z_test = torch.randn(B, base.z_fusion)
    z_pred = head(z_test)
    print(f"  Input:  {z_test.shape}")
    print(f"  Output: {z_pred.shape}")

    print("\n=== TemporalPredictionAE ===")
    temp_model = TemporalPredictionAE(base)
    x_a = torch.randn(B, N_AUDIT)
    x_l = torch.randn(B, N_LOGS)
    x_m = torch.randn(B, N_METRICS)
    x_n = torch.randn(B, N_NETWORK)
    x_a1 = torch.randn(B, N_AUDIT)
    x_l1 = torch.randn(B, N_LOGS)
    x_m1 = torch.randn(B, N_METRICS)
    x_n1 = torch.randn(B, N_NETWORK)

    recon_t, z_t, z_t1_pred, z_t1_true, attn_w = temp_model(
        x_a, x_l, x_m, x_n, x_a1, x_l1, x_m1, x_n1,
    )
    print(f"  recon_t shapes: {[r.shape for r in recon_t]}")
    print(f"  z_t:      {z_t.shape}")
    print(f"  z_t1_pred: {z_t1_pred.shape}")
    print(f"  z_t1_true: {z_t1_true.shape}")
    print(f"  attn_w:   {attn_w.shape}")

    # Without t+1
    recon_t2, z_t2, zp, zt, aw = temp_model(x_a, x_l, x_m, x_n)
    assert zp is None and zt is None
    print("  Without t+1: z_t1_pred=None, z_t1_true=None -- OK")

    scores = temp_model.anomaly_score_temporal(
        x_a, x_l, x_m, x_n, x_a1, x_l1, x_m1, x_n1,
    )
    print(f"  Anomaly scores: {scores.shape}, mean={scores.mean():.4f}")

    print("\n=== SequenceAnomalyDataset ===")
    N = 100
    X = np.random.randn(N, D).astype(np.float32)
    y = np.zeros(N, dtype=np.int64)
    y[80:] = 1  # last 20 are attacks
    namespaces = np.array(["ns-a"] * 40 + ["ns-b"] * 30 + ["ns-c"] * 30)

    ds = SequenceAnomalyDataset(X, y, namespaces, (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK))
    print(f"  Total windows: {N}, pairs: {len(ds)}")
    x_t, x_t1, y_pair = ds[0]
    print(f"  x_t: {x_t.shape}, x_t1: {x_t1.shape}, y_pair: {y_pair}")

    print("\n=== Training (2 epochs, smoke test) ===")
    val_ds = SequenceAnomalyDataset(X, y, namespaces, (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK))
    trained_model, hist = train_temporal_model(
        base, ds, val_ds, device=torch.device("cpu"),
        n_epochs=2, lr=1e-3, alpha=0.8, batch_size=32,
    )
    print(f"  History keys: {list(hist.keys())}")

    print("\n=== Evaluation ===")
    scores_np, labels_np = evaluate_temporal_model(trained_model, val_ds, torch.device("cpu"))
    print(f"  Scores: {scores_np.shape}, Labels: {labels_np.shape}")
    print(f"  Score range: [{scores_np.min():.4f}, {scores_np.max():.4f}]")

    print("\nSmoke test passed!")
