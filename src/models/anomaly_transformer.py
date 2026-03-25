"""
anomaly_transformer.py -- Anomaly Transformer Baseline
=============================================================

Simplified AnomalyTransformer (Xu et al., ICLR 2022) adapted for
point-wise anomaly detection on multimodal Kubernetes telemetry.

The key idea: Transformer self-attention naturally models point-wise
associations. An anomaly disrupts these associations, creating a
discrepancy between a learned prior (Gaussian) and the series
(data-driven) association distribution.

Architecture:
    x(D) -> Linear(D, d_model) -> TransformerEncoder(N_layers)
          -> ReconstructionHead -> x_hat(D)
    anomaly_score = reconstruction_error + lambda * association_discrepancy

This is a flat-input model (like EarlyFusion/USAD) -- no modality splits.

Loss: Huber reconstruction + KL divergence (association)
Scoring: Reconstruction error (primary) + association discrepancy
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import N_TOTAL


class AnomalyAttention(nn.Module):
    """Association-discrepancy attention module.

    Computes two attention distributions:
    1. Series association (data-driven, from Q*K^T)
    2. Prior association (learnable Gaussian, based on distance)

    The KL divergence between them = association discrepancy.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        # Learnable prior: sigma parameter per head
        self.sigma = nn.Parameter(torch.ones(n_heads, 1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, d_model) -- for point-wise, L=1 or small window

        Returns:
            out: (B, L, d_model) -- attention output
            series_assoc: (B, n_heads, L, L) -- data-driven association
            prior_assoc: (B, n_heads, L, L) -- Gaussian prior association
        """
        B, L, _ = x.shape

        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        K = self.W_K(x).view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3)
        V = self.W_V(x).view(B, L, self.n_heads, self.d_k).permute(0, 2, 1, 3)

        # Series association (standard scaled dot-product attention)
        scale = math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        series_assoc = F.softmax(scores, dim=-1)

        # Prior association (Gaussian based on relative positions)
        positions = torch.arange(L, device=x.device, dtype=torch.float32)
        dist_matrix = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs()
        dist_matrix = dist_matrix.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)

        sigma = self.sigma.abs() + 1e-4  # (n_heads, 1, 1)
        prior = torch.exp(-0.5 * (dist_matrix / sigma) ** 2)
        prior_assoc = prior / (prior.sum(dim=-1, keepdim=True) + 1e-10)
        prior_assoc = prior_assoc.expand(B, -1, -1, -1)

        # Attention output
        attn_out = torch.matmul(self.dropout(series_assoc), V)
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, L, self.d_model)
        out = self.W_O(attn_out)

        return out, series_assoc, prior_assoc


class AnomalyTransformerLayer(nn.Module):
    """Single Transformer encoder layer with anomaly attention."""

    def __init__(self, d_model: int, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.attention = AnomalyAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, series, prior = self.attention(x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x, series, prior


class AnomalyTransformer(nn.Module):
    """
    Anomaly Transformer for point-wise / short-window anomaly detection.

    For point-wise (L=1), the association discrepancy degenerates to a scalar.
    For short windows (L=5-10), we get meaningful temporal associations.

    Args:
        n_features: input dimension (default: N_TOTAL from config)
        d_model: Transformer hidden dimension
        n_heads: number of attention heads
        n_layers: number of Transformer layers
        d_ff: feed-forward hidden dimension
        window_size: number of consecutive timesteps to process together
        dropout: dropout probability
        lambda_assoc: weight of association discrepancy in anomaly score
        huber_delta: Huber loss delta for reconstruction
    """

    def __init__(
        self,
        n_features: int = N_TOTAL,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        window_size: int = 5,
        dropout: float = 0.1,
        lambda_assoc: float = 1.0,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.n_layers = n_layers
        self.window_size = window_size
        self.lambda_assoc = lambda_assoc
        self.huber_delta = huber_delta

        # Input projection
        self.input_proj = nn.Linear(n_features, d_model)

        # Positional encoding (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, window_size, d_model) * 0.02)

        # Transformer layers
        self.layers = nn.ModuleList([
            AnomalyTransformerLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Reconstruction head
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, n_features),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """
        Args:
            x: (B, W, D) -- batch of windows, W=window_size, D=n_features

        Returns:
            x_hat: (B, W, D) -- reconstructed windows
            all_series: list of (B, n_heads, W, W) per layer
            all_prior: list of (B, n_heads, W, W) per layer
        """
        B, W, D = x.shape
        h = self.input_proj(x)  # (B, W, d_model)
        h = h + self.pos_embed[:, :W, :]

        all_series = []
        all_prior = []

        for layer in self.layers:
            h, series, prior = layer(h)
            all_series.append(series)
            all_prior.append(prior)

        x_hat = self.recon_head(h)  # (B, W, D)
        return x_hat, all_series, all_prior

    def reconstruction_loss(self, x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Huber reconstruction loss."""
        return F.huber_loss(x_hat, x, delta=self.huber_delta)

    def association_loss(
        self,
        all_series: list[torch.Tensor],
        all_prior: list[torch.Tensor],
    ) -> torch.Tensor:
        """KL divergence between series and prior associations.

        Minimax: minimize KL(prior || series) + maximize KL(series || prior)
        Simplified: just minimize symmetric KL for stable training.
        """
        kl_total = torch.tensor(0.0, device=all_series[0].device)
        for series, prior in zip(all_series, all_prior):
            # KL(series || prior) -- detach prior for minimax
            kl1 = (series * (torch.log(series + 1e-10) - torch.log(prior.detach() + 1e-10))).sum(dim=-1).mean()
            # KL(prior || series) -- detach series for minimax
            kl2 = (prior * (torch.log(prior + 1e-10) - torch.log(series.detach() + 1e-10))).sum(dim=-1).mean()
            kl_total = kl_total + kl1 + kl2

        return kl_total / len(all_series)

    def compute_loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Combined training loss.

        Returns:
            loss: scalar
            info: dict with component losses
        """
        x_hat, all_series, all_prior = self.forward(x)
        l_recon = self.reconstruction_loss(x_hat, x)
        l_assoc = self.association_loss(all_series, all_prior)
        loss = l_recon + self.lambda_assoc * l_assoc
        return loss, {"recon": l_recon.item(), "assoc": l_assoc.item(), "total": loss.item()}

    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample anomaly score.

        For a window (B, W, D), the score is the mean reconstruction error
        across timesteps plus the association discrepancy.

        Returns:
            scores: (B,) anomaly scores
        """
        self.eval()
        with torch.no_grad():
            x_hat, all_series, all_prior = self.forward(x)

            # Reconstruction error per sample
            recon_err = F.huber_loss(
                x_hat, x, delta=self.huber_delta, reduction="none"
            ).mean(dim=(1, 2))  # (B,)

            # Association discrepancy per sample
            assoc_disc = torch.zeros(x.shape[0], device=x.device)
            for series, prior in zip(all_series, all_prior):
                kl = (series * (torch.log(series + 1e-10) - torch.log(prior + 1e-10)))
                kl = kl.sum(dim=-1).mean(dim=(1, 2))  # (B,)
                assoc_disc = assoc_disc + kl

            assoc_disc = assoc_disc / len(all_series)

            return recon_err + self.lambda_assoc * assoc_disc

    def anomaly_score_pointwise(self, x: torch.Tensor) -> torch.Tensor:
        """Score for individual points (no windowing).

        Wraps each point x_i into a window of size 1.
        Association discrepancy is degenerate (L=1), so we only use
        reconstruction error.

        Args:
            x: (B, D) -- batch of individual feature vectors

        Returns:
            scores: (B,)
        """
        self.eval()
        with torch.no_grad():
            x_w = x.unsqueeze(1)  # (B, 1, D)
            x_hat, _, _ = self.forward(x_w)
            return F.huber_loss(
                x_hat.squeeze(1), x, delta=self.huber_delta, reduction="none"
            ).mean(dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        return (
            f"AnomalyTransformer(\n"
            f"  input:       {self.n_features}\n"
            f"  d_model:     {self.d_model}\n"
            f"  n_heads:     4, n_layers: {self.n_layers}\n"
            f"  window_size: {self.window_size}\n"
            f"  lambda:      {self.lambda_assoc}\n"
            f"  params:      {n:,}\n"
            f"  loss:        Huber(delta={self.huber_delta}) + KL_assoc\n"
            f")"
        )


# Dataset: creates sliding windows from flat feature vectors

class WindowDataset(torch.utils.data.Dataset):
    """Creates sliding windows over feature vectors.

    Args:
        features: (N, D) numpy array
        labels: (N,) numpy array
        window_size: number of consecutive timesteps per window
        stride: step between windows
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        window_size: int = 5,
        stride: int = 1,
    ):
        self.window_size = window_size
        self.stride = stride
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

        # Precompute valid window start indices
        self.starts = list(range(0, len(features) - window_size + 1, stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        start = self.starts[idx]
        end = start + self.window_size
        window = self.X[start:end]  # (W, D)
        # Label: 1 if any timestep in window is attack
        label = int(self.y[start:end].max().item())
        return window, label


# Smoke test

if __name__ == "__main__":
    print("=== AnomalyTransformer Smoke Test ===")
    B, W, D = 8, 5, N_TOTAL
    model = AnomalyTransformer(n_features=D, window_size=W)
    print(model)

    x = torch.randn(B, W, D)
    x_hat, series, prior = model(x)
    print(f"Reconstruction: {x_hat.shape}")
    print(f"Series associations: {len(series)} layers, shape={series[0].shape}")

    loss, info = model.compute_loss(x)
    print(f"Loss: {loss.item():.4f} (recon={info['recon']:.4f}, assoc={info['assoc']:.4f})")

    scores = model.anomaly_score(x)
    print(f"Anomaly scores: shape={scores.shape}, mean={scores.mean():.4f}")

    # Point-wise scoring
    x_pt = torch.randn(B, D)
    scores_pt = model.anomaly_score_pointwise(x_pt)
    print(f"Point-wise scores: shape={scores_pt.shape}, mean={scores_pt.mean():.4f}")

    # WindowDataset test
    features = np.random.randn(100, D).astype(np.float32)
    labels = np.zeros(100, dtype=np.int64)
    labels[50:55] = 1
    ds = WindowDataset(features, labels, window_size=5)
    print(f"\nWindowDataset: {len(ds)} windows from {len(features)} samples")
    w, l = ds[0]
    print(f"  Window shape: {w.shape}, label: {l}")

    print("\nSmoke test passed!")
