"""
early_fusion_ae.py — Early Fusion Autoencoder Baseline
=============================================================

Simple autoencoder that concatenates ALL features from all 4 modalities
into a single vector and processes them through a shared encoder/decoder.

This is the "early fusion" baseline required by the thesis ablation study.
It serves as a lower-bound comparison vs late fusion (MFA) and attention
fusion (AttentionFusionAE), demonstrating the value of per-modality
encoding before fusion.

Architecture:
    x(71) -> Encoder(71->128->64->32->latent) -> z(32)
          -> Decoder(32->64->128->71) -> x_hat(71)

Loss: Huber (consistent with other models)
Scoring: MSE per-sample reconstruction error
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import N_TOTAL


class EarlyFusionAutoencoder(nn.Module):
    """
    Early Fusion baseline: single encoder/decoder on concatenated features.

    No per-modality structure — treats all 71 features as homogeneous input.
    This is intentionally simple to demonstrate the benefit of late fusion.

    Args:
        n_features: total input dimension (default: 71)
        hidden_dims: encoder hidden layer sizes (mirrored for decoder)
        latent_dim: bottleneck dimension
        dropout_p: dropout probability
        huber_delta: Huber loss delta
    """

    def __init__(
        self,
        n_features: int = N_TOTAL,
        hidden_dims: list[int] | None = None,
        latent_dim: int = 32,
        dropout_p: float = 0.1,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.huber_delta = huber_delta

        if hidden_dims is None:
            hidden_dims = [128, 64]

        # Encoder
        enc_layers: list[nn.Module] = []
        prev = n_features
        for h in hidden_dims:
            enc_layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(p=dropout_p),
            ]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder (mirrored)
        dec_layers: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [
                nn.Linear(prev, h),
                nn.LeakyReLU(0.1, inplace=True),
            ]
            prev = h
        dec_layers.append(nn.Linear(prev, n_features))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_features) -> z: (B, latent_dim)"""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim) -> x_hat: (B, n_features)"""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (x_hat, z)."""
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def reconstruction_loss(
        self,
        x_hat: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Huber reconstruction loss."""
        return F.huber_loss(x_hat, x, delta=self.huber_delta)

    def anomaly_score(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample reconstruction error (B,)."""
        self.eval()
        with torch.no_grad():
            x_hat, _ = self.forward(x)
            return F.huber_loss(
                x_hat, x, delta=self.huber_delta, reduction="none"
            ).mean(dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        return (
            f"EarlyFusionAutoencoder(\n"
            f"  input:   {self.n_features}\n"
            f"  encoder: {self.n_features}->128->64->{self.latent_dim}\n"
            f"  decoder: {self.latent_dim}->64->128->{self.n_features}\n"
            f"  params:  {n:,}\n"
            f"  loss:    Huber(delta={self.huber_delta})\n"
            f")"
        )


# Dataset helper (simple — no modality splits)

class EarlyFusionDataset(torch.utils.data.Dataset):
    """Simple dataset: full feature vector + label."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# Smoke test

if __name__ == "__main__":
    B = 16

    print("=== EarlyFusionAutoencoder ===")
    model = EarlyFusionAutoencoder()
    print(model)

    x = torch.randn(B, N_TOTAL)
    x_hat, z = model(x)
    loss = model.reconstruction_loss(x_hat, x)
    print(f"Loss: {loss.item():.4f}")
    print(f"z shape: {z.shape}")

    scores = model.anomaly_score(x)
    print(f"Anomaly scores shape: {scores.shape}, mean: {scores.mean():.4f}")

    print("\nSmoke test passed!")
