"""
usad.py -- USAD: UnSupervised Anomaly Detection
========================================================

Implementation of USAD (Audibert et al., KDD 2020).
Baseline for comparison with MFA — operates on flat feature vector without modalities.

Architecture:
  Shared Encoder:  D -> h1 -> h2 -> z
  Decoder 1 (D1):  z -> h2 -> h1 -> D   (reconstruction)
  Decoder 2 (D2):  z -> h2 -> h1 -> D   (adversarial)

Loss:
  Phase 1: L = (1/n)||x - D1(E(x))||^2 + (1 - 1/n)||x - D2(D1(E(x)))||^2
  Anomaly score: alpha * ||x - D1(E(x))||^2 + beta * ||x - D2(D1(E(x)))||^2

USAD trains D2 to reconstruct D1's output, creating an adversarial dynamic
that amplifies anomaly signals.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class USAD(nn.Module):
    """
    USAD model for unsupervised anomaly detection.

    Args:
        input_dim: number of input features (e.g., 61 or 97)
        hidden_dims: list of hidden layer sizes for encoder
        latent_dim: latent space dimension
    """

    def __init__(
        self,
        input_dim: int = 61,
        hidden_dims: list[int] | None = None,
        latent_dim: int = 16,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        if hidden_dims is None:
            hidden_dims = [48, 32]

        # Shared Encoder
        enc_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
            ]
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder 1 (reconstruction)
        dec_layers_1: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers_1 += [
                nn.Linear(prev, h),
                nn.ReLU(inplace=True),
            ]
            prev = h
        dec_layers_1.append(nn.Linear(prev, input_dim))
        self.decoder1 = nn.Sequential(*dec_layers_1)

        # Decoder 2 (adversarial)
        dec_layers_2: list[nn.Module] = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers_2 += [
                nn.Linear(prev, h),
                nn.ReLU(inplace=True),
            ]
            prev = h
        dec_layers_2.append(nn.Linear(prev, input_dim))
        self.decoder2 = nn.Sequential(*dec_layers_2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            x_hat1: D1(E(x)) -- direct reconstruction
            x_hat2: D2(E(D1(E(x)))) -- adversarial reconstruction
        """
        z = self.encoder(x)
        x_hat1 = self.decoder1(z)

        # D2 reconstructs from D1's output (re-encoded)
        z2 = self.encoder(x_hat1)
        x_hat2 = self.decoder2(z2)

        return x_hat1, x_hat2

    def training_loss(
        self,
        x: torch.Tensor,
        epoch: int,
        n_epochs: int,
    ) -> torch.Tensor:
        """
        USAD training loss with epoch-dependent weighting.

        L = (1/n)*Huber(x, D1(E(x))) + (1 - 1/n)*Huber(x, D2(D1(E(x))))

        As training progresses, D2's adversarial term gets more weight.
        """
        x_hat1, x_hat2 = self.forward(x)
        n = max(epoch, 1)

        loss_d1 = (1 / n) * F.huber_loss(x_hat1, x, delta=1.0)
        loss_d2 = (1 - 1 / n) * F.huber_loss(x_hat2, x, delta=1.0)

        return loss_d1 + loss_d2

    def anomaly_score(
        self,
        x: torch.Tensor,
        alpha: float = 0.5,
        beta: float = 0.5,
    ) -> torch.Tensor:
        """
        Compute anomaly score for each sample.

        score = alpha * Huber(x, D1(E(x))) + beta * Huber(x, D2(D1(E(x))))

        Args:
            x: (B, D) input tensor
            alpha: weight for D1 reconstruction error
            beta: weight for D2 adversarial error

        Returns:
            (B,) anomaly scores
        """
        self.eval()
        with torch.no_grad():
            x_hat1, x_hat2 = self.forward(x)
            score1 = F.huber_loss(x_hat1, x, delta=1.0, reduction="none").mean(dim=1)
            score2 = F.huber_loss(x_hat2, x, delta=1.0, reduction="none").mean(dim=1)
            return alpha * score1 + beta * score2

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        return (
            f"USAD(\n"
            f"  input_dim:  {self.input_dim}\n"
            f"  latent_dim: {self.latent_dim}\n"
            f"  params:     {n:,}\n"
            f"  encoder:    {self.input_dim} -> ... -> {self.latent_dim}\n"
            f"  decoder1:   {self.latent_dim} -> ... -> {self.input_dim} (reconstruction)\n"
            f"  decoder2:   {self.latent_dim} -> ... -> {self.input_dim} (adversarial)\n"
            f")"
        )


# Smoke test

if __name__ == "__main__":
    B = 8

    print("=== USAD (61 features) ===")
    model = USAD(input_dim=61)
    print(model)

    x = torch.randn(B, 61)
    x_hat1, x_hat2 = model(x)
    print(f"x_hat1 shape: {x_hat1.shape}")
    print(f"x_hat2 shape: {x_hat2.shape}")

    loss = model.training_loss(x, epoch=5, n_epochs=60)
    print(f"Training loss (epoch 5): {loss.item():.4f}")

    scores = model.anomaly_score(x)
    print(f"Anomaly scores: {scores.tolist()[:3]}...")

    print("\n=== USAD (97 features, extended) ===")
    model_ext = USAD(input_dim=97, hidden_dims=[64, 48, 32], latent_dim=20)
    print(model_ext)

    x2 = torch.randn(B, 97)
    scores2 = model_ext.anomaly_score(x2)
    print(f"Scores: {scores2.tolist()[:3]}...")

    print("\nSmoke test passed!")
