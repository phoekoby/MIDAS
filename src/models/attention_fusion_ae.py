"""
attention_fusion_ae.py — Attention-based Multimodal Fusion Autoencoder
==============================================================================

Replaces concat-fusion with self-attention: each modality receives
dynamic weights based on input data.

References:
  - Multimodal Transformer (Tsai et al., 2019, ACL)
  - Anomaly Transformer (Xu et al., 2022, ICLR)
  - AnomalyBERT (Jeong et al., 2023)

Architecture:
  Encoders → z_a(Z_A), z_l(Z_L), z_m(Z_M), z_n(Z_N)
                         ↓
  Pad to d_attn:  z_a'(d), z_l'(d), z_m'(d), z_n'(d)
                         ↓
  Self-Attention:  Q=K=V = stack → (B, 4, d), n_heads=2
                         ↓
  Flatten:         (B, 4*d) → Linear → z_fused(Z_FUSION)
                         ↓
  Decoders → x̂_a, x̂_l, x̂_m, x̂_n

Key advantage:
  attention_weights (B, 4) provide interpretability —
  they show which modality "voted" for anomaly detection.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models._blocks import _decoder_block, _encoder_block


class AttentionFusionAutoencoder(nn.Module):
    """
    Multimodal Fusion Autoencoder with Self-Attention Fusion.

    Поддерживает произвольные размерности входов через параметры конструктора.
    Работает как с base (61), так и с extended (97) feature sets.

    Args:
        n_audit, n_logs, n_metrics, n_network: input dims per modality
        z_audit, z_logs, z_metrics, z_network: latent dims per modality
        d_attn: attention hidden dim (all modalities projected to this)
        n_heads: number of attention heads
        dropout_p: dropout probability
        huber_delta: Huber loss delta parameter
    """

    def __init__(
        self,
        n_audit: int = 24,
        n_logs: int = 6,
        n_metrics: int = 31,
        n_network: int = 14,
        z_audit: int = 10,
        z_logs: int = 3,
        z_metrics: int = 18,
        z_network: int = 8,
        d_attn: int = 16,
        n_heads: int = 2,
        dropout_p: float = 0.1,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.n_dims = (n_audit, n_logs, n_metrics, n_network)
        self.z_dims = (z_audit, z_logs, z_metrics, z_network)
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.huber_delta = huber_delta
        self.dropout_p = dropout_p
        self.z_fusion = sum(self.z_dims)

        # Encoders (v2-style: 3 hidden layers)
        self.enc_audit   = _encoder_block(n_audit,   [64, 32],  z_audit)
        self.enc_logs    = _encoder_block(n_logs,    [16, 8],   z_logs)
        self.enc_metrics = _encoder_block(n_metrics, [64, 32],  z_metrics)
        self.enc_network = _encoder_block(n_network, [32, 16],  z_network)

        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()

        # Modality projection to common attention dim
        self.proj_audit   = nn.Linear(z_audit,   d_attn)
        self.proj_logs    = nn.Linear(z_logs,    d_attn)
        self.proj_metrics = nn.Linear(z_metrics, d_attn)
        self.proj_network = nn.Linear(z_network, d_attn)

        # Multi-Head Self-Attention
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_attn,
            num_heads=n_heads,
            dropout=dropout_p,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(d_attn)

        # Fusion projection: 4*d_attn → z_fusion
        self.fusion_proj = nn.Sequential(
            nn.Linear(4 * d_attn, 2 * self.z_fusion),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(2 * self.z_fusion, self.z_fusion),
        )

        # Decoders (v2-style: 2 hidden layers)
        self.dec_audit   = _decoder_block(self.z_fusion, [32, 64],  n_audit)
        self.dec_logs    = _decoder_block(self.z_fusion, [8, 16],   n_logs)
        self.dec_metrics = _decoder_block(self.z_fusion, [32, 64],  n_metrics)
        self.dec_network = _decoder_block(self.z_fusion, [16, 32],  n_network)

        # Stored attention weights (for interpretability)
        self._last_attn_weights: torch.Tensor | None = None

    def encode(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
        """
        Returns:
            z_fused: (B, z_fusion) — fused latent
            latents: (z_a, z_l, z_m, z_n) — per-modality latents
            attn_weights: (B, 4) — mean attention weights per modality
        """
        # Validate input shapes
        expected = self.n_dims  # (n_audit, n_logs, n_metrics, n_network)
        actual = (x_audit.shape[1], x_logs.shape[1], x_metrics.shape[1], x_network.shape[1])
        if actual != expected:
            raise ValueError(f"Input dimension mismatch: expected {expected}, got {actual}")

        # Encode each modality
        z_a = self.dropout(self.enc_audit(x_audit))
        z_l = self.dropout(self.enc_logs(x_logs))
        z_m = self.dropout(self.enc_metrics(x_metrics))
        z_n = self.dropout(self.enc_network(x_network))

        # Project to common attention dimension
        p_a = self.proj_audit(z_a)    # (B, d_attn)
        p_l = self.proj_logs(z_l)
        p_m = self.proj_metrics(z_m)
        p_n = self.proj_network(z_n)

        # Stack as sequence: (B, 4, d_attn)
        tokens = torch.stack([p_a, p_l, p_m, p_n], dim=1)

        # Self-attention
        attn_out, attn_weights_raw = self.self_attn(
            tokens, tokens, tokens,
            need_weights=True,
        )
        # attn_weights_raw: (B, n_heads, 4, 4) or (B, 4, 4) depending on PyTorch version
        attn_out = self.attn_norm(attn_out + tokens)  # residual connection

        # Average over heads if multi-head returns (B, n_heads, 4, 4)
        if attn_weights_raw.dim() == 4:
            attn_avg = attn_weights_raw.mean(dim=1)  # (B, 4, 4)
        else:
            attn_avg = attn_weights_raw  # (B, 4, 4) — already averaged

        # Per-modality attention importance: how much attention each modality RECEIVES = column mean
        attn_importance = attn_avg.mean(dim=1)  # (B, 4)

        self._last_attn_weights = attn_importance.detach()

        # Flatten and project to fusion latent
        attn_flat = attn_out.reshape(attn_out.shape[0], -1)  # (B, 4*d_attn)
        z_fused = self.fusion_proj(attn_flat)  # (B, z_fusion)

        return z_fused, (z_a, z_l, z_m, z_n), attn_importance

    def decode(
        self, z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.dec_audit(z),
            self.dec_logs(z),
            self.dec_metrics(z),
            self.dec_network(z),
        )

    def forward(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
    ]:
        """
        Returns:
            recon: (x̂_audit, x̂_logs, x̂_metrics, x̂_network)
            latents: (z_a, z_l, z_m, z_n)
            attn_weights: (B, 4) — per-modality attention importance
        """
        z, latents, attn_w = self.encode(x_audit, x_logs, x_metrics, x_network)
        recon = self.decode(z)
        return recon, latents, attn_w

    # Loss

    def reconstruction_loss(
        self,
        recon: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 2.0),
    ) -> torch.Tensor:
        """Weighted Huber loss across 4 modalities."""
        loss = 0.0
        for x_hat, x, w in zip(recon, inputs, weights):
            loss = loss + w * F.huber_loss(x_hat, x, delta=self.huber_delta)
        return loss

    # Anomaly scoring

    def anomaly_score(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
        per_modality: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Anomaly score with optional per-modality breakdown.

        Returns dict with keys: audit, logs, metrics, network, total, attn_weights
        """
        self.eval()
        with torch.no_grad():
            recon, _, attn_w = self.forward(x_audit, x_logs, x_metrics, x_network)
            inputs = (x_audit, x_logs, x_metrics, x_network)
            names = ("audit", "logs", "metrics", "network")

            scores = {}
            total = torch.zeros(x_audit.shape[0], device=x_audit.device)
            for name, x_hat, x in zip(names, recon, inputs):
                s = F.huber_loss(
                    x_hat, x, delta=self.huber_delta, reduction="none"
                ).mean(dim=1)
                scores[name] = s
                total = total + s

            scores["total"] = total
            scores["attn_weights"] = attn_w  # (B, 4)

        if per_modality:
            return scores
        return scores["total"]

    # Adaptive anomaly scoring (MAX-NORM)

    def calibrate_thresholds(
        self,
        dataloader: DataLoader,
        device: torch.device | str = "cpu",
        percentile: float = 95.0,
        exclude_logs: bool = False,
    ) -> None:
        """
        Calibrate per-modality thresholds on validation normal data.

        Computes the ``percentile``-th percentile of per-modality
        reconstruction errors and stores them as registered buffers
        (saved with checkpoint, moved with ``.to(device)``).

        Args:
            dataloader: DataLoader of NORMAL validation samples
            device: computation device
            percentile: threshold percentile (default 95)
            exclude_logs: set logs threshold to inf (exclude from scoring)
        """
        self.eval()
        per_mod: dict[str, list[torch.Tensor]] = {
            "audit": [], "logs": [], "metrics": [], "network": [],
        }
        names = ("audit", "logs", "metrics", "network")

        with torch.no_grad():
            for batch in dataloader:
                x_a = batch[0].to(device)
                x_l = batch[1].to(device)
                x_m = batch[2].to(device)
                x_n = batch[3].to(device)
                recon, _, _ = self.forward(x_a, x_l, x_m, x_n)
                for name, x_hat, x in zip(names, recon, (x_a, x_l, x_m, x_n)):
                    s = F.huber_loss(
                        x_hat, x, delta=self.huber_delta, reduction="none",
                    ).mean(dim=1)
                    per_mod[name].append(s.cpu())

        thresholds = []
        for name in names:
            all_scores = torch.cat(per_mod[name]).numpy()
            thr = max(float(np.percentile(all_scores, percentile)), 1e-8)
            if exclude_logs and name == "logs":
                thr = float("inf")
            thresholds.append(thr)

        thr_tensor = torch.tensor(thresholds, dtype=torch.float32)
        if hasattr(self, "_modality_thresholds"):
            self._modality_thresholds.copy_(thr_tensor)
        else:
            self.register_buffer("_modality_thresholds", thr_tensor)

        print(f"  Calibrated thresholds (p{percentile:.0f}): "
              f"audit={thresholds[0]:.6f}  logs={thresholds[1]:.6f}  "
              f"metrics={thresholds[2]:.6f}  network={thresholds[3]:.6f}")

    def anomaly_score_adaptive(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
        per_modality: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        MAX-NORM anomaly scoring — fixes fusion dilution.

        Instead of summing per-modality errors (which dilutes unimodal
        signals), normalises each modality's error by its calibrated
        threshold and takes the **maximum**.  If ANY single modality is
        anomalous the score is high, regardless of other modalities.

        Requires ``calibrate_thresholds()`` to have been called first.

        Returns:
            per_modality=False → (B,) max-norm scores
            per_modality=True  → dict with per-modality scores, total,
                max_norm, dominant_modality, norm_scores, attn_weights
        """
        if not hasattr(self, "_modality_thresholds"):
            raise RuntimeError(
                "Call calibrate_thresholds() before anomaly_score_adaptive()"
            )

        self.eval()
        with torch.no_grad():
            recon, _, attn_w = self.forward(
                x_audit, x_logs, x_metrics, x_network,
            )
            inputs = (x_audit, x_logs, x_metrics, x_network)
            names = ("audit", "logs", "metrics", "network")

            scores: dict[str, torch.Tensor] = {}
            raw_errors = []
            for name, x_hat, x in zip(names, recon, inputs):
                s = F.huber_loss(
                    x_hat, x, delta=self.huber_delta, reduction="none",
                ).mean(dim=1)
                scores[name] = s
                raw_errors.append(s)

            # (B, 4)
            error_matrix = torch.stack(raw_errors, dim=1)
            thresholds = self._modality_thresholds.to(error_matrix.device)
            norm_scores = error_matrix / thresholds.unsqueeze(0)

            # MAX-NORM: strongest modality signal wins
            max_norm_scores, dominant_idx = norm_scores.max(dim=1)

            scores["total"] = error_matrix.sum(dim=1)
            scores["max_norm"] = max_norm_scores
            scores["dominant_modality"] = dominant_idx
            scores["attn_weights"] = attn_w
            scores["norm_scores"] = norm_scores

        if per_modality:
            return scores
        return scores["max_norm"]

    def get_attention_weights(self) -> torch.Tensor | None:
        """Return last computed attention weights (B, 4)."""
        return self._last_attn_weights

    # Summary

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        n_a, n_l, n_m, n_n = self.n_dims
        z_a, z_l, z_m, z_n = self.z_dims
        return (
            f"AttentionFusionAutoencoder(\n"
            f"  enc_audit:   {n_a}->[64,32]->{z_a}\n"
            f"  enc_logs:    {n_l}->[16,8]->{z_l}\n"
            f"  enc_metrics: {n_m}->[64,32]->{z_m}\n"
            f"  enc_network: {n_n}->[32,16]->{z_n}\n"
            f"  attention:   d={self.d_attn}, heads={self.n_heads}\n"
            f"  fusion:      4*{self.d_attn} -> {self.z_fusion}\n"
            f"  params:      {n:,}\n"
            f"  loss:        Huber(delta={self.huber_delta})\n"
            f")"
        )


# Dataset helper (supports dynamic dimensions)

class AnomalyDatasetExt(torch.utils.data.Dataset):
    """
    PyTorch Dataset for extended features (supports both 61 and 97 features).
    Splits features by modality based on provided dimension tuple.
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        modality_dims: tuple[int, int, int, int] = (18, 8, 22, 13),
    ):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)
        self.dims = modality_dims

        # Compute split indices
        self._splits = []
        acc = 0
        for d in modality_dims:
            self._splits.append((acc, acc + d))
            acc += d

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx]
        parts = tuple(x[s:e] for s, e in self._splits)
        return (*parts, self.y[idx])


# Smoke test

if __name__ == "__main__":
    B = 8

    # Test with base dimensions (61 features)
    print("=== AttentionFusionAE (base: 61 features) ===")
    model = AttentionFusionAutoencoder()
    print(model)

    x_a = torch.randn(B, 18)
    x_l = torch.randn(B, 8)
    x_m = torch.randn(B, 22)
    x_n = torch.randn(B, 13)

    recon, latents, attn_w = model(x_a, x_l, x_m, x_n)
    loss = model.reconstruction_loss(recon, (x_a, x_l, x_m, x_n))
    print(f"Loss: {loss.item():.4f}")
    print(f"Attention weights shape: {attn_w.shape}")
    print(f"Attention weights (sample 0): {attn_w[0].tolist()}")

    scores = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
    per_mod = {k: round(v.mean().item(), 4) for k, v in scores.items() if k != "attn_weights"}
    print(f"Per-modality scores: {per_mod}")

    # Test with extended dimensions (97 features)
    from src.config import (
        N_AUDIT_EXT,
        N_LOGS_EXT,
        N_METRICS_EXT,
        N_NETWORK_EXT,
        Z_AUDIT_EXT,
        Z_LOGS_EXT,
        Z_METRICS_EXT,
        Z_NETWORK_EXT,
    )
    print(f"\n=== AttentionFusionAE (extended: {N_AUDIT_EXT+N_LOGS_EXT+N_METRICS_EXT+N_NETWORK_EXT} features) ===")
    model_ext = AttentionFusionAutoencoder(
        n_audit=N_AUDIT_EXT, n_logs=N_LOGS_EXT,
        n_metrics=N_METRICS_EXT, n_network=N_NETWORK_EXT,
        z_audit=Z_AUDIT_EXT, z_logs=Z_LOGS_EXT,
        z_metrics=Z_METRICS_EXT, z_network=Z_NETWORK_EXT,
        d_attn=20, n_heads=2,
    )
    print(model_ext)

    x_a2 = torch.randn(B, N_AUDIT_EXT)
    x_l2 = torch.randn(B, N_LOGS_EXT)
    x_m2 = torch.randn(B, N_METRICS_EXT)
    x_n2 = torch.randn(B, N_NETWORK_EXT)

    recon2, _, attn_w2 = model_ext(x_a2, x_l2, x_m2, x_n2)
    loss2 = model_ext.reconstruction_loss(recon2, (x_a2, x_l2, x_m2, x_n2))
    print(f"Loss: {loss2.item():.4f}")
    print(f"Attention weights (sample 0): {attn_w2[0].tolist()}")

    print("\nSmoke test passed!")
