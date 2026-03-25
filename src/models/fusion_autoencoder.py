"""
fusion_autoencoder.py — Multimodal Fusion Autoencoder (MFA)
===================================================================

Two versions:

  MultimodalFusionAutoencoder (v1, lightweight):
    Audit(18)  → Encoder_A(18→32→8)   → z_a(8)  ┐
    Logs(8)    → Encoder_L(8→8→4)     → z_l(4)  ├→ concat z(36) → FusionMLP → 4 Decoders → x̂
    Metrics(22)→ Encoder_M(22→32→16)  → z_m(16) ┤
    Network(13)→ Encoder_N(13→16→8)   → z_n(8)  ┘
    params: ~7.6k | Loss: MSE

  MultimodalFusionAutoencoderV2 (v2, deeper):
    Audit(18)  → Encoder_A(18→64→32→8)  → z_a(8)  ┐
    Logs(8)    → Encoder_L(8→16→8→4)    → z_l(4)  ├→ concat(36) → FusionMLP(36→64→36) → 4 Decoders → x̂
    Metrics(22)→ Encoder_M(22→64→32→16) → z_m(16) ┤
    Network(13)→ Encoder_N(13→32→16→8)  → z_n(8)  ┘
    params: ~25k | Loss: Huber (delta=1.0)

Training: only on normal windows (label=0).
Detection: score > threshold (F1-optimal on val_normal).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    import numpy as np

# Building blocks (shared via models/_blocks.py)
from src.models._blocks import _decoder_block, _encoder_block
from src.config import (
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    Z_AUDIT,
    Z_FUSION,
    Z_LOGS,
    Z_METRICS,
    Z_NETWORK,
)

# V1: Original (lightweight) — kept for backward compatibility

class MultimodalFusionAutoencoder(nn.Module):
    """
    Multimodal Fusion Autoencoder v1 (лёгкая версия, ~7.6k params).

    Параметры:
        dropout_p: вероятность дропаута в энкодерах (0.0 = выключен)
        fusion_hidden: размер скрытого слоя fusion MLP (None = без MLP)

    Пример использования:
        model = MultimodalFusionAutoencoder()
        x_a = batch[:, :18]
        x_l = batch[:, 18:26]
        x_m = batch[:, 26:48]
        x_n = batch[:, 48:61]
        recon, latents = model(x_a, x_l, x_m, x_n)
        score = model.anomaly_score(x_a, x_l, x_m, x_n)  # (B,)
    """

    def __init__(
        self,
        dropout_p: float = 0.1,
        fusion_hidden: int | None = None,
    ):
        super().__init__()
        self.dropout_p = dropout_p

        # Encoders
        self.enc_audit   = _encoder_block(N_AUDIT,   [32],     Z_AUDIT)    # 18→32→8
        self.enc_logs    = _encoder_block(N_LOGS,    [8],      Z_LOGS)     # 8→8→4
        self.enc_metrics = _encoder_block(N_METRICS, [32],     Z_METRICS)  # 22→32→16
        self.enc_network = _encoder_block(N_NETWORK, [16],     Z_NETWORK)  # 13→16→8

        # Optional Dropout after encoders
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()

        # Optional Fusion MLP (36 → fusion_hidden → 36)
        if fusion_hidden is not None:
            self.fusion_mlp: nn.Module = nn.Sequential(
                nn.Linear(Z_FUSION, fusion_hidden),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Linear(fusion_hidden, Z_FUSION),
            )
        else:
            self.fusion_mlp = nn.Identity()  # просто concat без доп. слоя

        # Decoders (all take full z_fusion = 36 as input)
        self.dec_audit   = _decoder_block(Z_FUSION, [32], N_AUDIT)    # 36→32→18
        self.dec_logs    = _decoder_block(Z_FUSION, [8],  N_LOGS)     # 36→8→8
        self.dec_metrics = _decoder_block(Z_FUSION, [32], N_METRICS)  # 36→32→22
        self.dec_network = _decoder_block(Z_FUSION, [16], N_NETWORK)  # 36→16→13

    # Forward

    def encode(
        self,
        x_audit: torch.Tensor,   # (B, 18)
        x_logs: torch.Tensor,    # (B, 8)
        x_metrics: torch.Tensor, # (B, 22)
        x_network: torch.Tensor, # (B, 13)
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Возвращает (z_fused, (z_a, z_l, z_m, z_n)).
        z_fused: (B, 36)
        """
        z_a = self.dropout(self.enc_audit(x_audit))
        z_l = self.dropout(self.enc_logs(x_logs))
        z_m = self.dropout(self.enc_metrics(x_metrics))
        z_n = self.dropout(self.enc_network(x_network))

        z = torch.cat([z_a, z_l, z_m, z_n], dim=1)  # (B, 36)
        z = self.fusion_mlp(z)
        return z, (z_a, z_l, z_m, z_n)

    def decode(
        self,
        z: torch.Tensor,  # (B, 36)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Возвращает (x̂_audit, x̂_logs, x̂_metrics, x̂_network).
        """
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
    ]:
        """
        Возвращает:
            recon = (x̂_audit, x̂_logs, x̂_metrics, x̂_network)
            latents = (z_a, z_l, z_m, z_n)
        """
        z, latents = self.encode(x_audit, x_logs, x_metrics, x_network)
        recon = self.decode(z)
        return recon, latents

    # Loss

    @staticmethod
    def reconstruction_loss(
        recon: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> torch.Tensor:
        """
        Взвешенная сумма MSE по 4 модальностям (скаляр).
        """
        loss = 0.0
        for x_hat, x, w in zip(recon, inputs, weights):
            loss = loss + w * F.mse_loss(x_hat, x)
        return loss

    def anomaly_score(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
        per_modality: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Оценка аномальности (reconstruction error) для каждого семпла.

        per_modality=False: возвращает (B,) — сумма MSE по модальностям.
        per_modality=True:  возвращает dict {"audit","logs","metrics","network","total"} → (B,)
        """
        self.eval()
        with torch.no_grad():
            recon, _ = self.forward(x_audit, x_logs, x_metrics, x_network)
            inputs = (x_audit, x_logs, x_metrics, x_network)
            names  = ("audit", "logs", "metrics", "network")

            scores = {}
            total = torch.zeros(x_audit.shape[0], device=x_audit.device)
            for name, x_hat, x in zip(names, recon, inputs):
                s = F.mse_loss(x_hat, x, reduction="none").mean(dim=1)  # (B,)
                scores[name] = s
                total = total + s

            scores["total"] = total

        if per_modality:
            return scores
        return scores["total"]

    # Summary

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"MultimodalFusionAutoencoder(\n"
            f"  enc_audit:   {N_AUDIT}->[32]->{Z_AUDIT}\n"
            f"  enc_logs:    {N_LOGS}->[8]->{Z_LOGS}\n"
            f"  enc_metrics: {N_METRICS}->[32]->{Z_METRICS}\n"
            f"  enc_network: {N_NETWORK}->[16]->{Z_NETWORK}\n"
            f"  fusion:      concat({Z_AUDIT},{Z_LOGS},{Z_METRICS},{Z_NETWORK})={Z_FUSION}\n"
            f"  dec_audit:   {Z_FUSION}->[32]->{N_AUDIT}\n"
            f"  dec_logs:    {Z_FUSION}->[8]->{N_LOGS}\n"
            f"  dec_metrics: {Z_FUSION}->[32]->{N_METRICS}\n"
            f"  dec_network: {Z_FUSION}->[16]->{N_NETWORK}\n"
            f"  params: {self.count_parameters():,}\n"
            f"  dropout: {self.dropout_p}\n"
            f")"
        )


# V2: Deep architecture + Fusion MLP + Huber loss (~25k params)

class MultimodalFusionAutoencoderV2(nn.Module):
    """
    Multimodal Fusion Autoencoder v2 (углублённая версия, ~25k params).

    Улучшения по сравнению с v1:
      1. Более глубокие энкодеры (3 слоя вместо 2) — больше ёмкости
      2. Fusion MLP включён по умолчанию (36→64→36) — учит cross-modal взаимодействия
      3. Huber loss вместо MSE — устойчив к spiky anomalies, не «выучивает» редкие выбросы нормы
      4. Deeper decoders — симметричны энкодерам

    Архитектура:
      Audit(18)  → [64→32→8]   ┐
      Logs(8)    → [16→8→4]    ├→ concat(36) → FusionMLP(64) → z(36) → 4 Decoders → x̂
      Metrics(22)→ [64→32→16]  ┤
      Network(13)→ [32→16→8]   ┘
    """

    HUBER_DELTA = 1.0  # граница MSE/MAE для Huber loss

    def __init__(
        self,
        dropout_p: float = 0.1,
        fusion_hidden: int = 64,
    ):
        super().__init__()
        self.dropout_p = dropout_p

        # Encoders (deeper: 3 hidden layers)
        self.enc_audit   = _encoder_block(N_AUDIT,   [64, 32],   Z_AUDIT)    # 18→64→32→8
        self.enc_logs    = _encoder_block(N_LOGS,    [16, 8],    Z_LOGS)     # 8→16→8→4
        self.enc_metrics = _encoder_block(N_METRICS, [64, 32],   Z_METRICS)  # 22→64→32→16
        self.enc_network = _encoder_block(N_NETWORK, [32, 16],   Z_NETWORK)  # 13→32→16→8

        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity()

        # Fusion MLP (always active in v2)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(Z_FUSION, fusion_hidden),
            nn.BatchNorm1d(fusion_hidden),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(fusion_hidden, Z_FUSION),
        )

        # Decoders (deeper: 2 hidden layers, symmetric to encoders)
        self.dec_audit   = _decoder_block(Z_FUSION, [32, 64],  N_AUDIT)    # 36→32→64→18
        self.dec_logs    = _decoder_block(Z_FUSION, [8, 16],   N_LOGS)     # 36→8→16→8
        self.dec_metrics = _decoder_block(Z_FUSION, [32, 64],  N_METRICS)  # 36→32→64→22
        self.dec_network = _decoder_block(Z_FUSION, [16, 32],  N_NETWORK)  # 36→16→32→13

    # Forward

    def encode(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        z_a = self.dropout(self.enc_audit(x_audit))
        z_l = self.dropout(self.enc_logs(x_logs))
        z_m = self.dropout(self.enc_metrics(x_metrics))
        z_n = self.dropout(self.enc_network(x_network))

        z = torch.cat([z_a, z_l, z_m, z_n], dim=1)   # (B, 36)
        z = self.fusion_mlp(z)                          # (B, 36) — learned cross-modal
        return z, (z_a, z_l, z_m, z_n)

    def decode(
        self,
        z: torch.Tensor,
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
    ]:
        z, latents = self.encode(x_audit, x_logs, x_metrics, x_network)
        recon = self.decode(z)
        return recon, latents

    # Loss (Huber)

    @classmethod
    def reconstruction_loss(
        cls,
        recon: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        weights: tuple[float, float, float, float] = (1.0, 2.0, 1.0, 2.0),
    ) -> torch.Tensor:
        """
        Взвешенная сумма Huber loss по 4 модальностям.

        Huber loss = MSE для малых ошибок, MAE для больших (delta=1.0).
        Устойчив к spiky anomalies — не даёт редким нормальным выбросам
        доминировать в градиентах при обучении.

        Веса по умолчанию: Logs и Network удвоены (2.0) — эти модальности
        несут основной сигнал для большинства сценариев атак.
        """
        loss = 0.0
        for x_hat, x, w in zip(recon, inputs, weights):
            loss = loss + w * F.huber_loss(x_hat, x, delta=cls.HUBER_DELTA)
        return loss

    def anomaly_score(
        self,
        x_audit: torch.Tensor,
        x_logs: torch.Tensor,
        x_metrics: torch.Tensor,
        x_network: torch.Tensor,
        per_modality: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Оценка аномальности через Huber error (per-sample).

        Возвращает сумму Huber-ошибок по всем модальностям.
        При per_modality=True — dict с разбивкой по модальностям.
        """
        self.eval()
        with torch.no_grad():
            recon, _ = self.forward(x_audit, x_logs, x_metrics, x_network)
            inputs = (x_audit, x_logs, x_metrics, x_network)
            names  = ("audit", "logs", "metrics", "network")

            scores = {}
            total = torch.zeros(x_audit.shape[0], device=x_audit.device)
            for name, x_hat, x in zip(names, recon, inputs):
                # per-sample Huber: mean over features, then sum over modalities
                s = F.huber_loss(x_hat, x, delta=self.HUBER_DELTA,
                                 reduction="none").mean(dim=1)  # (B,)
                scores[name] = s
                total = total + s

            scores["total"] = total

        if per_modality:
            return scores
        return scores["total"]

    # Summary

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        return (
            f"MultimodalFusionAutoencoderV2(\n"
            f"  enc_audit:   {N_AUDIT}->[64,32]->{Z_AUDIT}\n"
            f"  enc_logs:    {N_LOGS}->[16,8]->{Z_LOGS}\n"
            f"  enc_metrics: {N_METRICS}->[64,32]->{Z_METRICS}\n"
            f"  enc_network: {N_NETWORK}->[32,16]->{Z_NETWORK}\n"
            f"  fusion_mlp:  {Z_FUSION}->64->{Z_FUSION}\n"
            f"  dec_audit:   {Z_FUSION}->[32,64]->{N_AUDIT}\n"
            f"  dec_logs:    {Z_FUSION}->[8,16]->{N_LOGS}\n"
            f"  dec_metrics: {Z_FUSION}->[32,64]->{N_METRICS}\n"
            f"  dec_network: {Z_FUSION}->[16,32]->{N_NETWORK}\n"
            f"  params: {n:,}\n"
            f"  loss: Huber(delta={self.HUBER_DELTA})\n"
            f"  dropout: {self.dropout_p}\n"
            f")"
        )


# Dataset helper (shared between v1 and v2)

class AnomalyDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset для features_labeled.parquet.

    Возвращает (x_audit, x_logs, x_metrics, x_network, label) — тензоры float32.
    Все признаки уже нормализованы внешним StandardScaler.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        features: (N, 61) numpy array, уже нормализованный
        labels:   (N,)    numpy array, 0=normal / 1=attack
        """
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels,   dtype=torch.long)

        self._a_end = N_AUDIT
        self._l_end = N_AUDIT + N_LOGS
        self._m_end = N_AUDIT + N_LOGS + N_METRICS

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        x = self.X[idx]
        return (
            x[:self._a_end],
            x[self._a_end:self._l_end],
            x[self._l_end:self._m_end],
            x[self._m_end:],
            self.y[idx],
        )


# Quick smoke test

if __name__ == "__main__":
    B = 8

    print("=== V1 (original) ===")
    model_v1 = MultimodalFusionAutoencoder(dropout_p=0.1)
    print(model_v1)

    print("\n=== V2 (deep + Huber) ===")
    model_v2 = MultimodalFusionAutoencoderV2(dropout_p=0.1)
    print(model_v2)

    x_a = torch.randn(B, N_AUDIT)
    x_l = torch.randn(B, N_LOGS)
    x_m = torch.randn(B, N_METRICS)
    x_n = torch.randn(B, N_NETWORK)

    recon_v1, _ = model_v1(x_a, x_l, x_m, x_n)
    loss_v1 = MultimodalFusionAutoencoder.reconstruction_loss(recon_v1, (x_a, x_l, x_m, x_n))
    print(f"\nV1 MSE loss (random): {loss_v1.item():.4f}")

    recon_v2, _ = model_v2(x_a, x_l, x_m, x_n)
    loss_v2 = MultimodalFusionAutoencoderV2.reconstruction_loss(recon_v2, (x_a, x_l, x_m, x_n))
    print(f"V2 Huber loss (random): {loss_v2.item():.4f}")

    scores_v2 = model_v2.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
    print("\nV2 anomaly scores (mean per modality):")
    for name, s in scores_v2.items():
        print(f"  {name:<10}: {s.mean().item():.4f}")

    print("\nSmoke test passed!")
