"""
temporal_fusion_ae.py — Temporal Multimodal Fusion Autoencoder (TMFA)
=============================================================================

Extension of MFA-v2 with LSTM-encoded temporal sequences.

Motivation
----------
Static MFA processes each 1-minute window independently.
Many attacks have distinct temporal patterns:
  - s5_exec_storm:     ramp-up of exec events over 5+ minutes
  - s3_privileged_pod: audit spike after quiet period
  - s4_network_scan:   sustained SYN packet pattern > 3 windows
  - s1_cryptominer:    gradual CPU load increase

TMFA takes a sequence of T consecutive windows as input,
passes each modality through an LSTM, then uses the final
hidden state h_T as a "compressed temporal representation" —
followed by MFA-v2 architecture (Fusion MLP + Decoders).

Реконструируется только последнее окно t=T, что позволяет модели «знать»
историю без необходимости декодировать весь ряд.

Архитектура
-----------
  Для каждой модальности m:
    x_m: (B, T, D_m) → LSTM_m(D_m, hidden_m) → h_m: (B, hidden_m)
    Encoder_m(h_m)   → z_m: (B, Z_m)

  Fusion:
    z = concat(z_a, z_l, z_m, z_n): (B, 36)
    z = FusionMLP(z):               (B, 36)

  Decoder (реконструирует x[T]):
    x̂_m = Decoder_m(z): (B, D_m)

  Loss:
    Huber(x[T], x̂) — только по последнему шагу, усреднённый по 4 модальностям

Использование
-------------
    # Подготовка: создать последовательности длины T из временного ряда
    dataset = TemporalAnomalyDataset(features, labels, seq_len=5)
    # features: (N, 61), temporally sorted — sorted by window_start!

    model = TemporalFusionAutoencoder(seq_len=5)
    # Батч: 5 тензоров (B, T, D_m) + (B, T, D_m) + ... + labels
    score = model.anomaly_score(x_a_seq, x_l_seq, x_m_seq, x_n_seq)  # (B,)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Shared encoder/decoder block builders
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

# LSTM per-modality temporal encoder

class ModalityLSTM(nn.Module):
    """
    Однослойный LSTM для одной модальности.

    Вход:  (B, T, D_in)
    Выход: (B, hidden_size) — последнее скрытое состояние h_T
    """

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,  # dropout только между слоями LSTM (у нас 1 слой)
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D_in) → h_T: (B, hidden_size)"""
        _, (h_n, _) = self.lstm(x)   # h_n: (1, B, hidden_size)
        h_T = h_n.squeeze(0)          # (B, hidden_size)
        return self.dropout(h_T)


class ModalityGRU(nn.Module):
    """
    Однослойный GRU для одной модальности.

    GRU — более лёгкая альтернатива LSTM (меньше параметров, быстрее сходимость).
    Используется в TemporalFusionAutoencoder(rnn_type="gru") для ablation study.

    Вход:  (B, T, D_in)
    Выход: (B, hidden_size) — последнее скрытое состояние h_T
    """

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D_in) → h_T: (B, hidden_size)"""
        _, h_n = self.gru(x)          # h_n: (1, B, hidden_size)
        h_T = h_n.squeeze(0)          # (B, hidden_size)
        return self.dropout(h_T)


# Main model

class TemporalFusionAutoencoder(nn.Module):
    """
    Temporal Multimodal Fusion Autoencoder (TMFA).

    Параметры:
        seq_len:       T — длина входной последовательности (окон)
        dropout_p:     вероятность dropout в LSTM и MLP-энкодерах
        fusion_hidden: размер Fusion MLP (по умолчанию 64)

    Поток данных:
        x_a: (B, T, 18) → LSTM_a(18→18) → h_a(B,18) → Enc_a → z_a(B,8)
        x_l: (B, T, 8)  → LSTM_l(8→8)   → h_l(B,8)  → Enc_l → z_l(B,4)
        x_m: (B, T, 22) → LSTM_m(22→22) → h_m(B,22) → Enc_m → z_m(B,16)
        x_n: (B, T, 13) → LSTM_n(13→13) → h_n(B,13) → Enc_n → z_n(B,8)
        concat(36) → FusionMLP → z(36)
        z → [Dec_a, Dec_l, Dec_m, Dec_n] → x̂ (last timestep only)
    """

    HUBER_DELTA = 1.0

    def __init__(
        self,
        seq_len: int = 5,
        dropout_p: float = 0.1,
        fusion_hidden: int = 64,
        rnn_type: str = "lstm",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.dropout_p = dropout_p
        self.rnn_type = rnn_type.lower()

        # Per-modality temporal encoders
        # hidden_size = input_size (maintain dimensionality for the MLP encoder)
        RNNClass = ModalityGRU if self.rnn_type == "gru" else ModalityLSTM
        self.rnn_audit   = RNNClass(N_AUDIT,   N_AUDIT,   dropout_p)
        self.rnn_logs    = RNNClass(N_LOGS,    N_LOGS,    dropout_p)
        self.rnn_metrics = RNNClass(N_METRICS, N_METRICS, dropout_p)
        self.rnn_network = RNNClass(N_NETWORK, N_NETWORK, dropout_p)

        # MLP encoders (same deep arch as MFA-v2)
        self.enc_audit   = _encoder_block(N_AUDIT,   [64, 32],   Z_AUDIT)
        self.enc_logs    = _encoder_block(N_LOGS,    [16, 8],    Z_LOGS)
        self.enc_metrics = _encoder_block(N_METRICS, [64, 32],   Z_METRICS)
        self.enc_network = _encoder_block(N_NETWORK, [32, 16],   Z_NETWORK)

        self.enc_dropout = nn.Dropout(p=dropout_p)

        # Fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(Z_FUSION, fusion_hidden),
            nn.BatchNorm1d(fusion_hidden),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(fusion_hidden, Z_FUSION),
        )

        # Decoders (reconstruct last timestep x[T])
        self.dec_audit   = _decoder_block(Z_FUSION, [32, 64],  N_AUDIT)
        self.dec_logs    = _decoder_block(Z_FUSION, [8, 16],   N_LOGS)
        self.dec_metrics = _decoder_block(Z_FUSION, [32, 64],  N_METRICS)
        self.dec_network = _decoder_block(Z_FUSION, [16, 32],  N_NETWORK)

    # Forward

    def encode(
        self,
        x_audit:   torch.Tensor,   # (B, T, 18)
        x_logs:    torch.Tensor,   # (B, T, 8)
        x_metrics: torch.Tensor,   # (B, T, 22)
        x_network: torch.Tensor,   # (B, T, 13)
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Возвращает (z_fused, (z_a, z_l, z_m, z_n)).
        z_fused: (B, 36)
        """
        # RNN temporal compression → (B, D_m)
        h_a = self.rnn_audit(x_audit)
        h_l = self.rnn_logs(x_logs)
        h_m = self.rnn_metrics(x_metrics)
        h_n = self.rnn_network(x_network)

        # MLP encoding
        z_a = self.enc_dropout(self.enc_audit(h_a))
        z_l = self.enc_dropout(self.enc_logs(h_l))
        z_m = self.enc_dropout(self.enc_metrics(h_m))
        z_n = self.enc_dropout(self.enc_network(h_n))

        z = torch.cat([z_a, z_l, z_m, z_n], dim=1)   # (B, 36)
        z = self.fusion_mlp(z)                          # (B, 36)
        return z, (z_a, z_l, z_m, z_n)

    def decode(
        self,
        z: torch.Tensor,  # (B, 36)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstructs last timestep features."""
        return (
            self.dec_audit(z),
            self.dec_logs(z),
            self.dec_metrics(z),
            self.dec_network(z),
        )

    def forward(
        self,
        x_audit:   torch.Tensor,  # (B, T, 18)
        x_logs:    torch.Tensor,  # (B, T, 8)
        x_metrics: torch.Tensor,  # (B, T, 22)
        x_network: torch.Tensor,  # (B, T, 13)
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """
        Возвращает (recon, latents).
        recon = (x̂_a, x̂_l, x̂_m, x̂_n) — реконструкция последнего окна (B, D_m)
        latents = (z_a, z_l, z_m, z_n)
        """
        z, latents = self.encode(x_audit, x_logs, x_metrics, x_network)
        recon = self.decode(z)
        return recon, latents

    # Loss

    @classmethod
    def reconstruction_loss(
        cls,
        recon:  tuple[torch.Tensor, ...],
        inputs: tuple[torch.Tensor, ...],   # LAST timestep: (B, D_m)
        weights: tuple[float, float, float, float] = (1.0, 2.0, 1.0, 2.0),
    ) -> torch.Tensor:
        """
        Взвешенная Huber loss по 4 модальностям.
        inputs — это x[:, -1, :] (последний шаг последовательности).
        """
        loss = 0.0
        for x_hat, x, w in zip(recon, inputs, weights):
            loss = loss + w * F.huber_loss(x_hat, x, delta=cls.HUBER_DELTA)
        return loss

    def anomaly_score(
        self,
        x_audit:   torch.Tensor,  # (B, T, 18)
        x_logs:    torch.Tensor,  # (B, T, 8)
        x_metrics: torch.Tensor,  # (B, T, 22)
        x_network: torch.Tensor,  # (B, T, 13)
        per_modality: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Anomaly score = Huber reconstruction error on last timestep.
        """
        self.eval()
        with torch.no_grad():
            recon, _ = self.forward(x_audit, x_logs, x_metrics, x_network)
            # targets = last timestep of each modality sequence
            last = (
                x_audit[:, -1, :],
                x_logs[:, -1, :],
                x_metrics[:, -1, :],
                x_network[:, -1, :],
            )
            names = ("audit", "logs", "metrics", "network")
            scores = {}
            total = torch.zeros(x_audit.shape[0], device=x_audit.device)
            for name, x_hat, x in zip(names, recon, last):
                s = F.huber_loss(x_hat, x, delta=self.HUBER_DELTA,
                                 reduction="none").mean(dim=1)  # (B,)
                scores[name] = s
                total = total + s
            scores["total"] = total

        if per_modality:
            return scores
        return scores["total"]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        n = self.count_parameters()
        rnn = self.rnn_type.upper()
        return (
            f"TemporalFusionAutoencoder(\n"
            f"  rnn_type: {rnn}\n"
            f"  seq_len: {self.seq_len}\n"
            f"  {rnn.lower()}_audit:   (B,T,{N_AUDIT})→(B,{N_AUDIT})\n"
            f"  {rnn.lower()}_logs:    (B,T,{N_LOGS})→(B,{N_LOGS})\n"
            f"  {rnn.lower()}_metrics: (B,T,{N_METRICS})→(B,{N_METRICS})\n"
            f"  {rnn.lower()}_network: (B,T,{N_NETWORK})→(B,{N_NETWORK})\n"
            f"  enc_audit:   {N_AUDIT}->[64,32]->{Z_AUDIT}\n"
            f"  enc_metrics: {N_METRICS}->[64,32]->{Z_METRICS}\n"
            f"  fusion_mlp:  {Z_FUSION}->64->{Z_FUSION}\n"
            f"  params: {n:,}\n"
            f"  loss: Huber(delta={self.HUBER_DELTA})\n"
            f")"
        )


# Dataset helper: sliding-window sequences

class TemporalAnomalyDataset(torch.utils.data.Dataset):
    """
    Dataset для TMFA: создаёт скользящие окна длины T из временного ряда.

    ВАЖНО: features и labels должны быть отсортированы по времени (window_start)!
    Для одного namespace — использовать только непрерывные куски (без гэпов > 5 мин).

    Каждый сэмпл — последовательность T окон:
      x_audit:   (T, 18)
      x_logs:    (T, 8)
      x_metrics: (T, 22)
      x_network: (T, 13)
      label:     scalar (метка ПОСЛЕДНЕГО окна в последовательности)

    Аномалия определяется по последнему окну последовательности.
    Это позволяет обнаруживать атаки «с контекстом» предыдущих T-1 минут.

    Параметры:
        features:  (N, 61) numpy array, нормализованный, ОТСОРТИРОВАННЫЙ по времени
        labels:    (N,) numpy array
        seq_len:   T — длина последовательности (рекомендуется 5)
        step:      шаг скользящего окна (1 = плотная выборка, seq_len = без перекрытий)
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        seq_len: int = 5,
        step: int = 1,
    ):

        self.seq_len = seq_len
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels,   dtype=torch.long)

        self._a_end = N_AUDIT
        self._l_end = N_AUDIT + N_LOGS
        self._m_end = N_AUDIT + N_LOGS + N_METRICS

        # Индексы последних элементов последовательностей
        N = len(features)
        self.indices = list(range(seq_len - 1, N, step))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        end_idx = self.indices[idx]
        start_idx = end_idx - self.seq_len + 1

        seq = self.X[start_idx : end_idx + 1]  # (T, 61)

        x_a = seq[:, :self._a_end]               # (T, 18)
        x_l = seq[:, self._a_end:self._l_end]    # (T, 8)
        x_m = seq[:, self._l_end:self._m_end]    # (T, 22)
        x_n = seq[:, self._m_end:]               # (T, 13)

        label = self.y[end_idx]                   # метка последнего окна

        return x_a, x_l, x_m, x_n, label


# Quick smoke test

if __name__ == "__main__":
    import numpy as np

    T, B = 5, 8

    print("=== TemporalFusionAutoencoder ===")
    model = TemporalFusionAutoencoder(seq_len=T, dropout_p=0.1)
    print(model)

    # Simulate batch of sequential windows
    x_a = torch.randn(B, T, N_AUDIT)
    x_l = torch.randn(B, T, N_LOGS)
    x_m = torch.randn(B, T, N_METRICS)
    x_n = torch.randn(B, T, N_NETWORK)

    recon, latents = model(x_a, x_l, x_m, x_n)
    last = (x_a[:, -1, :], x_l[:, -1, :], x_m[:, -1, :], x_n[:, -1, :])
    loss = TemporalFusionAutoencoder.reconstruction_loss(recon, last)
    print(f"\nHuber loss (random): {loss.item():.4f}")

    scores = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
    print("Anomaly scores (mean per modality):")
    for name, s in scores.items():
        print(f"  {name:<10}: {s.mean().item():.4f}")

    # Dataset test
    print("\n=== TemporalAnomalyDataset ===")
    N = 1000
    features = np.random.randn(N, 61).astype(np.float32)
    labels = np.zeros(N, dtype=np.int64)
    labels[500:510] = 1

    dataset = TemporalAnomalyDataset(features, labels, seq_len=T)
    print(f"Dataset size: {len(dataset)} (from {N} windows with T={T})")
    sample = dataset[0]
    print(f"Sample shapes: {[s.shape for s in sample[:-1]]}, label={sample[-1].item()}")

    print("\nSmoke test passed!")
