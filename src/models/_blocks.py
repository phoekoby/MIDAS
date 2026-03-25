"""
_blocks.py — Shared encoder/decoder building blocks
===========================================================

Used by: attention_fusion_ae, fusion_autoencoder, temporal_fusion_ae.
"""
from __future__ import annotations

import torch.nn as nn


def _encoder_block(in_dim: int, hidden: list[int], out_dim: int) -> nn.Sequential:
    """
    Encoder: Linear -> BN -> LeakyReLU (repeated) -> Linear (no activation).
    BN stabilises training when feature scales vary widely.
    """
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers += [
            nn.Linear(prev, h),
            nn.BatchNorm1d(h),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        ]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def _decoder_block(in_dim: int, hidden: list[int], out_dim: int) -> nn.Sequential:
    """
    Decoder: Linear -> LeakyReLU (repeated) -> Linear (no activation).
    No BN — reconstructed features should preserve their original scale.
    """
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers += [
            nn.Linear(prev, h),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        ]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)
