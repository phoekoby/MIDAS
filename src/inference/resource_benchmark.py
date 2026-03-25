"""
resource_benchmark.py -- CPU/RAM/Latency benchmark for all models
=========================================================================

Measures model size, parameter count, peak RSS memory, single-window and
batch inference latency, and throughput for each saved model.

All measurements are on CPU for fair comparison.

Outputs:
  - saved/resource_benchmark.csv
  - Pretty-printed table to stdout

Usage:
    python -m models.resource_benchmark
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    SAVE_DIR,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    N_TOTAL,
    Z_AUDIT,
    Z_LOGS,
    Z_METRICS,
    Z_NETWORK,
)

DEVICE = torch.device("cpu")
WARMUP = 50
N_SINGLE = 1000
N_BATCH = 200
BATCH_SIZE = 512


def count_parameters(model: nn.Module) -> int:
    """Count total trainable + non-trainable parameters."""
    return sum(p.numel() for p in model.parameters())


def get_rss_mb() -> float:
    """Current process RSS in MB."""
    return psutil.Process().memory_info().rss / (1024 * 1024)


def file_size_bytes(path: str) -> int:
    """File size in bytes."""
    return os.path.getsize(path)


def make_flat_input(batch_size: int) -> torch.Tensor:
    """Create random flat input (B, N_TOTAL)."""
    return torch.randn(batch_size, N_TOTAL, device=DEVICE)


def make_modality_inputs(batch_size: int) -> tuple[torch.Tensor, ...]:
    """Create random per-modality inputs."""
    return (
        torch.randn(batch_size, N_AUDIT, device=DEVICE),
        torch.randn(batch_size, N_LOGS, device=DEVICE),
        torch.randn(batch_size, N_METRICS, device=DEVICE),
        torch.randn(batch_size, N_NETWORK, device=DEVICE),
    )


def benchmark_inference(
    score_fn,
    input_fn,
    n_warmup: int = WARMUP,
    n_iter: int = N_SINGLE,
) -> dict:
    """Benchmark a scoring function.

    Args:
        score_fn: callable that takes inputs and returns scores
        input_fn: callable that returns inputs for one call
        n_warmup: warmup iterations (not timed)
        n_iter: timed iterations

    Returns:
        dict with mean_ms, std_ms, p99_ms
    """
    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            score_fn(input_fn())

    # Timed
    times = []
    for _ in range(n_iter):
        inp = input_fn()
        t0 = time.perf_counter()
        with torch.no_grad():
            score_fn(inp)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    times = np.array(times)
    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "p99_ms": float(np.percentile(times, 99)),
    }


# Model loading helpers

def load_attention_mfa():
    """Load Attention-MFA (base)."""
    from src.models.attention_fusion_ae import AttentionFusionAutoencoder

    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2
    model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    ).to(DEVICE)
    path = os.path.join(SAVE_DIR, "attn_ae_base.pt")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, path


def load_deepsad():
    """Load DeepSAD variant."""
    from src.models.attention_fusion_ae import AttentionFusionAutoencoder

    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2
    model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    ).to(DEVICE)
    path = os.path.join(SAVE_DIR, "attn_ae_deepsad.pt")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, path


def load_usad():
    """Load USAD model."""
    from src.models.usad import USAD

    model = USAD(input_dim=N_TOTAL).to(DEVICE)
    path = os.path.join(SAVE_DIR, "usad_base.pt")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, path


def load_early_fusion():
    """Load Early Fusion AE."""
    from src.models.early_fusion_ae import EarlyFusionAutoencoder

    model = EarlyFusionAutoencoder(n_features=N_TOTAL).to(DEVICE)
    path = os.path.join(SAVE_DIR, "early_fusion_base.pt")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, path


def load_anomaly_transformer():
    """Load AnomalyTransformer."""
    from src.models.anomaly_transformer import AnomalyTransformer

    model = AnomalyTransformer(n_features=N_TOTAL).to(DEVICE)
    path = os.path.join(SAVE_DIR, "anomaly_transformer.pt")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, path


def load_temporal_prediction():
    """Load Temporal Prediction model."""
    from src.models.attention_fusion_ae import AttentionFusionAutoencoder
    from src.models.temporal_prediction import TemporalPredictionAE

    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2
    base = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    )
    model = TemporalPredictionAE(base).to(DEVICE)
    path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, path


# Score function wrappers

def score_modality_model(model):
    """Returns a scoring fn for modality-input models (Attention-MFA, DeepSAD)."""
    def fn(inputs):
        x_a, x_l, x_m, x_n = inputs
        return model.anomaly_score(x_a, x_l, x_m, x_n)
    return fn


def score_flat_model(model):
    """Returns a scoring fn for flat-input models (USAD, EarlyFusion, AnomalyTransformer)."""
    def fn(x):
        return model.anomaly_score(x)
    return fn


def score_anomaly_transformer(model):
    """Returns a scoring fn for AnomalyTransformer (uses pointwise variant)."""
    def fn(x):
        return model.anomaly_score_pointwise(x)
    return fn


def score_temporal_model(model):
    """Returns a scoring fn for TemporalPrediction (needs t and t+1 inputs)."""
    def fn(inputs):
        x_a, x_l, x_m, x_n = inputs[:4]
        x_a2, x_l2, x_m2, x_n2 = inputs[4:]
        return model.anomaly_score_temporal(x_a, x_l, x_m, x_n, x_a2, x_l2, x_m2, x_n2)
    return fn


# Main

MODEL_SPECS = [
    {
        "name": "Attention-MFA",
        "loader": load_attention_mfa,
        "input_type": "modality",
        "score_wrapper": score_modality_model,
    },
    {
        "name": "DeepSAD",
        "loader": load_deepsad,
        "input_type": "modality",
        "score_wrapper": score_modality_model,
    },
    {
        "name": "USAD",
        "loader": load_usad,
        "input_type": "flat",
        "score_wrapper": score_flat_model,
    },
    {
        "name": "Early Fusion AE",
        "loader": load_early_fusion,
        "input_type": "flat",
        "score_wrapper": score_flat_model,
    },
    {
        "name": "AnomalyTransformer",
        "loader": load_anomaly_transformer,
        "input_type": "flat",
        "score_wrapper": score_anomaly_transformer,
    },
    {
        "name": "Temporal Prediction",
        "loader": load_temporal_prediction,
        "input_type": "temporal",
        "score_wrapper": score_temporal_model,
    },
]


def make_input_fn(input_type: str, batch_size: int):
    """Return a callable that generates random inputs for the given input type."""
    if input_type == "modality":
        return lambda: make_modality_inputs(batch_size)
    elif input_type == "flat":
        return lambda: make_flat_input(batch_size)
    elif input_type == "temporal":
        # Temporal model needs (t, t+1) modality pairs = 8 tensors
        return lambda: make_modality_inputs(batch_size) + make_modality_inputs(batch_size)
    else:
        raise ValueError(f"Unknown input type: {input_type}")


def main():
    print("=" * 80)
    print("RESOURCE BENCHMARK -- CPU-only, fair comparison")
    print("=" * 80)
    print(f"Device: {DEVICE}")
    print(f"Single-window iterations: {N_SINGLE} (+ {WARMUP} warmup)")
    print(f"Batch iterations: {N_BATCH} (batch_size={BATCH_SIZE})")
    print()

    rows = []

    for spec in MODEL_SPECS:
        name = spec["name"]
        pt_path = os.path.join(SAVE_DIR, "placeholder")  # will be set by loader

        print(f"\n--- {name} ---")

        # Force GC before measuring memory
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        rss_before = get_rss_mb()

        # Load model
        try:
            model, pt_path = spec["loader"]()
        except FileNotFoundError:
            print(f"  SKIPPED: model file not found")
            continue
        except Exception as e:
            print(f"  SKIPPED: {e}")
            continue

        rss_after = get_rss_mb()
        rss_delta = rss_after - rss_before

        n_params = count_parameters(model)
        disk_bytes = file_size_bytes(pt_path)
        disk_mb = disk_bytes / (1024 * 1024)

        print(f"  File: {os.path.basename(pt_path)}")
        print(f"  Parameters: {n_params:,}")
        print(f"  Disk size: {disk_mb:.2f} MB")
        print(f"  RSS delta: {rss_delta:.1f} MB (peak RSS: {rss_after:.1f} MB)")

        score_fn = spec["score_wrapper"](model)

        # Single-window latency (batch_size=1)
        input_fn_single = make_input_fn(spec["input_type"], 1)
        single = benchmark_inference(score_fn, input_fn_single, n_warmup=WARMUP, n_iter=N_SINGLE)
        print(f"  Single-window latency: {single['mean_ms']:.3f} +/- {single['std_ms']:.3f} ms "
              f"(p99: {single['p99_ms']:.3f} ms)")

        # Batch latency (batch_size=512)
        input_fn_batch = make_input_fn(spec["input_type"], BATCH_SIZE)
        batch = benchmark_inference(score_fn, input_fn_batch, n_warmup=WARMUP // 2, n_iter=N_BATCH)
        throughput = BATCH_SIZE / (batch["mean_ms"] / 1000)
        print(f"  Batch latency (B={BATCH_SIZE}): {batch['mean_ms']:.3f} +/- {batch['std_ms']:.3f} ms "
              f"(p99: {batch['p99_ms']:.3f} ms)")
        print(f"  Throughput: {throughput:,.0f} windows/sec")

        rows.append({
            "model": name,
            "pt_file": os.path.basename(pt_path),
            "n_params": n_params,
            "disk_bytes": disk_bytes,
            "disk_mb": round(disk_mb, 2),
            "rss_peak_mb": round(rss_after, 1),
            "rss_delta_mb": round(rss_delta, 1),
            "single_mean_ms": round(single["mean_ms"], 3),
            "single_std_ms": round(single["std_ms"], 3),
            "single_p99_ms": round(single["p99_ms"], 3),
            "batch_mean_ms": round(batch["mean_ms"], 3),
            "batch_std_ms": round(batch["std_ms"], 3),
            "batch_p99_ms": round(batch["p99_ms"], 3),
            "throughput_wps": round(throughput, 1),
        })

        # Free model to avoid memory accumulation
        del model
        gc.collect()

    # Save results
    df = pd.DataFrame(rows)
    csv_path = os.path.join(SAVE_DIR, "resource_benchmark.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Pretty table
    print("\n" + "=" * 100)
    print("RESOURCE BENCHMARK SUMMARY")
    print("=" * 100)
    header = (
        f"{'Model':<25s} {'Params':>10s} {'Disk':>8s} {'RSS':>8s} "
        f"{'Lat(1)':>10s} {'Lat(512)':>10s} {'Throughput':>14s}"
    )
    print(header)
    print("-" * 100)

    for row in rows:
        params_str = f"{row['n_params']:,}"
        disk_str = f"{row['disk_mb']:.2f} MB"
        rss_str = f"{row['rss_delta_mb']:.1f} MB"
        lat1_str = f"{row['single_mean_ms']:.2f} ms"
        lat512_str = f"{row['batch_mean_ms']:.2f} ms"
        tp_str = f"{row['throughput_wps']:,.0f} w/s"
        print(
            f"{row['model']:<25s} {params_str:>10s} {disk_str:>8s} {rss_str:>8s} "
            f"{lat1_str:>10s} {lat512_str:>10s} {tp_str:>14s}"
        )

    print("-" * 100)
    print("Lat(1) = single-window latency; Lat(512) = batch latency; w/s = windows/second")
    print("All timings on CPU. RSS = resident set size delta after model load.")
    print("Done!")


if __name__ == "__main__":
    main()
