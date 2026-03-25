"""
semi_supervised.py — DeepSAD Semi-Supervised Fine-Tuning
=================================================================

Two-stage training for AttentionFusionAutoencoder:

  Stage 1 (existing): Unsupervised reconstruction on normal data
  Stage 2 (this module): Semi-supervised fine-tuning with margin loss

Scientific basis:
  Ruff et al. (2020) — "Deep Semi-Supervised Anomaly Detection" (ICLR 2020)

The margin loss pushes attack latent representations away from the normal
centroid while pulling normal samples toward it.  This improves separation
in the latent space without changing the model to a supervised classifier.

Usage:
    model = AttentionFusionAutoencoder(...)
    # ... train unsupervised (Stage 1) ...
    centroid, cov_inv = compute_normal_statistics(model, val_normal_dl, device)
    fine_tune_deepsad(model, train_all_dl, centroid, device)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_normal_statistics(
    model: nn.Module,
    normal_dataloader: DataLoader,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute centroid and inverse covariance of normal samples in latent space.

    Args:
        model: Trained AttentionFusionAutoencoder
        normal_dataloader: DataLoader of normal-only samples
        device: computation device

    Returns:
        centroid: (z_fusion,) mean of normal latents
        cov_inv: (z_fusion, z_fusion) inverse covariance matrix
    """
    model.eval()
    all_z = []

    with torch.no_grad():
        for batch in normal_dataloader:
            x_a = batch[0].to(device)
            x_l = batch[1].to(device)
            x_m = batch[2].to(device)
            x_n = batch[3].to(device)
            z_fused, _, _ = model.encode(x_a, x_l, x_m, x_n)
            all_z.append(z_fused.cpu())

    Z = torch.cat(all_z, dim=0)  # (N, z_fusion)
    centroid = Z.mean(dim=0)      # (z_fusion,)

    # Covariance matrix with regularisation
    Z_centered = Z - centroid.unsqueeze(0)
    cov = (Z_centered.T @ Z_centered) / (Z.shape[0] - 1)
    # Regularise to ensure invertibility
    cov += 1e-4 * torch.eye(cov.shape[0])
    cov_inv = torch.linalg.inv(cov)

    print(f"  Normal centroid computed: dim={centroid.shape[0]}, "
          f"N={Z.shape[0]}, cov_cond={torch.linalg.cond(cov).item():.1f}")

    return centroid, cov_inv


def fine_tune_deepsad(
    model: nn.Module,
    train_dataloader: DataLoader,
    centroid: torch.Tensor,
    device: torch.device | str = "cpu",
    n_epochs: int = 10,
    lr: float = 5e-5,
    lambda_margin: float = 0.01,
    margin: float = 2.0,
    patience: int = 5,
    freeze_encoders: bool = True,
) -> dict[str, list[float]]:
    """
    DeepSAD-style semi-supervised fine-tuning.

    Fine-tunes the pretrained autoencoder with an additional margin loss
    that shapes the latent space: normal samples are pulled toward the
    centroid, attack samples are pushed away.

    IMPORTANT: lambda_margin must be small (0.01) to avoid disrupting
    reconstruction quality on normal data. The margin loss is a gentle
    regularizer, not the primary objective.

    Args:
        model: Pretrained AttentionFusionAutoencoder
        train_dataloader: DataLoader with BOTH normal and attack samples
            (last element of each batch is the label: 0=normal, 1=attack)
        centroid: (z_fusion,) normal centroid from compute_normal_statistics
        device: computation device
        n_epochs: number of fine-tuning epochs
        lr: learning rate (should be lower than pretraining)
        lambda_margin: weight of margin loss relative to reconstruction
        margin: minimum distance for attack samples from centroid
        patience: early stopping patience
        freeze_encoders: if True, freeze per-modality encoders (only fine-tune
            fusion and decoder layers). Preserves reconstruction quality.

    Returns:
        dict with training history (losses per epoch)
    """
    model.to(device)
    centroid = centroid.to(device)

    # Freeze BatchNorm to prevent mode collapse during fine-tuning
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

    # Optionally freeze per-modality encoders to preserve reconstruction
    frozen_names = set()
    if freeze_encoders:
        for name, param in model.named_parameters():
            if any(prefix in name for prefix in ("enc_audit", "enc_logs", "enc_metrics", "enc_network")):
                param.requires_grad = False
                frozen_names.add(name.split('.')[0])
        if frozen_names:
            print(f"  Frozen encoder modules: {sorted(frozen_names)}")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-5,
    )

    history = {
        "total_loss": [],
        "recon_loss": [],
        "margin_loss": [],
    }

    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    print(f"\n  DeepSAD fine-tuning: {n_epochs} epochs, "
          f"lr={lr}, lambda={lambda_margin}, margin={margin}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        # Keep BatchNorm in eval
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()

        epoch_recon = 0.0
        epoch_margin = 0.0
        epoch_total = 0.0
        n_batches = 0

        for batch in train_dataloader:
            x_a = batch[0].to(device)
            x_l = batch[1].to(device)
            x_m = batch[2].to(device)
            x_n = batch[3].to(device)
            labels = batch[4].to(device)  # 0=normal, 1=attack

            # Forward pass
            z_fused, latents, attn_w = model.encode(x_a, x_l, x_m, x_n)
            recon = model.decode(z_fused)

            # Reconstruction loss (only on normal samples)
            normal_mask = labels == 0
            if normal_mask.any():
                inputs_normal = tuple(
                    inp[normal_mask] for inp in (x_a, x_l, x_m, x_n)
                )
                recon_normal = tuple(r[normal_mask] for r in recon)
                l_recon = model.reconstruction_loss(recon_normal, inputs_normal)
            else:
                l_recon = torch.tensor(0.0, device=device)

            # Margin loss (DeepSAD)
            dist_sq = ((z_fused - centroid.unsqueeze(0)) ** 2).sum(dim=1)

            attack_mask = labels == 1

            # Normal: pull toward centroid
            if normal_mask.any():
                l_pull = dist_sq[normal_mask].mean()
            else:
                l_pull = torch.tensor(0.0, device=device)

            # Attack: push away from centroid (at least `margin` away)
            if attack_mask.any():
                l_push = F.relu(margin - dist_sq[attack_mask]).mean()
            else:
                l_push = torch.tensor(0.0, device=device)

            l_margin = l_pull + l_push

            # Total loss
            loss = l_recon + lambda_margin * l_margin

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_recon += l_recon.item()
            epoch_margin += l_margin.item()
            epoch_total += loss.item()
            n_batches += 1

        avg_recon = epoch_recon / max(n_batches, 1)
        avg_margin = epoch_margin / max(n_batches, 1)
        avg_total = epoch_total / max(n_batches, 1)

        history["recon_loss"].append(avg_recon)
        history["margin_loss"].append(avg_margin)
        history["total_loss"].append(avg_total)

        if epoch % 3 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}: total={avg_total:.6f}  "
                  f"recon={avg_recon:.6f}  margin={avg_margin:.6f}")

        if avg_total < best_loss:
            best_loss = avg_total
            patience_counter = 0
            best_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
            }
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stopping at epoch {epoch}")
                break

    # Restore best state
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Unfreeze all parameters
    for p in model.parameters():
        p.requires_grad = True

    print(f"  DeepSAD fine-tuning complete. Best loss: {best_loss:.6f}")
    return history


def mahalanobis_score(
    z: torch.Tensor,
    centroid: torch.Tensor,
    cov_inv: torch.Tensor,
) -> torch.Tensor:
    """
    Compute Mahalanobis distance from centroid in latent space.

    Args:
        z: (B, d) latent vectors
        centroid: (d,) normal centroid
        cov_inv: (d, d) inverse covariance matrix

    Returns:
        (B,) Mahalanobis distances
    """
    diff = z - centroid.unsqueeze(0)  # (B, d)
    # (B, d) @ (d, d) → (B, d), then element-wise * (B, d) → sum → (B,)
    left = diff @ cov_inv
    dist_sq = (left * diff).sum(dim=1)
    return torch.sqrt(dist_sq.clamp(min=0))


def fine_tune_deepsad_weighted(
    model: nn.Module,
    train_dataloader: DataLoader,
    centroid: torch.Tensor,
    scenario_weights: dict[str, float] | None = None,
    sample_scenarios: np.ndarray | None = None,
    device: torch.device | str = "cpu",
    n_epochs: int = 15,
    lr: float = 5e-5,
    lambda_margin: float = 0.02,
    margin: float = 2.0,
    patience: int = 5,
    freeze_encoders: bool = True,
) -> dict[str, list[float]]:
    """
    Class-weighted DeepSAD fine-tuning: applies per-sample weights
    inversely proportional to scenario frequency.

    Rare/hard scenarios (e.g., s3_privileged_pod) get higher weight
    in the margin loss, pushing the model to learn their patterns.

    Args:
        model: Pretrained AttentionFusionAutoencoder
        train_dataloader: DataLoader with (x_a, x_l, x_m, x_n, label)
            Note: scenario info is passed separately via sample_scenarios
        centroid: (z_fusion,) normal centroid
        scenario_weights: {scenario_name: weight} mapping.
            If None, computed automatically (inverse frequency).
        sample_scenarios: (N_train,) array of scenario labels per sample.
            Needed to compute per-sample weights within batches.
        device: computation device
        n_epochs: fine-tuning epochs (slightly more than base DeepSAD)
        lr: learning rate
        lambda_margin: margin loss weight (slightly higher for weighted variant)
        margin: minimum distance for attack samples
        patience: early stopping patience
        freeze_encoders: freeze per-modality encoders

    Returns:
        dict with training history
    """
    import numpy as _np

    model.to(device)
    centroid = centroid.to(device)

    # Precompute sample weights
    if scenario_weights is None and sample_scenarios is not None:
        # Auto-compute inverse frequency weights for attack scenarios
        attack_scenarios = sample_scenarios[sample_scenarios != ""]
        unique, counts = _np.unique(attack_scenarios, return_counts=True)
        total = counts.sum()
        scenario_weights = {}
        for sc, cnt in zip(unique, counts):
            # Inverse frequency, normalized so mean weight = 1.0
            scenario_weights[sc] = total / (len(unique) * cnt)
        print(f"  Auto scenario weights: { {k: f'{v:.2f}' for k, v in scenario_weights.items()} }")

    # Build per-sample weight array if scenarios provided
    sample_weight_array = None
    if sample_scenarios is not None and scenario_weights is not None:
        sample_weight_array = _np.ones(len(sample_scenarios), dtype=_np.float32)
        for sc, w in scenario_weights.items():
            mask = sample_scenarios == sc
            sample_weight_array[mask] = w
        sample_weight_array = torch.tensor(sample_weight_array, dtype=torch.float32, device=device)

    # Freeze BatchNorm
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False

    # Freeze encoders
    frozen_names = set()
    if freeze_encoders:
        for name, param in model.named_parameters():
            if any(prefix in name for prefix in ("enc_audit", "enc_logs", "enc_metrics", "enc_network")):
                param.requires_grad = False
                frozen_names.add(name.split('.')[0])

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-5,
    )

    history = {"total_loss": [], "recon_loss": [], "margin_loss": []}
    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    print(f"\n  DeepSAD WEIGHTED fine-tuning: {n_epochs} epochs, "
          f"lr={lr}, lambda={lambda_margin}, margin={margin}")

    # Track batch offset for sample weight lookup
    batch_size = None
    for batch in train_dataloader:
        batch_size = len(batch[0])
        break

    for epoch in range(1, n_epochs + 1):
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()

        epoch_recon = 0.0
        epoch_margin = 0.0
        epoch_total = 0.0
        n_batches = 0
        sample_offset = 0

        for batch in train_dataloader:
            x_a = batch[0].to(device)
            x_l = batch[1].to(device)
            x_m = batch[2].to(device)
            x_n = batch[3].to(device)
            labels = batch[4].to(device)
            bs = len(x_a)

            # Get per-sample weights for this batch
            if sample_weight_array is not None and sample_offset + bs <= len(sample_weight_array):
                weights = sample_weight_array[sample_offset:sample_offset + bs]
            else:
                weights = torch.ones(bs, device=device)
            sample_offset += bs

            z_fused, latents, attn_w = model.encode(x_a, x_l, x_m, x_n)
            recon = model.decode(z_fused)

            # Reconstruction loss (normal samples only)
            normal_mask = labels == 0
            if normal_mask.any():
                inputs_normal = tuple(inp[normal_mask] for inp in (x_a, x_l, x_m, x_n))
                recon_normal = tuple(r[normal_mask] for r in recon)
                l_recon = model.reconstruction_loss(recon_normal, inputs_normal)
            else:
                l_recon = torch.tensor(0.0, device=device)

            # Weighted margin loss
            dist_sq = ((z_fused - centroid.unsqueeze(0)) ** 2).sum(dim=1)
            attack_mask = labels == 1

            if normal_mask.any():
                l_pull = (dist_sq[normal_mask] * weights[normal_mask]).mean()
            else:
                l_pull = torch.tensor(0.0, device=device)

            if attack_mask.any():
                # Weighted push: rare scenarios get higher weight
                push_loss = F.relu(margin - dist_sq[attack_mask])
                l_push = (push_loss * weights[attack_mask]).mean()
            else:
                l_push = torch.tensor(0.0, device=device)

            l_margin = l_pull + l_push
            loss = l_recon + lambda_margin * l_margin

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_recon += l_recon.item()
            epoch_margin += l_margin.item()
            epoch_total += loss.item()
            n_batches += 1

        avg_recon = epoch_recon / max(n_batches, 1)
        avg_margin = epoch_margin / max(n_batches, 1)
        avg_total = epoch_total / max(n_batches, 1)

        history["recon_loss"].append(avg_recon)
        history["margin_loss"].append(avg_margin)
        history["total_loss"].append(avg_total)

        if epoch % 3 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}: total={avg_total:.6f}  "
                  f"recon={avg_recon:.6f}  margin={avg_margin:.6f}")

        if avg_total < best_loss:
            best_loss = avg_total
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

    for p in model.parameters():
        p.requires_grad = True

    print(f"  DeepSAD WEIGHTED fine-tuning complete. Best loss: {best_loss:.6f}")
    return history


if __name__ == "__main__":
    from src.models.attention_fusion_ae import AnomalyDatasetExt, AttentionFusionAutoencoder

    B = 64
    model = AttentionFusionAutoencoder()

    # Create dummy data with labels
    X_normal = np.random.randn(200, 61).astype(np.float32)
    y_normal = np.zeros(200, dtype=np.int64)
    X_attack = np.random.randn(20, 61).astype(np.float32) + 2.0  # shifted
    y_attack = np.ones(20, dtype=np.int64)
    X_all = np.vstack([X_normal, X_attack])
    y_all = np.concatenate([y_normal, y_attack])

    dims = (18, 8, 22, 13)
    ds_normal = AnomalyDatasetExt(X_normal, y_normal, dims)
    ds_all = AnomalyDatasetExt(X_all, y_all, dims)
    dl_normal = DataLoader(ds_normal, batch_size=32)
    dl_all = DataLoader(ds_all, batch_size=32, shuffle=True)

    # Compute centroid
    centroid, cov_inv = compute_normal_statistics(model, dl_normal)
    print(f"Centroid shape: {centroid.shape}")
    print(f"Cov_inv shape: {cov_inv.shape}")

    # Fine-tune
    history = fine_tune_deepsad(
        model, dl_all, centroid, n_epochs=5, lr=1e-3,
    )
    print(f"History keys: {list(history.keys())}")
    print(f"Final losses: {[f'{v[-1]:.4f}' for v in history.values()]}")

    # Test Mahalanobis
    z = torch.randn(8, 36)
    dist = mahalanobis_score(z, centroid, cov_inv)
    print(f"Mahalanobis distances: {dist.tolist()[:4]}")

    print("\nSmoke test passed!")
