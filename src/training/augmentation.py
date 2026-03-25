"""
augmentation.py -- Feature-Space Augmentation for Rare Scenarios
=======================================================================

SMOTE-like interpolation in feature space for attack scenarios with
few labeled windows (e.g., s9: 15 windows, s11: 28, s10: 30).

Only used during DeepSAD fine-tuning, NEVER for evaluation.

Scientific basis:
  Chawla et al. (2002) — "SMOTE: Synthetic Minority Over-sampling Technique"
  Fernandez et al. (2018) — "SMOTE for Learning from Imbalanced Data" (survey)
"""

from __future__ import annotations

import numpy as np


def smote_augment(
    X: np.ndarray,
    y: np.ndarray,
    target_label: int = 1,
    target_count: int | None = None,
    k_neighbors: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    SMOTE-like augmentation in feature space.

    Creates synthetic samples by interpolating between existing minority
    samples and their k nearest neighbors.

    Args:
        X: (N, D) feature matrix
        y: (N,) labels
        target_label: label to augment (default 1 = attack)
        target_count: desired number of minority samples after augmentation.
            If None, augments to match majority class count.
        k_neighbors: number of nearest neighbors for interpolation
        seed: random seed

    Returns:
        X_aug: (N + n_synthetic, D) augmented features
        y_aug: (N + n_synthetic,) augmented labels
    """
    rng = np.random.RandomState(seed)

    minority_mask = y == target_label
    majority_mask = ~minority_mask

    X_min = X[minority_mask]
    n_minority = len(X_min)

    if target_count is None:
        target_count = int(majority_mask.sum())

    n_synthetic = max(0, target_count - n_minority)
    if n_synthetic == 0 or n_minority < 2:
        return X, y

    # Adjust k if we have fewer samples than k_neighbors
    k = min(k_neighbors, n_minority - 1)

    # Compute pairwise distances for minority samples
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X_min)
    _, indices = nn.kneighbors(X_min)
    # indices[:, 0] is the point itself, neighbors are indices[:, 1:]
    neighbor_indices = indices[:, 1:]

    # Generate synthetic samples
    synthetic = np.zeros((n_synthetic, X.shape[1]), dtype=X.dtype)
    for i in range(n_synthetic):
        # Pick a random minority sample
        idx = rng.randint(0, n_minority)
        # Pick a random neighbor
        nn_idx = neighbor_indices[idx, rng.randint(0, k)]
        # Interpolate
        lam = rng.uniform(0.0, 1.0)
        synthetic[i] = X_min[idx] + lam * (X_min[nn_idx] - X_min[idx])

    X_aug = np.vstack([X, synthetic])
    y_aug = np.concatenate([y, np.full(n_synthetic, target_label, dtype=y.dtype)])

    return X_aug, y_aug


def augment_rare_scenarios(
    X: np.ndarray,
    y: np.ndarray,
    scenario_labels: np.ndarray | None = None,
    min_samples: int = 50,
    k_neighbors: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Augment attack samples that have fewer than min_samples windows.

    If scenario_labels is provided, augments each rare scenario separately
    to preserve scenario-specific distributions. Otherwise, augments all
    attack samples as one group.

    Args:
        X: (N, D) feature matrix
        y: (N,) labels (0=normal, 1=attack)
        scenario_labels: (N,) optional scenario identifiers (e.g., "s1", "s9")
        min_samples: minimum samples per scenario
        k_neighbors: SMOTE k parameter
        seed: random seed

    Returns:
        X_aug, y_aug: augmented arrays
    """
    if scenario_labels is None:
        # Simple augmentation: all attacks as one group
        n_attacks = (y == 1).sum()
        if n_attacks >= min_samples:
            return X, y
        return smote_augment(
            X, y, target_label=1, target_count=min_samples,
            k_neighbors=k_neighbors, seed=seed,
        )

    # Per-scenario augmentation
    X_aug = X.copy()
    y_aug = y.copy()

    unique_scenarios = np.unique(scenario_labels[y == 1])
    for scenario in unique_scenarios:
        scenario_mask = scenario_labels == scenario
        n_scenario = scenario_mask.sum()

        if n_scenario >= min_samples or n_scenario < 2:
            continue

        # Extract this scenario's samples
        X_scenario = X[scenario_mask]

        # Generate synthetic samples for this scenario
        y_dummy = np.ones(n_scenario, dtype=y.dtype)
        X_synth, _ = smote_augment(
            X_scenario, y_dummy, target_label=1,
            target_count=min_samples,
            k_neighbors=min(k_neighbors, n_scenario - 1),
            seed=seed,
        )

        # Only keep the new synthetic samples
        n_new = len(X_synth) - n_scenario
        if n_new > 0:
            X_aug = np.vstack([X_aug, X_synth[n_scenario:]])
            y_aug = np.concatenate([y_aug, np.ones(n_new, dtype=y.dtype)])
            print(f"    Augmented {scenario}: {n_scenario} -> {n_scenario + n_new}")

    return X_aug, y_aug


def add_gaussian_noise(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    sigma_range: tuple[float, float] = (0.05, 0.25),
    n_copies: int = 2,
    clip: float = 10.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gaussian noise augmentation for normal training samples.

    Creates n_copies noisy versions of each normal (label=0) training sample.
    Each copy uses a sigma drawn uniformly from sigma_range, then adds
    N(0, sigma) noise per feature.  Results are clipped to [-clip, clip].

    Only augments normal samples (label=0) in the training set.
    Val/test indices remain valid because new rows are appended at the end.

    Scientific basis:
      - Bishop (1995)  "Training with Noise is Equivalent to Tikhonov Regularization"
      - Vincent et al. (2008)  "Extracting and Composing Robust Features with DAE"

    Args:
        X:           (N, D) scaled feature matrix (all splits share this array).
        y:           (N,)   labels.
        train_idx:   indices of training samples within X.
        sigma_range: (min_sigma, max_sigma) for uniform sigma sampling.
        n_copies:    number of noisy copies per normal sample.
        clip:        clip augmented features to [-clip, clip].
        seed:        random seed for reproducibility.

    Returns:
        X_aug:         (N + n_new, D) with noisy copies appended.
        y_aug:         (N + n_new,)   with label=0 for all augmented rows.
        train_idx_aug: expanded train indices including new rows.
    """
    rng = np.random.RandomState(seed)

    # Identify normal training samples
    normal_train_mask = y[train_idx] == 0
    normal_train_idx = train_idx[normal_train_mask]
    n_normal = len(normal_train_idx)

    if n_normal == 0 or n_copies <= 0:
        return X, y, train_idx

    X_normal = X[normal_train_idx]  # (n_normal, D)
    n_features = X.shape[1]

    # Generate noisy copies
    all_copies = []
    for _ in range(n_copies):
        # Per-sample sigma drawn uniformly
        sigma = rng.uniform(sigma_range[0], sigma_range[1], size=n_normal)
        noise = rng.randn(n_normal, n_features) * sigma[:, np.newaxis]
        noisy = np.clip(X_normal + noise, -clip, clip)
        all_copies.append(noisy)

    X_new = np.vstack(all_copies).astype(X.dtype)  # (n_copies * n_normal, D)
    n_new = len(X_new)

    # Append to arrays
    X_aug = np.vstack([X, X_new])
    y_aug = np.concatenate([y, np.zeros(n_new, dtype=y.dtype)])

    # New indices: original_length .. original_length + n_new - 1
    new_indices = np.arange(len(X), len(X) + n_new)
    train_idx_aug = np.concatenate([train_idx, new_indices])

    print(f"  Gaussian noise augmentation: {n_normal} normal -> +{n_new} copies "
          f"(sigma ~ U({sigma_range[0]:.2f}, {sigma_range[1]:.2f}), n_copies={n_copies})")

    return X_aug, y_aug, train_idx_aug


if __name__ == "__main__":
    np.random.seed(42)

    # Simulate imbalanced data
    X_normal = np.random.randn(500, 10).astype(np.float32)
    X_attack = np.random.randn(20, 10).astype(np.float32) + 1.5
    X = np.vstack([X_normal, X_attack])
    y = np.concatenate([np.zeros(500), np.ones(20)]).astype(np.int64)

    print(f"Before: {len(X)} samples ({(y==1).sum()} attacks)")
    X_aug, y_aug = smote_augment(X, y, target_count=100)
    print(f"After:  {len(X_aug)} samples ({(y_aug==1).sum()} attacks)")

    # Per-scenario test
    scenarios = np.array(["normal"] * 500 + ["s9"] * 10 + ["s11"] * 10)
    X_aug2, y_aug2 = augment_rare_scenarios(
        X, y, scenario_labels=scenarios, min_samples=30,
    )
    print(f"Per-scenario: {len(X_aug2)} samples ({(y_aug2==1).sum()} attacks)")

    # Gaussian noise augmentation test
    print("\n--- Gaussian noise augmentation test ---")
    train_idx = np.arange(400)   # first 400 = train (380 normal + 20 attacks at end)
    val_idx = np.arange(400, 460)
    test_idx = np.arange(460, 520)

    X_g, y_g, train_idx_g = add_gaussian_noise(
        X, y, train_idx, sigma_range=(0.05, 0.25), n_copies=2, clip=10.0, seed=42,
    )
    print(f"  X: {X.shape} -> {X_g.shape}")
    print(f"  train_idx: {len(train_idx)} -> {len(train_idx_g)}")
    print(f"  val_idx unchanged: {len(val_idx)}, max={val_idx.max()}")
    print(f"  test_idx unchanged: {len(test_idx)}, max={test_idx.max()}")

    # Verify: val/test indices still valid
    assert val_idx.max() < len(X_g), "val_idx out of bounds!"
    assert test_idx.max() < len(X_g), "test_idx out of bounds!"
    # Verify: augmented rows are all normal
    assert (y_g[train_idx_g[len(train_idx):]] == 0).all(), "augmented rows should be normal!"
    # Verify: original test labels unchanged
    assert np.array_equal(y[test_idx], y_g[test_idx]), "test labels changed!"
    print("  All assertions passed!")

    print("\nSmoke test passed!")
