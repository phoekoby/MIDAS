"""Tests for data split logic in models.data_utils."""

import numpy as np
import pytest

from src.data_utils import _split_normal_attack


class TestSplitNormalAttack:
    """Test the canonical _split_normal_attack function directly."""

    @pytest.fixture
    def labels(self):
        """Synthetic label array: 1000 normals then 100 attacks."""
        return np.concatenate([np.zeros(1000), np.ones(100)]).astype(int)

    def test_split_proportions(self, labels):
        """Normal data should be split roughly 70/15/15."""
        train_idx, val_idx, test_idx = _split_normal_attack(labels)

        n_normal = (labels == 0).sum()
        expected_train = int(n_normal * 0.70)
        expected_val = int(n_normal * 0.15)
        expected_test_normal = n_normal - expected_train - expected_val

        # Train should be exactly the expected count (deterministic split)
        assert len(train_idx) == expected_train
        assert len(val_idx) == expected_val

        # Test contains remaining normals + all attacks
        n_attacks = (labels == 1).sum()
        assert len(test_idx) == expected_test_normal + n_attacks

    def test_all_attacks_in_test(self, labels):
        """ALL attack samples must end up in the test set."""
        train_idx, val_idx, test_idx = _split_normal_attack(labels)

        assert (labels[train_idx] == 1).sum() == 0, "Attacks leaked into train"
        assert (labels[val_idx] == 1).sum() == 0, "Attacks leaked into val"
        assert (labels[test_idx] == 1).sum() == (labels == 1).sum()

    def test_no_overlap(self, labels):
        """Train, val, and test index sets must be disjoint."""
        train_idx, val_idx, test_idx = _split_normal_attack(labels)

        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)

        assert len(train_set & val_set) == 0, "Overlap between train and val"
        assert len(train_set & test_set) == 0, "Overlap between train and test"
        assert len(val_set & test_set) == 0, "Overlap between val and test"

    def test_val_is_pure_normal(self, labels):
        """Validation set must contain only normal samples."""
        _, val_idx, _ = _split_normal_attack(labels)
        assert (labels[val_idx] == 0).all()

    def test_train_is_pure_normal(self, labels):
        """In unsupervised mode, train must be pure normal."""
        train_idx, _, _ = _split_normal_attack(labels)
        assert (labels[train_idx] == 0).all()

    def test_all_indices_covered(self, labels):
        """Every sample must appear in exactly one split."""
        train_idx, val_idx, test_idx = _split_normal_attack(labels)
        all_idx = np.concatenate([train_idx, val_idx, test_idx])
        assert len(all_idx) == len(labels)
        assert len(set(all_idx)) == len(labels)

    def test_no_attacks_trivial(self):
        """Edge case: dataset with zero attacks."""
        labels = np.zeros(500, dtype=int)
        train_idx, val_idx, test_idx = _split_normal_attack(labels)
        assert len(train_idx) + len(val_idx) + len(test_idx) == 500
        assert len(train_idx) == int(500 * 0.70)
