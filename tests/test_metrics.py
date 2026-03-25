"""Tests for models.metrics_utils.compute_metrics."""

import numpy as np
import pytest

from src.evaluation.metrics_utils import compute_metrics


@pytest.fixture
def synthetic_data():
    """Create synthetic anomaly detection data with known properties.

    100 normals with low scores, 20 attacks with high scores.
    Scores are designed so that a reasonable threshold separates them well.
    """
    rng = np.random.RandomState(42)
    n_normal, n_attack = 100, 20

    y_true = np.concatenate([np.zeros(n_normal), np.ones(n_attack)]).astype(int)
    # Normals: scores drawn from N(0.2, 0.1), attacks: N(0.8, 0.1)
    scores_normal = rng.normal(0.2, 0.1, size=n_normal).clip(0, 1)
    scores_attack = rng.normal(0.8, 0.1, size=n_attack).clip(0, 1)
    scores = np.concatenate([scores_normal, scores_attack])

    return y_true, scores


class TestComputeMetricsBasic:
    """Basic correctness of compute_metrics on synthetic data."""

    def test_pr_auc_in_range(self, synthetic_data):
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="test")
        assert 0.0 <= result["pr_auc"] <= 1.0

    def test_roc_auc_in_range(self, synthetic_data):
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="test")
        assert 0.0 <= result["roc_auc"] <= 1.0

    def test_f1_opt_in_range(self, synthetic_data):
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="test")
        assert 0.0 <= result["f1_opt"] <= 1.0

    def test_high_separation_gives_high_metrics(self, synthetic_data):
        """With well-separated normals and attacks, metrics should be high."""
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="test")
        assert result["pr_auc"] > 0.8
        assert result["roc_auc"] > 0.8
        assert result["f1_opt"] > 0.7

    def test_model_name_propagated(self, synthetic_data):
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="MyModel")
        assert result["model"] == "MyModel"

    def test_expected_keys_present(self, synthetic_data):
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="test")
        expected_keys = {
            "model", "pr_auc", "roc_auc", "f1_opt",
            "p_opt", "r_opt", "thr_f1opt",
            "recall_at_p90", "rec_fpr1",
        }
        assert expected_keys.issubset(result.keys())


class TestComputeMetricsValScores:
    """Tests for val-calibrated threshold via val_normal_scores."""

    def test_val_scores_adds_f1_val(self, synthetic_data):
        y_true, scores = synthetic_data
        val_normal = np.random.RandomState(0).normal(0.2, 0.1, size=50).clip(0, 1)
        result = compute_metrics(
            y_true, scores, model_name="test", val_normal_scores=val_normal,
        )
        assert "f1_val" in result
        assert "p_val" in result
        assert "r_val" in result
        assert "thr_val" in result

    def test_f1_opt_ge_f1_val(self, synthetic_data):
        """Oracle F1 (optimised on test) should be >= val-calibrated F1."""
        y_true, scores = synthetic_data
        val_normal = np.random.RandomState(0).normal(0.2, 0.1, size=50).clip(0, 1)
        result = compute_metrics(
            y_true, scores, model_name="test", val_normal_scores=val_normal,
        )
        assert result["f1_opt"] >= result["f1_val"]

    def test_without_val_scores_no_f1_val(self, synthetic_data):
        y_true, scores = synthetic_data
        result = compute_metrics(y_true, scores, model_name="test")
        assert "f1_val" not in result


class TestComputeMetricsEdgeCases:
    """Edge-case behaviour."""

    def test_all_normal_returns_zeros(self):
        """When there are no attacks, metrics should be zero (single class)."""
        y_true = np.zeros(100, dtype=int)
        scores = np.random.RandomState(0).uniform(0, 1, size=100)
        result = compute_metrics(y_true, scores, model_name="zero")
        assert result["pr_auc"] == 0.0
        assert result["roc_auc"] == 0.0
        assert result["f1_opt"] == 0.0

    def test_nan_scores_handled(self):
        """NaN scores should be dropped; valid portion still evaluated."""
        rng = np.random.RandomState(42)
        n_normal, n_attack = 80, 20
        y_true = np.concatenate([np.zeros(n_normal), np.ones(n_attack)]).astype(int)
        scores = np.concatenate([
            rng.normal(0.2, 0.1, n_normal),
            rng.normal(0.8, 0.1, n_attack),
        ])
        # Inject 10 NaN scores into normal portion
        scores[:10] = np.nan

        result = compute_metrics(y_true, scores, model_name="nan_test")
        # Should still compute valid metrics on remaining data
        assert result["pr_auc"] > 0.0
        assert result["roc_auc"] > 0.0

    def test_all_nan_scores_returns_zeros(self):
        """If all scores are NaN, should return zero metrics."""
        y_true = np.array([0, 0, 0, 1, 1])
        scores = np.full(5, np.nan)
        result = compute_metrics(y_true, scores, model_name="allnan")
        assert result["pr_auc"] == 0.0
        assert result["f1_opt"] == 0.0

    def test_too_few_samples_returns_zeros(self):
        """Fewer than 10 valid samples should return zero metrics."""
        y_true = np.array([0, 0, 1])
        scores = np.array([0.1, 0.2, 0.9])
        result = compute_metrics(y_true, scores, model_name="tiny")
        assert result["pr_auc"] == 0.0
