"""Tests for models.config feature registry."""

from src.config import (
    ALL_FEATURES,
    AUDIT_FEATURES,
    LOG_FEATURES,
    METRIC_FEATURES,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    N_TOTAL,
    NETWORK_FEATURES,
    Z_AUDIT,
    Z_FUSION,
    Z_LOGS,
    Z_METRICS,
    Z_NETWORK,
)


class TestFeatureCounts:
    """Verify feature registry dimensions."""

    def test_total_features_75(self):
        assert len(ALL_FEATURES) == 75

    def test_n_constants_sum_to_75(self):
        assert N_AUDIT + N_LOGS + N_METRICS + N_NETWORK == 75

    def test_n_total_equals_75(self):
        assert N_TOTAL == 75

    def test_modality_sizes_match_lists(self):
        assert N_AUDIT == len(AUDIT_FEATURES)
        assert N_LOGS == len(LOG_FEATURES)
        assert N_METRICS == len(METRIC_FEATURES)
        assert N_NETWORK == len(NETWORK_FEATURES)


class TestFeatureUniqueness:
    """Verify no duplicate features."""

    def test_no_duplicate_features(self):
        assert len(ALL_FEATURES) == len(set(ALL_FEATURES))

    def test_no_cross_modality_duplicates(self):
        sets = [
            set(AUDIT_FEATURES),
            set(LOG_FEATURES),
            set(METRIC_FEATURES),
            set(NETWORK_FEATURES),
        ]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                overlap = sets[i] & sets[j]
                assert len(overlap) == 0, f"Overlap between modalities: {overlap}"


class TestLatentDimensions:
    """Verify latent dimension consistency."""

    def test_z_fusion_is_sum(self):
        assert Z_FUSION == Z_AUDIT + Z_LOGS + Z_METRICS + Z_NETWORK

    def test_z_fusion_equals_39(self):
        assert Z_FUSION == 39
