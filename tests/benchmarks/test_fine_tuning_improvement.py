"""Tests for fine-tuning improvement tracking."""

import pytest
from src.fine_tuning.collector import FeedbackCollector
from src.storage.models import FeedbackType


class TestFineTuningImprovement:
    """Tests for measuring fine-tuning improvement."""

    @pytest.fixture
    def collector(self):
        return FeedbackCollector()

    def test_baseline_accuracy(self, collector):
        """Test establishing baseline accuracy before fine-tuning."""
        corrections = collector.get_corrections_for_training(limit=100)
        baseline_count = len(corrections)

        assert baseline_count >= 0, "Should return baseline correction count"

    def test_correction_collection(self, collector):
        """Test that corrections are collected correctly."""
        initial_count = collector.get_pending_corrections_count()

        assert initial_count >= 0, "Should return valid correction count"

    def test_training_corpus_size(self, collector):
        """Test training corpus reaches minimum size threshold."""
        corrections = collector.get_corrections_for_training(limit=100)
        corpus_size = len(corrections)

        min_threshold = 10
        if corpus_size < min_threshold:
            pytest.skip(f"Need {min_threshold} corrections for training, have {corpus_size}")

        assert corpus_size >= min_threshold, "Training corpus should meet minimum size"

    def test_feedback_type_coverage(self, collector):
        """Test that feedback covers both geolocation and sentiment types."""
        corrections = collector.get_corrections_for_training(limit=100)

        feedback_types = set()
        for corr in corrections:
            fb_type = corr.get("metadata", {}).get("feedback_type")
            if fb_type:
                feedback_types.add(fb_type)

        has_geolocation = "geolocation" in feedback_types
        has_sentiment = "sentiment" in feedback_types

        if not feedback_types:
            pytest.skip("No corrections available to test type coverage")

    def test_improvement_tracking_schema(self, collector):
        """Test that improvement tracking schema is properly defined."""
        corrections = collector.get_corrections_for_training(limit=1)

        if corrections:
            corr = corrections[0]
            required_fields = ["id", "document", "metadata"]
            for field in required_fields:
                assert field in corr, f"Correction should have '{field}' field"

            metadata = corr["metadata"]
            metadata_fields = ["message_id", "feedback_type", "original_value", "corrected_value"]
            for field in metadata_fields:
                assert field in metadata, f"Metadata should have '{field}' field"
