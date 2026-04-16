"""Tests for query performance benchmark."""

import time
import pytest
from src.storage.chromadb import ChromaDBClient
from src.extraction.embedder import Embedder


class TestQueryPerformance:
    """Tests for query response time."""

    @pytest.fixture
    def db(self):
        return ChromaDBClient()

    @pytest.fixture
    def embedder(self):
        return Embedder()

    def test_query_response_time_under_2s(self, db, embedder):
        """Test that semantic queries return within 2 seconds."""
        query_text = "тестовое сообщение"
        embedding = embedder.encode_single(query_text)

        start_time = time.time()
        results = db.query_messages(embedding, n_results=10)
        elapsed = time.time() - start_time

        assert elapsed < 2.0, f"Query took {elapsed:.2f}s, exceeds 2s target"

    def test_filter_query_performance(self, db):
        """Test filter-based query performance."""
        start_time = time.time()
        results = db.filter_messages(limit=100)
        elapsed = time.time() - start_time

        assert elapsed < 1.0, f"Filter query took {elapsed:.2f}s, exceeds 1s target"

    def test_geopoint_query_performance(self, db, embedder):
        """Test geopoint query performance."""
        query_text = "центр города"
        embedding = embedder.encode_single(query_text)

        start_time = time.time()
        results = db.query_geopoints(embedding, n_results=10)
        elapsed = time.time() - start_time

        assert elapsed < 2.0, f"Geopoint query took {elapsed:.2f}s, exceeds 2s target"

    def test_batch_query_performance(self, db, embedder):
        """Test batch query performance for multiple queries."""
        queries = [
            "сообщение один",
            "сообщение два",
            "сообщение три",
            "сообщение четыре",
            "сообщение пять",
        ]

        start_time = time.time()
        for query in queries:
            embedding = embedder.encode_single(query)
            db.query_messages(embedding, n_results=5)
        elapsed = time.time() - start_time

        avg_time = elapsed / len(queries)
        assert avg_time < 0.5, f"Average query time {avg_time:.2f}s exceeds 0.5s target"

    def test_count_operations_performance(self, db):
        """Test count operations performance."""
        start_time = time.time()
        count = db.count_messages()
        elapsed = time.time() - start_time

        assert elapsed < 0.5, f"Count operation took {elapsed:.2f}s, exceeds 0.5s target"
