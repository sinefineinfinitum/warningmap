"""Unit tests for core services."""

import pytest
from datetime import datetime


class TestStorageModels:
    """Tests for Pydantic models."""

    def test_chat_model(self):
        from src.storage.models import Chat

        chat = Chat(
            id="123",
            title="Test Chat",
            district_id="central",
            created_at=datetime.now(),
        )
        assert chat.id == "123"
        assert chat.title == "Test Chat"

    def test_message_model(self):
        from src.storage.models import Message, Sentiment

        msg = Message(
            id="456",
            chat_id="123",
            text="Test message",
            timestamp=datetime.now(),
            sentiment=Sentiment.POSITIVE,
        )
        assert msg.sentiment == Sentiment.POSITIVE

    def test_geopoint_validation(self):
        from src.storage.models import GeolocationPoint

        gp = GeolocationPoint(
            id="789",
            message_id="456",
            chat_id="123",
            district_id="central",
            raw_location="ул. Пушкина",
            confidence=0.85,
            latitude=55.7558,
            longitude=37.6173,
            created_at=datetime.now(),
        )
        assert gp.latitude == 55.7558
        assert gp.confidence == 0.85


class TestSentimentAnalyzer:
    """Tests for sentiment analyzer."""

    def test_analyzer_init(self):
        from src.sentiment.analyzer import SentimentAnalyzer

        analyzer = SentimentAnalyzer()
        assert analyzer.llm is not None


class TestEmbedder:
    """Tests for embedder."""

    def test_embedder_init(self):
        from src.extraction.embedder import Embedder

        embedder = Embedder()
        assert embedder.model_name is not None


class TestChromaDBClient:
    """Tests for ChromaDB client."""

    def test_client_init(self):
        from src.storage.chromadb import ChromaDBClient

        client = ChromaDBClient()
        assert client.client is not None
