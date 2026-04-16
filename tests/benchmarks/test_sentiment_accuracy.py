"""Tests for sentiment accuracy benchmark."""

import pytest
from src.sentiment.analyzer import SentimentAnalyzer
from src.storage.models import Sentiment


POSITIVE_SAMPLES = [
    "Отличная погода сегодня!",
    "Очень хороший сервис",
    "Прекрасное место для отдыха",
    "Спасибо за помощь",
    "Все понравилось",
    "Рекомендую всем",
]

NEGATIVE_SAMPLES = [
    "Ужасное качество",
    "Не рекомендую",
    "Очень плохой сервис",
    "Разочарован",
    "Никогда больше",
    "Ужасное обслуживание",
]

NEUTRAL_SAMPLES = [
    "Видел объявление",
    "Завтра будет встреча",
    "Погода",
    "Время",
    "Номер телефона",
]


class TestSentimentAccuracy:
    """Tests for sentiment classification accuracy."""

    @pytest.fixture
    def analyzer(self):
        return SentimentAnalyzer()

    def test_positive_sentiment_accuracy(self, analyzer):
        """Test accuracy on positive samples."""
        correct = 0
        for text in POSITIVE_SAMPLES:
            sentiment, _ = analyzer.analyze_sentiment(text)
            if sentiment == Sentiment.POSITIVE:
                correct += 1

        accuracy = correct / len(POSITIVE_SAMPLES)
        assert accuracy >= 0.70, f"Positive sentiment accuracy {accuracy:.2%} below 70%"

    def test_negative_sentiment_accuracy(self, analyzer):
        """Test accuracy on negative samples."""
        correct = 0
        for text in NEGATIVE_SAMPLES:
            sentiment, _ = analyzer.analyze_sentiment(text)
            if sentiment == Sentiment.NEGATIVE:
                correct += 1

        accuracy = correct / len(NEGATIVE_SAMPLES)
        assert accuracy >= 0.70, f"Negative sentiment accuracy {accuracy:.2%} below 70%"

    def test_neutral_sentiment_accuracy(self, analyzer):
        """Test accuracy on neutral samples."""
        correct = 0
        for text in NEUTRAL_SAMPLES:
            sentiment, _ = analyzer.analyze_sentiment(text)
            if sentiment == Sentiment.NEUTRAL:
                correct += 1

        accuracy = correct / len(NEUTRAL_SAMPLES)
        assert accuracy >= 0.70, f"Neutral sentiment accuracy {accuracy:.2%} below 70%"

    def test_confidence_scoring(self, analyzer):
        """Test confidence scoring range."""
        text = "Тестовое сообщение"
        _, confidence = analyzer.analyze_sentiment(text)

        assert 0.0 <= confidence <= 1.0, "Confidence must be between 0 and 1"

    def test_overall_accuracy(self, analyzer):
        """Test overall sentiment accuracy target."""
        all_samples = POSITIVE_SAMPLES + NEGATIVE_SAMPLES + NEUTRAL_SAMPLES
        expected = (
            [Sentiment.POSITIVE] * len(POSITIVE_SAMPLES)
            + [Sentiment.NEGATIVE] * len(NEGATIVE_SAMPLES)
            + [Sentiment.NEUTRAL] * len(NEUTRAL_SAMPLES)
        )

        correct = 0
        for text, expected_sentiment in zip(all_samples, expected):
            sentiment, _ = analyzer.analyze_sentiment(text)
            if sentiment == expected_sentiment:
                correct += 1

        accuracy = correct / len(all_samples)
        assert accuracy >= 0.65, f"Overall sentiment accuracy {accuracy:.2%} below 65% target"
