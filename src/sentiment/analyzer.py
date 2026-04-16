"""Sentiment analysis service."""

from typing import Optional

from src.extraction.llm import OllamaClient
from src.storage.models import Sentiment
from src.utils.logging import get_logger

logger = get_logger("sentiment.analyzer")


SENTIMENT_PROMPT = """Analyze the sentiment of the following text. Classify as:
- positive: praising, approving, satisfied, happy
- negative: complaining, criticizing, dissatisfied, angry
- neutral: informational, factual, unclear sentiment

Return ONLY one word: positive, negative, or neutral

Text: """


class SentimentAnalyzer:
    """Service for analyzing message sentiment."""

    def __init__(self, llm_client: Optional[OllamaClient] = None):
        self.llm = llm_client or OllamaClient()

    def analyze_sentiment(self, text: str) -> tuple[Sentiment, float]:
        """Analyze sentiment of text, returning sentiment and confidence."""
        try:
            response = self.llm.generate(
                prompt=f"{SENTIMENT_PROMPT}\n{text}",
                temperature=0.1,
            )

            response = response.strip().lower()

            if "positive" in response:
                sentiment = Sentiment.POSITIVE
                confidence = 0.85
            elif "negative" in response:
                sentiment = Sentiment.NEGATIVE
                confidence = 0.85
            else:
                sentiment = Sentiment.NEUTRAL
                confidence = 0.70

            return sentiment, confidence

        except Exception as e:
            logger.warning(f"Failed to analyze sentiment: {e}")
            return Sentiment.NEUTRAL, 0.5

    def analyze_batch(self, texts: list[str]) -> list[tuple[Sentiment, float]]:
        """Analyze sentiment for multiple texts."""
        results = []
        for text in texts:
            sentiment, confidence = self.analyze_sentiment(text)
            results.append((sentiment, confidence))
        return results

    def get_sentiment_distribution(
        self,
        sentiments: list[Sentiment],
    ) -> dict[str, int]:
        """Calculate sentiment distribution."""
        dist = {
            Sentiment.POSITIVE.value: 0,
            Sentiment.NEGATIVE.value: 0,
            Sentiment.NEUTRAL.value: 0,
        }
        for s in sentiments:
            dist[s.value] += 1
        return dist
