"""Geolocation extraction service using LLM."""

import uuid
from datetime import datetime
from typing import Optional

from src.extraction.llm import OllamaClient
from src.extraction.embedder import Embedder
from src.storage.chromadb import ChromaDBClient
from src.storage.models import GeolocationPoint, GeoPointState, Message
from src.storage.config import settings, load_districts
from src.utils.logging import get_logger

logger = get_logger("extraction.geopoint")

DELETED_MESSAGE_TEXT = "[deleted]"


def get_confidence_threshold() -> float:
    return settings.confidence_threshold


LOCATION_EXTRACTION_PROMPT = """You are a location extraction system. Extract all geographical locations mentioned in the text.

For each location found, provide:
- raw_location: The exact text from the message
- address: A standardized address or place name (if determinable)

Return ONLY valid JSON array:
[
  {"raw_location": "street address or place name", "address": "standardized form"}
]

If no locations found, return: []

Location patterns by language:

Russian (RUS):
- "ул. Пушкина", "улица Ленина", "переулок Садовый"
- "проспект Независимости", "площадь Победы"
- "шоссе Западное", "набережная реки"
- "дом 15", "дом 10а", "корпус 3"

Ukrainian (UKR):
- "вул. Пушкіна", "вулиця Леніна", "провулок Садовий"
- "проспект Незалежності", "площа Перемоги"
- "шосе Західне", "набережна річки"
- "будинок 15", "будинок 10а", "корпус 3"

Examples:
- Russian: "на улице Ленина" -> [{"raw_location": "на улице Ленина", "address": "ул. Ленина"}]
- Russian: "в парке Горького" -> [{"raw_location": "в парке Горького", "address": "Парк Горького"}]
- Russian: "яма на Пушкина 15" -> [{"raw_location": "Пушкина 15", "address": "ул. Пушкина, 15"}]
- Ukrainian: "на вулиці Шевченка" -> [{"raw_location": "на вулиці Шевченка", "address": "вул. Шевченка"}]
- Ukrainian: "в парку ім. Тараса Шевченка" -> [{"raw_location": "в парку ім. Тараса Шевченка", "address": "Парк ім. Тараса Шевченка"}]
"""


class GeolocationExtractor:
    """Service for extracting geolocation points from messages."""

    def __init__(
        self,
        llm_client: Optional[OllamaClient] = None,
        embedder: Optional[Embedder] = None,
        chromadb_client: Optional[ChromaDBClient] = None,
    ):
        self.llm = llm_client or OllamaClient()
        self.embedder = embedder or Embedder()
        self.db = chromadb_client or ChromaDBClient()
        self._districts = None

    @property
    def districts(self) -> list[dict]:
        if self._districts is None:
            self._districts = load_districts(settings.districts_config_path)
        return self._districts

    def extract_locations(self, text: str) -> list[dict]:
        """Extract locations from message text using LLM."""
        try:
            locations = self.llm.extract_json(
                prompt=text,
                system=LOCATION_EXTRACTION_PROMPT,
            )

            if not isinstance(locations, list):
                logger.warning(f"Unexpected LLM output type: {type(locations)}")
                return []

            return locations
        except Exception as e:
            logger.error(f"Failed to extract locations: {e}")
            return []

    def calculate_confidence(self, locations: list[dict], text: str) -> float:
        """Calculate confidence score for extracted locations."""
        if not locations:
            return 0.0

        base_confidence = 0.5

        street_keywords = [
            "ул",
            "улица",
            "переулок",
            "проспект",
            "площадь",
            "шоссе",
            "дом",
            "вул",
            "вулиця",
            "провулок",
            "проспект",
            "площа",
            "шосе",
            "будинок",
        ]
        has_street = any(kw in text.lower() for kw in street_keywords)

        landmark_keywords = [
            "парк",
            "метро",
            "магазин",
            "школа",
            "больница",
            "музей",
            "театр",
            "park",
            "metro",
            "school",
            "hospital",
            "museum",
        ]
        has_landmark = any(kw in text.lower() for kw in landmark_keywords)

        if has_street:
            base_confidence += 0.2
        if has_landmark:
            base_confidence += 0.15

        base_confidence = min(base_confidence, 0.95)

        return round(base_confidence, 2)

    def match_district(self, location: dict) -> str:
        """Match extracted location to a district."""
        return "unassigned"

    def extract_geopoint(
        self,
        message: Message,
        chat_id: str,
    ) -> list[GeolocationPoint]:
        """Extract and store geolocation points from a message.

        Handles edge cases:
        - Deleted messages: Skips extraction, message shown as "[deleted]"
        - Ambiguous locations: Sets state to PENDING_VERIFICATION
        - No district match: Assigns "unassigned" district
        """
        if not message.text or message.text.strip() in ("", DELETED_MESSAGE_TEXT):
            logger.info(f"Skipping deleted/empty message {message.id}")
            return []

        locations = self.extract_locations(message.text)
        if not locations:
            return []

        confidence = self.calculate_confidence(locations, message.text)
        geopoints = []

        for loc in locations:
            district_id = self.match_district(loc)
            state = GeoPointState.EXTRACTED

            if confidence < get_confidence_threshold():
                state = GeoPointState.PENDING_VERIFICATION
                logger.info(
                    f"Location '{loc.get('raw_location')}' flagged for verification "
                    f"(confidence: {confidence})"
                )

            geopoint = GeolocationPoint(
                id=str(uuid.uuid4()),
                message_id=message.id,
                chat_id=chat_id,
                district_id=district_id,
                address=loc.get("address"),
                raw_location=loc.get("raw_location", ""),
                confidence=confidence,
                state=state,
                created_at=datetime.now(),
            )

            embedding = self.embedder.encode_single(
                f"{geopoint.address or ''} {geopoint.raw_location}"
            )
            self.db.add_geopoint(geopoint, embedding)
            self.db.update_message_geopoint(message.id, geopoint.id)

            geopoints.append(geopoint)

        return geopoints

    def process_batch(
        self,
        messages: list[Message],
        chat_id: str,
    ) -> list[GeolocationPoint]:
        """Process a batch of messages with optimized batch extraction."""
        texts_to_extract = []
        valid_messages = []

        for msg in messages:
            if not msg.text or msg.text.strip() in ("", DELETED_MESSAGE_TEXT):
                continue
            texts_to_extract.append(msg.text)
            valid_messages.append(msg)

        if not texts_to_extract:
            return []

        all_locations = self.extract_locations_batch(texts_to_extract)
        all_geopoints = []
        threshold = get_confidence_threshold()

        for msg, locations in zip(valid_messages, all_locations):
            try:
                if not locations:
                    continue

                confidence = self.calculate_confidence(locations, msg.text)

                for loc in locations:
                    district_id = self.match_district(loc)
                    state = GeoPointState.EXTRACTED

                    if confidence < threshold:
                        state = GeoPointState.PENDING_VERIFICATION
                        logger.info(
                            f"Location '{loc.get('raw_location')}' flagged for verification "
                            f"(confidence: {confidence})"
                        )

                    geopoint = GeolocationPoint(
                        id=str(uuid.uuid4()),
                        message_id=msg.id,
                        chat_id=chat_id,
                        district_id=district_id,
                        address=loc.get("address"),
                        raw_location=loc.get("raw_location", ""),
                        confidence=confidence,
                        state=state,
                        created_at=datetime.now(),
                    )

                    embedding = self.embedder.encode_single(
                        f"{geopoint.address or ''} {geopoint.raw_location}"
                    )
                    self.db.add_geopoint(geopoint, embedding)
                    self.db.update_message_geopoint(msg.id, geopoint.id)

                    all_geopoints.append(geopoint)

            except Exception as e:
                logger.warning(f"Failed to process message {msg.id}: {e}")

        return all_geopoints

    def extract_locations_batch(self, texts: list[str]) -> list[list[dict]]:
        """Extract locations from multiple texts efficiently."""
        results = []
        for text in texts:
            locations = self.extract_locations(text)
            results.append(locations)
        return results
