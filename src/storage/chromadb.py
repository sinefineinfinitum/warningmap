"""ChromaDB client wrapper for vector storage."""

import uuid
from datetime import datetime
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.storage.config import settings
from src.storage.models import GeolocationPoint, Message, Sentiment, UserFeedback


class ChromaDBClient:
    """Wrapper for ChromaDB operations."""

    def __init__(self, persist_directory: str | None = None):
        persist_dir = persist_directory or settings.chromadb_path
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        self._messages_collection = None
        self._geopoints_collection = None
        self._corrections_collection = None
        self._raw_messages_collection = None
        self._lock_timeout = 30

    def _get_collection(self, name: str):
        """Get or create collection with retry logic for locked database."""
        import time

        max_retries = 3
        for attempt in range(max_retries):
            try:
                return self.client.get_or_create_collection(name)
            except Exception as e:
                if "database is locked" in str(e).lower() and attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                raise

    @property
    def raw_messages_collection(self):
        if self._raw_messages_collection is None:
            self._raw_messages_collection = self._get_collection(
                name=settings.chromadb_collection_raw_messages,
            )
        return self._raw_messages_collection

    @property
    def messages_collection(self):
        if self._messages_collection is None:
            self._messages_collection = self._get_collection(
                name=settings.chromadb_collection_messages,
            )
        return self._messages_collection

    @property
    def geopoints_collection(self):
        if self._geopoints_collection is None:
            self._geopoints_collection = self._get_collection(
                name=settings.chromadb_collection_geopoints,
            )
        return self._geopoints_collection

    @property
    def corrections_collection(self):
        if self._corrections_collection is None:
            self._corrections_collection = self._get_collection(
                name=settings.chromadb_collection_corrections,
            )
        return self._corrections_collection

    def _serialize_metadata(self, data: dict) -> dict:
        """Convert metadata values to ChromaDB-compatible types."""
        result = {}
        for key, value in data.items():
            if value is None:
                result[key] = ""
            elif isinstance(value, bool):
                result[key] = "true" if value else "false"
            elif isinstance(value, int):
                result[key] = float(value)
            elif isinstance(value, float):
                result[key] = value
            elif isinstance(value, str):
                result[key] = value
            elif hasattr(value, "isoformat"):
                result[key] = value.isoformat()
            else:
                result[key] = str(value) if value else ""
        return result

    def add_message(
        self,
        message: Message,
        embedding: list[float],
    ) -> str:
        """Add a message to the messages collection."""
        msg_id = message.id or str(uuid.uuid4())
        metadata = self._serialize_metadata(
            {
                "chat_id": message.chat_id,
                "sentiment": message.sentiment.value if message.sentiment else None,
                "language": message.language.value if message.language else None,
                "timestamp": message.timestamp.isoformat() if message.timestamp else None,
                "reply_to_id": message.reply_to_id,
                "root_geopoint_id": message.root_geopoint_id,
            }
        )
        self.messages_collection.add(
            ids=[msg_id],
            embeddings=[embedding],
            documents=[message.text],
            metadatas=[metadata],
        )
        return msg_id

    def add_geopoint(self, geopoint: GeolocationPoint, embedding: list[float]) -> str:
        """Add a geolocation point to the collection."""
        gp_id = geopoint.id or str(uuid.uuid4())
        metadata = self._serialize_metadata(
            {
                "message_id": geopoint.message_id,
                "chat_id": geopoint.chat_id,
                "district_id": geopoint.district_id,
                "latitude": geopoint.latitude,
                "longitude": geopoint.longitude,
                "confidence": geopoint.confidence,
                "verified": geopoint.verified,
                "state": geopoint.state.value,
            }
        )
        self.geopoints_collection.add(
            ids=[gp_id],
            embeddings=[embedding],
            documents=[f"{geopoint.address or ''} {geopoint.raw_location}".strip()],
            metadatas=[metadata],
        )
        return gp_id

    def add_correction(self, correction: UserFeedback, embedding: list[float]) -> str:
        """Add a user correction to the corrections collection."""
        corr_id = correction.id or str(uuid.uuid4())
        metadata = self._serialize_metadata(
            {
                "message_id": correction.message_id,
                "feedback_type": correction.feedback_type.value,
                "original_value": correction.original_value,
                "corrected_value": correction.corrected_value,
                "used_for_training": correction.used_for_training,
            }
        )
        self.corrections_collection.add(
            ids=[corr_id],
            embeddings=[embedding],
            documents=[correction.corrected_value],
            metadatas=[metadata],
        )
        return corr_id

    def query_messages(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: Optional[dict[str, Any]] = None,
    ) -> dict:
        """Query messages by embedding similarity."""
        return self.messages_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
        )

    def query_geopoints(
        self,
        query_embedding: list[float],
        n_results: int = 10,
        where: Optional[dict[str, Any]] = None,
    ) -> dict:
        """Query geopoints by embedding similarity."""
        return self.geopoints_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
        )

    def filter_messages(
        self,
        district_id: Optional[str] = None,
        sentiment: Optional[Sentiment] = None,
        chat_id: Optional[str] = None,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        limit: int = 100,
    ) -> list[dict]:
        """Filter messages by various criteria."""
        where = {}
        if district_id:
            where["district_id"] = district_id
        if sentiment:
            where["sentiment"] = sentiment.value
        if chat_id:
            where["chat_id"] = chat_id

        results = self.messages_collection.get(where=where if where else None, limit=limit)
        messages = []
        for i, msg_id in enumerate(results["ids"]):
            messages.append(
                {
                    "id": msg_id,
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i],
                }
            )
        return messages

    def get_message(self, message_id: str) -> Optional[dict]:
        """Get a single message by ID."""
        results = self.messages_collection.get(ids=[message_id])
        if not results["ids"]:
            return None
        return {
            "id": results["ids"][0],
            "text": results["documents"][0],
            "metadata": results["metadatas"][0],
            "embedding": results["embeddings"][0] if results.get("embeddings") else None,
        }

    def get_geopoint(self, geopoint_id: str) -> Optional[dict]:
        """Get a single geopoint by ID."""
        results = self.geopoints_collection.get(ids=[geopoint_id])
        if not results["ids"]:
            return None
        return {
            "id": results["ids"][0],
            "text": results["documents"][0],
            "metadata": results["metadatas"][0],
        }

    def update_message_sentiment(
        self,
        message_id: str,
        sentiment: Sentiment,
        confidence: float,
    ) -> None:
        """Update sentiment for a message."""
        self.messages_collection.update(
            ids=[message_id],
            metadatas=[{"sentiment": sentiment.value, "sentiment_confidence": confidence}],
        )

    def update_message_geopoint(self, message_id: str, geopoint_id: str) -> None:
        """Link a message to a geopoint."""
        existing = self.get_message(message_id)
        if existing:
            metadata = existing["metadata"].copy()
            metadata["root_geopoint_id"] = geopoint_id
            self.messages_collection.update(ids=[message_id], metadatas=[metadata])

    def update_message_language(self, message_id: str, language: str) -> None:
        """Update language for a message."""
        existing = self.get_message(message_id)
        if existing:
            metadata = existing["metadata"].copy()
            metadata["language"] = language
            self.messages_collection.update(ids=[message_id], metadatas=[metadata])

    def count_messages(self, where: Optional[dict] = None) -> int:
        """Count messages in collection."""
        return len(self.messages_collection.get(where=where)["ids"])

    def count_geopoints(self, where: Optional[dict] = None) -> int:
        """Count geopoints in collection."""
        return len(self.geopoints_collection.get(where=where)["ids"])

    def count_corrections(self, where: Optional[dict] = None) -> int:
        """Count corrections in collection."""
        return len(self.corrections_collection.get(where=where)["ids"])

    def add_raw_message(self, message_data: dict) -> str:
        """Add raw Telegram message data."""
        msg_id = str(message_data.get("id", uuid.uuid4()))
        metadata = self._serialize_metadata(
            {
                "chat_id": message_data.get("chat_id"),
                "timestamp": message_data.get("date"),
                "from_id": message_data.get("from_id"),
                "sender": message_data.get("from"),
                "reply_to_msg_id": message_data.get("reply_to_msg_id"),
                "forward_from": message_data.get("forward_from"),
                "group_id": message_data.get("group_id"),
            }
        )
        self.raw_messages_collection.add(
            ids=[msg_id],
            documents=[message_data.get("message", "")],
            metadatas=[metadata],
        )
        return msg_id

    def get_raw_message(self, message_id: str) -> Optional[dict]:
        """Get raw message by ID."""
        results = self.raw_messages_collection.get(ids=[message_id])
        if not results["ids"]:
            return None
        return {
            "id": results["ids"][0],
            "text": results["documents"][0],
            "metadata": results["metadatas"][0],
        }

    def get_raw_messages_by_chat(self, chat_id: str, limit: int = 100) -> list[dict]:
        """Get all raw messages for a chat."""
        results = self.raw_messages_collection.get(
            where={"chat_id": chat_id},
            limit=limit,
        )
        messages = []
        for i, msg_id in enumerate(results["ids"]):
            messages.append(
                {
                    "id": msg_id,
                    "text": results["documents"][i],
                    "metadata": results["metadatas"][i],
                }
            )
        return messages
