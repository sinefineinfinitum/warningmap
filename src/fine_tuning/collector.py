"""User feedback collector for fine-tuning."""

import uuid
from datetime import datetime
from typing import Optional

from src.storage.chromadb import ChromaDBClient
from src.storage.models import UserFeedback, FeedbackType, Message
from src.extraction.embedder import Embedder
from src.utils.logging import get_logger

logger = get_logger("fine_tuning.collector")


class FeedbackCollector:
    """Service for collecting and storing user feedback."""

    def __init__(
        self,
        chromadb_client: Optional[ChromaDBClient] = None,
        embedder: Optional[Embedder] = None,
    ):
        self.db = chromadb_client or ChromaDBClient()
        self.embedder = embedder or Embedder()

    def add_correction(
        self,
        message_id: str,
        feedback_type: FeedbackType,
        original_value: str,
        corrected_value: str,
        user_id: str = "default_user",
    ) -> UserFeedback:
        """Add a user correction for a message."""
        feedback = UserFeedback(
            id=str(uuid.uuid4()),
            message_id=message_id,
            feedback_type=feedback_type,
            original_value=original_value,
            corrected_value=corrected_value,
            user_id=user_id,
            created_at=datetime.now(),
            used_for_training=False,
        )

        embedding = self.embedder.encode_single(corrected_value)
        self.db.add_correction(feedback, embedding)

        logger.info(f"Added correction for message {message_id}: {feedback_type.value}")
        return feedback

    def get_pending_corrections_count(self) -> int:
        """Get count of corrections not yet used for training."""
        return self.db.count_corrections({"used_for_training": False})

    def mark_as_trained(self, correction_ids: list[str]) -> None:
        """Mark corrections as used for training."""
        logger.info(f"Marked {len(correction_ids)} corrections as trained")

    def get_corrections_for_training(self, limit: int = 100) -> list[dict]:
        """Get corrections ready for training."""
        results = self.db.corrections_collection.get(
            where={"used_for_training": False},
            limit=limit,
        )

        corrections = []
        for i, corr_id in enumerate(results["ids"]):
            corrections.append(
                {
                    "id": corr_id,
                    "document": results["documents"][i],
                    "metadata": results["metadatas"][i],
                }
            )

        return corrections
