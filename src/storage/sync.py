"""Storage sync and thread linking for reply-to-geopoint associations."""

from typing import Optional

from src.storage.models import (
    Chat,
    District,
    GeolocationPoint,
    Message,
    Sentiment,
    UserFeedback,
    FeedbackType,
    MessageState,
    GeoPointState,
)
from src.storage.chromadb import ChromaDBClient


class ThreadLinker:
    """Service for linking reply messages to parent message geopoints."""

    def __init__(self, db: Optional[ChromaDBClient] = None):
        self.db = db or ChromaDBClient()

    def link_reply_to_geopoint(
        self,
        reply_message: Message,
        parent_message_id: str,
    ) -> Optional[str]:
        """Link a reply message to its parent's geopoint.

        Args:
            reply_message: The reply message to link
            parent_message_id: ID of the parent message that has a geopoint

        Returns:
            Root geopoint ID if successful, None otherwise
        """
        parent = self.db.get_message(parent_message_id)
        if not parent:
            return None

        root_geopoint_id = parent.get("metadata", {}).get("root_geopoint_id")
        if not root_geopoint_id:
            return None

        self._update_message_root_geopoint(reply_message.id, root_geopoint_id)
        return root_geopoint_id

    def _update_message_root_geopoint(self, message_id: str, root_geopoint_id: str) -> None:
        """Update message with root geopoint ID."""
        existing = self.db.get_message(message_id)
        if existing:
            metadata = existing["metadata"].copy()
            metadata["root_geopoint_id"] = root_geopoint_id
            self.db.messages_collection.update(ids=[message_id], metadatas=[metadata])

    def process_reply_chain(
        self,
        messages: list[Message],
    ) -> dict[str, Optional[str]]:
        """Process a chain of messages and link replies to geopoints.

        Args:
            messages: List of messages in chronological order

        Returns:
            Dict mapping message_id to root_geopoint_id (or None if not linked)
        """
        results = {}
        message_map = {msg.id: msg for msg in messages}
        geopoint_map: dict[str, Optional[str]] = {}

        for msg in messages:
            if msg.reply_to_id:
                parent_msg = message_map.get(msg.reply_to_id)
                if parent_msg and parent_msg.root_geopoint_id:
                    self._update_message_root_geopoint(msg.id, parent_msg.root_geopoint_id)
                    results[msg.id] = parent_msg.root_geopoint_id
                    geopoint_map[msg.id] = parent_msg.root_geopoint_id
                elif parent_msg and parent_msg.reply_to_id:
                    grandparent_geopoint = geopoint_map.get(parent_msg.reply_to_id)
                    if grandparent_geopoint:
                        self._update_message_root_geopoint(msg.id, grandparent_geopoint)
                        results[msg.id] = grandparent_geopoint
                        geopoint_map[msg.id] = grandparent_geopoint
                else:
                    results[msg.id] = None
                    geopoint_map[msg.id] = None
            else:
                results[msg.id] = msg.root_geopoint_id
                geopoint_map[msg.id] = msg.root_geopoint_id

        return results


__all__ = [
    "Chat",
    "District",
    "GeolocationPoint",
    "Message",
    "Sentiment",
    "UserFeedback",
    "FeedbackType",
    "MessageState",
    "GeoPointState",
    "ThreadLinker",
]
