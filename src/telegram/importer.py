"""Chat and message import service."""

from datetime import datetime
from typing import Optional

from telethon.types import Message as TelethonMessage

from src.storage.models import Chat as ChatModel, Message as MessageModel
from src.storage.chromadb import ChromaDBClient
from src.extraction.embedder import Embedder
from src.utils.logging import get_logger

logger = get_logger("telegram.importer")


class ChatImporter:
    """Service for importing Telegram chats."""

    def __init__(
        self,
        chromadb_client: Optional[ChromaDBClient] = None,
        embedder: Optional[Embedder] = None,
    ):
        self.db = chromadb_client or ChromaDBClient()
        self.embedder = embedder or Embedder()

    def import_chat(
        self,
        chat_id: str,
        chat_title: str,
        messages: list[TelethonMessage],
        district_id: str = "unassigned",
    ) -> ChatModel:
        """Import a chat with all its messages."""
        logger.info(f"Importing chat '{chat_title}' with {len(messages)} messages")

        chat = ChatModel(
            id=chat_id,
            title=chat_title,
            district_id=district_id,
            created_at=datetime.now(),
            message_count=len(messages),
        )

        imported_count = 0
        for msg in messages:
            try:
                self._import_message(msg, chat_id)
                imported_count += 1
            except Exception as e:
                logger.warning(f"Failed to import message {msg.id}: {e}")

        logger.info(f"Imported {imported_count}/{len(messages)} messages")
        return chat

    def _import_message(self, msg: TelethonMessage, chat_id: str) -> MessageModel:
        """Import a single message."""
        text = msg.text or msg.message or ""

        timestamp = msg.date if msg.date else datetime.now()

        message = MessageModel(
            id=str(msg.id),
            chat_id=chat_id,
            text=text,
            timestamp=timestamp,
            reply_to_id=str(msg.reply_to_msg_id) if msg.reply_to_msg_id else None,
        )

        raw_message_data = {
            "id": str(msg.id),
            "chat_id": chat_id,
            "date": timestamp.isoformat() if timestamp else None,
            "message": text,
            "from": msg.from_id if hasattr(msg, "from_id") and msg.from_id else None,
            "from_id": str(msg.from_id) if hasattr(msg, "from_id") and msg.from_id else None,
            "reply_to_msg_id": str(msg.reply_to_msg_id) if msg.reply_to_msg_id else None,
            "forward_from": str(msg.forward) if hasattr(msg, "forward") and msg.forward else None,
            "group_id": str(msg.grouped_id) if msg.grouped_id else None,
        }
        self.db.add_raw_message(raw_message_data)

        if text:
            embedding = self.embedder.encode_single(text)
            self.db.add_message(message, embedding)

        return message

    def assign_district(self, chat_id: str, district_id: str) -> None:
        """Manually assign a district to a chat."""
        logger.info(f"Assigning district '{district_id}' to chat '{chat_id}'")
        logger.info("District assignment update not yet persisted")

    def get_chat_info(self, chat_id: str) -> Optional[dict]:
        """Get chat information from storage."""
        return {
            "id": chat_id,
            "district_id": "unassigned",
            "message_count": 0,
        }
