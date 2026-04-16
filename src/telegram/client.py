"""Telegram client wrapper using Telethon."""

from datetime import datetime
from pathlib import Path
from typing import Optional

from telethon import TelegramClient
from telethon.types import Chat, Message as TelethonMessage, InputPeerChannel, InputPeerChat

from src.storage.config import settings, load_credentials
from src.storage.models import Chat as ChatModel
from src.utils.logging import get_logger

logger = get_logger("telegram.client")


class TelegramClientWrapper:
    """Wrapper for Telethon Telegram client."""

    def __init__(self, session_name: Optional[str] = None):
        self.session_name = session_name or settings.tg_session
        self._client: Optional[TelegramClient] = None
        self._credentials: Optional[dict] = None

    @property
    def credentials(self) -> dict:
        if self._credentials is None:
            self._credentials = load_credentials(settings.credentials_config_path)
        return self._credentials

    @property
    def api_id(self) -> int:
        api_id = self.credentials.get("tg_api_id") or settings.tg_api_id
        if not api_id:
            raise ValueError("Telegram API ID not configured. Run 'warningmap configure' first.")
        return int(api_id)

    @property
    def api_hash(self) -> str:
        api_hash = self.credentials.get("tg_api_hash") or settings.tg_api_hash
        if not api_hash:
            raise ValueError("Telegram API Hash not configured. Run 'warningmap configure' first.")
        return api_hash

    @property
    def session_path(self) -> str:
        base_dir = "/app" if Path("/app").exists() else "."
        return f"{base_dir}/{self.session_name}.session"

    async def connect(self) -> TelegramClient:
        """Connect to Telegram."""
        if self._client is None:
            self._client = TelegramClient(self.session_path, self.api_id, self.api_hash)
            await self._client.start()
            logger.info("Connected to Telegram")
        return self._client

    async def disconnect(self) -> None:
        """Disconnect from Telegram."""
        if self._client:
            await self._client.disconnect()
            self._client = None
            logger.info("Disconnected from Telegram")

    async def list_chats(self) -> list[Chat]:
        """List all accessible chats."""
        client = await self.connect()
        dialogs = await client.get_dialogs()
        return [dialog.entity for dialog in dialogs]

    async def get_entity_by_id(self, chat_id: int) -> Chat:
        """Get chat entity by ID, using dialogs cache if needed."""
        client = await self.connect()
        dialogs = await client.get_dialogs()
        for dialog in dialogs:
            if dialog.entity.id == chat_id:
                return dialog.entity
        return await client.get_entity(chat_id)

    async def get_chat(self, chat_id: int) -> Chat:
        """Get a specific chat by ID."""
        return await self.get_entity_by_id(chat_id)

    async def get_messages(
        self,
        chat_id: int,
        limit: Optional[int] = None,
        offset_id: int = 0,
    ) -> list[TelethonMessage]:
        """Get messages from a chat."""
        entity = await self.get_entity_by_id(chat_id)
        client = await self.connect()
        messages = []
        async for message in client.iter_messages(entity, limit=limit, offset_id=offset_id):
            messages.append(message)
        return messages

    async def get_message_count(self, chat_id: int) -> int:
        """Get total message count in a chat."""
        entity = await self.get_entity_by_id(chat_id)
        client = await self.connect()
        return await client.get_message_count(entity)


class SyncTelegramClient:
    """Synchronous wrapper for TelegramClientWrapper."""

    def __init__(self, session_name: Optional[str] = None):
        self.wrapper = TelegramClientWrapper(session_name)

    def list_chats(self) -> list[Chat]:
        """List all accessible chats synchronously."""
        import asyncio

        return asyncio.run(self.wrapper.list_chats())

    def get_chat(self, chat_id: int) -> Chat:
        """Get a specific chat synchronously."""
        import asyncio

        return asyncio.run(self.wrapper.get_chat(chat_id))

    def get_messages(self, chat_id: int, limit: Optional[int] = None) -> list[TelethonMessage]:
        """Get messages from a chat synchronously."""
        import asyncio

        return asyncio.run(self.wrapper.get_messages(chat_id, limit))

    def get_message_count(self, chat_id: int) -> int:
        """Get message count synchronously."""
        import asyncio

        return asyncio.run(self.wrapper.get_message_count(chat_id))
