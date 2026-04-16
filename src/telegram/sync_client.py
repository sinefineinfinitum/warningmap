"""Synchronous wrapper for TelegramClientWrapper."""

import asyncio
from typing import Optional

from telethon.types import Chat, Message as TelethonMessage

from src.telegram.client import TelegramClientWrapper


class SyncTelegramClient:
    """Synchronous wrapper for TelegramClientWrapper using shared event loop."""

    def __init__(self, session_name: Optional[str] = None):
        self.wrapper = TelegramClientWrapper(session_name)
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _run(self, coro):
        """Run coroutine in shared event loop."""
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
        return self._loop.run_until_complete(coro)

    def list_chats(self) -> list[Chat]:
        """List all accessible chats synchronously."""
        return self._run(self.wrapper.list_chats())

    def get_chat(self, chat_id: int) -> Chat:
        """Get a specific chat synchronously."""
        return self._run(self.wrapper.get_chat(chat_id))

    def get_messages(self, chat_id: int, limit: Optional[int] = None) -> list[TelethonMessage]:
        """Get messages from a chat synchronously."""
        return self._run(self.wrapper.get_messages(chat_id, limit))

    def get_message_count(self, chat_id: int) -> int:
        """Get message count synchronously."""
        return self._run(self.wrapper.get_message_count(chat_id))
