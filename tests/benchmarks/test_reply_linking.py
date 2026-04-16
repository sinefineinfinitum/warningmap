"""Tests for reply linking accuracy."""

import pytest
from src.storage.sync import ThreadLinker
from src.storage.models import Message, GeolocationPoint
from datetime import datetime
import uuid


class TestReplyLinkingAccuracy:
    """Tests for reply to geopoint linking."""

    @pytest.fixture
    def linker(self):
        return ThreadLinker()

    def test_direct_reply_linking(self, linker):
        """Test linking a direct reply to parent message geopoint."""
        parent_id = str(uuid.uuid4())
        reply_id = str(uuid.uuid4())

        parent_message = Message(
            id=parent_id,
            chat_id="chat_1",
            text="Parent message with location",
            timestamp=datetime.now(),
            root_geopoint_id="geo_123",
        )

        reply_message = Message(
            id=reply_id,
            chat_id="chat_1",
            text="Reply message",
            timestamp=datetime.now(),
            reply_to_id=parent_id,
        )

        class MockDB:
            def get_message(self, msg_id):
                if msg_id == parent_id:
                    return {
                        "id": parent_id,
                        "metadata": {"root_geopoint_id": "geo_123"},
                    }
                return None

            def messages_collection(self):
                return MockCollection()

        class MockCollection:
            def update(self, ids, metadatas=None):
                pass

        linker.db = MockDB()
        result = linker.link_reply_to_geopoint(reply_message, parent_id)

        assert result == "geo_123", "Reply should be linked to parent's geopoint"

    def test_nested_reply_chain(self, linker):
        """Test handling of nested reply chains."""
        messages = [
            Message(
                id="msg_1",
                chat_id="chat_1",
                text="Original message with location",
                timestamp=datetime.now(),
                root_geopoint_id="geo_1",
            ),
            Message(
                id="msg_2",
                chat_id="chat_1",
                text="First reply",
                timestamp=datetime.now(),
                reply_to_id="msg_1",
                root_geopoint_id="geo_1",
            ),
            Message(
                id="msg_3",
                chat_id="chat_1",
                text="Second reply",
                timestamp=datetime.now(),
                reply_to_id="msg_2",
            ),
            Message(
                id="msg_4",
                chat_id="chat_1",
                text="Third reply",
                timestamp=datetime.now(),
                reply_to_id="msg_3",
            ),
        ]

        results = linker.process_reply_chain(messages)

        assert results["msg_3"] == "geo_1", "Nested reply should inherit root geopoint"
        assert results["msg_4"] == "geo_1", "Deep nested reply should inherit root geopoint"

    def test_reply_without_parent_geopoint(self, linker):
        """Test reply to message without geopoint."""
        parent_id = str(uuid.uuid4())
        reply_id = str(uuid.uuid4())

        reply_message = Message(
            id=reply_id,
            chat_id="chat_1",
            text="Reply message",
            timestamp=datetime.now(),
            reply_to_id=parent_id,
        )

        class MockDB:
            def get_message(self, msg_id):
                if msg_id == parent_id:
                    return {
                        "id": parent_id,
                        "metadata": {},
                    }
                return None

            def messages_collection(self):
                return MockCollection()

        class MockCollection:
            def update(self, ids, metadatas=None):
                pass

        linker.db = MockDB()
        result = linker.link_reply_to_geopoint(reply_message, parent_id)

        assert result is None, "Should return None when parent has no geopoint"

    def test_reply_without_parent_message(self, linker):
        """Test reply to non-existent parent message."""
        reply_message = Message(
            id="reply_id",
            chat_id="chat_1",
            text="Reply message",
            timestamp=datetime.now(),
            reply_to_id="nonexistent_parent",
        )

        class MockDB:
            def get_message(self, msg_id):
                return None

            def messages_collection(self):
                return MockCollection()

        class MockCollection:
            def update(self, ids, metadatas=None):
                pass

        linker.db = MockDB()
        result = linker.link_reply_to_geopoint(reply_message, "nonexistent_parent")

        assert result is None, "Should return None when parent message not found"

    def test_message_without_reply(self, linker):
        """Test non-reply messages retain their geopoint."""
        messages = [
            Message(
                id="msg_1",
                chat_id="chat_1",
                text="Standalone message",
                timestamp=datetime.now(),
                root_geopoint_id="geo_1",
            ),
        ]

        results = linker.process_reply_chain(messages)

        assert results["msg_1"] == "geo_1", "Non-reply message should retain geopoint"
