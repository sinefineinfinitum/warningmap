"""Pytest configuration and fixtures."""

import pytest
import sys
from pathlib import Path

src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def sample_message():
    """Sample message for testing."""
    from datetime import datetime
    from src.storage.models import Message

    return Message(
        id="test_msg_1",
        chat_id="test_chat_1",
        text="В парке Горького на улице Пушкина образовалась яма",
        timestamp=datetime.now(),
    )


@pytest.fixture
def sample_chat():
    """Sample chat for testing."""
    from datetime import datetime
    from src.storage.models import Chat

    return Chat(
        id="test_chat_1",
        title="Test Chat",
        district_id="central",
        created_at=datetime.now(),
    )
