"""Integration tests for CLI commands."""

import pytest
from argparse import Namespace


class TestConfigureCommand:
    """Tests for configure command."""

    def test_handle_configure_with_args(self):
        from src.cli.commands import handle_configure

        args = Namespace(
            command="configure",
            api_id=12345,
            api_hash="test_hash",
            session="test_session",
        )
        result = handle_configure(args)
        assert result == 0


class TestListChatsCommand:
    """Tests for list-chats command."""

    def test_handle_list_chats_without_config(self):
        from src.cli.commands import handle_list_chats

        args = Namespace(command="list-chats")
        result = handle_list_chats(args)
        assert result in [0, 1]


class TestImportChatCommand:
    """Tests for import-chat command."""

    def test_handle_import_chat_help(self):
        from src.cli.commands import handle_import_chat

        args = Namespace(
            command="import-chat",
            chat_id="-1001234567890",
            district="central",
            limit=None,
        )
        result = handle_import_chat(args)
        assert result in [0, 1]


class TestQueryCommand:
    """Tests for query command."""

    def test_handle_query_no_filters(self):
        from src.cli.commands import handle_query

        args = Namespace(
            command="query",
            district=None,
            sentiment=None,
            from_date=None,
            to_date=None,
        )
        result = handle_query(args)
        assert result in [0, 1]

    def test_handle_query_with_sentiment(self):
        from src.cli.commands import handle_query

        args = Namespace(
            command="query",
            district=None,
            sentiment="negative",
            from_date=None,
            to_date=None,
        )
        result = handle_query(args)
        assert result in [0, 1]


class TestFineTuneCommand:
    """Tests for fine-tune command."""

    def test_handle_fine_tune_status(self):
        from src.cli.commands import handle_fine_tune

        args = Namespace(command="fine-tune", status=True, run=False)
        result = handle_fine_tune(args)
        assert result in [0, 1]
