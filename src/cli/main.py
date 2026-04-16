"""CLI entry point for WarningMap."""

import argparse
import sys

from src.utils.logging import setup_logging, get_logger


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="warningmap",
        description="Telegram Chat Geolocation Analyzer",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    configure_parser = subparsers.add_parser("configure", help="Configure Telegram API credentials")
    configure_parser.add_argument("--api-id", type=int, help="Telegram API ID")
    configure_parser.add_argument("--api-hash", type=str, help="Telegram API Hash")
    configure_parser.add_argument(
        "--session", type=str, default="warningmap_session", help="Session name"
    )

    list_parser = subparsers.add_parser("list-chats", help="List accessible Telegram chats")

    import_parser = subparsers.add_parser("import-chat", help="Import chat history")
    import_parser.add_argument("--chat-id", type=str, required=True, help="Telegram chat ID")
    import_parser.add_argument("--district", type=str, help="Assign to district")
    import_parser.add_argument("--limit", type=int, help="Max messages to import")

    process_parser = subparsers.add_parser(
        "process-messages", help="Process messages for extraction"
    )
    process_parser.add_argument("--chat-id", type=str, required=True, help="Chat ID to process")
    process_parser.add_argument("--batch-size", type=int, default=50, help="Batch size")

    query_parser = subparsers.add_parser("query", help="Query messages")
    query_parser.add_argument("--district", type=str, help="Filter by district")
    query_parser.add_argument(
        "--sentiment",
        type=str,
        choices=["positive", "negative", "neutral"],
        help="Filter by sentiment",
    )
    query_parser.add_argument("--from", dest="from_date", type=str, help="Start date (YYYY-MM-DD)")
    query_parser.add_argument("--to", dest="to_date", type=str, help="End date (YYYY-MM-DD)")

    correct_parser = subparsers.add_parser("correct", help="Submit correction")
    correct_parser.add_argument("--message-id", type=str, required=True, help="Target message ID")
    correct_parser.add_argument(
        "--type",
        type=str,
        required=True,
        choices=["geolocation", "sentiment"],
        help="Correction type",
    )
    correct_parser.add_argument("--value", type=str, required=True, help="Corrected value")

    review_parser = subparsers.add_parser("review", help="Review pending corrections")
    review_parser.add_argument("--message-id", type=str, help="Specific message ID")

    finetune_parser = subparsers.add_parser("fine-tune", help="Manage fine-tuning")
    finetune_parser.add_argument("--status", action="store_true", help="Show status")
    finetune_parser.add_argument("--run", action="store_true", help="Run fine-tuning")

    return parser


def main() -> int:
    """Main entry point."""
    setup_logging()
    logger = get_logger("cli.main")

    parser = create_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    logger.info(f"Running command: {args.command}")

    try:
        from src.cli.commands import handle_command

        return handle_command(args)
    except ImportError as e:
        logger.error(f"Failed to import commands: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Command failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
