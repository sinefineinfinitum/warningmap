"""CLI command handlers."""

from argparse import Namespace

from src.utils.logging import get_logger

logger = get_logger("cli.commands")


def handle_command(args: Namespace) -> int:
    """Route command to appropriate handler."""
    command = args.command

    if command == "configure":
        return handle_configure(args)
    elif command == "list-chats":
        return handle_list_chats(args)
    elif command == "import-chat":
        return handle_import_chat(args)
    elif command == "process-messages":
        return handle_process_messages(args)
    elif command == "query":
        return handle_query(args)
    elif command == "correct":
        return handle_correct(args)
    elif command == "review":
        return handle_review(args)
    elif command == "fine-tune":
        return handle_fine_tune(args)
    else:
        logger.error(f"Unknown command: {command}")
        return 1


def handle_configure(args: Namespace) -> int:
    """Handle configure command."""
    from src.storage.config import save_credentials

    credentials = {}
    if args.api_id:
        credentials["tg_api_id"] = args.api_id
    if args.api_hash:
        credentials["tg_api_hash"] = args.api_hash
    if args.session:
        credentials["tg_session"] = args.session

    if not credentials:
        logger.error("No credentials provided. Use --api-id and --api-hash")
        return 1

    save_credentials(credentials)
    logger.info("Credentials saved successfully")
    return 0


def handle_list_chats(args: Namespace) -> int:
    """Handle list-chats command."""
    logger.info("Listing chats...")
    try:
        from src.telegram.sync_client import SyncTelegramClient

        client = SyncTelegramClient()
        chats = client.list_chats()
        print("ID                    Title                  Type")
        print("-" * 60)
        for chat in chats:
            chat_type = type(chat).__name__
            title = getattr(chat, "title", None) or getattr(chat, "first_name", "Unknown")
            print(f"{chat.id:<20} {title:<25} {chat_type}")
        return 0
    except ValueError as e:
        logger.error(str(e))
        print(f"Error: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Failed to list chats: {e}")
        print(f"Failed to list chats: {e}")
        return 1


def handle_import_chat(args: Namespace) -> int:
    """Handle import-chat command."""
    logger.info(f"Importing chat: {args.chat_id}")
    try:
        from src.telegram.sync_client import SyncTelegramClient
        from src.telegram.importer import ChatImporter
        import asyncio

        client = SyncTelegramClient()
        importer = ChatImporter()

        chat_id = int(args.chat_id)
        print(f"Importing chat {args.chat_id}...")

        messages = client.get_messages(chat_id, limit=getattr(args, "limit", 100000))
        print(f"Retrieved {len(messages)} messages")

        chat = client.get_chat(chat_id)
        district_id = args.district or "unassigned"

        importer.import_chat(
            chat_id=str(chat_id),
            chat_title=chat.title,
            messages=messages,
            district_id=district_id,
        )

        print(f"Successfully imported chat '{chat.title}'")
        return 0
    except ValueError as e:
        logger.error(str(e))
        print(f"Error: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Failed to import chat: {e}")
        print(f"Failed to import chat: {e}")
        return 1


def handle_process_messages(args: Namespace) -> int:
    """Handle process-messages command."""
    logger.info(f"Processing messages for chat: {args.chat_id}")
    try:
        from src.extraction.geopoint import GeolocationExtractor
        from src.extraction.language import LanguageDetector
        from src.sentiment.analyzer import SentimentAnalyzer
        from src.storage.chromadb import ChromaDBClient

        db = ChromaDBClient()
        extractor = GeolocationExtractor()
        sentiment_analyzer = SentimentAnalyzer()
        language_detector = LanguageDetector()

        chat_id = args.chat_id
        batch_size = args.batch_size

        total_messages = db.count_messages({"chat_id": chat_id})
        if total_messages == 0:
            print(f"No messages found for chat {chat_id}")
            return 0

        print(f"Processing messages for chat {chat_id}...")
        print(f"Batch size: {batch_size}")
        print(f"Total messages: {total_messages}")

        processed = 0
        geopoints_count = 0
        batches = (total_messages + batch_size - 1) // batch_size

        for i in range(batches):
            print(f"Batch {i + 1}/{batches}: Processing...")
            batch_start = i * batch_size
            batch_end = min(batch_start + batch_size, total_messages)

            messages = db.messages_collection.get(
                where={"chat_id": chat_id},
                limit=batch_size,
                offset=batch_start,
            )

            for idx, msg_id in enumerate(messages["ids"]):
                msg_text = messages["documents"][idx]
                metadata = messages["metadatas"][idx]

                language = language_detector.detect(msg_text)
                db.update_message_language(msg_id, language.value)
                print(f"  [{i * batch_size + idx + 1}] Language: {language.value}")

                sentiment, confidence = sentiment_analyzer.analyze_sentiment(msg_text)
                if sentiment:
                    db.update_message_sentiment(msg_id, sentiment, confidence)

                processed += 1

        print(f"Completed: {processed} processed, {geopoints_count} geopoints extracted")
        return 0
    except Exception as e:
        logger.exception(f"Failed to process messages: {e}")
        print(f"Failed to process messages: {e}")
        return 1


def handle_query(args: Namespace) -> int:
    """Handle query command."""
    logger.info("Querying messages...")
    try:
        from src.storage.chromadb import ChromaDBClient
        from src.storage.models import Sentiment

        db = ChromaDBClient()

        sentiment = None
        if args.sentiment:
            sentiment = Sentiment(args.sentiment)

        messages = db.filter_messages(
            district_id=args.district,
            sentiment=sentiment,
        )

        print(f"Found {len(messages)} messages:")
        print("-" * 80)

        for msg in messages[:20]:
            meta = msg["metadata"]
            sentiment_str = meta.get("sentiment", "unknown")
            geopoint_id = meta.get("root_geopoint_id", "")
            print(f"[{sentiment_str:>8}] {msg['text'][:60]}...")
            if geopoint_id:
                print(f"          -> Geopoint: {geopoint_id}")

        if len(messages) > 20:
            print(f"\n... and {len(messages) - 20} more messages")

        return 0
    except Exception as e:
        logger.exception(f"Failed to query messages: {e}")
        print(f"Failed to query messages: {e}")
        return 1


def handle_correct(args: Namespace) -> int:
    """Handle correct command."""
    logger.info(f"Correcting message {args.message_id}: {args.type} = {args.value}")
    try:
        from src.fine_tuning.collector import FeedbackCollector
        from src.storage.models import FeedbackType
        from src.storage.chromadb import ChromaDBClient

        db = ChromaDBClient()

        message = db.get_message(args.message_id)
        if not message:
            print(f"Message {args.message_id} not found")
            return 1

        feedback_type = FeedbackType(args.type)
        original_value = message.get("metadata", {}).get(args.type, "")

        collector = FeedbackCollector(db)
        collector.add_correction(
            message_id=args.message_id,
            feedback_type=feedback_type,
            original_value=original_value or "unknown",
            corrected_value=args.value,
        )

        pending = collector.get_pending_corrections_count()
        print(f"Correction saved: message {args.message_id}, type={args.type}")
        print(f"Pending training examples: {pending}")
        return 0
    except Exception as e:
        logger.exception(f"Failed to save correction: {e}")
        print(f"Failed to save correction: {e}")
        return 1


def handle_review(args: Namespace) -> int:
    """Handle review command."""
    logger.info("Reviewing pending corrections...")
    try:
        from src.fine_tuning.collector import FeedbackCollector

        collector = FeedbackCollector()
        corrections = collector.get_corrections_for_training(limit=20)

        print(f"Pending corrections: {len(corrections)}")
        print("-" * 80)

        for corr in corrections[:10]:
            meta = corr["metadata"]
            print(f"ID: {corr['id']}")
            print(f"  Message: {meta.get('message_id')}")
            print(f"  Type: {meta.get('feedback_type')}")
            print(f"  Original: {meta.get('original_value', '')[:40]}")
            print(f"  Corrected: {corr['document'][:40]}")
            print()

        return 0
    except Exception as e:
        logger.exception(f"Failed to review corrections: {e}")
        print(f"Failed to review corrections: {e}")
        return 1


def handle_fine_tune(args: Namespace) -> int:
    """Handle fine-tune command."""
    try:
        from src.fine_tuning.trainer import RAGTrainer

        trainer = RAGTrainer()

        if args.status:
            logger.info("Showing fine-tune status...")
            status = trainer.get_status()
            print("Fine-tuning status:")
            print(f"  Pending corrections: {status['pending_corrections']}")
            print(f"  Total corrections: {status['total_corrections']}")
            print(f"  Ready for training: {status['ready_for_training']}")
            print(f"  Threshold: {status['threshold']}")
        elif args.run:
            logger.info("Running fine-tuning...")
            result = trainer.trigger_fine_tuning()
            print(f"Fine-tuning result: {result}")
        else:
            print("Use --status or --run")
            return 1
        return 0
    except Exception as e:
        logger.exception(f"Failed to manage fine-tuning: {e}")
        print(f"Failed to manage fine-tuning: {e}")
        return 1
