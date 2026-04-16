# WarningMap - Telegram Chat Geolocation Analyzer

System for importing Telegram chats, extracting geolocation points using local LLM, and storing messages with sentiment analysis in ChromaDB.

## Features

- **Telegram Chat Import**: Import chats with automatic district assignment
- **Geolocation Extraction**: Extract locations using local LLM (Ollama)
- **Sentiment Analysis**: Classify messages as positive/negative/neutral
- **Message Threading**: Link replies to parent message geopoints
- **RAG-based Fine-tuning**: Improve accuracy with user corrections

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Configure Telegram
python -m src.cli.main configure --api-id YOUR_ID --api-hash YOUR_HASH

# Import and process chats
python -m src.cli.main import-chat --chat-id YOUR_CHAT_ID
python -m src.cli.main process-messages --chat-id YOUR_CHAT_ID
```

## Requirements

- Python 3.11+
- Ollama (for local LLM)
- 8GB+ RAM for model inference

## Documentation

- [Quickstart Guide](specs/001-telegram-chat-geolocation/quickstart.md)
- [Specification](specs/001-telegram-chat-geolocation/spec.md)
- [Implementation Plan](specs/001-telegram-chat-geolocation/plan.md)
- [Tasks](specs/001-telegram-chat-geolocation/tasks.md)
