"""Configuration loader for environment variables."""

import json
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    tg_api_id: Optional[int] = Field(default=None, description="Telegram API ID")
    tg_api_hash: Optional[str] = Field(default=None, description="Telegram API Hash")
    tg_session: str = Field(default="warningmap_session", description="Telegram session name")

    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server URL")
    ollama_model: str = Field(default="llama3.2", description="LLM model name")
    ollama_embed_model: str = Field(default="nomic-embed-text", description="Embedding model name")
    use_ollama_embeddings: bool = Field(
        default=True, description="Use Ollama for embeddings instead of sentence-transformers"
    )

    chromadb_path: str = Field(default=".chroma", description="ChromaDB storage path")
    chromadb_collection_messages: str = Field(
        default="messages", description="Messages collection name"
    )
    chromadb_collection_geopoints: str = Field(
        default="geopoints", description="Geopoints collection name"
    )
    chromadb_collection_corrections: str = Field(
        default="corrections", description="Corrections collection name"
    )
    chromadb_collection_raw_messages: str = Field(
        default="raw_messages", description="Raw Telegram messages collection name"
    )

    embedding_dimensions: int = Field(default=384, description="Embedding vector dimensions")
    confidence_threshold: float = Field(
        default=0.7, description="Minimum confidence for auto-approval"
    )
    auto_approve_threshold: float = Field(default=0.95, description="Confidence for auto-approve")

    districts_config_path: str = Field(
        default="config/districts.json", description="Districts config path"
    )
    credentials_config_path: str = Field(
        default="config/credentials.json", description="Credentials config path"
    )

    log_level: str = Field(default="INFO", description="Logging level")

    processing_batch_size: int = Field(default=50, description="Batch size for message processing")
    embedding_cache_size: int = Field(default=1000, description="Embedding cache size")
    query_timeout: int = Field(default=30, description="Query timeout in seconds")

    credentials_encrypted: bool = Field(default=False, description="Enable credentials encryption")
    credentials_key_env: str = Field(
        default="WM_CRED_KEY", description="Env var for encryption key"
    )


def load_districts(config_path: str = "config/districts.json") -> list[dict]:
    """Load districts from JSON config file."""
    path = Path(config_path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("districts", [])


def load_credentials(config_path: str = "config/credentials.json") -> dict:
    """Load credentials from JSON config file."""
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_credentials(credentials: dict, config_path: str = "config/credentials.json") -> None:
    """Save credentials to JSON config file."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(credentials, f, indent=2)


settings = Settings()
