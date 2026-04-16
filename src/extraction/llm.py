"""Ollama client wrapper for LLM interactions."""

import json
from typing import Optional

import httpx

from src.storage.config import settings


class OllamaClient:
    """Wrapper for Ollama API interactions."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.base_url = base_url or settings.ollama_base_url
        self.model = model or settings.ollama_model
        self._client: Optional[httpx.Client] = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=120.0)
        return self._client

    def is_available(self) -> bool:
        """Check if Ollama server is available."""
        try:
            response = self.client.get("/api/tags")
            return response.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        options: Optional[dict] = None,
    ) -> str:
        """Generate text completion using Ollama."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                **(options or {}),
            },
        }
        if system:
            payload["system"] = system

        response = self.client.post("/api/generate", json=payload)
        response.raise_for_status()
        return response.json().get("response", "")

    def extract_json(self, prompt: str, system: Optional[str] = None) -> dict:
        """Generate and parse JSON response."""
        text = self.generate(prompt=prompt, system=system)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            for line in text.split("\n"):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        return json.loads(line)
                    except json.JSONDecodeError:
                        continue
            raise ValueError(f"Could not parse JSON from response: {text[:200]}")

    def embeddings(self, text: str, model: Optional[str] = None) -> list[float]:
        """Get embeddings for text using Ollama."""
        embed_model = model or settings.ollama_embed_model
        payload = {
            "model": embed_model,
            "prompt": text,
        }
        response = self.client.post("/api/embeddings", json=payload)
        response.raise_for_status()
        return response.json().get("embedding", [])

    def list_models(self) -> list[dict]:
        """List available models."""
        response = self.client.get("/api/tags")
        response.raise_for_status()
        return response.json().get("models", [])

    def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            self._client.close()
            self._client = None
