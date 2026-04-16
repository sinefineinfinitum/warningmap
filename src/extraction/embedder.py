"""Embeddings using Ollama or sentence-transformers."""

from functools import lru_cache
from typing import Optional

from src.storage.config import settings


@lru_cache(maxsize=1000)
def _cached_embedding_hashable(text: str, normalize: bool = True) -> tuple:
    return (text, normalize)


class Embedder:
    """Wrapper for embeddings - uses Ollama or sentence-transformers."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        cache_size: int = 1000,
    ):
        self.model_name = model_name or settings.ollama_embed_model
        self._device = device
        self._model = None
        self._ollama = None
        self._use_ollama = getattr(settings, "use_ollama_embeddings", True)
        self._embedding_cache: dict[str, list[float]] = {}
        self._cache_size = cache_size

    @property
    def _sentence_transformers_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    @property
    def _ollama_client(self):
        if self._ollama is None:
            from src.extraction.llm import OllamaClient

            self._ollama = OllamaClient()
        return self._ollama

    @property
    def embedding_dimensions(self) -> int:
        return settings.embedding_dimensions

    def _get_from_cache(self, text: str) -> Optional[list[float]]:
        return self._embedding_cache.get(text)

    def _add_to_cache(self, text: str, embedding: list[float]) -> None:
        if len(self._embedding_cache) >= self._cache_size:
            oldest_key = next(iter(self._embedding_cache))
            del self._embedding_cache[oldest_key]
        self._embedding_cache[text] = embedding

    def encode(self, texts: str | list[str], normalize: bool = True) -> list[list[float]]:
        """Encode text(s) to embeddings."""
        if isinstance(texts, str):
            texts = [texts]

        uncached_texts = []
        uncached_indices = []
        results = []

        for idx, text in enumerate(texts):
            cached = self._get_from_cache(text)
            if cached is not None:
                results.append((idx, cached))
            else:
                uncached_texts.append(text)
                uncached_indices.append(idx)

        if uncached_texts:
            if self._use_ollama:
                new_embeddings = []
                for text in uncached_texts:
                    emb = self._ollama_client.embeddings(text)
                    new_embeddings.append(emb)
            else:
                embeddings = self._sentence_transformers_model.encode(
                    uncached_texts, normalize_embeddings=normalize
                )
                new_embeddings = [emb.tolist() for emb in embeddings]

            for idx, emb in zip(uncached_indices, new_embeddings):
                self._add_to_cache(texts[idx], emb)
                results.append((idx, emb))

        results.sort(key=lambda x: x[0])
        return [emb for _, emb in results]

    def encode_single(self, text: str, normalize: bool = True) -> list[float]:
        """Encode a single text to embedding."""
        return self.encode(texts=[text], normalize=normalize)[0]

    def similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts."""
        emb1, emb2 = self.encode([text1, text2], normalize=True)
        return float(sum(a * b for a, b in zip(emb1, emb2)))

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._embedding_cache.clear()
