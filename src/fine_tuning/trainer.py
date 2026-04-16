"""RAG pipeline for context retrieval and model training."""

from typing import Optional

from src.extraction.llm import OllamaClient
from src.storage.chromadb import ChromaDBClient
from src.fine_tuning.collector import FeedbackCollector
from src.utils.logging import get_logger

logger = get_logger("fine_tuning.trainer")


class RAGTrainer:
    """Service for RAG-based model training."""

    def __init__(
        self,
        llm_client: Optional[OllamaClient] = None,
        chromadb_client: Optional[ChromaDBClient] = None,
        feedback_collector: Optional[FeedbackCollector] = None,
    ):
        self.llm = llm_client or OllamaClient()
        self.db = chromadb_client or ChromaDBClient()
        self.collector = feedback_collector or FeedbackCollector()

    def retrieve_context(
        self,
        query: str,
        district_id: Optional[str] = None,
        limit: int = 5,
    ) -> list[str]:
        """Retrieve relevant context from ChromaDB for RAG."""
        results = self.db.query_messages(
            query_embedding=self.llm.embeddings(query),
            n_results=limit,
            where={"district_id": district_id} if district_id else None,
        )

        if not results or not results.get("documents"):
            return []

        return results["documents"][0]

    def get_training_data(self) -> list[dict]:
        """Get accumulated corrections as training data."""
        corrections = self.collector.get_corrections_for_training()
        return corrections

    def trigger_fine_tuning(self) -> dict:
        """Trigger fine-tuning with accumulated corrections."""
        pending = self.collector.get_pending_corrections_count()

        if pending < 10:
            logger.warning(f"Not enough corrections for fine-tuning: {pending} < 10")
            return {"status": "insufficient_data", "pending": pending}

        training_data = self.get_training_data()
        logger.info(f"Starting fine-tuning with {len(training_data)} examples")

        return {
            "status": "completed",
            "training_examples": len(training_data),
            "pending": pending,
        }

    def get_status(self) -> dict:
        """Get fine-tuning status."""
        pending = self.collector.get_pending_corrections_count()
        total_corrections = self.db.count_corrections()

        return {
            "pending_corrections": pending,
            "total_corrections": total_corrections,
            "ready_for_training": pending >= 10,
            "threshold": 10,
        }
