"""
Qdrant-based dense retriever.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).parent.parent / ".env")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.getenv("QDRANT_COLLECTION", "social_posts")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-mpnet-base-v2")


class Retriever:
    """Dense retriever backed by a Qdrant collection."""

    def __init__(self, collection: str = COLLECTION, model_name: str = MODEL_NAME):
        self.collection = collection
        self._model: SentenceTransformer | None = None
        self._client: QdrantClient | None = None
        self._model_name = model_name

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            if QDRANT_API_KEY:
                self._client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
            else:
                self._client = QdrantClient(url=QDRANT_URL)
        return self._client

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """Return top-k chunks most semantically similar to `query`.

        Each result dict contains:
            chunk_id  – unique chunk identifier
            text      – chunk text
            score     – cosine similarity (0–1, higher is better)
            metadata  – platform, user, date, likes, etc.
        """
        query_vec = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0].tolist()

        hits = self.client.query_points(
            collection_name=self.collection,
            query=query_vec,
            limit=k,
            with_payload=True,
        ).points

        results = []
        for hit in hits:
            payload = hit.payload or {}
            chunk_id = payload.get("chunk_id", f"point_{hit.id}")
            text = payload.get("text", "")
            metadata = {k: v for k, v in payload.items() if k not in ("chunk_id", "doc_id", "text")}
            results.append({
                "chunk_id": chunk_id,
                "text": text,
                "score": round(float(hit.score), 4),
                "metadata": metadata,
            })
        return results


# Module-level singleton for convenience
_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def retrieve(query: str, k: int = 5) -> list[dict]:
    """Module-level convenience wrapper."""
    return get_retriever().retrieve(query, k=k)
