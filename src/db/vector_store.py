"""Deterministic and Approximate Vector Store Retriever for Sentinel-RAG.

Supports:
1. DeterministicPGVectorRetriever: connects to PostgreSQL + pgvector, selectively forcing
   Exact-KNN in CI by disabling index scans and sorting ties by chunk_id ASC.
2. InMemoryVectorRetriever: in-memory cosine retriever for rapid unit testing without external DB.
"""

import logging
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import yaml

from src.sentinel_rag.db.retriever import HybridPGVectorRetriever, SentenceTransformerEmbedder, MODEL
from src.reranker.cross_encoder import BaseReranker, get_reranker

logger = logging.getLogger(__name__)


class BaseEmbeddingClient:
    """Interface for embedding models."""

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class FastDeterministicEmbedder(BaseEmbeddingClient):
    """Deterministic hash-based pseudo-embedder for CI tests and fast offline runs.

    Generates stable, reproducible 384-dimensional unit vectors using Murmur3 / SHA256 hashes.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _hash_to_vec(self, text: str) -> List[float]:
        import hashlib
        tokens = text.lower().split()
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return (vec / np.linalg.norm(vec + 1e-9)).tolist()

        for i, token in enumerate(tokens):
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16)
            idx = h % self.dim
            sign = 1.0 if (h % 2 == 0) else -1.0
            vec[idx] += sign * (1.0 / (i + 1.0))

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._hash_to_vec(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._hash_to_vec(t) for t in texts]


def get_embedder(model_name: Optional[str] = None, use_fast: bool = False) -> BaseEmbeddingClient:
    """Factory returning embedding client."""
    if use_fast or model_name == "fast-deterministic" or os.getenv("USE_FAST_EMBEDDER", "false").lower() == "true":
        return FastDeterministicEmbedder()
    return SentenceTransformerEmbedder(model_name or MODEL)


# Retain the original public class name for existing graph callers.
DeterministicPGVectorRetriever = HybridPGVectorRetriever


class InMemoryVectorRetriever:
    """In-memory exact cosine vector store for testing and offline execution."""

    def __init__(
        self,
        embedding_client: Optional[BaseEmbeddingClient] = None,
        reranker: Optional[BaseReranker] = None,
    ):
        self.embedder = embedding_client or get_embedder()
        self.reranker = reranker or get_reranker()
        self.chunks: List[Dict[str, Any]] = []

    def add_documents(self, documents: List[Dict[str, Any]]):
        """Documents format: [{'chunk_id': str, 'doc_id': str, 'content': str}]"""
        texts = [d["content"] for d in documents]
        vectors = self.embedder.embed_documents(texts)
        for doc, vec in zip(documents, vectors):
            self.chunks.append({
                "chunk_id": doc["chunk_id"],
                "doc_id": doc["doc_id"],
                "content": doc["content"],
                "embedding": np.array(vec, dtype=np.float32),
            })

    def retrieve_and_rerank(
        self,
        query: str,
        top_k_initial: int = 20,
        top_k_final: int = 5,
    ) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []

        query_vec = np.array(self.embedder.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        if q_norm > 0:
            query_vec = query_vec / q_norm

        scored = []
        for c in self.chunks:
            c_norm = np.linalg.norm(c["embedding"])
            cosine_sim = float(np.dot(query_vec, c["embedding"]) / (q_norm * c_norm + 1e-9))
            cosine_dist = 1.0 - cosine_sim
            scored.append({
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "content": c["content"],
                "cosine_dist": cosine_dist,
            })

        # Sort by distance ascending, chunk_id ascending
        scored.sort(key=lambda x: (x["cosine_dist"], x["chunk_id"]))
        candidates = scored[:top_k_initial]

        # Second-stage rerank
        pairs = [[query, c["content"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        for idx, score in enumerate(scores):
            candidates[idx]["rerank_score"] = float(score)

        candidates.sort(key=lambda x: (x["rerank_score"], x["chunk_id"]), reverse=True)
        return candidates[:top_k_final]


def get_retriever(
    db_url: Optional[str] = None,
    embedding_client: Optional[BaseEmbeddingClient] = None,
    reranker: Optional[BaseReranker] = None,
):
    """Factory returning configured retriever instance."""
    url = db_url or os.getenv("DATABASE_URL")
    if url and url.startswith("postgres"):
        config_path = Path(__file__).resolve().parents[2] / "config/rag_config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        retrieval = config["retrieval"]
        return HybridPGVectorRetriever(
            url, embedding_client or SentenceTransformerEmbedder(retrieval["embedding_model"]),
            reranker or get_reranker(config["reranker"]["model"]),
            vec_weight=retrieval["vec_weight"], lex_weight=retrieval["lex_weight"],
        )
    return InMemoryVectorRetriever(
        embedding_client=embedding_client,
        reranker=reranker,
    )

