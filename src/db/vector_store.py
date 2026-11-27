"""Deterministic and Approximate Vector Store Retriever for Sentinel-RAG.

Supports:
1. DeterministicPGVectorRetriever: connects to PostgreSQL + pgvector, selectively forcing
   Exact-KNN in CI by disabling index scans and sorting ties by chunk_id ASC.
2. InMemoryVectorRetriever: in-memory cosine retriever for rapid unit testing without external DB.
"""

import json
import logging
import os
from typing import List, Dict, Any, Optional
import numpy as np

from src.sentinel_rag.db.retriever import HybridPGVectorRetriever, SentenceTransformerEmbedder, MODEL
from src.sentinel_rag.reranker.cross_encoder import CrossEncoderReranker
from src.reranker.cross_encoder import BaseReranker, get_reranker
from src.config import RESOURCE_ROOT, load_rag_config

logger = logging.getLogger(__name__)


class BaseEmbeddingClient:
    """Interface for embedding models."""

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class FastDeterministicEmbedder(BaseEmbeddingClient):
    """Deterministic hash-based pseudo-embedder for CI tests and fast offline runs.

    Maps tokens to reproducible vector coordinates for offline fixtures.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _hash_to_vec(self, text: str) -> List[float]:
        import hashlib
        tokens = text.lower().split()
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vec.tolist()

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
        *,
        top_k_initial: int = 20,
        top_k_final: int = 5,
    ):
        self.embedder = embedding_client or get_embedder()
        self.reranker = reranker or get_reranker()
        self.chunks: List[Dict[str, Any]] = []
        if not 1 <= top_k_final <= top_k_initial:
            raise ValueError("Expected 1 <= top_k_final <= top_k_initial")
        self.top_k_initial = top_k_initial
        self.top_k_final = top_k_final

    def add_documents(self, documents: List[Dict[str, Any]]):
        """Documents format: [{'chunk_id': str, 'doc_id': str, 'content': str}]"""
        texts = [d["content"] for d in documents]
        vectors = self.embedder.embed_documents(texts)
        chunks = []
        for doc, vec in zip(documents, vectors, strict=True):
            chunks.append({
                "chunk_id": doc["chunk_id"],
                "doc_id": doc["doc_id"],
                "content": doc["content"],
                "embedding": np.array(vec, dtype=np.float32),
            })
        self.chunks.extend(chunks)

    def retrieve_and_rerank(
        self,
        query: str,
        top_k_initial: Optional[int] = None,
        top_k_final: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if top_k_final is None:
            top_k_final = self.top_k_final
        if top_k_initial is None:
            top_k_initial = max(self.top_k_initial, top_k_final)
        if not 1 <= top_k_final <= top_k_initial:
            raise ValueError("Expected 1 <= top_k_final <= top_k_initial")
        if not self.chunks:
            return []

        query_vec = np.array(self.embedder.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        scored = []
        for c in self.chunks:
            c_norm = np.linalg.norm(c["embedding"])
            norm_product = q_norm * c_norm
            cosine_sim = float(np.dot(query_vec, c["embedding"]) / norm_product) if norm_product else 0.0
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
        for candidate, score in zip(candidates, scores, strict=True):
            candidate["rerank_score"] = float(score)

        candidates.sort(key=lambda x: (-x["rerank_score"], x["cosine_dist"], x["chunk_id"]))
        return candidates[:top_k_final]


def get_retriever(
    db_url: Optional[str] = None,
    embedding_client: Optional[BaseEmbeddingClient] = None,
    reranker: Optional[BaseReranker] = None,
):
    """Factory returning configured retriever instance."""
    url = db_url or os.getenv("DATABASE_URL")
    config = load_rag_config()
    retrieval = config["retrieval"]
    candidate_count = retrieval["top_k_initial"]
    result_count = retrieval["top_k_final"]
    if url and not url.startswith(("postgresql://", "postgres://")):
        raise ValueError("DATABASE_URL must be a PostgreSQL connection URL")
    if embedding_client is None:
        embedding_client = (SentenceTransformerEmbedder(retrieval["embedding_model"]) if url
                            else get_embedder(retrieval["embedding_model"]))
    if reranker is None:
        reranker = get_reranker(config["reranker"]["model"])
    # Prepare model weights during application startup, before timing individual queries.
    if isinstance(embedding_client, SentenceTransformerEmbedder) and (not url or retrieval["vec_weight"]):
        _ = embedding_client.model
    if isinstance(reranker, CrossEncoderReranker):
        _ = reranker.model
    if url:
        return HybridPGVectorRetriever(
            url, embedding_client, reranker,
            vec_weight=retrieval["vec_weight"], lex_weight=retrieval["lex_weight"],
            top_k_initial=candidate_count, top_k_final=result_count,
        )
    retriever = InMemoryVectorRetriever(
        embedding_client=embedding_client, reranker=reranker,
        top_k_initial=candidate_count, top_k_final=result_count,
    )
    snapshot = RESOURCE_ROOT / "data/seeded_chunks.json"
    with snapshot.open(encoding="utf-8") as stream:
        retriever.add_documents(json.load(stream))
    return retriever

