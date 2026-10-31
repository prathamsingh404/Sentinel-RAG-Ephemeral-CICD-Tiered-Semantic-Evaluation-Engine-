"""Pytest configuration and fixtures for Sentinel-RAG evaluation gates."""

import json
import logging
import os
import pytest
from typing import List, Dict, Any

from src.agent.graph import build_sentinel_rag_graph
from src.agent.nodes import get_llm_client
from src.db.vector_store import InMemoryVectorRetriever, DeterministicPGVectorRetriever, get_embedder
from src.reranker.cross_encoder import get_reranker

logger = logging.getLogger(__name__)

GOLDEN_PR_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "golden_dataset_pr.json")
SEEDED_CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "seeded_chunks.json")
RESULTS_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "eval_results_pr.json")

# Global log to capture results from all test cases
EVAL_RESULTS_LOG: List[Dict[str, Any]] = []


@pytest.fixture(scope="session")
def golden_cases() -> List[Dict[str, Any]]:
    """Loads curated 100 PR golden cases."""
    with open(GOLDEN_PR_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def rag_application():
    """Initializes and yields the compiled Sentinel-RAG application."""
    embedder = get_embedder()
    reranker = get_reranker()
    db_url = os.getenv("DATABASE_URL")

    if db_url and db_url.startswith("postgres"):
        logger.info(f"Conftest: using PostgreSQL pgvector container at {db_url}")
        retriever = DeterministicPGVectorRetriever(
            db_url=db_url,
            embedding_client=embedder,
            reranker=reranker,
        )
    else:
        logger.info("Conftest: initializing InMemoryVectorRetriever with seeded corpus.")
        retriever = InMemoryVectorRetriever(
            embedding_client=embedder,
            reranker=reranker,
        )
        if os.path.exists(SEEDED_CHUNKS_PATH):
            with open(SEEDED_CHUNKS_PATH, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            retriever.add_documents(chunks)
            logger.info(f"Loaded {len(chunks)} pre-seeded chunks into memory.")

    llm = get_llm_client()
    app = build_sentinel_rag_graph(retriever=retriever, llm_client=llm)
    return app


def pytest_sessionfinish(session, exitstatus):
    """Saves serialized evaluation metrics upon test suite completion."""
    if EVAL_RESULTS_LOG:
        with open(RESULTS_OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(EVAL_RESULTS_LOG, f, indent=2)
        logger.info(f"Wrote {len(EVAL_RESULTS_LOG)} evaluation scores to {RESULTS_OUTPUT_PATH}")

