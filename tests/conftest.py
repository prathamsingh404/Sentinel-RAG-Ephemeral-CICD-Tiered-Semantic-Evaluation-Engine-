"""Pytest configuration and fixtures for Sentinel-RAG evaluation gates."""

import json
import logging
import os
import pytest
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

GOLDEN_PR_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "golden_dataset_pr.json")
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
    from src.agent.graph import build_sentinel_rag_graph
    return build_sentinel_rag_graph()


def pytest_sessionfinish(session, exitstatus):
    """Saves serialized evaluation metrics upon test suite completion."""
    if EVAL_RESULTS_LOG:
        with open(RESULTS_OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(EVAL_RESULTS_LOG, f, indent=2)
        logger.info(f"Wrote {len(EVAL_RESULTS_LOG)} evaluation scores to {RESULTS_OUTPUT_PATH}")

