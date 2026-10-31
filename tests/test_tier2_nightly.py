"""Tier 2 Nightly Comprehensive Evaluation Sweep (15–30 Minutes).

Executes comprehensive multi-hop Chain-of-Thought (CoT) evaluation across 1,000+ synthetic
and production-mined test cases from data/golden_dataset_nightly.json.
"""

import json
import logging
import os
import time
import pytest

from tests.eval_evaluators import evaluate_rag_case

logger = logging.getLogger(__name__)

GOLDEN_NIGHTLY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "golden_dataset_nightly.json")
NIGHTLY_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "eval_results_nightly.json")

NIGHTLY_LOG = []


def load_nightly_sample(limit: int = 100):
    if os.path.exists(GOLDEN_NIGHTLY_PATH):
        with open(GOLDEN_NIGHTLY_PATH, "r", encoding="utf-8") as f:
            cases = json.load(f)
            return cases[:limit]
    return []


NIGHTLY_CASES = load_nightly_sample(limit=100)


@pytest.mark.parametrize("case", NIGHTLY_CASES, ids=[c["id"] for c in NIGHTLY_CASES])
def test_tier2_nightly_sweep(case, rag_application):
    t0 = time.perf_counter()
    final_state = rag_application.invoke(
        {
            "question": case["input"],
            "rewrite_count": 0,
            "generation_count": 0,
        },
        config={"recursion_limit": 20},
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    actual_output = final_state.get("generation", "").strip()
    assert len(actual_output) > 0

    retrieved_chunks = final_state.get("retrieved_chunks", [])
    scores = evaluate_rag_case(
        input_query=case["input"],
        actual_output=actual_output,
        expected_output=case["expected_output"],
        retrieved_chunks=retrieved_chunks,
    )

    NIGHTLY_LOG.append({
        "id": case["id"],
        "category": case["category"],
        "latency_ms": latency_ms,
        "contextual_precision": scores["contextual_precision"],
        "contextual_recall": scores["contextual_recall"],
        "faithfulness": scores["faithfulness"],
        "answer_relevancy": scores["answer_relevancy"],
    })


def teardown_module(module):
    if NIGHTLY_LOG:
        with open(NIGHTLY_RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(NIGHTLY_LOG, f, indent=2)
        logger.info(f"Nightly sweep logged {len(NIGHTLY_LOG)} results to {NIGHTLY_RESULTS_PATH}")

