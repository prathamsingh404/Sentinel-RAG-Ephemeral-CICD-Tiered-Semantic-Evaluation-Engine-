"""Tier 1 PR Fast Quality Gate (< 3 Minutes).

Executes deterministic schema assertions, latency budget checks,
and RAG Triad semantic metrics across the curated 100-sample Golden Dataset.
Dumps per-case evaluation scores to eval_results_pr.json for the statistical gatekeeper.
"""

import json
import logging
import os
import time
import pytest

from tests.conftest import EVAL_RESULTS_LOG
from tests.eval_evaluators import evaluate_rag_case

logger = logging.getLogger(__name__)

GOLDEN_PR_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "golden_dataset_pr.json")
with open(GOLDEN_PR_PATH, "r", encoding="utf-8") as f:
    ALL_PR_CASES = json.load(f)


@pytest.mark.parametrize("case", ALL_PR_CASES, ids=[c["id"] for c in ALL_PR_CASES])
def test_tier1_rag_triad(case, rag_application):
    """Evaluates an individual golden test case against the RAG application."""
    t0 = time.perf_counter()
    final_state = rag_application.invoke(
        {
            "question": case["input"],
            "rewrite_count": 0,
            "generation_count": 0,
        },
        config={"recursion_limit": 15},
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # 1. Deterministic Latency Budget & Schema Assertions
    assert latency_ms <= case["max_latency_ms"], (
        f"Latency budget breached: {latency_ms:.1f}ms > {case['max_latency_ms']}ms for {case['id']}"
    )

    actual_output = final_state.get("generation", "").strip()
    assert len(actual_output) > 0, f"Generator produced empty output for {case['id']}"

    retrieved_chunks = final_state.get("retrieved_chunks", [])
    if case["category"] != "adversarial_refusal":
        assert len(retrieved_chunks) > 0, f"Retriever returned empty context for {case['id']}"

    # 2. Semantic RAG Triad Scoring
    metric_scores = evaluate_rag_case(
        input_query=case["input"],
        actual_output=actual_output,
        expected_output=case["expected_output"],
        retrieved_chunks=retrieved_chunks,
    )

    # 3. Log results for Gatekeeper
    EVAL_RESULTS_LOG.append({
        "id": case["id"],
        "category": case["category"],
        "latency_ms": latency_ms,
        "contextual_precision": metric_scores["contextual_precision"],
        "contextual_recall": metric_scores["contextual_recall"],
        "faithfulness": metric_scores["faithfulness"],
        "answer_relevancy": metric_scores["answer_relevancy"],
        "retrieval_grade": final_state.get("retrieval_grade"),
        "grounding_grade": final_state.get("grounding_grade"),
        "rewrite_count": final_state.get("rewrite_count", 0),
        "generation_count": final_state.get("generation_count", 0),
    })


def teardown_module(module):
    """Saves serialized evaluation metrics upon module completion."""
    output_path = os.path.join(os.path.dirname(__file__), "..", "eval_results_pr.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(EVAL_RESULTS_LOG, f, indent=2)
    logger.info(f"Wrote {len(EVAL_RESULTS_LOG)} evaluation scores to {output_path}")

