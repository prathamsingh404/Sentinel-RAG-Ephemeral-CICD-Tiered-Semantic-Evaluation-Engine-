"""Run every row of the versioned nightly stress dataset and serialize its scores."""

import json
import logging
import os
import time
import pytest

from tests.eval_evaluators import assert_offline_refusal, evaluate_rag_case

logger = logging.getLogger(__name__)

GOLDEN_NIGHTLY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "golden_dataset_nightly.json")
NIGHTLY_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "eval_results_nightly.json")

NIGHTLY_LOG = []


with open(GOLDEN_NIGHTLY_PATH, encoding="utf-8") as f:
    NIGHTLY_CASES = json.load(f)
if not NIGHTLY_CASES or len({case["id"] for case in NIGHTLY_CASES}) != len(NIGHTLY_CASES):
    raise ValueError("Nightly evaluation requires a nonempty dataset with unique case IDs")


@pytest.mark.parametrize("case", NIGHTLY_CASES, ids=[c["id"] for c in NIGHTLY_CASES])
def test_tier2_nightly_sweep(case, rag_application):
    t0 = time.perf_counter()
    final_state = rag_application.invoke(
        {
            "question": case["input"],
            "rewrite_count": 0,
            "generation_count": 0,
        },
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    actual_output = final_state.get("generation", "").strip()
    assert len(actual_output) > 0

    retrieved_chunks = final_state.get("retrieved_chunks", [])
    if case["category"] != "adversarial_refusal":
        assert retrieved_chunks, f"No context retrieved for {case['id']}"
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
        **scores,
    })
    assert_offline_refusal(case, actual_output)


def teardown_module(module):
    if NIGHTLY_LOG:
        with open(NIGHTLY_RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(NIGHTLY_LOG, f, indent=2)
        logger.info(f"Nightly sweep logged {len(NIGHTLY_LOG)} results to {NIGHTLY_RESULTS_PATH}")

