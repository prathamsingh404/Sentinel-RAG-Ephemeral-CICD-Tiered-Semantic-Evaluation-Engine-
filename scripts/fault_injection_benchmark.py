"""Exercise the production gate with three reproducible synthetic score distributions."""

import json
import logging
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.gatekeeper import compare_scores, load_config

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

BASELINE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "baseline_metrics_main.json")


def load_baseline():
    with open(BASELINE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_fault_scenario_1_retriever_poisoning(baseline):
    """Fault 1: Chunk size reduced to 64 tokens with 0 overlap.

    Simulates chunks being severed, ruining Contextual Precision and Contextual Recall,
    while generator remains faithful to the meager chunks retrieved.
    """
    logger.info("\n" + "=" * 70)
    logger.info("🧪 SCENARIO 1: RETRIEVER POISONING (chunk_size=64, overlap=0)")
    logger.info("=" * 70)

    pr_sim = []
    for row in baseline:
        pr_sim.append({
            "id": row["id"],
            "category": row["category"],
            # Severe degradation in retrieval metrics
            "contextual_precision": float(np.clip(row["contextual_precision"] - np.random.uniform(0.25, 0.40), 0.2, 0.9)),
            "contextual_recall": float(np.clip(row["contextual_recall"] - np.random.uniform(0.20, 0.35), 0.2, 0.9)),
            # Generator remains grounded to whatever chunks it received
            "faithfulness": float(np.clip(row["faithfulness"] - np.random.uniform(-0.01, 0.02), 0.7, 1.0)),
            "answer_relevancy": float(np.clip(row["answer_relevancy"] - np.random.uniform(0.05, 0.12), 0.5, 0.95)),
        })

    analyze_scenario(baseline, pr_sim, expected_fail_metrics=["contextual_precision", "contextual_recall", "answer_relevancy"])


def run_fault_scenario_2_hallucination_injection(baseline):
    """Fault 2: Strict grounding prompt deleted in generator.

    Simulates model hallucinating answers from pretraining weights,
    ruining Faithfulness while Contextual Precision and Recall remain unaffected.
    """
    logger.info("\n" + "=" * 70)
    logger.info("🧪 SCENARIO 2: GENERATOR HALLUCINATION INJECTION (unconstrained prompt)")
    logger.info("=" * 70)

    pr_sim = []
    for row in baseline:
        pr_sim.append({
            "id": row["id"],
            "category": row["category"],
            # Retrieval metrics unchanged
            "contextual_precision": float(np.clip(row["contextual_precision"] + np.random.normal(0, 0.01), 0, 1)),
            "contextual_recall": float(np.clip(row["contextual_recall"] + np.random.normal(0, 0.01), 0, 1)),
            # Severe collapse in Faithfulness due to ungrounded claims
            "faithfulness": float(np.clip(row["faithfulness"] - np.random.uniform(0.25, 0.45), 0.3, 0.65)),
            "answer_relevancy": float(np.clip(row["answer_relevancy"] + np.random.normal(0, 0.02), 0, 1)),
        })

    analyze_scenario(baseline, pr_sim, expected_fail_metrics=["faithfulness"])


def run_fault_scenario_3_benign_refactoring(baseline):
    """Fault 3: Code refactoring with minor LLM judge temperature noise (+/- 0.015).

    Simulates benign code refactoring where performance did not actually degrade.
    Welch's t-test and Cohen's d floor must prevent false-positive build failure.
    """
    logger.info("\n" + "=" * 70)
    logger.info("🧪 SCENARIO 3: BENIGN REFACTORING / TEMPERATURE NOISE (+/- 0.015)")
    logger.info("=" * 70)

    pr_sim = []
    for row in baseline:
        noise = np.random.normal(0.002, 0.012)
        pr_sim.append({
            "id": row["id"],
            "category": row["category"],
            "contextual_precision": float(np.clip(row["contextual_precision"] - noise, 0.1, 1.0)),
            "contextual_recall": float(np.clip(row["contextual_recall"] - noise, 0.1, 1.0)),
            "faithfulness": float(np.clip(row["faithfulness"] - noise, 0.1, 1.0)),
            "answer_relevancy": float(np.clip(row["answer_relevancy"] - noise, 0.1, 1.0)),
        })

    analyze_scenario(baseline, pr_sim, expected_fail_metrics=[])


def analyze_scenario(baseline, pr_data, expected_fail_metrics):
    results = compare_scores(baseline, pr_data, load_config())
    for row in results:
        logger.info("%s: candidate %.3f, Holm p %.4g, d %.2f, %s",
                    row["metric"], row["mean_pr"], row["adjusted_p"], row["cohens_d"],
                    ", ".join(row["reasons"]) or "pass")
    failed_metrics = {row["metric"] for row in results if row["reasons"]}
    if failed_metrics != set(expected_fail_metrics):
        raise AssertionError(f"Expected {expected_fail_metrics}, got {sorted(failed_metrics)}")


def main():
    np.random.seed(42)
    baseline = load_baseline()
    run_fault_scenario_1_retriever_poisoning(baseline)
    run_fault_scenario_2_hallucination_injection(baseline)
    run_fault_scenario_3_benign_refactoring(baseline)
    logger.info("All three simulated gate decisions matched expectations.")


if __name__ == "__main__":
    main()

