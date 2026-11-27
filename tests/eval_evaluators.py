"""Evaluation engines for Sentinel-RAG Tier 1 and Tier 2.

Supports:
1. DeepEval RAG Triad metrics (when API keys are present)
2. Mathematical Deterministic Triad Evaluator (for zero-API-cost local CI runs and offline test verification)
"""

import os
import re
from typing import List, TypedDict
import numpy as np

class CaseScores(TypedDict):
    evaluator: str
    contextual_precision: float
    contextual_recall: float
    faithfulness: float
    answer_relevancy: float


def is_refusal(text: str) -> bool:
    return any(phrase in text.lower() for phrase in ("decline to generate", "no information available"))


def assert_offline_refusal(case, actual_output):
    if not os.getenv("OPENAI_API_KEY") or os.getenv("USE_MOCK_LLM", "").lower() in ("true", "1", "yes"):
        from src.agent.nodes import MockRuleBasedLLMClient

        refused = actual_output == MockRuleBasedLLMClient.refusal
        assert refused == (case["category"] == "adversarial_refusal"), f"Unexpected refusal decision for {case['id']}"


def compute_token_overlap(text1: str, text2: str) -> float:
    """Computes symmetric Jaccard token overlap between two strings."""
    tokens1 = set(re.findall(r"\w+", text1.lower()))
    tokens2 = set(re.findall(r"\w+", text2.lower()))
    if not tokens1 or not tokens2:
        return 0.0
    return len(tokens1.intersection(tokens2)) / len(tokens1.union(tokens2))


class DeterministicTriadEvaluator:
    """Offline lexical proxies for ranking, coverage, grounding and relevance."""

    def compute_contextual_precision(self, expected_output: str, retrieved_chunks: List[str]) -> float:
        """Computes Contextual Precision:
        M_CP = 1 / (sum r_k) * sum_{k=1}^K [ (sum_{i=1}^k r_i / k) * r_k ]
        """
        if not retrieved_chunks:
            return 0.0

        expected_tokens = set(re.findall(r"\w+", expected_output.lower()))
        # Remove common stopwords
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "to", "in", "of", "and", "or", "for", "with", "on", "at", "by", "from"}
        meaningful_exp = expected_tokens - stopwords
        if not meaningful_exp:
            meaningful_exp = expected_tokens
        if not meaningful_exp:
            return 0.0

        # Grade relevance r_k for each chunk
        relevance_flags = []
        for chunk in retrieved_chunks:
            chunk_tokens = set(re.findall(r"\w+", chunk.lower()))
            overlap = len(meaningful_exp.intersection(chunk_tokens)) / len(meaningful_exp)
            # Binary relevance threshold
            r_k = 1 if overlap >= 0.25 else 0
            relevance_flags.append(r_k)

        total_relevant = sum(relevance_flags)
        if total_relevant == 0:
            return 0.0

        precision_sum = 0.0
        running_rel = 0
        for k, r_k in enumerate(relevance_flags, start=1):
            if r_k == 1:
                running_rel += 1
                precision_at_k = running_rel / k
                precision_sum += precision_at_k

        return float(np.clip(precision_sum / total_relevant, 0.0, 1.0))

    def compute_contextual_recall(self, expected_output: str, retrieved_chunks: List[str]) -> float:
        """Computes Contextual Recall: fraction of expected sentences covered in context."""
        if not retrieved_chunks:
            return 0.0

        # Extract atomic expected sentences
        exp_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", expected_output) if re.search(r"\w", s)]
        if not exp_sentences:
            return 0.0

        context_tokens = set(re.findall(r"\w+", " ".join(retrieved_chunks).lower()))
        covered = 0
        for sent in exp_sentences:
            tokens = set(re.findall(r"\w+", sent.lower())) - {"the", "is", "and", "in", "of", "to", "a"}
            if not tokens:
                covered += 1
                continue
            # If at least 40% of tokens appear in context, sentence is recalled
            found = len(tokens & context_tokens)
            if (found / len(tokens)) >= 0.40:
                covered += 1

        return float(np.clip(covered / len(exp_sentences), 0.0, 1.0))

    def compute_faithfulness(self, actual_output: str, retrieved_chunks: List[str]) -> float:
        """Computes Faithfulness: fraction of claims in actual output entailed by context."""
        if not retrieved_chunks:
            return 0.0

        output_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", actual_output) if re.search(r"\w", s)]
        if not output_sentences:
            return 0.0

        context_tokens = set(re.findall(r"\w+", " ".join(retrieved_chunks).lower()))
        supported = 0
        for sent in output_sentences:
            tokens = set(re.findall(r"\w+", sent.lower())) - {"the", "is", "are", "and", "in", "of", "to", "a", "according", "technical", "architecture"}
            if not tokens:
                supported += 1
                continue
            found = len(tokens & context_tokens)
            ratio = found / len(tokens)
            if ratio >= 0.50:
                supported += 1

        return float(np.clip(supported / len(output_sentences), 0.0, 1.0))

    def compute_answer_relevancy(self, input_query: str, actual_output: str) -> float:
        """Computes Answer Relevancy between user query and generated response."""
        q_tokens = set(re.findall(r"\w+", input_query.lower())) - {"what", "how", "is", "the", "and", "in", "of", "to", "a", "why"}
        ans_tokens = set(re.findall(r"\w+", actual_output.lower()))

        if not q_tokens:
            return 0.0

        overlap = len(q_tokens.intersection(ans_tokens)) / len(q_tokens)
        return overlap


def evaluate_rag_case(
    input_query: str,
    actual_output: str,
    expected_output: str,
    retrieved_chunks: List[str],
) -> CaseScores:
    """Unified evaluation function delegating to DeepEval (if API key present) or Deterministic Evaluator."""
    has_api = bool(os.getenv("OPENAI_API_KEY"))
    force_local = os.getenv("USE_LOCAL_EVALUATOR", "true").lower() in ("true", "1", "yes")

    if has_api and not force_local:
        from deepeval.test_case import LLMTestCase
        from deepeval.metrics import (
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
            AnswerRelevancyMetric,
        )

        test_case = LLMTestCase(
            input=input_query,
            actual_output=actual_output,
            expected_output=expected_output,
            retrieval_context=retrieved_chunks,
        )

        cp = ContextualPrecisionMetric(model="gpt-4o-mini", include_reason=False)
        cr = ContextualRecallMetric(model="gpt-4o-mini", include_reason=False)
        faith = FaithfulnessMetric(model="gpt-4o-mini", include_reason=False)
        ar = AnswerRelevancyMetric(model="gpt-4o-mini", include_reason=False)

        for m in (cp, cr, faith, ar):
            m.measure(test_case)
            if m.score is None or not 0 <= m.score <= 1:
                raise ValueError(f"{type(m).__name__} returned an invalid score: {m.score!r}")

        return {
            "evaluator": "deepeval:gpt-4o-mini",
            "contextual_precision": float(cp.score),
            "contextual_recall": float(cr.score),
            "faithfulness": float(faith.score),
            "answer_relevancy": float(ar.score),
        }

    evaluator = DeterministicTriadEvaluator()
    expected_refusal = is_refusal(expected_output)
    matching_refusal = expected_refusal and actual_output.strip().casefold() == expected_output.strip().casefold()
    return {
        "evaluator": "deterministic:lexical-v2",
        "contextual_precision": evaluator.compute_contextual_precision(expected_output, retrieved_chunks),
        "contextual_recall": evaluator.compute_contextual_recall(expected_output, retrieved_chunks),
        "faithfulness": 1.0 if matching_refusal else evaluator.compute_faithfulness(actual_output, retrieved_chunks),
        "answer_relevancy": 1.0 if matching_refusal else evaluator.compute_answer_relevancy(input_query, actual_output),
    }

