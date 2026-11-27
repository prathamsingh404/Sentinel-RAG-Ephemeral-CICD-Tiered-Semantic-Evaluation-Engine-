"""Nodes and LLM reasoning primitives for Sentinel-RAG.

Implements:
1. CRAG Retrieval Evaluation & Query Rewriter
2. Generator with Grounding Enforcement
3. Self-RAG Grounding & Hallucination Critique
4. OpenAI and a deterministic rule-based client for offline testing
"""

import logging
import os
import re
from typing import List, Dict, Any, Optional

from src.agent.state import AgentState

logger = logging.getLogger(__name__)


# =========================================================================
# LLM Client Interfaces & Implementations
# =========================================================================

class BaseLLMClient:
    """Interface for LLM reasoning steps."""

    def grade_context_relevance(self, question: str, chunks: List[str]) -> str:
        raise NotImplementedError

    def rewrite_query(self, question: str) -> str:
        raise NotImplementedError

    def generate(self, question: str, chunks: List[str]) -> str:
        raise NotImplementedError

    def verify_grounding(self, question: str, chunks: List[str], answer: str) -> str:
        raise NotImplementedError


class MockRuleBasedLLMClient(BaseLLMClient):
    """Fast, deterministic rule-based LLM engine for offline tests and CI gates.

    Allows running full integration and pytest suites without external API keys or rate limits.
    """

    refusal = "Based on the provided documentation, there is no information available regarding this subject. I must decline to generate an unsubstantiated answer."

    def grade_context_relevance(self, question: str, chunks: List[str]) -> str:
        stopwords = {"a", "an", "and", "are", "as", "at", "be", "by", "can", "did",
                     "do", "does", "for", "from", "how", "in", "is", "it", "of", "on",
                     "or", "the", "their", "to", "what", "when", "where", "which", "with"}
        q_words = {w for w in re.findall(r"[^\W\d_]+", question.lower())
                   if len(w) > 1 and w not in stopwords}
        if not q_words:
            return "irrelevant"
        for chunk in chunks:
            c_words = set(re.findall(r"\w+", chunk.lower()))
            overlap = q_words.intersection(c_words)
            if len(overlap) >= min(2, len(q_words)) and len(overlap) / len(q_words) >= 0.25:
                return "relevant"
        return "irrelevant"

    def rewrite_query(self, question: str) -> str:
        # Expand known technical terms without adding unrelated search terms.
        expansions = {"mla": "multi-head latent attention", "kv": "key-value",
                      "hnsw": "hierarchical navigable small world", "ann": "approximate nearest neighbor"}
        words = set(re.findall(r"\w+", question.casefold()))
        terms = [term for acronym, term in expansions.items() if acronym in words and term not in question.casefold()]
        return " ".join([question, *terms])

    def generate(self, question: str, chunks: List[str]) -> str:
        if self.grade_context_relevance(question, chunks) == "irrelevant":
            return self.refusal

        # Synthesize from chunks
        summary_sentences = []
        query_terms = set(re.findall(r"\w+", question.casefold()))
        for c in chunks[:3]:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", c)
                         if s.strip() and not s.lstrip().startswith("#")]
            if sentences:
                best = max(sentences, key=lambda s: len(query_terms.intersection(re.findall(r"\w+", s.casefold()))))
                if best not in summary_sentences:
                    summary_sentences.append(best)

        if not summary_sentences:
            return self.refusal
        combined = " ".join(summary_sentences)
        return f"According to the technical architecture: {combined}"

    def verify_grounding(self, question: str, chunks: List[str], answer: str) -> str:
        if answer == self.refusal:
            return "grounded"
        if not chunks:
            return "hallucinated"
        
        # Verify word overlap between answer and context (Self-RAG Grounding check)
        ans_words = set(re.findall(r"\w+", answer.lower()))
        context_words = set()
        for c in chunks:
            context_words.update(re.findall(r"\w+", c.lower()))
        
        # Stop-words to ignore
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "to", "in", "of", "and", "or", "for", "with", "on", "at", "by", "from", "according"}
        meaningful_ans_words = ans_words - stopwords
        if not meaningful_ans_words:
            return "incomplete"
        
        grounded_ratio = len(meaningful_ans_words.intersection(context_words)) / len(meaningful_ans_words)
        if grounded_ratio >= 0.50:
            return "grounded"
        elif grounded_ratio >= 0.30:
            return "incomplete"
        else:
            return "hallucinated"


class OpenAILLMClient(BaseLLMClient):
    """Production OpenAI client using gpt-4o / gpt-4o-mini."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None,
                 *, temperature: float = 0.1, max_tokens: int = 1024):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def grade_context_relevance(self, question: str, chunks: List[str]) -> str:
        if not chunks:
            return "irrelevant"
        context_block = "\n---\n".join(chunks[:4])
        prompt = (
            f"You are a strict CRAG retrieval evaluator. Determine if the retrieved context contains "
            f"factual evidence to answer the user query.\n\n"
            f"Query: {question}\n\nContext:\n{context_block}\n\n"
            f"Respond with EXACTLY one word: 'relevant' or 'irrelevant'."
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10,
        )
        out = resp.choices[0].message.content.strip().lower()
        return "relevant" if out == "relevant" else "irrelevant"

    def rewrite_query(self, question: str) -> str:
        prompt = (
            f"Rewrite the following query into an optimized, keyword-dense search query for vector retrieval. "
            f"Output ONLY the rewritten query text:\n\nOriginal: {question}"
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=60,
        )
        return resp.choices[0].message.content.strip()

    def generate(self, question: str, chunks: List[str]) -> str:
        context_block = "\n\n".join(chunks)
        system_prompt = (
            "You are Sentinel-RAG, an expert AI systems engineer. Answer the user question strictly "
            "using the retrieved documentation. If the context does not contain sufficient facts to answer, "
            "explicitly state that the documentation does not contain this information. Never hallucinate."
        )
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message.content.strip()

    def verify_grounding(self, question: str, chunks: List[str], answer: str) -> str:
        context_block = "\n\n".join(chunks)
        prompt = (
            f"You are a Self-RAG grounding critic. Check if EVERY factual claim in the Answer is strictly "
            f"entailed by the Context.\n\n"
            f"Question:\n{question}\n\nContext:\n{context_block}\n\nAnswer:\n{answer}\n\n"
            f"Output EXACTLY one category: 'grounded' (if 100% supported), 'hallucinated' (if unsupported claims exist), "
            f"or 'incomplete' (if critical answer elements are missing)."
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=20,
        )
        out = resp.choices[0].message.content.strip().lower()
        return out if out in {"grounded", "hallucinated", "incomplete"} else "incomplete"


def get_llm_client(*, temperature: float = 0.1, max_tokens: int = 1024) -> BaseLLMClient:
    """Factory selecting the appropriate LLM client."""
    force_mock = os.getenv("USE_MOCK_LLM", "false").lower() in ("true", "1", "yes")
    if force_mock:
        return MockRuleBasedLLMClient()
    
    if os.getenv("OPENAI_API_KEY"):
        return OpenAILLMClient(temperature=temperature, max_tokens=max_tokens)
    
    return MockRuleBasedLLMClient()


# =========================================================================
# Graph Node Definitions
# =========================================================================

def create_nodes(retriever, llm_client: BaseLLMClient):
    """Creates LangGraph node functions closed over retriever and LLM client."""

    def retrieve_node(state: AgentState) -> Dict[str, Any]:
        active_query = state.get("rewritten_question") or state["question"]
        if "top_k" in state:
            docs = retriever.retrieve_and_rerank(active_query, top_k_final=state["top_k"])
        else:
            docs = retriever.retrieve_and_rerank(active_query)
        chunks = [d["content"] for d in docs]
        return {
            "retrieved_chunks": chunks,
            "retrieved_docs": docs,
            "trace_metadata": {
                **(state.get("trace_metadata") or {}),
                "num_retrieved": len(chunks),
                "active_query": active_query,
            },
        }

    def grade_retrieval_node(state: AgentState) -> Dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        grade = llm_client.grade_context_relevance(state["question"], chunks)
        return {"retrieval_grade": grade}

    def rewrite_query_node(state: AgentState) -> Dict[str, Any]:
        improved_q = llm_client.rewrite_query(state["question"])
        current_rewrites = state.get("rewrite_count", 0) + 1
        return {
            "rewritten_question": improved_q,
            "rewrite_count": current_rewrites,
        }

    def generate_node(state: AgentState) -> Dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        ans = llm_client.generate(state["question"], chunks)
        current_gens = state.get("generation_count", 0) + 1
        return {
            "generation": ans,
            "generation_count": current_gens,
        }

    def critique_generation_node(state: AgentState) -> Dict[str, Any]:
        status = llm_client.verify_grounding(
            question=state["question"],
            chunks=state.get("retrieved_chunks", []),
            answer=state.get("generation", ""),
        )
        return {"grounding_grade": status}

    return {
        "retrieve": retrieve_node,
        "grade_retrieval": grade_retrieval_node,
        "rewrite_query": rewrite_query_node,
        "generate": generate_node,
        "critique": critique_generation_node,
    }

