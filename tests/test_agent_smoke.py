"""Smoke test for LangGraph cyclic agent runtime."""
import pytest
from src.agent.graph import build_sentinel_rag_graph
from src.agent.nodes import MockRuleBasedLLMClient
from src.db.vector_store import InMemoryVectorRetriever, FastDeterministicEmbedder
from src.reranker.cross_encoder import FastLexicalReranker


def test_agent_graph_execution():
    embedder = FastDeterministicEmbedder()
    reranker = FastLexicalReranker()
    retriever = InMemoryVectorRetriever(embedding_client=embedder, reranker=reranker)

    retriever.add_documents([
        {
            "chunk_id": "test_chunk_1",
            "doc_id": "doc_mla",
            "content": "Multi-Head Latent Attention compresses the KV cache into a low-rank latent vector to optimize VRAM consumption during inference."
        },
        {
            "chunk_id": "test_chunk_2",
            "doc_id": "doc_irminsul",
            "content": "Irminsul handles position shifts by applying a closed-form delta-rotation exclusively to the decoupled 64-dim RoPE key slice."
        }
    ])

    llm_client = MockRuleBasedLLMClient()
    app = build_sentinel_rag_graph(retriever=retriever, llm_client=llm_client)

    result = app.invoke(
        {
            "question": "How does Multi-Head Latent Attention compress KV cache?",
            "rewrite_count": 0,
            "generation_count": 0,
        },
        config={"recursion_limit": 15}
    )

    assert "generation" in result
    assert len(result["generation"]) > 0
    assert len(result["retrieved_chunks"]) > 0
    assert result["retrieval_grade"] in ("relevant", "irrelevant")
    assert result["grounding_grade"] in ("grounded", "hallucinated", "incomplete")
    print("\n[SMOKE TEST PASSED] Output:", result["generation"])


if __name__ == "__main__":
    test_agent_graph_execution()

