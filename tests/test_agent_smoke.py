"""Smoke test for LangGraph cyclic agent runtime."""
import pytest
from src.agent.graph import build_sentinel_rag_graph
from src.agent.nodes import MockRuleBasedLLMClient
from src.db.vector_store import InMemoryVectorRetriever, FastDeterministicEmbedder
from src.reranker.cross_encoder import FastLexicalReranker


def test_scaled_query_cosine_and_rerank_ties():
    class ScaledEmbedder:
        def embed_query(self, text):
            return [3, 0]

        def embed_documents(self, texts):
            return [[2, 0], [1, 0]]

    retriever = InMemoryVectorRetriever(ScaledEmbedder(), FastLexicalReranker())
    retriever.add_documents([
        {"chunk_id": chunk_id, "doc_id": "d", "content": "same content"}
        for chunk_id in ("z", "a")
    ])
    results = retriever.retrieve_and_rerank("question")
    assert [hit["chunk_id"] for hit in results] == ["a", "z"]
    assert [hit["cosine_dist"] for hit in results] == pytest.approx([0, 0])


def test_api_query_uses_seeded_context_and_links_trace(monkeypatch):
    from fastapi.testclient import TestClient
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from src.api import main
    from src.db.vector_store import get_retriever

    monkeypatch.delenv("DATABASE_URL", raising=False)
    retriever = get_retriever(embedding_client=FastDeterministicEmbedder(), reranker=FastLexicalReranker())
    graph = build_sentinel_rag_graph(retriever, MockRuleBasedLLMClient())
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(main, "init_telemetry", lambda **kwargs: provider)
    monkeypatch.setattr(main, "get_compiled_rag_app", lambda: graph)
    with TestClient(main.app) as client:
        payload = {"query": "How does latent attention compress the KV cache?"}
        res = client.post("/v1/rag/query", json={**payload, "top_k": 1, "explain_traces": True})
        assert res.status_code == 200
        data = res.json()
        assert len(data["retrieved_chunks"]) == 1
        assert data["reflection_steps"][0].startswith("retrieval_grade: ")
        assert data["reflection_steps"][-1] == "grounding_grade: " + data["grounding_grade"]
        assert data["trace_id"] == format(exporter.get_finished_spans()[-1].context.trace_id, "032x")
        ordinary = client.post("/v1/rag/query", json=payload).json()
        assert len(ordinary["retrieved_chunks"]) == 5
        assert ordinary["reflection_steps"] is None
        assert client.post("/v1/rag/query", json={**payload, "top_k": 0}).status_code == 422
        assert client.post("/v1/rag/query", json={"query": "   "}).status_code == 422


def test_offline_refusal_with_irrelevant_or_empty_evidence():
    llm = MockRuleBasedLLMClient()
    for chunks in ([], ["The cache stores keys in memory for later access."]):
        question = "What is the temperature of Venus?"
        assert llm.grade_context_relevance(question, chunks) == "irrelevant"
        answer = llm.generate(question, chunks)
        assert answer == llm.refusal
        assert llm.verify_grounding(question, chunks, answer) == "grounded"


def test_offline_answer_preserves_decimal_in_relevant_sentence():
    passage = "The overview describes the architecture. KV cache compression saves 93.3% of memory."
    answer = MockRuleBasedLLMClient().generate("How much memory does KV cache compression save?", [passage])
    assert "93.3% of memory." in answer
    assert "overview" not in answer


def test_repeated_rewrite_reuses_current_context():
    class EmptyRetriever:
        def __init__(self):
            self.queries = []

        def retrieve_and_rerank(self, query):
            self.queries.append(query)
            return []

    retriever = EmptyRetriever()
    client = MockRuleBasedLLMClient()
    graph = build_sentinel_rag_graph(retriever, client)
    result = graph.invoke({"question": "What is MLA?"})
    assert result["generation"] == client.refusal
    assert retriever.queries == ["What is MLA?", client.rewrite_query("What is MLA?")]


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

