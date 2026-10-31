"""Cyclic LangGraph state machine compiling CRAG and Self-RAG into an autonomous quality loop."""

import logging
from typing import Literal, Optional
from langgraph.graph import StateGraph, END, START

from src.agent.state import AgentState
from src.agent.nodes import create_nodes, get_llm_client, BaseLLMClient
from src.db.vector_store import get_retriever

logger = logging.getLogger(__name__)


def build_sentinel_rag_graph(retriever=None, llm_client: Optional[BaseLLMClient] = None):
    """Builds and compiles the cyclic CRAG + Self-RAG LangGraph state machine.

    Architecture:
    [START] -> retrieve -> grade_retrieval
                               |
              [relevant / max_rewrites] -> generate -> critique
                               |                          |
                      [irrelevant]                   [grounded / max_gens] -> [END]
                               |                          |
                         rewrite_query <------+    [hallucinated] -> generate (retry)
                               |              |           |
                               +-> retrieve   +---- [incomplete]
    """
    active_retriever = retriever or get_retriever()
    active_llm = llm_client or get_llm_client()

    node_map = create_nodes(active_retriever, active_llm)

    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("retrieve", node_map["retrieve"])
    workflow.add_node("grade_retrieval", node_map["grade_retrieval"])
    workflow.add_node("rewrite_query", node_map["rewrite_query"])
    workflow.add_node("generate", node_map["generate"])
    workflow.add_node("critique", node_map["critique"])

    # Routing functions
    def route_after_retrieval(state: AgentState) -> Literal["generate", "rewrite_query"]:
        grade = state.get("retrieval_grade", "relevant")
        rewrites = state.get("rewrite_count", 0)
        # Bounded loop: if relevant or reached max rewrite budget (2), proceed to generate
        if grade == "relevant" or rewrites >= 2:
            return "generate"
        return "rewrite_query"

    def route_after_critique(state: AgentState) -> Literal["accept", "regenerate", "rewrite_query"]:
        grade = state.get("grounding_grade", "grounded")
        gens = state.get("generation_count", 0)
        rewrites = state.get("rewrite_count", 0)

        # Bounded loop: if grounded or reached max generation budget (2), accept and terminate
        if grade == "grounded" or gens >= 2:
            return "accept"
        if grade == "hallucinated":
            return "regenerate"
        # If incomplete and rewrites still available, search again
        if rewrites < 2:
            return "rewrite_query"
        return "accept"

    # Define edges
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_retrieval")

    workflow.add_conditional_edges(
        "grade_retrieval",
        route_after_retrieval,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )

    # CRAG loop: re-query after rewriting
    workflow.add_edge("rewrite_query", "retrieve")

    workflow.add_edge("generate", "critique")

    # Self-RAG loop: verify grounding and either accept, regenerate, or rewrite
    workflow.add_conditional_edges(
        "critique",
        route_after_critique,
        {
            "accept": END,
            "regenerate": "generate",
            "rewrite_query": "rewrite_query",
        },
    )

    compiled_app = workflow.compile()
    return compiled_app


# Cached singleton instance for testing and FastAPI runner
_COMPILED_APP = None


def get_compiled_rag_app(retriever=None, llm_client=None, force_new=False):
    """Returns singleton or newly constructed compiled LangGraph application."""
    global _COMPILED_APP
    if _COMPILED_APP is None or force_new:
        _COMPILED_APP = build_sentinel_rag_graph(retriever=retriever, llm_client=llm_client)
    return _COMPILED_APP

