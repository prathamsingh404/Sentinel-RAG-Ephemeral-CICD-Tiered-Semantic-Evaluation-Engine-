"""State schema definition for the Sentinel-RAG cyclic agentic state machine."""

from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Unified state tracking both CRAG and Self-RAG cyclic transitions."""

    # Input and query transforms
    question: str
    rewritten_question: Optional[str]
    top_k: int

    # Retrieval outcomes
    retrieved_chunks: List[str]
    retrieved_docs: List[Dict[str, Any]]
    retrieval_grade: str  # "relevant" | "irrelevant"
    knowledge_strips: List[str]

    # Generation and critique
    generation: str
    grounding_grade: str  # "grounded" | "hallucinated" | "incomplete"

    # Termination safety counters
    rewrite_count: int
    generation_count: int

    # Observability & diagnostic trace attributes
    trace_metadata: Dict[str, Any]

