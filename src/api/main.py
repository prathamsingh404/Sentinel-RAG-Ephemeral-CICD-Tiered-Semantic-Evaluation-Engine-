"""FastAPI Serving API for Sentinel-RAG with OpenTelemetry Tracing Middleware."""

import logging
import os
import time
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.agent.graph import get_compiled_rag_app
from src.telemetry import init_telemetry

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="User prompt or technical inquiry")
    top_k: Optional[int] = Field(default=5, ge=1, le=20, description="Number of final context chunks to surface")
    explain_traces: Optional[bool] = Field(default=False, description="Whether to include intermediate reflection traces")


class QueryResponse(BaseModel):
    answer: str
    retrieved_chunks: List[str]
    retrieval_grade: str
    grounding_grade: str
    rewrite_count: int
    generation_count: int
    latency_ms: float
    trace_id: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize telemetry and pre-compile agent state machine
    logger.info("Initializing Sentinel-RAG API runtime...")
    init_telemetry(project_name="sentinel-rag-production")
    app.state.rag_engine = get_compiled_rag_app()
    logger.info("Sentinel-RAG LangGraph runtime compiled and ready.")
    yield
    logger.info("Shutting down Sentinel-RAG API runtime...")


app = FastAPI(
    title="Sentinel-RAG Serving Engine",
    description="Production Agentic RAG runtime with CRAG + Self-RAG self-correcting state machine",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz", tags=["System"])
async def health_check():
    """Kubernetes liveness and readiness probe."""
    return {
        "status": "healthy",
        "service": "sentinel-rag-engine",
        "environment": os.getenv("ENVIRONMENT", "development"),
        "ci_exact_knn": os.getenv("CI_EXACT_KNN", "false"),
    }


@app.post("/v1/rag/query", response_model=QueryResponse, tags=["RAG Inference"])
async def query_rag_engine(req: QueryRequest, request: Request):
    """Executes the cyclic CRAG + Self-RAG state machine for an incoming prompt."""
    rag_engine = getattr(request.app.state, "rag_engine", None)
    if rag_engine is None:
        rag_engine = get_compiled_rag_app()

    t0 = time.perf_counter()
    try:
        final_state = rag_engine.invoke(
            {
                "question": req.query,
                "rewrite_count": 0,
                "generation_count": 0,
            },
            config={"recursion_limit": 20},
        )
    except Exception as e:
        logger.error(f"Inference error during graph execution: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {str(e)}")

    latency_ms = (time.perf_counter() - t0) * 1000.0

    return QueryResponse(
        answer=final_state.get("generation", ""),
        retrieved_chunks=final_state.get("retrieved_chunks", []),
        retrieval_grade=final_state.get("retrieval_grade", "unknown"),
        grounding_grade=final_state.get("grounding_grade", "unknown"),
        rewrite_count=final_state.get("rewrite_count", 0),
        generation_count=final_state.get("generation_count", 0),
        latency_ms=round(latency_ms, 2),
        trace_id=final_state.get("trace_metadata", {}).get("trace_id"),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)

