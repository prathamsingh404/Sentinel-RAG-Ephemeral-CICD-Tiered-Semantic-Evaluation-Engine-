"""FastAPI Serving API for Sentinel-RAG with OpenTelemetry Tracing Middleware."""

import logging
import os
import time
from typing import Annotated, List, Optional
from contextlib import asynccontextmanager, nullcontext

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StringConstraints

from src.agent.graph import get_compiled_rag_app
from src.telemetry import init_telemetry

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3)] = Field(
        description="User prompt or technical inquiry"
    )
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="Override the configured final context chunk count")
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
    reflection_steps: Optional[List[str]] = Field(default=None, description="Ordered retrieval and grounding verdicts")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize telemetry and pre-compile agent state machine
    logger.info("Initializing Sentinel-RAG API runtime...")
    provider = init_telemetry(project_name="sentinel-rag-production")
    app.state.tracer = provider.get_tracer(__name__) if provider is not None else None
    app.state.rag_engine = get_compiled_rag_app()
    logger.info("Sentinel-RAG LangGraph runtime compiled and ready.")
    try:
        yield
    finally:
        if provider is not None:
            provider.force_flush()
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
    """Report API process liveness."""
    return {
        "status": "healthy",
        "service": "sentinel-rag-engine",
        "environment": os.getenv("ENVIRONMENT", "development"),
        "ci_exact_knn": os.getenv("CI_EXACT_KNN", "false"),
    }


@app.post("/v1/rag/query", response_model=QueryResponse, tags=["RAG Inference"])
def query_rag_engine(req: QueryRequest, request: Request):
    """Executes the cyclic CRAG + Self-RAG state machine for an incoming prompt."""
    rag_engine = getattr(request.app.state, "rag_engine", None)
    if rag_engine is None:
        rag_engine = get_compiled_rag_app()

    t0 = time.perf_counter()
    tracer = getattr(request.app.state, "tracer", None)
    span_context = tracer.start_as_current_span("rag.query") if tracer else nullcontext()
    inputs = {"question": req.query, "rewrite_count": 0, "generation_count": 0}
    if req.top_k is not None:
        inputs["top_k"] = req.top_k
    reflection_steps = None
    trace_id = None
    try:
        with span_context as span:
            if span is not None and span.get_span_context().is_valid:
                trace_id = format(span.get_span_context().trace_id, "032x")
            if req.explain_traces:
                reflection_steps = []
                final_state = {}
                for update in rag_engine.stream(inputs, stream_mode="updates"):
                    for changes in update.values():
                        final_state.update(changes)
                        for field in ("retrieval_grade", "grounding_grade"):
                            if field in changes:
                                reflection_steps.append(f"{field}: {changes[field]}")
            else:
                final_state = rag_engine.invoke(inputs)
    except Exception:
        logger.exception("Inference error during graph execution")
        raise HTTPException(status_code=500, detail="Graph execution failed")

    latency_ms = (time.perf_counter() - t0) * 1000.0

    return QueryResponse(
        answer=final_state.get("generation", ""),
        retrieved_chunks=final_state.get("retrieved_chunks", []),
        retrieval_grade=final_state.get("retrieval_grade", "unknown"),
        grounding_grade=final_state.get("grounding_grade", "unknown"),
        rewrite_count=final_state.get("rewrite_count", 0),
        generation_count=final_state.get("generation_count", 0),
        latency_ms=round(latency_ms, 2),
        trace_id=trace_id,
        reflection_steps=reflection_steps,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)

