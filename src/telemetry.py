"""OpenTelemetry and OpenInference distributed tracing initialization for Sentinel-RAG.

Instruments LangGraph, LangChain, and retriever steps into hierarchical OTel spans,
exporting traces to Arize Phoenix.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def init_telemetry(project_name: str = "sentinel-rag-engine") -> Optional[object]:
    """Initializes OpenTelemetry and OpenInference tracing for LangGraph and LangChain.

    Args:
        project_name: Project tag for Phoenix dashboard grouping.

    Returns:
        TracerProvider instance if successfully configured, else None.
    """
    enable_otel = os.getenv("ENABLE_OTEL", "true").lower() in ("true", "1", "yes")
    if not enable_otel:
        logger.info("Telemetry explicitly disabled via ENABLE_OTEL=false.")
        return None

    collector_endpoint = os.getenv(
        "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006/v1/traces"
    )

    try:
        from phoenix.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor

        tracer_provider = register(
            project_name=project_name,
            endpoint=collector_endpoint,
            batch=True,
            auto_instrument=False,
        )
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        logger.info(
            f"OpenInference tracing active: streaming spans to {collector_endpoint} (project={project_name})"
        )
        return tracer_provider
    except ImportError as e:
        logger.warning(
            f"Telemetry packages not installed ({e}). Running in uninstrumented mode."
        )
        return None
    except Exception as e:
        logger.warning(
            f"Failed to register OpenTelemetry collector at {collector_endpoint}: {e}. Proceeding without live trace export."
        )
        return None

