"""Second-Stage Cross-Encoder Reranker for Sentinel-RAG.

Applies a deep neural cross-encoder (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2)
to score (query, passage) pairs, filtering out spurious embedding collisions.
"""

import logging
import math
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Computes standard sigmoid to normalize logits into [0, 1]."""
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class BaseReranker:
    """Interface for document rerankers."""

    def predict(self, pairs: List[List[str]]) -> List[float]:
        raise NotImplementedError


class FastLexicalReranker(BaseReranker):
    """Fast, deterministic fallback reranker using lexical overlap and token coverage.

    Ensures zero-download, lightning-fast execution for CI fast-gates and unit tests.
    """

    def predict(self, pairs: List[List[str]]) -> List[float]:
        scores = []
        for query, content in pairs:
            q_tokens = set(query.lower().split())
            c_tokens = set(content.lower().split())
            if not q_tokens or not c_tokens:
                scores.append(0.0)
                continue
            intersection = q_tokens.intersection(c_tokens)
            # Jaccard + query coverage blend
            jaccard = len(intersection) / len(q_tokens.union(c_tokens))
            coverage = len(intersection) / len(q_tokens)
            score = 0.7 * coverage + 0.3 * jaccard
            scores.append(float(score))
        return scores


class CrossEncoderReranker(BaseReranker):
    """Deep cross-encoder reranker wrapping sentence_transformers.CrossEncoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except Exception as e:
                logger.warning(
                    f"Could not load CrossEncoder model '{self.model_name}' ({e}). "
                    "Falling back to FastLexicalReranker."
                )
                self._model = FastLexicalReranker()
        return self._model

    def predict(self, pairs: List[List[str]]) -> List[float]:
        if not pairs:
            return []
        model = self._get_model()
        raw_scores = model.predict(pairs)
        # Normalize logits if using neural cross-encoder
        if isinstance(raw_scores, (list, tuple)):
            return [sigmoid(float(s)) for s in raw_scores]
        elif hasattr(raw_scores, "tolist"):
            return [sigmoid(float(s)) for s in raw_scores.tolist()]
        return [sigmoid(float(raw_scores))]


def get_reranker(model_name: Optional[str] = None, use_fast: bool = False) -> BaseReranker:
    """Factory function returning the appropriate reranker."""
    if use_fast or model_name == "fast-lexical":
        return FastLexicalReranker()
    return CrossEncoderReranker(model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2")

