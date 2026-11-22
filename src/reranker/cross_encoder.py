"""Second-Stage Cross-Encoder Reranker for Sentinel-RAG.

Applies a deep neural cross-encoder (e.g., cross-encoder/ms-marco-MiniLM-L-6-v2)
to score (query, passage) pairs, filtering out spurious embedding collisions.
"""

from typing import List, Optional

from src.sentinel_rag.reranker.cross_encoder import CrossEncoderReranker, MODEL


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


def get_reranker(model_name: Optional[str] = None, use_fast: bool = False) -> BaseReranker:
    """Factory function returning the appropriate reranker."""
    if use_fast or model_name == "fast-lexical":
        return FastLexicalReranker()
    return CrossEncoderReranker(model_name or MODEL)

