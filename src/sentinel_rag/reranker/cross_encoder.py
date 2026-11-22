"""Batch CPU inference using the published MS MARCO checkpoint."""

from functools import cached_property
from math import isfinite

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoderReranker:
    def __init__(self, model_name=MODEL, batch_size=16):
        self.model_name = MODEL if model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2" else model_name
        self.batch_size = batch_size

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder
        from torch import nn

        return CrossEncoder(self.model_name, device="cpu", activation_fn=nn.Sigmoid(),
                            revision=REVISION if self.model_name == MODEL else None)

    def predict(self, pairs):
        if not pairs:
            return []
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        result = [float(score) for score in scores]
        if len(result) != len(pairs) or not all(map(isfinite, result)):
            raise ValueError("Cross-encoder returned an invalid score batch")
        return result
