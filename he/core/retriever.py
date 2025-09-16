from __future__ import annotations

from typing import Any, Dict, List

try:
    import numpy as np
except Exception:
    np = None  # type: ignore

from .casebank import CaseBank, embed_state


class NonParamRetriever:
    """Non-parametric retriever using cosine/ANN over state embeddings."""

    def __init__(self, casebank: CaseBank, metric: str = "cosine") -> None:
        self.casebank = casebank
        self.metric = metric

    def topk(self, state_features: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
        if np is None:
            return []
        q = embed_state(state_features)
        return self.casebank.search_by_state_embed(q, top_k=k)


class ParametricQRetriever:
    """Stub for future soft Q-learning based retriever.

    Currently falls back to NonParamRetriever with zero scoring.
    """

    def __init__(self, casebank: CaseBank, fallback_metric: str = "cosine") -> None:
        self.casebank = casebank
        self.fallback = NonParamRetriever(casebank, metric=fallback_metric)

    def score(self, state_features: Dict[str, Any], case: Dict[str, Any]) -> float:
        return 0.0

    def topk(self, state_features: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
        return self.fallback.topk(state_features, k)



