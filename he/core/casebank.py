from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

import math

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy should exist per repo deps
    np = None  # type: ignore

try:  # optional ANN
    import faiss  # type: ignore
except Exception:
    faiss = None  # type: ignore


CASE_SCHEMA_KEYS = {
    "domain",
    "state",
    "context_used",
    "proposal",
    "evaluation",
    "reward",
    "embeddings",
    "provenance",
}


def ensure_schema_minimal(d: Dict[str, Any]) -> None:
    """Minimal schema validation; raises ValueError if missing keys.

    This intentionally checks only for the presence of top-level fields as
    specified in the prompt. Types are loosely validated to keep flexibility.
    """
    missing = [k for k in CASE_SCHEMA_KEYS if k not in d]
    if missing:
        raise ValueError(f"Case missing keys: {missing}")


def _safe_np_array(x: Any) -> "np.ndarray":
    if np is None:
        raise RuntimeError("NumPy not available but required for embeddings")
    return np.asarray(x, dtype=float)


def embed_state(features: Dict[str, Any]) -> "np.ndarray":
    """Create a lightweight hand-crafted embedding from feature dict.

    This is a placeholder for sentence-transformers or learned encoders.
    We map known numeric features to a vector in a fixed order and fill
    unknowns with zeros for stability.
    """
    vec_order = [
        "n",
        "density",
        "coord_entropy",
        "clust_coeff",
        "avg_nn",
    ]
    values: List[float] = []
    for key in vec_order:
        v = features.get(key, 0.0)
        try:
            values.append(float(v))
        except Exception:
            values.append(0.0)
    return _safe_np_array(values)


def _cosine_similarity(a: "np.ndarray", b: "np.ndarray") -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


@dataclass
class CaseBank:
    path: str
    read_only: bool = False

    def __post_init__(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        if not os.path.exists(self.path) and not self.read_only:
            with open(self.path, "w", encoding="utf-8") as _:
                pass

    def append(self, case: Dict[str, Any]) -> None:
        if self.read_only:
            raise PermissionError("CaseBank is read-only")
        ensure_schema_minimal(case)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    def iter(self, limit: Optional[int] = None) -> Iterator[Dict[str, Any]]:
        if not os.path.exists(self.path):
            return iter(())
        def _gen() -> Iterator[Dict[str, Any]]:
            cnt = 0
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    yield obj
                    cnt += 1
                    if limit is not None and cnt >= limit:
                        break
        return _gen()

    def _all_state_embs(self) -> List["np.ndarray"]:
        embs: List["np.ndarray"] = []
        for case in self.iter():
            emb = case.get("embeddings", {}).get("state_emb")
            if emb is None:
                # fallback: build from state.features
                features = (case.get("state") or {}).get("features") or {}
                try:
                    embs.append(embed_state(features))
                except Exception:
                    continue
            else:
                embs.append(_safe_np_array(emb))
        return embs

    def search_by_state_embed(self, query_vec: "np.ndarray", top_k: int = 4) -> List[Dict[str, Any]]:
        """Return top-k cases by ANN if faiss is available, else cosine.

        If there are fewer than k cases, return all.
        """
        cases = list(self.iter())
        if not cases:
            return []
        embs = self._all_state_embs()
        k = min(top_k, len(embs))
        if k == 0:
            return []

        if faiss is not None and np is not None and len(embs) >= 2:
            dim = int(query_vec.shape[0])
            idx = faiss.IndexFlatIP(dim)
            mat = np.stack([e / (np.linalg.norm(e) + 1e-12) for e in embs], axis=0)
            q = (query_vec / (np.linalg.norm(query_vec) + 1e-12)).astype(mat.dtype)
            idx.add(mat.astype(np.float32))
            scores, inds = idx.search(q.reshape(1, -1).astype(np.float32), k)
            order = inds[0].tolist()
            return [cases[i] for i in order]

        # cosine fallback
        scored = []
        for i, emb in enumerate(embs):
            try:
                s = _cosine_similarity(query_vec, emb)
            except Exception:
                s = -1.0
            scored.append((s, i))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [cases[i] for _, i in scored[:k]]


def new_case(
    *,
    state_features: Dict[str, Any],
    budget_s: float,
    proposal: Dict[str, Any],
    evaluation: Dict[str, Any],
    reward: float,
    agent_ver: str = "tsp-he-v0",
) -> Dict[str, Any]:
    """Helper to construct a case dict with minimal schema filled."""
    ts = datetime.utcnow().isoformat()
    emb = embed_state(state_features).tolist() if np is not None else []
    case = {
        "domain": "TSP",
        "state": {"n": int(state_features.get("n", 0)), "features": state_features, "budget_s": float(budget_s)},
        "context_used": {"plan_snippet": [], "few_shot": None, "code_template": None},
        "proposal": proposal,
        "evaluation": evaluation,
        "reward": float(reward),
        "embeddings": {"state_emb": emb},
        "provenance": {"ts": ts, "agent_ver": agent_ver},
    }
    ensure_schema_minimal(case)
    return case



