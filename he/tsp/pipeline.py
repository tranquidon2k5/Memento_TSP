from __future__ import annotations

import json
import os
from typing import Any, Dict, List

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

from ..core.casebank import CaseBank, new_case, embed_state
from ..core.prompt_builder import build_tsp_prompt
from ..core.retriever import NonParamRetriever, ParametricQRetriever
from ..core.reward import compute_reward
from .state import extract_features
from .eval import load_instance, baseline_solve, run_proposal


def tsp_run_one(
    instance,
    casebank_path: str,
    k: int = 4,
    time_budget_s: float = 30.0,
    seeds: int = 3,
    retriever: str = "nonparam",
    exec_mode: str = "auto",
    model: str | None = None,
) -> Dict[str, Any]:
    """Run a single TSP instance through the HE pipeline.

    LLM call is optional; for smoke test use exec_mode='params' to avoid codegen.
    """
    coords = load_instance(instance)
    feats = extract_features(coords)

    casebank = CaseBank(casebank_path, read_only=False)
    if retriever == "param":
        ret = ParametricQRetriever(casebank)
    else:
        ret = NonParamRetriever(casebank)
    retrieved = ret.topk(feats, k)

    prompt = build_tsp_prompt({"n": int(feats.get("n", 0)), "features": feats}, retrieved, mode=exec_mode)

    # Proposal selection
    if exec_mode in {"params", "plan"}:
        if exec_mode == "params":
            proposal = {"type": "params", "payload": {"operator": "nn_2opt", "budget_swaps": 500}}
        else:
            proposal = {"type": "plan", "payload": {"steps": ["nearest_neighbor", "two_opt"]}}
    else:
        # Placeholder LLM call: default to params if no model provided
        proposal = {"type": "params", "payload": {"operator": "nn_2opt", "budget_swaps": 500}}

    # Baseline
    base_order, base_len = baseline_solve(coords, budget_swaps=200)
    baseline_metrics = {"tour_length": float(base_len), "latency_s": 0.01}

    # Quick eval (single seed)
    metrics = run_proposal(proposal, coords, time_budget_s=time_budget_s, seed=0)
    reward = compute_reward(metrics, baseline_metrics, mode="SO")

    case_dict = new_case(
        state_features=feats,
        budget_s=time_budget_s,
        proposal=proposal,
        evaluation={"metrics": metrics, "baseline": baseline_metrics, "seeds": seeds},
        reward=reward,
    )
    casebank.append(case_dict)

    return {
        "n": int(feats.get("n", 0)),
        "metrics": metrics,
        "baseline": baseline_metrics,
        "reward": reward,
        "casebank_path": casebank_path,
        "proposal": proposal,
        "prompt": prompt,
    }



