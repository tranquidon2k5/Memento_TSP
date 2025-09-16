from __future__ import annotations

from typing import Any, Dict, List


def build_tsp_prompt(state: Dict[str, Any], cases: List[Dict[str, Any]], mode: str = "auto") -> Dict[str, Any]:
    """Build prompt+instruction for TSP artifact generation.

    Returns a dict with keys:
      - prompt: str
      - instruction: str (JSON contract)
      - exec_mode: str (auto|code|patch|params|plan)
    """
    n = state.get("n", 0)
    feats = state.get("features", {})
    plan_snippets: List[str] = []
    for c in cases:
        ctx = (c.get("context_used") or {})
        plan_snippets.extend(ctx.get("plan_snippet") or [])
    few_shots = "\n\n".join(plan_snippets[:3]) if plan_snippets else ""

    prompt_lines: List[str] = []
    prompt_lines.append("You are generating a TSP heuristic artifact.")
    prompt_lines.append(f"Problem size n={n} with features: {feats}.")
    if few_shots:
        prompt_lines.append("Reference plan snippets from past cases:\n" + few_shots)

    contract = (
        "Output MUST be a single JSON object with fields: \n"
        "- type: one of ['code','patch','params','plan']\n"
        "If type='code': include keys { 'lang': 'python', 'entrypoint': 'heuristic.solve', 'files': { 'heuristic.py': '...code...' } }\n"
        "If type='patch': include keys { 'target': 'baseline.py', 'diff': 'unified diff string' }\n"
        "If type='params': include e.g. { 'operator': 'nn_2opt', 'budget_swaps': 2000 }\n"
        "If type='plan': include { 'steps': [ '...'] }\n"
    )

    return {
        "prompt": "\n".join(prompt_lines),
        "instruction": contract,
        "exec_mode": mode,
    }



