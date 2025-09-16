from __future__ import annotations

import importlib.util
import io
import os
import sys
import tempfile
import time
from typing import Any, Dict, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore


def load_instance(path_or_array) -> "np.ndarray":
    """Load and normalize coordinates to [0,1]^2.

    Accepts a path to .npy or a numpy array-like.
    """
    if isinstance(path_or_array, str):
        arr = np.load(path_or_array)
    else:
        arr = np.asarray(path_or_array, dtype=float)
    arr = arr.astype(float)
    arr = arr - arr.min(axis=0, keepdims=True)
    denom = arr.max(axis=0, keepdims=True) - arr.min(axis=0, keepdims=True) + 1e-12
    arr = arr / denom
    return arr


def _tour_length(coords: "np.ndarray", order: "np.ndarray") -> float:
    d = 0.0
    for i in range(len(order)):
        a = coords[order[i]]
        b = coords[order[(i + 1) % len(order)]]
        d += float(np.linalg.norm(a - b))
    return d


def _nearest_neighbor(coords: "np.ndarray", start: int = 0) -> "np.ndarray":
    n = coords.shape[0]
    rem = set(range(n))
    tour = [start]
    rem.remove(start)
    cur = start
    while rem:
        dists = np.linalg.norm(coords[list(rem)] - coords[cur], axis=1)
        j = int(np.argmin(dists))
        nxt = list(rem)[j]
        tour.append(nxt)
        rem.remove(nxt)
        cur = nxt
    return np.array(tour, dtype=int)


def _two_opt(coords: "np.ndarray", order: "np.ndarray", budget_swaps: int = 1000) -> "np.ndarray":
    best = order.copy()
    best_len = _tour_length(coords, best)
    n = len(order)
    swaps = 0
    improved = True
    while improved and swaps < budget_swaps:
        improved = False
        for i in range(1, n - 2):
            for k in range(i + 1, n - 1):
                new_order = best.copy()
                new_order[i:k] = new_order[i:k][::-1]
                new_len = _tour_length(coords, new_order)
                if new_len < best_len:
                    best, best_len = new_order, new_len
                    improved = True
                swaps += 1
                if swaps >= budget_swaps:
                    break
            if swaps >= budget_swaps:
                break
    return best


def baseline_solve(coords: "np.ndarray", budget_swaps: int = 1000) -> Tuple["np.ndarray", float]:
    order = _nearest_neighbor(coords, start=0)
    order = _two_opt(coords, order, budget_swaps=budget_swaps)
    length = _tour_length(coords, order)
    return order, length


def run_proposal(proposal: Dict[str, Any], coords: "np.ndarray", time_budget_s: float, seed: int) -> Dict[str, float]:
    t0 = time.perf_counter()
    typ = str(proposal.get("type", "params"))
    if typ == "params":
        budget_swaps = int(proposal.get("payload", {}).get("budget_swaps", 1000))
        _, length = baseline_solve(coords, budget_swaps=budget_swaps)
        latency = time.perf_counter() - t0
        return {"tour_length": float(length), "improve_vs_baseline": 0.0, "latency_s": float(latency)}

    if typ == "plan":
        # Map to default params
        _, length = baseline_solve(coords, budget_swaps=1000)
        latency = time.perf_counter() - t0
        return {"tour_length": float(length), "improve_vs_baseline": 0.0, "latency_s": float(latency)}

    if typ == "code":
        files = dict((proposal.get("payload", {}) or {}).get("files", {}))
        entry = (proposal.get("payload", {}) or {}).get("entrypoint", "heuristic.solve")
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in files.items():
                with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                    f.write(content)
            mod_name, func_name = entry.rsplit(".", 1)
            mod_path = os.path.join(tmp, f"{mod_name.split('.')[-1]}.py")
            spec = importlib.util.spec_from_file_location(mod_name, mod_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("Failed to import proposal module")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            solve = getattr(mod, func_name)
            order = solve(coords)
            length = _tour_length(coords, order)
            latency = time.perf_counter() - t0
            return {"tour_length": float(length), "improve_vs_baseline": 0.0, "latency_s": float(latency)}

    if typ == "patch":
        # Not implemented fully; fallback to baseline
        _, length = baseline_solve(coords, budget_swaps=1000)
        latency = time.perf_counter() - t0
        return {"tour_length": float(length), "improve_vs_baseline": 0.0, "latency_s": float(latency)}

    # default
    _, length = baseline_solve(coords, budget_swaps=1000)
    latency = time.perf_counter() - t0
    return {"tour_length": float(length), "improve_vs_baseline": 0.0, "latency_s": float(latency)}



