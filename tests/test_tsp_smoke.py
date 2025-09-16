from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from he.tsp.pipeline import tsp_run_one


def test_tsp_smoke(tmp_path: Path):
    rng = np.random.default_rng(0)
    coords = rng.random((50, 2))
    casebank = tmp_path / "tsp_cases.jsonl"
    res = tsp_run_one(coords, str(casebank), k=2, time_budget_s=5.0, seeds=1, exec_mode="params")
    assert "metrics" in res and "reward" in res
    assert -1.0 <= float(res["reward"]) <= 1.0
    assert casebank.exists()
    # at least one line written
    with open(casebank, "r", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    assert len(lines) >= 1



