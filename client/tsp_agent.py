from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import List

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

import os as _os
import sys as _sys

# Ensure project root on sys.path for imports when running as a script
_CURRENT_DIR = _os.path.dirname(_os.path.abspath(__file__))
_PROJECT_ROOT = _os.path.abspath(_os.path.join(_CURRENT_DIR, ".."))
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

from he.tsp.pipeline import tsp_run_one


def _iter_instances(path: str) -> List[str]:
    p = Path(path)
    if p.is_file():
        return [str(p)]
    files: List[str] = []
    for f in sorted(p.glob("**/*")):
        if f.suffix.lower() in {".npy"}:
            files.append(str(f))
    return files


def main():
    ap = argparse.ArgumentParser("TSP Heuristic Evolution Agent")
    ap.add_argument("--instances", type=str, required=True, help="Path to .npy file or directory")
    ap.add_argument("--casebank", type=str, default="memory/tsp_cases.jsonl")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--time_budget_s", type=float, default=30.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--model", type=str, default="gpt-4.1")
    ap.add_argument("--exec_mode", type=str, default="params", choices=["auto","code","patch","params","plan"])
    args = ap.parse_args()

    inst_list = _iter_instances(args.instances)
    if not inst_list:
        print("No instances found.")
        return

    out_csv = Path(args.casebank).with_suffix(".csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for inst in inst_list:
        res = tsp_run_one(inst, args.casebank, k=args.k, time_budget_s=args.time_budget_s, seeds=args.seeds, exec_mode=args.exec_mode, model=args.model)
        rows.append({
            "instance": inst,
            "n": res.get("n"),
            "reward": res.get("reward"),
            "tour_length": res.get("metrics", {}).get("tour_length"),
            "baseline": res.get("baseline", {}).get("tour_length"),
        })
        # Use ASCII arrow to avoid Windows console encoding issues
        print(f"Instance {inst} -> n={res.get('n')} reward={res.get('reward'):.3f} tour={res['metrics']['tour_length']:.4f}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["instance","n","reward","tour_length","baseline"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    main()



