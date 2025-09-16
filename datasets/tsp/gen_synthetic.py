from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore


def _gen_uniform(n: int, count: int, rng: np.random.Generator) -> list["np.ndarray"]:
    return [rng.random((n, 2), dtype=float) for _ in range(count)]


def _gen_cluster(n: int, count: int, clusters: int, rng: np.random.Generator) -> list["np.ndarray"]:
    out = []
    for _ in range(count):
        centers = rng.random((clusters, 2))
        points = []
        for i in range(n):
            c = centers[rng.integers(0, clusters)]
            p = c + rng.normal(0, 0.05, size=(2,))
            points.append(p)
        arr = np.clip(np.array(points, dtype=float), 0.0, 1.0)
        out.append(arr)
    return out


def main():
    ap = argparse.ArgumentParser("Generate synthetic TSP instances")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--n_list", type=int, nargs="+", required=True)
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--dist", type=str, choices=["uniform","cluster"], default="uniform")
    ap.add_argument("--clusters", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    for n in args.n_list:
        if args.dist == "uniform":
            arrs = _gen_uniform(n, args.count, rng)
            sub = out_dir / f"uniform_n{n}"
        else:
            arrs = _gen_cluster(n, args.count, args.clusters, rng)
            sub = out_dir / f"cluster_n{n}_k{args.clusters}"
        sub.mkdir(parents=True, exist_ok=True)
        for i, arr in enumerate(arrs):
            path = sub / f"inst_{i:04d}.npy"
            np.save(str(path), arr)
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()



