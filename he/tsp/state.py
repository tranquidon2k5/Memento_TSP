from __future__ import annotations

from typing import Dict

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore


def _pairwise_distances(coords: "np.ndarray") -> "np.ndarray":
    diff = coords[:, None, :] - coords[None, :, :]
    return (diff ** 2).sum(-1) ** 0.5


def extract_features(coords: "np.ndarray") -> Dict[str, float]:
    """Extract simple geometric features for TSP instance.

    Features:
      - n: number of nodes
      - density: inverse of average nearest neighbor distance
      - coord_entropy: histogram entropy on 10x10 grid over [0,1]^2
      - clust_coeff: average 1/mean distance to k=5 neighbors
      - avg_nn: average nearest neighbor distance
    """
    n = int(coords.shape[0])
    if n == 0:
        return {"n": 0, "density": 0.0, "coord_entropy": 0.0, "clust_coeff": 0.0, "avg_nn": 0.0}

    D = _pairwise_distances(coords)
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1)
    avg_nn = float(nn.mean())
    density = float(1.0 / (avg_nn + 1e-9))

    # grid entropy
    bins = 10
    H, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=bins, range=[[0, 1], [0, 1]])
    p = H.ravel().astype(float)
    p = p / (p.sum() + 1e-12)
    coord_entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())

    # simple clustering coefficient proxy via kNN distances
    k = min(5, max(1, n - 1))
    sorted_D = np.sort(D, axis=1)
    knn_mean = sorted_D[:, :k].mean(axis=1)
    clust_coeff = float(1.0 / (knn_mean.mean() + 1e-9))

    return {
        "n": float(n),
        "density": density,
        "coord_entropy": coord_entropy,
        "clust_coeff": clust_coeff,
        "avg_nn": avg_nn,
    }



