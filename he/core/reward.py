from __future__ import annotations

from typing import Dict


def compute_reward(metrics: Dict, baseline_metrics: Dict, mode: str = "SO") -> float:
    """Compute reward: clip(improvement, 0, 1) - lambda_t * latency_norm.

    - improvement: positive if proposal improves over baseline (lower tour length)
    - latency_norm: proposal latency divided by (baseline latency + 1e-6), clipped
    - lambda_t: 0.1 for now (can be tuned)
    """
    tour = float(metrics.get("tour_length", 1e9))
    base = float(baseline_metrics.get("tour_length", tour))
    improve = max(0.0, (base - tour) / (base + 1e-9))

    latency = float(metrics.get("latency_s", 0.0))
    base_lat = float(baseline_metrics.get("latency_s", latency + 1e-6))
    latency_norm = min(1.0, latency / (base_lat + 1e-6))
    lambda_t = 0.1
    return float(max(-1.0, min(1.0, improve - lambda_t * latency_norm)))



