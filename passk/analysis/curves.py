# passk/analysis/curves.py
"""Curve-level summaries of pass@k curves (ADR-0004 revision #2: per-k points are
dependent, so we summarize the curve rather than treating k=1..256 as independent
confirmations). Curves are {k: value} dicts over a shared, sorted k-grid.

The collapse signature is RL above base at small k (RL buys reliability) and base above
RL at large k (RL loses coverage) -> a CROSSING. We summarize that with three numbers:
the crossing location, the area between the curves, and the large-k delta.
"""
from __future__ import annotations

import math


def large_k_delta(base: dict[int, float], rl: dict[int, float], k: int) -> float:
    """base pass@k minus RL pass@k at budget k (collapse magnitude at large k)."""
    return base[k] - rl[k]


def area_between(base: dict[int, float], rl: dict[int, float], ks: list[int]) -> float:
    """Signed area of (base - rl) integrated trapezoidally over log2(k).

    Positive => base is above RL on average across the curve (collapse signature).
    log2(k) spacing matches the geometric k-grid (1, 2, 4, ..., 256).
    """
    ks = sorted(ks)
    if len(ks) < 2:
        raise ValueError("need >= 2 k values for an area")
    area = 0.0
    for k0, k1 in zip(ks, ks[1:]):
        d0 = base[k0] - rl[k0]
        d1 = base[k1] - rl[k1]
        width = math.log2(k1) - math.log2(k0)
        area += 0.5 * (d0 + d1) * width
    return area


def crossing_location(base: dict[int, float], rl: dict[int, float],
                      ks: list[int]) -> float | None:
    """Smallest k where base overtakes RL: (base - rl) goes from <= 0 to > 0,
    linearly interpolated in log2(k). Returns None if base never overtakes RL on the
    grid (no collapse crossing).
    """
    ks = sorted(ks)
    diffs = [base[k] - rl[k] for k in ks]
    for i in range(1, len(ks)):
        if diffs[i - 1] <= 0 < diffs[i]:
            l0, l1 = math.log2(ks[i - 1]), math.log2(ks[i])
            t = -diffs[i - 1] / (diffs[i] - diffs[i - 1])
            return 2 ** (l0 + t * (l1 - l0))
    return None
