"""Can this benchmark answer the coverage question at all?

A coverage difference at k == n is an exact conditional test on discordant pairs, so its power is
set entirely by how many problems sit near the sampling detection floor. On a saturated benchmark
almost every problem is solved abundantly by both models, no problem can flip, and the comparison
is dead on arrival regardless of how many samples you draw.

MATH-500 is such a benchmark: 88% of its problems are immovable and the entire large-k difference
rests on ~6 problems at 0.1-0.5% success rates. Run `benchmark_power` before spending on any
coverage claim -- and report it in the paper, because a null on an underpowered benchmark is not
evidence of absence.
"""
from __future__ import annotations

import numpy as np

from passk.analysis.surface import pass_at_k

# A two-sided exact sign test on d one-way discordant pairs reaches p < 0.05 at d >= 6
# (2 * 0.5**6 = 0.03125); at d = 5 the best attainable p is 0.0625. This is a threshold on the
# discordant TOTAL, and it is exported only so a figure can draw the line at the right place --
# `significance_attainable` below computes the p from the total rather than consulting it.
MIN_DISCORDANT_FOR_SIG = 6

# The conventional level `significance_attainable` is asked at.
SIG_ALPHA = 0.05


def min_attainable_p(n_discordant: int) -> float:
    """Smallest two-sided exact-test p that `n_d` discordant pairs COULD produce.

    Attained at the all-one-way split, so it is `2 * 0.5**n_d` capped at 1. This is the structural
    power question -- asked BEFORE the split is seen -- which is why it takes the discordant TOTAL
    and nothing else. Computed from the value rather than compared against MIN_DISCORDANT_FOR_SIG
    so that no caller depends on a named constant to decide a numeric fact.
    """
    if n_discordant < 0:
        raise ValueError("n_discordant must be non-negative")
    if n_discordant == 0:
        return 1.0
    return min(1.0, 2.0 * 0.5 ** n_discordant)


def benchmark_power(base_c, rl_c, n: int, fringe: int = 5, immovable: int = 20):
    """Structural power summary for a coverage comparison.

    base_c, rl_c: per-problem raw correct-counts at the SAME sampling budget `n` (pool across
    temperatures first if you want the temperature-marginalized policy).

    Returns counts of at-risk problems (either model near the floor), immovable problems (both
    models far above it), the observed one-way discordant counts, and whether significance is even
    attainable.

    `significance_attainable` is a property of the benchmark and the sampling budget, not of the
    outcome: it asks whether the discordant TOTAL could have produced p < 0.05 under the best
    possible split. Reading it off the realised split -- `max(lost, gained) >= 6`, as this function
    once did -- is circular, and it put a wrong verdict on two rows of tab:unified-power
    (docs/results-audit.md D14). `n_discordant` and `min_attainable_p` carry the structural fact;
    `lost`, `gained` and `max_one_way` remain as descriptions of what was observed.
    """
    base_c, rl_c = np.asarray(base_c), np.asarray(rl_c)
    if len(base_c) != len(rl_c):
        raise ValueError("base_c and rl_c must be paired and equal length")
    n_prob = len(base_c)
    at_risk = int(np.sum((base_c <= fringe) | (rl_c <= fringe)))
    immov = int(np.sum((base_c > immovable) & (rl_c > immovable)))
    lost = int(np.sum((base_c > 0) & (rl_c == 0)))
    gained = int(np.sum((base_c == 0) & (rl_c > 0)))
    return {
        "n_problems": n_prob,
        "at_risk": at_risk,
        "at_risk_frac": at_risk / n_prob,
        "immovable": immov,
        "immovable_frac": immov / n_prob,
        "lost": lost,
        "gained": gained,
        "max_one_way": max(lost, gained),
        "n_discordant": lost + gained,
        "min_attainable_p": min_attainable_p(lost + gained),
        "significance_attainable": min_attainable_p(lost + gained) < SIG_ALPHA,
        "base_coverage": float(np.mean(base_c > 0)),
        "rl_coverage": float(np.mean(rl_c > 0)),
    }


def saturation_curve(counts, n: int, ks=(64, 128, 256, 512, 1024)):
    """Mean pass@k and its per-doubling increments -- how close to the coverage ceiling we are.

    A benchmark whose increments have decayed to well under 1 pp per doubling is saturated and
    cannot support a reachable-set claim. One still climbing several pp per doubling can, given
    enough problems.
    """
    ks = [k for k in ks if k <= n]
    vals = [float(pass_at_k(counts, n, k).mean()) for k in ks]
    inc = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    return {"ks": ks, "pass_at_k": vals, "per_doubling_increment": inc,
            "saturated": bool(inc and inc[-1] < 0.01)}
