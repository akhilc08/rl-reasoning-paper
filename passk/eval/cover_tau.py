# passk/eval/cover_tau.py
"""Cover@tau: reliability-thresholded coverage (no judge).

Our operationalization of the Cover@tau family (arXiv:2510.08325): a problem counts as
*covered* iff the model solves it with estimated probability c/n >= tau, NOT merely
"at least one of k samples was correct". This defuses the answer-guessing artifact
without a judge: a single lucky correct trace among n gives c/n ~ 1/n, far below any
reasonable tau, so it does not count. The MPP-0 fallback metric (ADR-0007) if the
CoT-Pass@k judge fails validation (gate G2).

The exact tau (and any coupling to a sampling budget k) is finalized against the paper
and the real data when wired up; tau is a parameter so that is a config change, not a
rewrite.
"""
from __future__ import annotations


def is_covered(n: int, c: int, tau: float) -> bool:
    """True iff the per-problem success rate c/n >= tau."""
    if n <= 0:
        raise ValueError(f"n ({n}) must be positive")
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"tau ({tau}) must be in [0, 1]")
    if c < 0 or c > n:
        raise ValueError(f"c ({c}) must be in [0, n]")
    return (c / n) >= tau


def cover_at_tau(per_problem: list[tuple[int, int]], tau: float) -> float:
    """Dataset-level Cover@tau: fraction of problems with c/n >= tau.

    per_problem: list of (n, c) per problem.
    """
    if not per_problem:
        raise ValueError("per_problem must be non-empty")
    return sum(is_covered(n, c, tau) for n, c in per_problem) / len(per_problem)
