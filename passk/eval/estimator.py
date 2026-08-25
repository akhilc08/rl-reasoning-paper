"""Unbiased pass@k estimator (Chen et al., 2021) and curve helper.

pass@k = 1 - C(n-c, k) / C(n, k), computed in a numerically stable product form.
"""
from __future__ import annotations

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of pass@k from n samples with c correct.

    n: total samples drawn for the problem (n >= k).
    c: number correct among the n.
    k: budget.
    """
    if k > n:
        raise ValueError(f"k ({k}) must be <= n ({n})")
    if c < 0 or c > n:
        raise ValueError(f"c ({c}) must be in [0, n]")
    if n - c < k:
        return 1.0
    # product form of 1 - C(n-c, k)/C(n, k), stable for large n
    prob_all_wrong = 1.0
    for i in range(k):
        prob_all_wrong *= (n - c - i) / (n - i)
    return 1.0 - prob_all_wrong

def pass_at_k_curve(n: int, c: int, ks: list[int]) -> dict[int, float]:
    """pass@k for every k in ks (k <= n), as {k: value}."""
    return {k: pass_at_k(n=n, c=c, k=k) for k in ks}
