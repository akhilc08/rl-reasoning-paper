"""Shared helpers for reading pass@k SURFACE parquets and computing curves from raw (n, c).

The surface parquets carry denormalized `pass@k` columns, but (n, c) is the canonical substrate
(ADR-0011). Everything here recomputes from `c` so a claim never depends on which k columns
happened to be materialized when the surface was written.
"""
from __future__ import annotations

from math import lgamma

import numpy as np
import pandas as pd

TEMPS = (0.6, 0.8, 1.0, 1.2)


def pass_at_k(c, n: int, k: int) -> np.ndarray:
    """Unbiased pass@k = 1 - C(n-c, k)/C(n, k), vectorized over an array of `c`.

    Same estimator as `passk.eval.estimator.pass_at_k`, which is the scalar reference
    implementation; this one is vectorized because the repeated-split analysis evaluates it
    hundreds of thousands of times. `tests/test_analysis_surface.py` asserts the two agree.

    At k == n this degenerates to the coverage indicator 1{c > 0} -- a count with zero variance
    reduction, not an estimate. Do not build claims on it; see docs/STATUS.md.
    """
    if not 0 < k <= n:
        raise ValueError(f"k ({k}) must be in (0, n={n}]")
    c = np.asarray(c, dtype=float)
    if np.any((c < 0) | (c > n)):
        raise ValueError("c must lie in [0, n]")
    out = np.ones_like(c)
    room = (n - c) >= k  # elsewhere every k-subset contains a success -> pass@k == 1
    if room.any():
        nc = (n - c)[room]
        num = np.array([lgamma(x + 1) - lgamma(x - k + 1) for x in nc])
        out[room] = 1.0 - np.exp(num - (lgamma(n + 1) - lgamma(n - k + 1)))
    return out


def counts_by_temperature(df: pd.DataFrame, temps=TEMPS) -> pd.DataFrame:
    """Pivot a surface to problem_id x temperature of raw correct-counts `c`, sorted by id.

    Sorting by problem_id is what makes two models' matrices row-aligned, so every downstream
    comparison is paired. Raises if a requested temperature is missing.
    """
    missing = set(temps) - set(df["temperature"].unique())
    if missing:
        raise ValueError(f"surface is missing temperatures {sorted(missing)}")
    wide = df.pivot(index="problem_id", columns="temperature", values="c")
    return wide[list(temps)].sort_index()


def load_counts(path, temps=TEMPS) -> pd.DataFrame:
    """Read a surface parquet and return its problem_id x temperature count matrix."""
    return counts_by_temperature(pd.read_parquet(path), temps=temps)


def assert_paired(*mats: pd.DataFrame) -> list:
    """Check that every matrix covers exactly the same problem_id set, in the same order."""
    ids = list(mats[0].index)
    for m in mats[1:]:
        if list(m.index) != ids:
            raise ValueError("surfaces are not aligned on problem_id; comparisons would be unpaired")
    return ids


def paired_bootstrap(diff: np.ndarray, reps: int = 4000, seed: int = 0):
    """Percentile CI for the mean of a paired per-problem difference.

    Resamples problems only, so it captures problem-to-problem variance but NOT generation-level
    variance in `c`. At k close to n the latter is non-negligible -- treat those intervals as
    optimistic.
    """
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(reps)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def exact_mcnemar(a_solved: np.ndarray, b_solved: np.ndarray):
    """Exact conditional (sign) test on discordant pairs of two boolean coverage vectors.

    Returns (a_only, b_only, two_sided_p). This is the correct test for a coverage difference at
    k == n; a problem-only bootstrap is anticonservative there.
    """
    from math import comb

    a_solved, b_solved = np.asarray(a_solved, bool), np.asarray(b_solved, bool)
    a_only = int(np.sum(a_solved & ~b_solved))
    b_only = int(np.sum(~a_solved & b_solved))
    nd = a_only + b_only
    if nd == 0:
        return a_only, b_only, 1.0
    tail = sum(comb(nd, i) for i in range(min(a_only, b_only) + 1))
    return a_only, b_only, min(1.0, 2 * tail / 2 ** nd)
