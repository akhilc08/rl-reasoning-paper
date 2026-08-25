# passk/analysis/bootstrap.py
"""Paired bootstrap over problems (and over seeds, when present) for curve-level
summaries, plus multiple-comparison correction (ADR-0004 revision #2). Base and RL are
resampled on the SAME problem indices each iteration (paired over problems); when a
problem carries multiple seeds (ADR-0012's 5 paired seeds), seeds are resampled too,
using the SAME seed indices for base and RL (paired over seeds). This is the statistical
backbone every downstream phase reuses, so the seed axis is built in now even though
Phase 1 has no real seeds yet.

Per-problem datum: either a single (n, c) tuple (one seed) OR a list of (n, c) tuples
(one per seed). Mixed is allowed.
"""
from __future__ import annotations

import numpy as np

from passk.eval.estimator import pass_at_k
from passk.analysis import curves


def _seeds(item):
    """Normalize a per-problem datum to a list of (n, c) per seed.

    A bare (n, c) (two ints) -> one seed; a list of (n, c) -> one entry per seed.
    Idempotent, so calling it on already-normalized data is safe.
    """
    if len(item) == 2 and all(isinstance(x, (int, np.integer)) for x in item):
        return [(int(item[0]), int(item[1]))]
    return [(int(n), int(c)) for (n, c) in item]


def _problem_passk(seeds, k):
    """Mean pass@k over a problem's seeds."""
    return float(np.mean([pass_at_k(n, c, k) for n, c in seeds]))


def aggregate_curve(per_problem, ks):
    """Mean pass@k over problems (and over seeds within each problem) for each k.

    per_problem: iterable where each element is (n, c) or a list of (n, c) per seed.
    """
    norm = [_seeds(p) for p in per_problem]
    return {k: float(np.mean([_problem_passk(s, k) for s in norm])) for k in ks}


def _statistic(base_norm, rl_norm, ks, statistic):
    bc = aggregate_curve(base_norm, ks)
    rc = aggregate_curve(rl_norm, ks)
    if statistic == "crossing":
        return curves.crossing_location(bc, rc, ks)
    if statistic == "area":
        return curves.area_between(bc, rc, ks)
    if statistic.startswith("large_k_delta:"):
        k = int(statistic.split(":", 1)[1])
        return curves.large_k_delta(bc, rc, k)
    raise ValueError(f"unknown statistic {statistic!r}")


def _uniform_seed_count(*norm_lists):
    """The common per-problem seed count if every problem in every list shares it, else None.

    Run-level clustering is only well-defined when seed j means the same training run across
    all problems (a rectangular problem x seed grid). Ragged seed counts -> None -> no seed
    resampling (problem-only bootstrap), rather than silently faking a cluster structure.
    """
    counts = {len(s) for lst in norm_lists for s in lst}
    return counts.pop() if len(counts) == 1 else None


def _bootstrap_pvalue(samples, point):
    """Two-sided bootstrap p-value for H0: statistic == 0 (percentile method).

    None if the statistic is undefined (no samples) or the point estimate is None.
    """
    if point is None or len(samples) == 0:
        return None
    arr = np.asarray(samples, dtype=float)
    return min(1.0, 2.0 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0))))


def _resample(rng, m, seed_count):
    """One bootstrap draw: problem indices (length m) and shared run/seed indices (length
    seed_count, or None). The seed indices are drawn ONCE and applied to every problem so a
    training run is resampled as a whole CLUSTER -- not independently per problem."""
    pidx = rng.integers(0, m, size=m)
    sidx = rng.integers(0, seed_count, size=seed_count) if seed_count else None
    return pidx, sidx


def _apply(norm, pidx, sidx):
    """Build a resampled per-problem list: pick problems by pidx, then (if sidx) pick the
    same seeds within each chosen problem."""
    if sidx is None:
        return [norm[i] for i in pidx]
    return [[norm[i][j] for j in sidx] for i in pidx]


def paired_bootstrap(base_pp, rl_pp, ks, statistic, B=1000, seed=0, ci=0.95,
                     resample_seeds=True):
    """base_pp, rl_pp: equal-length lists aligned by problem index; each element is
    (n, c) or a list of (n, c) per seed. statistic: 'crossing'|'area'|'large_k_delta:<K>'.

    Two-stage CLUSTER bootstrap (audit fix): each iteration resamples RUNS (seed indices,
    drawn once and shared across all problems -- a seed is a whole training run, ADR-0006
    rev) and problems (paired: same indices for base and RL). Resampling seeds independently
    per problem -- the prior bug -- destroys run-level correlation and understates the CI.
    Returns {point, lo, hi, p, n_valid}; p is a two-sided bootstrap p-value for statistic==0
    (None for 'crossing', whose dropped no-crossing draws make a p meaningless). lo/hi None
    only if no resample yielded a value.
    """
    base_norm = [_seeds(p) for p in base_pp]
    rl_norm = [_seeds(p) for p in rl_pp]
    if len(base_norm) != len(rl_norm):
        raise ValueError("base and rl must have the same number of problems")
    ks = list(ks)
    m = len(base_norm)
    S = _uniform_seed_count(base_norm, rl_norm) if resample_seeds else None
    S = S if (S and S > 1) else None
    rng = np.random.default_rng(seed)
    point = _statistic(base_norm, rl_norm, ks, statistic)
    samples = []
    for _ in range(B):
        pidx, sidx = _resample(rng, m, S)
        s = _statistic(_apply(base_norm, pidx, sidx), _apply(rl_norm, pidx, sidx), ks, statistic)
        if s is not None:
            samples.append(s)
    if not samples:
        return {"point": point, "lo": None, "hi": None, "p": None, "n_valid": 0}
    lo = float(np.quantile(samples, (1 - ci) / 2))
    hi = float(np.quantile(samples, 1 - (1 - ci) / 2))
    p = None if statistic == "crossing" else _bootstrap_pvalue(samples, point)
    return {"point": point, "lo": lo, "hi": hi, "p": p, "n_valid": len(samples)}


def paired_condition_contrast(base_pp, rl_a_pp, rl_b_pp, ks, statistic="area",
                              B=1000, seed=0, ci=0.95, resample_seeds=True):
    """The headline test: difference-of-differences between two conditions' base-vs-RL
    collapse (audit T1.1). E.g. statistic='area' with rl_a=C4 (entropy bonus), rl_b=C0
    (baseline) estimates how much the entropy intervention CHANGES the collapse at fixed KL.

    contrast = stat(base, rl_a) - stat(base, rl_b), bootstrapped with the SAME problem and
    run (seed) indices applied to base, rl_a, AND rl_b each iteration -- the shared-seed
    pairing (ADR-0006) cancels the noise common to the two conditions. Returns
    {point, lo, hi, p, n_valid}; p is two-sided for contrast==0 (no condition difference).
    """
    bn = [_seeds(p) for p in base_pp]
    an = [_seeds(p) for p in rl_a_pp]
    cn = [_seeds(p) for p in rl_b_pp]
    if not (len(bn) == len(an) == len(cn)):
        raise ValueError("base, rl_a, rl_b must have the same number of problems")
    ks = list(ks)
    m = len(bn)
    S = _uniform_seed_count(bn, an, cn) if resample_seeds else None
    S = S if (S and S > 1) else None
    rng = np.random.default_rng(seed)

    def contrast(b, a, c):
        sa = _statistic(b, a, ks, statistic)
        sb = _statistic(b, c, ks, statistic)
        return None if (sa is None or sb is None) else sa - sb

    point = contrast(bn, an, cn)
    samples = []
    for _ in range(B):
        pidx, sidx = _resample(rng, m, S)
        s = contrast(_apply(bn, pidx, sidx), _apply(an, pidx, sidx), _apply(cn, pidx, sidx))
        if s is not None:
            samples.append(s)
    if not samples:
        return {"point": point, "lo": None, "hi": None, "p": None, "n_valid": 0}
    lo = float(np.quantile(samples, (1 - ci) / 2))
    hi = float(np.quantile(samples, 1 - (1 - ci) / 2))
    return {"point": point, "lo": lo, "hi": hi,
            "p": _bootstrap_pvalue(samples, point), "n_valid": len(samples)}


def holm_correction(pvals):
    """Holm-Bonferroni step-down adjusted p-values, in the input order.

    Adjusted_(i) = max over ranks <= i of (m - rank) * p_(rank), capped at 1.0,
    enforced monotone non-decreasing in sorted order.
    """
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj
