"""Pre-registered decoding-setting selection, averaged over repeated calibration/eval splits.

ADR-0004 requires the decoding setting to be chosen on a CALIBRATION split and every reported
number read off the disjoint LOCKED EVAL split. A single 20% split is noisy enough to pick a
suboptimal temperature, so `repeated_prereg` averages the honest estimate over many partitions and
also reports HOW OFTEN each temperature was selected -- that distribution is itself the evidence
that the base and RL models want different decoding settings.

This is the module that produces the headline table in docs/STATUS.md. Selecting on the same data
you then report is what produced the retracted "exact tie at pass@256".
"""
from __future__ import annotations

import collections

import numpy as np

from passk.analysis.surface import TEMPS, assert_paired, pass_at_k
from passk.eval.splits import split_ids

DEFAULT_KS = (1, 8, 32, 64, 128, 256)


def repeated_prereg(base_counts, rl_counts, n: int, ks=DEFAULT_KS, criterion_k: int = 64,
                    reps: int = 400, calib_frac: float = 0.2, temps=TEMPS):
    """Average the RL-minus-base delta over `reps` calibration/eval partitions.

    base_counts, rl_counts: problem_id x temperature matrices of raw `c` (see surface.load_counts).
    criterion_k: the COVERAGE column the temperature is selected on. ADR-0004 selects on coverage,
        not pass@1, so each model gets its best shot at coverage. Avoid criterion_k == n.

    Returns {"deltas": {k: array of per-split deltas in pp},
             "selected": {"base": Counter, "rl": Counter},
             "eval_means": {k: (base_mean, rl_mean)}}
    """
    ids = assert_paired(base_counts, rl_counts)
    pos = {pid: i for i, pid in enumerate(ids)}
    need = set(ks) | {criterion_k}
    pb = {(t, k): pass_at_k(base_counts[t].values, n, k) for t in temps for k in need}
    pr = {(t, k): pass_at_k(rl_counts[t].values, n, k) for t in temps for k in need}

    deltas = {k: [] for k in ks}
    means = {k: ([], []) for k in ks}
    sel = {"base": collections.Counter(), "rl": collections.Counter()}
    for rep in range(reps):
        calib, ev = split_ids(ids, calib_frac=calib_frac, seed=rep)
        ci = np.array([pos[x] for x in calib])
        ei = np.array([pos[x] for x in ev])
        tb = max(temps, key=lambda t: pb[(t, criterion_k)][ci].mean())
        tr = max(temps, key=lambda t: pr[(t, criterion_k)][ci].mean())
        sel["base"][tb] += 1
        sel["rl"][tr] += 1
        for k in ks:
            b, r = pb[(tb, k)][ei].mean(), pr[(tr, k)][ei].mean()
            means[k][0].append(b)
            means[k][1].append(r)
            deltas[k].append((r - b) * 100.0)
    return {
        "deltas": {k: np.array(v) for k, v in deltas.items()},
        "selected": sel,
        "eval_means": {k: (float(np.mean(b)), float(np.mean(r))) for k, (b, r) in means.items()},
    }


def summarize(result, ks=DEFAULT_KS):
    """Rows of (k, base%, rl%, delta_pp, lo, hi, significant) from a repeated_prereg result."""
    rows = []
    for k in ks:
        d = result["deltas"][k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        b, r = result["eval_means"][k]
        rows.append((k, b * 100, r * 100, float(d.mean()), float(lo), float(hi),
                     bool(lo > 0 or hi < 0)))
    return rows
