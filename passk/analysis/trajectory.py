"""When during training does coverage move, relative to when reliability moves?

The literature reports base-vs-final. That collapses training into one arrow and hides the
question that actually distinguishes the mechanisms: are reliability gain and coverage loss ONE
process or TWO?

- One process: the coverage delta peaks immediately and decays monotonically -- the model is
  trading breadth for reliability continuously, from step 10.
- Two processes: the coverage delta stays flat (or rises) while pass@1 climbs, and only later
  turns over. The turnover step is then a measurable event, and it tells a follow-up sweep
  exactly where to look.

`turnover_step` is the primary statistic here, and it is deliberately defined on the PAIRED
per-problem delta against the base model at a fixed k, not on the raw curve -- a raw coverage
curve can drift for reasons that have nothing to do with training (see docs/STATUS.md on
temperature and prompt format).

Every number is recomputed from raw (n, c), never from materialized pass@k columns
(ADR-0011), and every comparison is paired on problem_id.
"""
from __future__ import annotations

import numpy as np

from passk.analysis.surface import pass_at_k, paired_bootstrap

DEFAULT_KS = (1, 8, 32, 64)


def delta_rows(base_c, step_counts: dict[int, np.ndarray], n: int, ks=DEFAULT_KS,
               reps: int = 4000, seed: int = 0):
    """Paired RL-minus-base delta in percentage points at every (step, k).

    base_c: per-problem correct-counts for the base model.
    step_counts: {training_step: per-problem correct-counts}, all aligned to base_c's problem order.

    Returns {k: [(step, delta_pp, lo, hi), ...]} with steps ascending. The CI is a paired
    bootstrap over problems, so it captures problem-to-problem variance but not generation
    variance in `c` -- at k near n treat it as optimistic.
    """
    base_c = np.asarray(base_c, dtype=float)
    out = {}
    for k in ks:
        pb = pass_at_k(base_c, n, k)
        row = []
        for step in sorted(step_counts):
            c = np.asarray(step_counts[step], dtype=float)
            if len(c) != len(base_c):
                raise ValueError(f"step {step} has {len(c)} problems, base has {len(base_c)}; "
                                 "surfaces must be paired on problem_id")
            d = (pass_at_k(c, n, k) - pb) * 100.0
            mean, lo, hi = paired_bootstrap(d, reps=reps, seed=seed)
            row.append((step, mean, lo, hi))
        out[k] = row
    return out


def turnover_step(rows_for_k):
    """The step at which the coverage advantage peaks, i.e. where the delta stops improving.

    rows_for_k: [(step, delta, lo, hi), ...] ascending, as produced by delta_rows.

    Returns {"peak_step", "peak_delta", "final_delta", "declined_by", "monotone_decay"}.
    `monotone_decay` True means the delta never improved after step one -- the ONE-process
    signature. A peak at a later step is the TWO-process signature, and `peak_step` is the
    separation point a follow-up sweep should target.
    """
    if len(rows_for_k) < 2:
        raise ValueError("need >= 2 steps to locate a turnover")
    steps = [r[0] for r in rows_for_k]
    deltas = [r[1] for r in rows_for_k]
    i = int(np.argmax(deltas))
    return {
        "peak_step": steps[i],
        "peak_delta": deltas[i],
        "final_delta": deltas[-1],
        "declined_by": deltas[i] - deltas[-1],
        "monotone_decay": bool(i == 0 and all(
            deltas[j + 1] <= deltas[j] + 1e-12 for j in range(len(deltas) - 1))),
    }


def gain_loss(base_c, rl_c, n: int, k: int):
    """Problems reachable at pass@k by exactly one of the two models.

    Uses a probabilistic threshold rather than the raw c>0 indicator: a problem counts as
    reachable if pass@k >= 0.5, i.e. a k-sample budget is more likely than not to hit it. This
    avoids the `c=0 does not mean p=0` trap that makes bare coverage counts unstable in the
    low-count fringe (docs/STATUS.md), where all the churn lives.
    """
    rb = pass_at_k(np.asarray(base_c, dtype=float), n, k) >= 0.5
    rr = pass_at_k(np.asarray(rl_c, dtype=float), n, k) >= 0.5
    return {"base_only": int(np.sum(rb & ~rr)), "rl_only": int(np.sum(~rb & rr)),
            "both": int(np.sum(rb & rr)), "neither": int(np.sum(~rb & ~rr))}


def summarize(rows, ks=DEFAULT_KS):
    """Printable lines: the per-k trajectory plus its turnover verdict."""
    lines = []
    for k in ks:
        if k not in rows:
            continue
        t = turnover_step(rows[k])
        lines.append(f"k={k:<4} peak {t['peak_delta']:+6.2f} pp @ step {t['peak_step']:<4} "
                     f"final {t['final_delta']:+6.2f} pp  (declined {t['declined_by']:5.2f} pp) "
                     f"{'ONE-process (monotone decay)' if t['monotone_decay'] else 'TWO-process (later peak)'}")
        for step, d, lo, hi in rows[k]:
            sig = "*" if (lo > 0 or hi < 0) else " "
            lines.append(f"    step {step:>4}  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]{sig}")
    return lines
