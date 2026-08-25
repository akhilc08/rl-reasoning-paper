"""CoT-Pass@k: pass@k over traces that are BOTH answer-correct AND reasoning-correct
(ADR-0004). Reported alongside raw pass@k, never replacing it. Only answer-correct
traces are sent to the judge -- an answer-wrong trace cannot be a CoT-pass, so judging
it would only waste judge calls.
"""
from __future__ import annotations

from passk.eval.estimator import pass_at_k_curve


def cot_correct_count(problem, gold, traces, is_correct_fn, judge, votes: int = 3) -> int:
    """Number of traces that are answer-correct AND judged reasoning-correct."""
    c = 0
    for trace in traces:
        if is_correct_fn(trace, gold) and judge.judge(
            problem, gold, trace, votes=votes
        ).reasoning_correct:
            c += 1
    return c


def cot_pass_at_k_curve(problem, gold, traces, is_correct_fn, judge, ks, votes: int = 3):
    """CoT-Pass@k curve from n=len(traces) samples (ks above n are dropped)."""
    n = len(traces)
    c = cot_correct_count(problem, gold, traces, is_correct_fn, judge, votes=votes)
    return pass_at_k_curve(n=n, c=c, ks=[k for k in ks if k <= n])
