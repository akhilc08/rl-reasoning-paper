import pytest
from passk.judge.client import MockJudge
from passk.judge.cot_passk import cot_correct_count, cot_pass_at_k_curve

def _is_correct(trace, gold):
    # toy answer-checker: trace counts as answer-correct iff it contains the gold token
    return gold in trace

def test_only_answer_and_reasoning_correct_are_counted():
    traces = ["ans=4 good", "ans=4 good", "ans=4 lucky", "ans=9 wrong"]
    gold = "4"
    # answer-correct traces are #0,#1,#2 (contain "4"); #3 is answer-wrong (not judged).
    # judge (votes=1) says reasoning-correct for #0,#1 and wrong for #2.
    judge = MockJudge([True, True, False])
    c = cot_correct_count("p", gold, traces, _is_correct, judge, votes=1)
    assert c == 2

def test_cot_curve_matches_estimator():
    from passk.eval.estimator import pass_at_k_curve
    traces = ["4", "4", "4", "9"]
    judge = MockJudge([True, True, False])  # 3 answer-correct traces judged
    curve = cot_pass_at_k_curve("p", "4", traces, _is_correct, judge, ks=[1, 2, 4], votes=1)
    assert curve == pass_at_k_curve(n=4, c=2, ks=[1, 2, 4])

def test_ks_above_n_are_dropped():
    traces = ["4", "9"]
    judge = MockJudge([True])  # only trace#0 is answer-correct -> 1 judge call
    curve = cot_pass_at_k_curve("p", "4", traces, _is_correct, judge, ks=[1, 2, 8], votes=1)
    assert set(curve.keys()) == {1, 2}
