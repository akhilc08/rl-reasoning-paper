"""Tests for the rewritten symbolic, correctness-only training reward (verl_reward.py).

These encode WHY the rewrite exists (design-audit Tier 0), not just that it runs:
- it must score the ~38% non-numeric MATH lv3-5 golds the old regex silently zeroed;
- it must be correctness-only (no format bonus/penalty) and lenient enough to give an
  unboxed-but-correct base-model completion signal (SimpleRL's exploration-preserving recipe);
- when the model DOES box, the boxed answer is authoritative (reasoning digits don't leak);
- it must never crash a rollout (fail-closed to 0.0).
These run on CPU at $0 (math-verify is in the dev venv).
"""
from passk.train.verl_reward import _last_boxed, compute_score


def _score(sol, gold):
    return compute_score(solution_str=sol, ground_truth=gold)["score"]


# --- the bug fix: nested-brace boxed answers the old regex could not parse ---

def test_nested_brace_fraction_now_scores_correct():
    # gold \frac{1}{4} with a boxed \frac{1}{4}: the old `\boxed{([^{}]*)}` regex stopped at
    # the inner brace and scored this correct answer 0. ~38% of the pool looked like this.
    assert _score(r"The answer is \boxed{\frac{1}{4}}.", r"\frac{1}{4}") == 1.0


def test_symbolic_equivalence_not_string_match():
    # \frac{1}{2} and 0.5 are the SAME number; a string grader would miss it. The training
    # reward must agree with the eval's notion of "correct" (both symbolic via math-verify).
    assert _score(r"\boxed{\frac{1}{2}}", "0.5") == 1.0


def test_wrong_answer_scores_zero():
    assert _score(r"\boxed{7}", "8") == 0.0


# --- correctness-only / no format coupling (the SimpleRL exploration finding) ---

def test_unboxed_correct_answer_still_earns_signal():
    # A base model that solves correctly but does not box must still get reward, or the
    # reward becomes a de-facto format requirement that suppresses exploration (2503.18892
    # §3.1). Lenient fallback parses the trailing answer.
    assert _score("Adding them gives a total of 118", "118") == 1.0


def test_boxed_answer_is_authoritative_over_reasoning_digits():
    # When the model DOES box, the boxed value decides — a different number mentioned mid-
    # reasoning must not leak in and flip the score.
    assert _score(r"I first thought 118, but \boxed{7}", "118") == 0.0


# --- contract / robustness ---

def test_return_shape_carries_score_and_acc():
    out = compute_score(solution_str=r"\boxed{42}", ground_truth="42")
    assert out["score"] == 1.0 and out["acc"] == 1.0


def test_fail_closed_on_garbage_never_raises():
    # reward must never crash the rollout; unparseable input -> 0.0, not an exception.
    assert compute_score(solution_str=None, ground_truth="3")["score"] == 0.0
    assert compute_score(solution_str=r"\boxed{", ground_truth="3")["score"] == 0.0


# --- the seed-1 host-OOM fix: a pathological input that hangs math-verify forever ---

_POWER_TOWER = r"\boxed{2^{2^{2^{2^{2^{2^{2^{2^{2^{2}}}}}}}}}}"


def test_power_tower_times_out_to_zero_not_hang():
    # 2^2^2^...^2 makes sympy try to materialize an astronomically large integer and never
    # returns. func_timeout could not kill the runaway thread, so these accumulated across
    # steps until the 372GB host OOMed at step 5 (seed-1 2026-06-25). The grade now runs in a
    # killable process; the timeout must reclaim it and score 0.0.
    import time
    t = time.time()
    assert compute_score(solution_str=_POWER_TOWER, ground_truth="2")["score"] == 0.0
    assert time.time() - t < 30


def test_grader_survives_a_hang_and_still_scores_the_next_completion():
    # the killed worker must be replaced: a correct answer right after a hang must still score,
    # or one bad completion would silently zero every reward after it for the rest of the run.
    compute_score(solution_str=_POWER_TOWER, ground_truth="2")
    assert _score(r"\boxed{\frac{1}{2}}", "0.5") == 1.0


# --- the balanced-brace extractor (the core of the bug fix) ---

def test_last_boxed_captures_nested_braces_whole():
    assert _last_boxed(r"x = \boxed{\frac{1}{2}}") == r"\boxed{\frac{1}{2}}"


def test_last_boxed_takes_the_last_one():
    assert _last_boxed(r"\boxed{1} then \boxed{2}") == r"\boxed{2}"


def test_last_boxed_none_when_absent_or_unterminated():
    assert _last_boxed("no box here") is None
    assert _last_boxed(r"\boxed{1+2") is None
