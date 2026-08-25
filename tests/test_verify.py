import threading
from unittest import mock

import pytest

from passk.eval.verify import (ScorerUnavailable, is_correct, parse_failed, parse_failure_rate)

def test_exact_integer():
    assert is_correct(pred=r"\boxed{42}", gold="42") is True

def test_equivalent_fraction():
    assert is_correct(pred=r"\boxed{\frac{1}{2}}", gold="0.5") is True

def test_wrong_answer():
    assert is_correct(pred=r"\boxed{7}", gold="8") is False

def test_unparseable_pred_is_false_not_crash():
    assert is_correct(pred="I think the answer is probably 5ish", gold="5") is False

def test_unboxed_prose_pred_does_not_count():
    # Strict pred extraction: a stray digit in prose must NOT score correct
    # (this is the answer-guessing artifact we armor against).
    assert is_correct(pred="The answer is 5", gold="5") is False

def test_latex_tuple_gold_parses_whole_answer():
    # MATH-500 golds are raw LaTeX (e.g. a polar tuple). The wrapper must compare
    # the WHOLE answer, not a sub-number — raw gold parse would grab just "3".
    g = r"\left( 3, \frac{\pi}{2} \right)"
    assert is_correct(pred=r"\boxed{" + g + "}", gold=g) is True
    # and a different tuple must NOT match
    assert is_correct(pred=r"\boxed{\left( 3, \frac{\pi}{4} \right)}", gold=g) is False


# --- parse-failure diagnostic (audit T2.1: the formatting-vs-capability confound) ---

def test_parse_failed_false_for_boxed_answer():
    assert parse_failed(r"so \boxed{42}") is False

def test_parse_failed_true_for_unboxed_prose():
    # an unboxed answer can't be scored by the strict scorer -> a parse failure, NOT a wrong
    # answer. Base models (esp. high temp) hit this far more than RL models -> the confound.
    assert parse_failed("The answer is 5") is True
    assert parse_failed("complete nonsense with no answer") is True

def test_parse_failure_rate_counts_unparseable_fraction():
    preds = [r"\boxed{1}", "unboxed prose", r"\boxed{2}"]
    assert parse_failure_rate(preds) == pytest.approx(1 / 3)

def test_parse_failure_rate_empty_is_zero():
    assert parse_failure_rate([]) == 0.0


# --- the scorer must work, or say it cannot, off the main thread ------------------------
# FINDING (2026-08-13): math-verify's timeout uses signal.alarm, which exists only on the main
# thread. Off a worker thread `parse` raised, the bare `except` swallowed it, and every input
# scored is_correct=False / parse_failed=True. These tests are the only kind that can see it:
# a test that never leaves the main thread passes against the broken version.

def _in_thread(fn, *args):
    """Run fn(*args) on a worker thread; re-raise anything it raised."""
    out = {}

    def target():
        try:
            out["value"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread below
            out["error"] = exc

    t = threading.Thread(target=target)
    t.start()
    t.join()
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_is_correct_agrees_across_threads():
    assert _in_thread(is_correct, r"\boxed{2}", "2") is True
    assert _in_thread(is_correct, r"\boxed{3}", "2") is False


def test_parse_failed_agrees_across_threads():
    # the dangerous direction: fail-closed True would report a 100% parse-failure rate
    assert _in_thread(parse_failed, r"\boxed{2}") is False
    assert _in_thread(parse_failed, "The answer is 5") is True


def test_threaded_results_match_main_thread_exactly():
    preds = [r"\boxed{1}", "unboxed prose", r"\boxed{2}", r"\boxed{\frac{1}{2}}", ""]
    assert [_in_thread(parse_failed, p) for p in preds] == [parse_failed(p) for p in preds]
    assert ([_in_thread(is_correct, p, "1") for p in preds]
            == [is_correct(p, "1") for p in preds])


def test_scorer_unavailable_is_not_a_verdict():
    """An inability to run must raise, not return a plausible answer."""
    def boom(*_a, **_k):
        raise ValueError("Math verify doesn't support threaded environment due to signal.alarm()")

    with mock.patch("passk.eval.verify.parse", boom):
        with pytest.raises(ScorerUnavailable):
            is_correct(r"\boxed{2}", "2")
        with pytest.raises(ScorerUnavailable):
            parse_failed(r"\boxed{2}")


def test_input_failures_still_fail_closed():
    """Only ENVIRONMENT failures raise; a genuinely broken input keeps the old behaviour."""
    def boom(*_a, **_k):
        raise ValueError("some sympy parsing problem with this expression")

    with mock.patch("passk.eval.verify.parse", boom):
        assert is_correct(r"\boxed{2}", "2") is False
        assert parse_failed(r"\boxed{2}") is True
