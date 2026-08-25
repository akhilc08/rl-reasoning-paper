import numpy as np
import pandas as pd
import pytest

from passk.eval.guessing_audit import (breakeven_phi, classify_tir, cover_tau_table,
                                       discordant_problems, extract_tir, outputs_agree,
                                       subprocess_runner, thin_counts, thinned_delta, tir_audit,
                                       wilson_ci)


def _tir(code, claimed):
    return (f"Reasoning first.\n```python\n{code}\n```\n```output\n{claimed}\n```\n"
            f"So the answer is \\boxed{{{claimed}}}.")


def _runner(table):
    """A fake code runner: maps code -> (status, stdout). No subprocess, no execution."""
    return lambda code: table[code.strip()]


# --- Cover@tau: does the comparison survive dropping the lucky-single-sample regime? ---------

def test_cover_tau_ignores_a_single_lucky_sample():
    """One success in 100 is coverage at tau=1/n and nothing at all at tau=0.05."""
    base = np.array([1, 1, 1, 60])
    rl = np.array([0, 0, 0, 60])
    rows = {t: r for t, *r in cover_tau_table(base, rl, n=100, taus=(0.01, 0.05))}
    assert rows[0.01][0] == pytest.approx(1.0)     # base covers all four
    assert rows[0.01][1] == pytest.approx(0.25)    # RL covers one
    assert rows[0.05][0] == pytest.approx(0.25)    # the three lucky ones stop counting
    assert rows[0.05][1] == pytest.approx(0.25)    # and the comparison becomes a tie


def test_cover_tau_reports_the_exact_conditional_test():
    base = np.array([80] * 10 + [80] * 6)
    rl = np.array([80] * 10 + [0] * 6)
    (_, _, _, delta, b_only, r_only, p), = cover_tau_table(base, rl, n=100, taus=(0.5,))
    assert (b_only, r_only) == (6, 0)
    assert delta < 0 and p < 0.05


def test_cover_tau_requires_paired_input():
    with pytest.raises(ValueError):
        cover_tau_table(np.array([1, 2]), np.array([1]), n=10)


def test_discordant_problems_exhibits_the_counts_the_edge_rests_on():
    base = np.array([2, 0, 500, 1])
    rl = np.array([0, 7, 500, 0])
    out = discordant_problems(base, rl, ["a", "b", "c", "d"], n=1024)
    assert out["base_only"] == [("d", 1), ("a", 2)]
    assert out["rl_only"] == [("b", 7)]
    assert out["base_only_completions"] == 3     # the whole edge is three completions
    assert out["rl_only_completions"] == 7


# --- the false-positive sensitivity model -----------------------------------------------------

def test_thin_counts_only_touches_the_fringe_when_asked():
    rng = np.random.default_rng(0)
    c = np.array([1, 2, 900])
    out = thin_counts(c, phi=1.0, n=1024, rng=rng, fringe_tau=0.05)
    assert out.tolist() == [0, 0, 900]           # fringe wiped, the abundant problem untouched


def test_thin_counts_uniform_removes_everything_at_phi_one():
    rng = np.random.default_rng(0)
    assert thin_counts(np.array([5, 900]), 1.0, 1024, rng).tolist() == [0, 0]


def test_thin_counts_rejects_a_bad_rate():
    with pytest.raises(ValueError):
        thin_counts(np.array([1]), 1.5, 10, np.random.default_rng(0))


def test_thinning_the_base_can_only_help_the_rl_arm():
    base = np.array([3] * 50 + [100] * 50)
    rl = np.array([0] * 50 + [100] * 50)
    ks = [8]
    before = thinned_delta(base, rl, 128, ks, 0.0, 0.0, reps=10)[8][0]
    after = thinned_delta(base, rl, 128, ks, 0.5, 0.0, reps=10)[8][0]
    assert after > before


def test_breakeven_phi_finds_the_rate_that_flips_a_conclusion():
    # the base leads only through 40 fringe problems solved 4/128 of the time
    base = np.array([4] * 40 + [100] * 60)
    rl = np.array([0] * 40 + [100] * 60)
    phi = breakeven_phi(base, rl, n=128, k=32, reps=10)
    assert phi is not None and 0.0 < phi < 1.0


def test_breakeven_phi_is_none_when_the_rl_arm_already_leads():
    base = np.array([10] * 20)
    rl = np.array([60] * 20)
    assert breakeven_phi(base, rl, n=128, k=8, reps=5) is None


# --- the executable detector -------------------------------------------------------------------

def test_extract_tir_returns_none_for_prose_only_traces():
    assert extract_tir("Just reasoning, then \\boxed{7}.") is None


def test_extract_tir_returns_none_for_multi_block_traces():
    two = _tir("print(1)", "1") + _tir("print(2)", "2")
    assert extract_tir(two) is None


def test_extract_tir_pulls_the_code_and_the_claimed_output():
    code, claimed = extract_tir(_tir("print(6*7)", "42"))
    assert code.strip() == "print(6*7)" and claimed == "42"


@pytest.mark.parametrize("claimed,actual,agree", [
    ("42", "42\n", True),
    ("3.0000000000000004", "2.9999999999999996", True),     # printing noise, not disagreement
    ("{0.5, 1.0, -0.5}", "{-0.5, 0.5, 1.0}", True),         # set iteration order
    ("72", "108", False),
    ("([1, 7], 2)", "([1, 3], 2)", False),
    ("-polygamma(0, 2) + pi**2/6", "-zeta(3) + pi**2/6", False),
])
def test_outputs_agree_separates_cosmetics_from_contradictions(claimed, actual, agree):
    assert outputs_agree(claimed, actual) is agree


def test_classify_tir_labels_the_three_outcomes():
    runner = _runner({"print(6*7)": ("ok", "42"),
                      "print(6*8)": ("ok", "48"),
                      "boom": ("error", "")})
    assert classify_tir(_tir("print(6*7)", "42"), runner) == "consistent"
    assert classify_tir(_tir("print(6*8)", "42"), runner) == "fabricated"
    assert classify_tir(_tir("boom", "42"), runner) == "unrunnable"
    assert classify_tir("no code here \\boxed{42}", runner) == "not_tir"


def test_tir_audit_rates_are_over_checkable_traces_only():
    runner = _runner({"print(6*7)": ("ok", "42"), "print(6*8)": ("ok", "48"),
                      "boom": ("error", "")})
    df = pd.DataFrame([
        {"trace": _tir("print(6*7)", "42"), "answer_correct": True},   # consistent
        {"trace": _tir("print(6*8)", "42"), "answer_correct": True},   # fabricated
        {"trace": _tir("boom", "42"), "answer_correct": True},         # unrunnable
        {"trace": "prose \\boxed{42}", "answer_correct": True},        # not checkable
        {"trace": _tir("print(6*8)", "42"), "answer_correct": False},  # excluded: not scored right
    ])
    out = tir_audit(df, runner)
    assert out["n_traces"] == 4
    assert (out["consistent"], out["fabricated"], out["unrunnable"], out["not_tir"]) == (1, 1, 1, 1)
    assert out["checkable"] == 2
    assert out["fabricated_rate"] == pytest.approx(0.5)


def test_classify_tir_splits_fabrication_by_whether_the_program_backs_the_answer():
    """Inventing an output is only a false positive if the real output misses the gold answer."""
    runner = _runner({"print(6*7)": ("ok", "42"), "print(6*8)": ("ok", "48")})
    eq = lambda pred, gold: gold in pred
    # claimed 41, program really prints 42, gold is 42 -> mis-transcribed but mathematically fine
    assert classify_tir(_tir("print(6*7)", "41"), runner, gold="42",
                        is_correct_fn=eq) == "fabricated_program_agrees"
    # claimed 42 (== gold, so the scorer accepted it) but the program prints 48
    assert classify_tir(_tir("print(6*8)", "42"), runner, gold="42",
                        is_correct_fn=eq) == "fabricated_answer_bearing"


def test_classify_tir_does_not_fire_when_the_program_never_prints_the_answer():
    """The `Evelyn` artifact: gold is a label the program has no way of printing.

    Both the claimed and the real output are lists of speeds. The answer comes from a prose step
    that reads the list, so the executable check cannot speak to it either way -- and without this
    gate the trace would be scored as a demonstrated guess.
    """
    runner = _runner({"print(speeds)": ("ok", "[3.6, 0.88, 1.22]")})
    trace = _tir("print(speeds)", "[3.6, 0.88, 1.21]")
    eq = lambda pred, gold: gold in pred
    assert classify_tir(trace, runner, gold="\\text{Evelyn}",
                        is_correct_fn=eq) == "fabricated_not_answer_bearing"


def test_tir_audit_answer_bearing_rate_is_the_false_positive_lower_bound():
    runner = _runner({"print(6*7)": ("ok", "42"), "print(6*8)": ("ok", "48"),
                      "print(speeds)": ("ok", "[3.6, 0.88]")})
    eq = lambda pred, gold: gold in pred
    df = pd.DataFrame([
        {"trace": _tir("print(6*7)", "42"), "gold": "42", "answer_correct": True},
        {"trace": _tir("print(6*8)", "42"), "gold": "42", "answer_correct": True},
        {"trace": _tir("print(speeds)", "[3.6, 0.9]"), "gold": "Evelyn", "answer_correct": True},
    ])
    out = tir_audit(df, runner, use_gold=True, is_correct_fn=eq)
    assert out["fabricated_answer_bearing"] == 1
    assert out["fabricated_not_answer_bearing"] == 1      # excluded from the numerator
    assert out["answer_bearing_rate"] == pytest.approx(1 / 3)
    assert np.isnan(tir_audit(df, runner)["answer_bearing_rate"])   # undefined without gold


def test_subprocess_runner_executes_and_reports_failure():
    """The one test that really runs code -- arithmetic and a deliberate error."""
    run = subprocess_runner(timeout=20)
    status, out = run("print(6*7)")
    assert (status, out.strip()) == ("ok", "42")
    status, _ = run("raise SystemExit(3)")
    assert status == "error"


# --- the labelled-sample interval ----------------------------------------------------------------

def test_wilson_ci_stays_inside_the_unit_interval_at_zero_successes():
    lo, hi = wilson_ci(0, 40)
    assert lo == 0.0 and 0.0 < hi < 0.15


def test_wilson_ci_brackets_the_point_estimate():
    lo, hi = wilson_ci(5, 50)
    assert lo < 0.1 < hi


def test_wilson_ci_rejects_impossible_input():
    with pytest.raises(ValueError):
        wilson_ci(5, 0)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)


def test_output_supports_accepts_the_answer_inside_a_debug_line():
    """A program that prints `(120.0, 120, True)` did establish 120; do not call that a guess."""
    from passk.eval.guessing_audit import output_supports
    eq = lambda pred, gold: pred.strip("\\boxed{}") == gold
    assert output_supports("(120.0, 120, True)", "120", eq) is True
    assert output_supports("(114.0, 118, False)", "120", eq) is False
    assert output_supports("   ", "120", eq) is False


def test_prose_states_answer_distinguishes_confirmatory_code_from_load_bearing_code():
    """A buggy confirmatory script is not a lucky guess; a buggy load-bearing one may be."""
    from passk.eval.guessing_audit import prose_states_answer
    confirmatory = "The count is 9 x 7 = 63.\n```python\nprint(9*8)\n```\n```output\n63\n```"
    load_bearing = "Let's compute this with Python.\n```python\nprint(9*8)\n```\n```output\n63\n```"
    assert prose_states_answer(confirmatory, "63") is True
    assert prose_states_answer(load_bearing, "63") is False
    # latex golds are compared with backslashes ignored, since prose spells them either way
    assert prose_states_answer("so the probability is \\frac{1}{3}.\n```python\n", "\\frac{1}{3}")
