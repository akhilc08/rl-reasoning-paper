"""Tests for the format-traces consumption path (passk/eval/trace_stats.py).

The statistic these jobs exist to produce is a parse-failure RATE per arm, and the claim it
adjudicates is directional: base/abel HIGH, the other three LOW. So the tests check both
directions -- that the analysis says HELD on data matching the prediction, and REJECTED on data
that contradicts it. An analysis that can only confirm is not a measurement.

Fixtures use the dump_traces schema (problem_id/model/problem/gold/sample_idx/trace/
answer_correct/parse_failed) and real completion text, so the strict scorer in
passk.eval.verify does the scoring here exactly as it will on the landed parquets.
"""
from pathlib import Path

import pandas as pd
import pytest

from passk.eval.trace_stats import (EXPLAINED_FLOOR, LEN_MIN_TRUNC, MIXED_FLOOR, accounting,
                                    arm_stats, categorize, contrast, decompose, discover,
                                    failure_profile, format_verdict, lenient_correct, load_traces,
                                    mechanism_report, mechanism_verdict, report, rl_delta_check,
                                    run, score_arm, signature_checks, truncation_shaped)

BOXED_RIGHT = "step by step... so \\boxed{{{gold}}}"
BOXED_WRONG = "step by step... so \\boxed{{999}}"
PROSE_RIGHT = "adding them up the answer is {gold}."      # right answer, unreadable to the scorer
PROSE_WRONG = "I would guess it is somewhere around there."
# a derivation that hit max_tokens before reaching an answer: long, unboxed, nothing to score
TRUNCATED = "We continue the derivation and substitute the next term, giving " * 40


def _arm(label, templates, n_problems=8, n=4):
    """One arm: `templates` is the per-sample_idx completion template, cycled to n."""
    rows = []
    for i in range(n_problems):
        gold = str(i + 1)
        for j in range(n):
            trace = templates[j % len(templates)].format(gold=gold)
            rows.append({"problem_id": f"p{i}", "model": label, "problem": f"q{i}", "gold": gold,
                         "sample_idx": j, "trace": trace,
                         # stored flags as dump_traces would have written them
                         # stored flags derived from the text, as dump_traces' scorer would
                         "answer_correct": f"\\boxed{{{gold}}}" in trace,
                         "parse_failed": "\\boxed{" not in trace})
    return pd.DataFrame(rows)


def _write(directory, arm, df):
    p = directory / f"traces_{arm}.parquet"
    df.to_parquet(p, index=False)
    return p


# --- schema and discovery ----------------------------------------------------------------

def test_discover_finds_arms_by_filename(tmp_path):
    _write(tmp_path, "base_abel", _arm("base_abel", [BOXED_RIGHT]))
    _write(tmp_path, "s1_150_boxed", _arm("s1_150_boxed", [BOXED_RIGHT]))
    (tmp_path / "surface_traj_base_abel.parquet").touch()
    assert sorted(discover(tmp_path)) == ["base_abel", "s1_150_boxed"]


def test_load_traces_rejects_a_foreign_schema(tmp_path):
    p = tmp_path / "traces_x.parquet"
    pd.DataFrame([{"problem_id": "p0", "c": 3}]).to_parquet(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_traces(p)


# --- the scorer is re-run, not read back --------------------------------------------------

def test_strict_flag_is_recomputed_from_the_trace_text():
    df = score_arm(_arm("base_abel", [BOXED_RIGHT, PROSE_RIGHT]), lenient=False)
    boxed = df[df["trace"].str.contains("boxed")]
    prose = df[~df["trace"].str.contains("boxed")]
    assert not boxed["strict_parse_failed"].any()
    assert prose["strict_parse_failed"].all()


def test_stale_stored_column_is_counted_not_trusted():
    """If the scorer changed since the dump, the number must not silently change with it."""
    df = _arm("base_abel", [PROSE_RIGHT])
    df["parse_failed"] = False                       # pretend the dump used a laxer scorer
    scored = score_arm(df, lenient=False)
    s = arm_stats(scored, "base_abel", reps=100)
    assert s["parse_failure_rate"] == 1.0            # the real scorer wins
    assert s["stored_flag_disagreements"] == len(df)
    assert "WARNING" in "\n".join(report({"base_abel": scored}, reps=100)[0])


def test_no_disagreement_when_the_stored_flags_are_current():
    scored = score_arm(_arm("base_abel", [BOXED_RIGHT, PROSE_RIGHT]), lenient=False)
    assert arm_stats(scored, "base_abel", reps=100)["stored_flag_disagreements"] == 0


def test_no_recompute_falls_back_to_the_stored_column():
    df = _arm("base_abel", [PROSE_RIGHT])
    df["parse_failed"] = False
    scored = score_arm(df, recompute=False, lenient=False)
    assert not scored["strict_parse_failed"].any()


# --- rates --------------------------------------------------------------------------------

def test_parse_failure_rate_is_the_fraction_of_unreadable_completions():
    scored = score_arm(_arm("base_abel", [BOXED_RIGHT, BOXED_WRONG, PROSE_RIGHT, PROSE_WRONG]),
                       lenient=False)
    s = arm_stats(scored, "base_abel", reps=500)
    assert s["parse_failure_rate"] == pytest.approx(0.5)
    assert s["pf_lo"] <= 0.5 <= s["pf_hi"]
    assert s["traces"] == 32 and s["problems"] == 8


def test_parse_failure_is_not_an_alias_for_scoring_zero():
    """A wrong but boxed answer is readable: it must not inflate the parse-failure rate."""
    scored = score_arm(_arm("s1_150_abel", [BOXED_WRONG]), lenient=False)
    s = arm_stats(scored, "s1_150_abel", reps=100)
    assert s["parse_failure_rate"] == 0.0 and s["accuracy"] == 0.0


# --- contrasts ------------------------------------------------------------------------------

def test_contrast_is_paired_when_the_arms_share_problems():
    a = score_arm(_arm("base_abel", [PROSE_RIGHT]), lenient=False)
    b = score_arm(_arm("base_boxed", [BOXED_RIGHT]), lenient=False)
    c = contrast(a, b, "strict_parse_failed", reps=500)
    assert c["full_overlap"] and c["n_problems"] == 8
    assert c["delta"] == pytest.approx(1.0) and c["significant"]


def test_contrast_reports_when_the_arms_do_not_cover_the_same_problems():
    """Still paired, but only over the overlap -- and the report has to say so."""
    a = score_arm(_arm("base_abel", [PROSE_RIGHT], n_problems=8), lenient=False)
    b = score_arm(_arm("base_boxed", [BOXED_RIGHT], n_problems=5), lenient=False)
    c = contrast(a, b, "strict_parse_failed", reps=200)
    assert c["n_problems"] == 5 and not c["full_overlap"]
    lines, _ = report({"base_abel": a, "base_boxed": b}, reps=200)
    assert "only the 5 shared problems" in "\n".join(lines)


def test_contrast_refuses_disjoint_problem_sets():
    a = score_arm(_arm("base_abel", [PROSE_RIGHT]), lenient=False)
    b = score_arm(_arm("base_boxed", [BOXED_RIGHT]), lenient=False)
    b["problem_id"] = "other_" + b["problem_id"]
    with pytest.raises(ValueError, match="share no problem_id"):
        contrast(a, b, "strict_parse_failed", reps=50)


# --- the verdict, in both directions -----------------------------------------------------

def _predicted_arms():
    """The pattern the campaign predicts: only base_abel fails to state a readable answer."""
    return {"base_abel": score_arm(_arm("base_abel", [PROSE_RIGHT]), lenient=False),
            "base_boxed": score_arm(_arm("base_boxed", [BOXED_RIGHT]), lenient=False),
            "s1_150_abel": score_arm(_arm("s1_150_abel", [BOXED_RIGHT]), lenient=False),
            "s1_150_boxed": score_arm(_arm("s1_150_boxed", [BOXED_RIGHT]), lenient=False)}


def test_verdict_held_on_the_predicted_pattern():
    v = format_verdict(_predicted_arms(), reps=500)
    assert v["verdict"] == "HELD"
    assert set(v["contrasts"]) == {"base_boxed", "s1_150_abel", "s1_150_boxed"}
    assert all(c["delta"] > 0 and c["significant"] for c in v["contrasts"].values())


def test_verdict_rejected_when_base_is_readable_in_both_formats():
    """The result that would force the STATUS.md rewrite must actually be reachable."""
    arms = _predicted_arms()
    arms["base_abel"] = score_arm(_arm("base_abel", [BOXED_RIGHT]), lenient=False)
    v = format_verdict(arms, reps=500)
    assert v["verdict"] == "REJECTED"
    assert all(c["delta"] == pytest.approx(0.0) for c in v["contrasts"].values())


def test_verdict_partial_when_an_rl_arm_is_also_unreadable():
    arms = _predicted_arms()
    arms["s1_150_abel"] = score_arm(_arm("s1_150_abel", [PROSE_RIGHT]), lenient=False)
    v = format_verdict(arms, reps=500)
    assert v["verdict"] == "PARTIAL"
    assert v["contrasts"]["s1_150_abel"]["delta"] == pytest.approx(0.0)
    assert v["contrasts"]["base_boxed"]["significant"]


def test_verdict_incomplete_while_arms_are_still_running():
    arms = _predicted_arms()
    assert format_verdict({"base_boxed": arms["base_boxed"]}, reps=100)["verdict"] == "INCOMPLETE"
    partial = format_verdict({k: arms[k] for k in ("base_abel", "base_boxed")}, reps=200)
    assert partial["verdict"] == "HELD (so far)"
    assert partial["missing_arms"] == ["s1_150_abel", "s1_150_boxed"]


# --- accounting for the +24.21 pp -----------------------------------------------------------

def test_accounting_bounds_and_estimates_the_artifact_share():
    """base/abel states the right answer in prose; base/boxed boxes it. The whole accuracy gain
    is then unreadability, so both the bound and the permissive estimate are ~1."""
    arms = {"base_abel": score_arm(_arm("base_abel", [PROSE_RIGHT])),
            "base_boxed": score_arm(_arm("base_boxed", [BOXED_RIGHT]))}
    a = accounting(arms, reps=500)
    assert a["accuracy_gain_pp"] == pytest.approx(100.0)
    assert a["parse_failure_drop_pp"] == pytest.approx(100.0)
    assert a["upper_bound_share"] == pytest.approx(1.0)
    assert a["lenient_share"] == pytest.approx(1.0)


def test_accounting_separates_a_real_reasoning_gain_from_a_format_artifact():
    """Unreadable AND wrong in the abel arm: the bound still says 1, but the permissive estimate
    says 0 -- the gain is not recovered answers. This is the distinction the campaign needs."""
    arms = {"base_abel": score_arm(_arm("base_abel", [PROSE_WRONG])),
            "base_boxed": score_arm(_arm("base_boxed", [BOXED_RIGHT]))}
    a = accounting(arms, reps=500)
    assert a["upper_bound_share"] == pytest.approx(1.0)
    assert a["lenient_share"] == pytest.approx(0.0)
    assert a["lenient_recoverable_drop_pp"] == pytest.approx(0.0)


def test_report_states_the_conclusion_the_shares_imply():
    """Both readings must be reachable from the printed report, not just from the raw numbers."""
    holds = {"base_abel": score_arm(_arm("base_abel", [PROSE_RIGHT])),
             "base_boxed": score_arm(_arm("base_boxed", [BOXED_RIGHT]))}
    assert "scorer-artifact reading holds" in "\n".join(report(holds, reps=300)[0])

    # unreadable but WRONG in the abel arm: the boxed gain is real reasoning, not lost answers
    fails = {"base_abel": score_arm(_arm("base_abel", [PROSE_WRONG])),
             "base_boxed": score_arm(_arm("base_boxed", [BOXED_RIGHT]))}
    text = "\n".join(report(fails, reps=300)[0])
    assert "must be rewritten" in text and "scorer-artifact reading holds" not in text


def test_report_says_when_the_artifact_is_too_small_to_explain_the_gain():
    """Half the abel arm is boxed-and-right, half is unreadable-and-wrong: the parse-failure
    drop is smaller than the accuracy gain, so the artifact cannot cover it."""
    arms = {"base_abel": score_arm(_arm("base_abel", [BOXED_RIGHT, BOXED_WRONG, BOXED_WRONG,
                                                      PROSE_WRONG])),
            "base_boxed": score_arm(_arm("base_boxed", [BOXED_RIGHT]))}
    a = accounting(arms, reps=300)
    assert a["upper_bound_share"] < 1
    assert "covers at most" in "\n".join(report(arms, reps=300)[0])


def test_accounting_declines_to_divide_when_boxed_is_not_more_accurate():
    arms = {"base_abel": score_arm(_arm("base_abel", [BOXED_RIGHT])),
            "base_boxed": score_arm(_arm("base_boxed", [BOXED_WRONG]))}
    a = accounting(arms, reps=200)
    assert a["accuracy_gain_pp"] < 0 and a["upper_bound_share"] is None
    lines, _ = report(arms, reps=200)
    assert "premise of the" in "\n".join(lines)


def test_accounting_absent_until_both_base_arms_land():
    assert accounting({"base_abel": score_arm(_arm("base_abel", [PROSE_RIGHT]))}, reps=50) is None


def test_failure_profile_separates_a_stated_answer_from_a_token_budget_failure():
    """The distinction the first real arm forced: unreadable because the answer was in prose,
    versus unreadable because generation stopped before any answer existed."""
    stated = score_arm(_arm("base_abel", [PROSE_RIGHT, BOXED_RIGHT]))
    ran_out = score_arm(_arm("s1_150_boxed", [TRUNCATED, BOXED_RIGHT]))

    ps, pr = failure_profile(stated), failure_profile(ran_out)
    assert ps["failures"] == pr["failures"]
    assert ps["lenient_correct_share"] == 1.0 and pr["lenient_correct_share"] == 0.0
    # a stated answer is about as long as a readable completion; a cut-off derivation is not
    assert ps["median_chars"] < 2 * ps["median_chars_readable"]
    assert pr["median_chars"] > 5 * pr["median_chars_readable"]
    assert ps["boxed_attempted"] == 0.0 and pr["boxed_attempted"] == 0.0

    text = "\n".join(report({"base_abel": stated, "s1_150_boxed": ran_out}, reps=200)[0])
    assert "token-budget failure" in text


def test_lenient_flag_only_marks_unreadable_but_right_completions():
    scored = score_arm(_arm("base_abel", [BOXED_RIGHT, PROSE_RIGHT, PROSE_WRONG]))
    assert not scored.loc[scored["trace"].str.contains("boxed"), "lenient_correct"].any()
    assert scored.loc[scored["trace"].str.startswith("adding"), "lenient_correct"].all()
    assert not scored.loc[scored["trace"].str.startswith("I would"), "lenient_correct"].any()


def test_lenient_diagnostic_reads_prose_the_strict_scorer_refuses():
    assert lenient_correct("the answer is 42", "42") and not lenient_correct("the answer is 41", "42")


# --- the pre-registered mechanism decomposition -------------------------------------------
# docs/mechanism-prereg.md. Every branch of the decision rule must be reachable, or the
# pre-registration is decoration: a rule that can only return one answer is not a test.

# A faithful mechanism world needs the whole signature, not just the failure category. Under a
# pure DELIMITER effect the model writes the same solution either way and only the ending
# changes, so failures are the same length as readable completions. Under a pure LENGTH effect
# the abel arm is verbose and truncates while the boxed arm is terse and finishes.
_SOLUTION = "We expand and simplify carefully at some length. " * 6
DELIM_OK = _SOLUTION + "so \\boxed{{{gold}}}"                      # solved, anchored
DELIM_FAIL = _SOLUTION + "the answer is {gold} and that is final."  # same solution, unanchored
TRUNC_FAIL = _SOLUTION * 4 + "and then we"                          # verbose, cut off, no answer
TERSE_OK = "Briefly: so \\boxed{{{gold}}}"                         # short, anchored


def test_truncation_shaped_needs_a_missing_sentence_end():
    assert truncation_shaped("we then compute the next term and")
    assert not truncation_shaped("the answer is 4.")
    assert not truncation_shaped("so \\boxed{4}")
    assert not truncation_shaped("")            # empty is a different failure, not truncation


def test_categories_are_mutually_exclusive_and_sum_to_the_failure_rate():
    df = categorize(score_arm(_arm("base_abel", [BOXED_RIGHT, DELIM_FAIL, TRUNC_FAIL, PROSE_WRONG])))
    assert not (df["cat_R"] & df["cat_T"]).any()
    assert not (df["cat_R"] & df["cat_O"]).any()
    assert not (df["cat_T"] & df["cat_O"]).any()
    total = df[["cat_R", "cat_T", "cat_O"]].sum(axis=1)
    assert (total == df["strict_parse_failed"].astype(int)).all()


def test_recoverable_takes_precedence_over_truncation_shape():
    """Pre-registered precedence: if a permissive scorer can read the right answer, the missing
    delimiter is what cost the point, whatever the completion's shape."""
    both = "the running total is {gold} and then we"          # right answer AND cut off
    df = categorize(score_arm(_arm("base_abel", [both])))
    assert df["cat_R"].all() and not df["cat_T"].any()


def _base_arms(abel_templates, boxed_templates=(BOXED_RIGHT,), n_problems=40):
    return (score_arm(_arm("base_abel", list(abel_templates), n_problems=n_problems)),
            score_arm(_arm("base_boxed", list(boxed_templates), n_problems=n_problems)))


def test_verdict_predominantly_delimiter():
    """abel states right answers in prose; boxed anchors them. Same solution, same length."""
    a, b = _base_arms([DELIM_FAIL, DELIM_OK], [DELIM_OK])
    dec = decompose(a, b, reps=300)
    sig = signature_checks(a, b)
    v = mechanism_verdict(dec, sig)
    assert v["verdict"] == "PREDOMINANTLY DELIMITER", (v, dec["D"], dec["L"])
    assert dec["D"] > dec["L"] and dec["dl_excludes_zero"]


def test_verdict_predominantly_length():
    """abel rambles to the cap; boxed is terse and finishes. Pure length."""
    a, b = _base_arms([TRUNC_FAIL, DELIM_OK], [TERSE_OK])
    dec = decompose(a, b, reps=300)
    sig = signature_checks(a, b)
    v = mechanism_verdict(dec, sig)
    assert v["verdict"] == "PREDOMINANTLY LENGTH", (v, dec["D"], dec["L"])
    assert sig["length_all_pass"] and sig["truncation_share_of_failures"] >= LEN_MIN_TRUNC


def test_verdict_mixed_when_both_are_present():
    a, b = _base_arms([DELIM_FAIL, TRUNC_FAIL, DELIM_OK, DELIM_OK], [DELIM_OK])
    dec = decompose(a, b, reps=300)
    v = mechanism_verdict(dec, signature_checks(a, b))
    assert v["verdict"] == "MIXED"
    assert dec["D"] >= MIXED_FLOOR and dec["L"] >= MIXED_FLOOR


def test_verdict_unexplained_when_neither_mechanism_covers_the_gain():
    """abel fails by stating a WRONG answer, completely: category O, neither mechanism."""
    a, b = _base_arms([PROSE_WRONG, DELIM_OK], [DELIM_OK])
    dec = decompose(a, b, reps=300)
    v = mechanism_verdict(dec, signature_checks(a, b))
    assert v["verdict"] == "UNEXPLAINED" and dec["D"] + dec["L"] < EXPLAINED_FLOOR


def test_verdict_premise_failed_when_boxed_is_not_better():
    a, b = _base_arms([DELIM_OK], [BOXED_WRONG])
    dec = decompose(a, b, reps=200)
    assert not dec["premise_holds"]
    assert mechanism_verdict(dec, signature_checks(a, b))["verdict"] == "PREMISE FAILED"


def test_dominance_is_downgraded_when_the_signature_checks_disagree():
    """A share past the threshold is not enough if the corroborating pattern is absent."""
    a, b = _base_arms([DELIM_FAIL, DELIM_OK], [DELIM_OK])
    dec = decompose(a, b, reps=300)
    sig = signature_checks(a, b)
    sig["delimiter_all_pass"] = False
    sig["delimiter"] = {**sig["delimiter"], "length_ratio": False}
    v = mechanism_verdict(dec, sig)
    assert v["verdict"] == "AMBIGUOUS" and "length_ratio" in v["why"]


def test_falsification_is_reachable_for_each_mechanism():
    a_len, b = _base_arms([TRUNC_FAIL, DELIM_OK], [TERSE_OK])
    assert signature_checks(a_len, b)["delimiter_falsified"]      # no answers to un-hide
    a_del, b_del = _base_arms([DELIM_FAIL, DELIM_OK], [DELIM_OK])
    assert signature_checks(a_del, b_del)["length_falsified"]     # nothing truncation-shaped


def test_rl_delta_check_fails_when_the_rl_arms_move_too(tmp_path):
    arms = {"s1_150_abel": score_arm(_arm("s1_150_abel", [BOXED_WRONG])),
            "s1_150_boxed": score_arm(_arm("s1_150_boxed", [BOXED_RIGHT]))}
    bad = rl_delta_check(arms, base_gain_pp=10.0, reps=200)
    assert not bad["passes"] and bad["rl_gain_pp"] > bad["limit_pp"]
    # ...and passes when the RL arms barely move relative to a large base gain
    arms["s1_150_abel"] = score_arm(_arm("s1_150_abel", [BOXED_RIGHT]))
    assert rl_delta_check(arms, base_gain_pp=100.0, reps=200)["passes"]


def test_mechanism_report_is_incomplete_without_both_base_arms():
    lines, res = mechanism_report({"base_abel": score_arm(_arm("base_abel", [DELIM_FAIL]))},
                                  reps=100)
    assert res["verdict"] == "INCOMPLETE" and res["missing"] == ["base_boxed"]
    assert "no partial verdict is computed" in "\n".join(lines)


def test_mechanism_report_runs_end_to_end_and_names_its_prereg():
    a, b = _base_arms([DELIM_FAIL, DELIM_OK], [DELIM_OK])
    lines, res = mechanism_report({"base_abel": a, "base_boxed": b}, reps=200)
    text = "\n".join(lines)
    assert "docs/mechanism-prereg.md" in text
    assert "VERDICT: PREDOMINANTLY DELIMITER" in text
    assert "rl_delta_check: not run" in text
    assert res["D"] > 0 and "signatures" in res


# --- end to end --------------------------------------------------------------------------

def test_run_on_a_partial_batch_names_the_missing_arms(tmp_path):
    _write(tmp_path, "base_abel", _arm("base_abel", [PROSE_RIGHT]))
    _write(tmp_path, "base_boxed", _arm("base_boxed", [BOXED_RIGHT]))
    lines, table, arms = run(tmp_path, reps=200)
    text = "\n".join(lines)
    assert "arms not landed: ['s1_150_abel', 's1_150_boxed']" in text
    assert "prediction (base_abel HIGH, others LOW): HELD (so far)" in text
    assert list(table["arm"]) == ["base_abel", "base_boxed"]
    assert set(arms) == {"base_abel", "base_boxed"}


def test_reads_a_parquet_written_by_the_real_producer(tmp_path):
    """Producer-consumer contract: the analysis must consume dump_traces' own records.

    build_trace_records + to_parquet is exactly what dump_traces.run does around the vLLM
    sampler, so this fails the day the dumped schema drifts -- which is the only way the
    landed parquets could stop being readable."""
    from passk.eval.dump_traces import build_trace_records

    problems = [{"id": "p1", "problem": "1+1?", "answer": "2"},
                {"id": "p2", "problem": "2+2?", "answer": "4"}]

    def sample_fn(prompts, n):
        return [[f"the answer is {2 if '1+1' in pr else 4}."] * n for pr in prompts]

    p = tmp_path / "traces_base_abel.parquet"
    pd.DataFrame(build_trace_records(problems, sample_fn, "base_abel", n=4)).to_parquet(p, index=False)
    lines, table, arms = run(tmp_path, reps=100)
    assert table.loc[0, "parse_failure_rate"] == 1.0          # prose answers, unreadable
    assert table.loc[0, "accuracy"] == 0.0                    # strict scorer cannot score them
    assert table.loc[0, "stored_flag_disagreements"] == 0     # producer and consumer agree
    assert arms["base_abel"]["lenient_correct"].all()         # ...but the answers were right


def test_run_on_an_empty_directory_says_nothing_landed(tmp_path):
    lines, table, arms = run(tmp_path, reps=50)
    assert "nothing has landed yet." in "\n".join(lines) and table.empty and not arms


def test_run_writes_the_csv(tmp_path):
    _write(tmp_path, "base_abel", _arm("base_abel", [PROSE_RIGHT]))
    csv = tmp_path / "out" / "stats.csv"
    run(tmp_path, reps=100, out_csv=csv)
    back = pd.read_csv(csv)
    assert back.loc[0, "arm"] == "base_abel" and back.loc[0, "parse_failure_rate"] == 1.0


def test_prereg_document_and_code_agree_on_every_threshold():
    """The pre-registration is only binding if the constants match the document it is written in."""
    import re

    import passk.eval.trace_stats as ts

    doc = (Path(__file__).resolve().parents[1] / "docs" / "mechanism-prereg.md").read_text()
    for name in ("DOMINANCE_SHARE", "DOMINANCE_RATIO", "MIXED_FLOOR", "EXPLAINED_FLOOR",
                 "DL_MC_MARGIN", "MECHANISM_REPS", "MECHANISM_SEED"):
        # compare numerically: the document writes 0.60 where Python reprs 0.6
        found = {float(m) for m in re.findall(rf"`{name} = ([0-9.]+)`", doc)}
        assert found, f"{name} is not stated in the pre-registration"
        assert found == {float(getattr(ts, name))}, (name, found, getattr(ts, name))


def test_dl_gate_requires_clearing_zero_by_more_than_monte_carlo_noise():
    """An interval that merely excludes zero is not enough: it must clear DL_MC_MARGIN."""
    import passk.eval.trace_stats as ts

    inside = {"premise_holds": True, "D": 0.9, "L": 0.0, "dl_lo": ts.DL_MC_MARGIN / 2,
              "dl_hi": 0.9, "dl_excludes_zero": False}
    sig = {"delimiter_all_pass": True, "length_all_pass": True, "delimiter": {}, "length": {}}
    assert mechanism_verdict(inside, sig)["verdict"] == "AMBIGUOUS"
    assert "interval covers 0" in mechanism_verdict(inside, sig)["why"]


def test_multi_boxed_detects_what_turn_markers_cannot():
    """The hazard is a second \\boxed{} -- math-verify takes the last one.

    It must NOT be detected via <|im_start|>/<|im_end|>: vLLM strips special tokens before the
    text is stored, so a marker search reports 0.0% whatever the model did. An earlier version
    of this diagnostic did exactly that and reported a number that could not have been non-zero.
    """
    two = "first \\boxed{1} then more reasoning and finally \\boxed{2}"
    one = "reasoning then \\boxed{1}"
    rows = [{"problem_id": f"p{i}", "model": "a", "problem": "q", "gold": "1", "sample_idx": j,
             "trace": t, "answer_correct": True, "parse_failed": False}
            for i in range(5) for j, t in enumerate((two, one))]
    p = failure_profile(score_arm(pd.DataFrame(rows)))
    assert p["multi_boxed_share"] == 0.5
    assert "spillover_share" not in p        # the detector that could not fire is gone


def test_mechanism_report_shows_tir_beside_the_length_statistics():
    """The median length is driven by the tool-integrated subpopulation; a reader must not have
    to discover that separately."""
    a, b = _base_arms([DELIM_FAIL, DELIM_OK], [DELIM_OK])
    text = "\n".join(mechanism_report({"base_abel": a, "base_boxed": b}, reps=200)[0])
    assert "len-ratio=" in text and "length context: tool-integrated traces" in text
    assert "they drive the median" in text


def test_structural_diagnostics_are_reported():
    # built directly rather than through _arm: these traces carry literal braces
    tir = "```python\nprint(1)\n```\n```output\n1\n```\nso \\boxed{1}"
    spill = "the answer is unclear<|im_start|>assistant\nso \\boxed{1}"
    rows = [{"problem_id": f"p{i}", "model": "base_abel", "problem": "q", "gold": "1",
             "sample_idx": j, "trace": t, "answer_correct": True, "parse_failed": False}
            for i in range(6) for j, t in enumerate((tir, spill))]
    df = score_arm(pd.DataFrame(rows))
    p = failure_profile(df)
    assert p["tir_share"] == 0.5 and p["multi_boxed_share"] == 0.0
    assert "2+ boxed" in "\n".join(report({"base_abel": df}, reps=100)[0])
