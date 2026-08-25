from passk.eval.dump_traces import build_trace_records

PROBLEMS = [
    {"id": "p1", "problem": "1+1?", "answer": "2"},
    {"id": "p2", "problem": "2+2?", "answer": "4"},
]


def _fake_sample_fn(prompts, n):
    # Per problem: a correct-answer trace, a wrong-answer trace, then padding, so each problem
    # has exactly one strict-correct completion regardless of n>=2.
    out = []
    for pr in prompts:
        gold = "2" if "1+1" in pr else "4"
        comps = [f"reasoning... so \\boxed{{{gold}}}", "reasoning... so \\boxed{0}"]
        comps += ["\\boxed{0}"] * (n - len(comps))
        out.append(comps[:n])
    return out


def test_one_record_per_completion():
    recs = build_trace_records(PROBLEMS, _fake_sample_fn, "c0_s1", n=4)
    assert len(recs) == len(PROBLEMS) * 4


def test_record_carries_trace_text_and_provenance():
    recs = build_trace_records(PROBLEMS, _fake_sample_fn, "c0_s1", n=2)
    r = recs[0]
    # The text itself must survive -- that's the whole point vs the (n,c) eval.
    assert "\\boxed" in r["trace"]
    assert r["model"] == "c0_s1"
    assert r["problem_id"] == "p1"
    assert r["gold"] == "2"
    assert r["sample_idx"] == 0


def test_answer_correct_flag_matches_strict_scorer():
    # G2 fishes for lucky-guess negatives, so the strict answer-correct flag must be right:
    # exactly the one correct-answer completion per problem is flagged True.
    recs = build_trace_records(PROBLEMS, _fake_sample_fn, "c0_s1", n=4)
    per_problem_correct = {}
    for r in recs:
        per_problem_correct.setdefault(r["problem_id"], 0)
        per_problem_correct[r["problem_id"]] += int(r["answer_correct"])
    assert per_problem_correct == {"p1": 1, "p2": 1}


def _unboxed_sample_fn(prompts, n):
    """Correct reasoning, correct final answer, stated in prose with no \\boxed{} anchor --
    i.e. exactly what the base model is hypothesized to do without a boxing instruction."""
    out = []
    for pr in prompts:
        gold = "2" if "1+1" in pr else "4"
        out.append([f"adding them gives {gold}, so the answer is {gold}."] * n)
    return out


def test_parse_failed_separates_unreadable_from_wrong():
    """The prompt-format claim rests on this distinction: a right-but-unboxed answer must score
    answer_correct=False AND parse_failed=True, so it can be told apart from a wrong answer."""
    recs = build_trace_records(PROBLEMS, _unboxed_sample_fn, "base", n=2)
    assert all(r["parse_failed"] for r in recs)
    assert not any(r["answer_correct"] for r in recs)


def test_parse_failed_false_for_boxed_traces():
    """A boxed answer is readable whether or not it is right -- parse_failed must not just be
    an alias for 'scored zero'."""
    recs = build_trace_records(PROBLEMS, _fake_sample_fn, "c0_s1", n=4)
    assert not any(r["parse_failed"] for r in recs)
    wrong_but_readable = [r for r in recs if not r["answer_correct"]]
    assert wrong_but_readable and not any(r["parse_failed"] for r in wrong_but_readable)
