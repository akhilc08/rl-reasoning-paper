import json

import pytest

from passk.data.fetch_omnimath import (ABEL, BOXED_INSTRUCTION, build_records, fetch,
                                       is_clean_answer, render)

ROWS = [
    {"problem": "Compute $1+1$.", "answer": "2", "difficulty": 4.0, "source": "hmmt"},
    {"problem": "Find all $n$ with property P.", "answer": "all even n", "difficulty": 5.0,
     "source": "imo_shortlist"},          # prose answer -> dropped
    {"problem": "Evaluate the sum.", "answer": "\\frac{1}{2}", "difficulty": 9.0, "source": "putnam"},
    {"problem": "An easy one.", "answer": "7", "difficulty": 1.0, "source": "amc"},
]


def test_is_clean_answer_keeps_closed_form_and_drops_prose():
    assert is_clean_answer("2")
    assert is_clean_answer("\\frac{1}{2}")
    assert not is_clean_answer("all even n")
    assert not is_clean_answer("")
    assert not is_clean_answer("x" * 100)
    assert not is_clean_answer("line1\nline2")
    assert not is_clean_answer("\\text{infinitely many}")


def test_render_formats():
    assert render("P", "abel") == ABEL.format(problem="P")
    assert render("P", "boxed") == f"P\n\n{BOXED_INSTRUCTION}"
    assert render("P", "bare") == "P"
    with pytest.raises(ValueError):
        render("P", "nonsense")


def test_build_records_filters_answers_and_bands():
    recs, stats = build_records(ROWS, bands={4, 5, 9}, prompt="bare")
    assert [r["answer"] for r in recs] == ["2", "\\frac{1}{2}"]
    assert stats["dropped_answer"] == 1        # the prose answer
    assert stats["dropped_out_of_band"] == 1   # the difficulty-1 problem
    assert stats["kept"] == 2


def test_build_records_ids_encode_the_band():
    recs, _ = build_records(ROWS, bands={4}, prompt="bare")
    assert recs[0]["id"].startswith("omni-d4-")


def test_build_records_applies_the_prompt_format():
    recs, _ = build_records(ROWS, bands={4}, prompt="abel")
    assert recs[0]["problem"] == ABEL.format(problem="Compute $1+1$.")


def test_build_records_drops_exact_training_duplicates():
    train = [{"problem": "Compute $1+1$."}]
    recs, stats = build_records(ROWS, train_problems=train, bands={4}, prompt="bare")
    assert stats["dropped_contaminated"] == 1
    assert recs == []


def test_build_records_keeps_unrelated_problems_when_decontaminating():
    train = [{"problem": "Something entirely different about triangles and circles."}]
    recs, stats = build_records(ROWS, train_problems=train, bands={4}, prompt="bare")
    assert stats["dropped_contaminated"] == 0
    assert len(recs) == 1


def test_fetch_writes_jsonl_and_provenance(tmp_path):
    out = tmp_path / "omni.jsonl"
    rev = tmp_path / "REVISIONS.json"
    meta = fetch(out, rev, bands={4, 9}, prompt="boxed", load_rows=lambda: ROWS)

    lines = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert len(lines) == 2 == meta["n"]
    assert all(set(r) == {"id", "problem", "answer"} for r in lines)
    assert lines[0]["problem"].endswith(BOXED_INSTRUCTION)

    saved = json.loads(rev.read_text())["omnimath_boxed"]
    assert saved["n"] == 2 and saved["prompt"] == "boxed" and saved["bands"] == [4, 9]
    assert len(saved["sha256_16"]) == 16


def test_fetch_merges_into_existing_revisions(tmp_path):
    rev = tmp_path / "REVISIONS.json"
    rev.write_text(json.dumps({"imo_answerbench": {"n": 400}}) + "\n")
    fetch(tmp_path / "o.jsonl", rev, bands={4}, prompt="bare", load_rows=lambda: ROWS)
    saved = json.loads(rev.read_text())
    assert "imo_answerbench" in saved and "omnimath_bare" in saved


def test_fetch_raises_when_everything_is_filtered_out(tmp_path):
    with pytest.raises(ValueError):
        fetch(tmp_path / "o.jsonl", tmp_path / "r.json", bands={99}, load_rows=lambda: ROWS)
