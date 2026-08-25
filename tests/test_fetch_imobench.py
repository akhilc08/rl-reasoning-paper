"""Tests for the IMO-AnswerBench downloader and JSONL conversion."""

import json

import pytest

from passk.data.fetch_imobench import fetch, records_from_csv


def test_records_keep_official_id_problem_and_short_answer():
    csv_text = (
        "Problem ID,Problem,Short Answer,Category\n"
        "imo-1,What is 2+2?,4,Algebra\n"
    )

    assert records_from_csv(csv_text) == [
        {"id": "imo-1", "problem": "What is 2+2?", "answer": "4"}
    ]


def test_records_reject_blank_short_answer():
    with pytest.raises(ValueError, match="blank Short Answer"):
        records_from_csv(
            "Problem ID,Problem,Short Answer\n"
            "imo-1,What is 2+2?,\n"
        )


def test_fetch_writes_jsonl_and_merges_provenance(tmp_path):
    def download(_url):
        return b"Problem ID,Problem,Short Answer\nimo-1,What is 2+2?,4\n"

    revisions = tmp_path / "REVISIONS.json"
    revisions.write_text(json.dumps({"existing": {"n": 1}}))
    out = tmp_path / "imo_answerbench.jsonl"

    metadata = fetch(out, revisions, download=download)

    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"id": "imo-1", "problem": "What is 2+2?", "answer": "4"}
    ]
    saved = json.loads(revisions.read_text())
    assert saved["existing"] == {"n": 1}
    assert saved["imo_answerbench"] == metadata
    assert metadata["n"] == 1
    assert metadata["revision"] == "96fa6c4cc3a9bb7450ee7b6773b659d3a030dace"
    assert len(metadata["sha256_16"]) == 16
