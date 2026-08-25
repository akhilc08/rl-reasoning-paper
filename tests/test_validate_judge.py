import pandas as pd
import pytest
from passk.judge.client import Verdict
from passk.eval.validate_judge import (
    stratified_sample, judge_metrics, g2_verdict, emit_label_tasks, load_labels,
)

def _verdict(b):
    return Verdict(reasoning_correct=b, votes=[b, b, b], model="mock", prompt_version="v1")

def test_stratified_sample_caps_per_stratum():
    df = pd.DataFrame({
        "model": ["base"] * 6 + ["rl"] * 6,
        "correct": [True, True, True, False, False, False] * 2,
        "x": range(12),
    })
    out = stratified_sample(df, strata_cols=["model", "correct"], n_per_stratum=2, seed=0)
    # 2 models x 2 correctness strata x up to 2 each = 8
    assert len(out) == 8

def test_judge_metrics_sensitivity_specificity():
    # humans:  T  T  F  F   ; judge: T  F  F  F
    labels = [True, True, False, False]
    calls = [_verdict(True), _verdict(False), _verdict(False), _verdict(False)]
    m = judge_metrics(labels, calls)
    assert m["sensitivity"] == pytest.approx(0.5)   # 1 of 2 positives caught
    assert m["specificity"] == pytest.approx(1.0)   # 2 of 2 negatives correct
    assert m["vote_agreement"] == pytest.approx(1.0)  # unanimous votes within each verdict
    assert m["n"] == 4

def test_g2_verdict_threshold():
    assert g2_verdict({"sensitivity": 0.9, "specificity": 0.86}) is True
    assert g2_verdict({"sensitivity": 0.84, "specificity": 0.99}) is False

def test_label_roundtrip(tmp_path):
    sample = pd.DataFrame([{"problem_id": "p1", "problem": "q", "gold": "4", "trace": "t"}])
    path = tmp_path / "labels.jsonl"
    emit_label_tasks(sample, str(path))
    # simulate a human appending labels then re-reading (here we just re-read what we wrote)
    loaded = load_labels(str(path))
    assert list(loaded["problem_id"]) == ["p1"]
