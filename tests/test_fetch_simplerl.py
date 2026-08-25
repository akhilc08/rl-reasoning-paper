"""Tests for the SimpleRL training-pool downloader's schema gate (fetch_simplerl.py).

The validator is the guard that a wrong revision/variant or a poisoned gold can't slip into
a training run. These run offline at $0 on a tiny fixture (no network / no 8523-row download).
"""
import pandas as pd
import pytest

from passk.data.fetch_simplerl import REQUIRED_COLS, drop_empty_gold, validate_schema


def _df(golds):
    # minimal verl-format rows; one reward_model per gold string.
    n = len(golds)
    return pd.DataFrame({
        "data_source": ["simplelr_qwen"] * n,
        "prompt": [[{"role": "user", "content": "q"}]] * n,
        "ability": ["math"] * n,
        "reward_model": [{"style": "rule", "ground_truth": g} for g in golds],
        "extra_info": [{"index": i} for i in range(n)],
    })


def test_good_frame_passes():
    validate_schema(_df(["42", "7"]), expected_rows=2)  # must not raise


def test_missing_verl_column_raises():
    df = _df(["42", "7"]).drop(columns=["reward_model"])
    with pytest.raises(ValueError, match="missing verl columns"):
        validate_schema(df, expected_rows=2)


def test_wrong_row_count_raises():
    # a wrong count means we pulled the wrong revision/variant -- fail loud, don't train on it.
    with pytest.raises(ValueError, match="expected 5 rows"):
        validate_schema(_df(["42", "7"]), expected_rows=5)


def test_drop_empty_gold_removes_and_counts():
    # a blank ground_truth trains against always-0 reward (no gradient); it must be dropped
    # and counted, not silently kept (SimpleRL ships 2 such rows upstream).
    clean, dropped = drop_empty_gold(_df(["42", "  ", "7"]))
    assert dropped == 1
    assert len(clean) == 2
    assert [str(rm["ground_truth"]) for rm in clean["reward_model"]] == ["42", "7"]


def test_drop_empty_gold_noop_when_all_present():
    clean, dropped = drop_empty_gold(_df(["1", "2", "3"]))
    assert dropped == 0 and len(clean) == 3


def test_required_cols_are_the_verl_contract():
    # guard against someone trimming the contract: prompt + gold + data_source are load-bearing.
    for c in ("data_source", "prompt", "reward_model"):
        assert c in REQUIRED_COLS
