# tests/test_splits.py
import pandas as pd
from passk.eval.splits import split_ids, tag_split

def test_split_is_deterministic():
    ids = [f"math-{i}" for i in range(100)]
    assert split_ids(ids, calib_frac=0.2, seed=0) == split_ids(ids, calib_frac=0.2, seed=0)

def test_split_is_disjoint_and_covers_all():
    ids = [f"math-{i}" for i in range(100)]
    cal, ev = split_ids(ids, calib_frac=0.2, seed=0)
    assert set(cal) & set(ev) == set()
    assert set(cal) | set(ev) == set(ids)

def test_split_calibration_fraction_size():
    ids = [f"math-{i}" for i in range(100)]
    cal, ev = split_ids(ids, calib_frac=0.2, seed=0)
    assert len(cal) == 20 and len(ev) == 80

def test_different_seed_changes_membership():
    ids = [f"math-{i}" for i in range(100)]
    assert split_ids(ids, calib_frac=0.2, seed=0)[0] != split_ids(ids, calib_frac=0.2, seed=1)[0]

def test_tag_split_labels_rows():
    df = pd.DataFrame({"problem_id": ["a", "b", "c"], "pass@1": [0.1, 0.2, 0.3]})
    out = tag_split(df, calibration_ids=["a"], eval_ids=["b"])
    assert list(out["split"]) == ["calibration", "eval", None]
