import json
import pandas as pd
import pytest
from passk.eval.select_temp import select_best_setting, write_selection

def _calib_df():
    # model "base": temp 0.8 wins on pass@1 (reliability) but temp 1.2 wins on pass@8
    # (coverage). The selector must default to COVERAGE -> temp 1.2 (audit T2.3).
    rows = []
    for pid in ["a", "b"]:
        rows.append({"problem_id": pid, "model": "base", "temperature": 0.8, "top_p": 1.0,
                     "min_p": 0.0, "pass@1": 0.7, "pass@8": 0.5, "split": "calibration"})
        rows.append({"problem_id": pid, "model": "base", "temperature": 1.2, "top_p": 1.0,
                     "min_p": 0.0, "pass@1": 0.4, "pass@8": 0.9, "split": "calibration"})
    return pd.DataFrame(rows)

def test_default_selects_coverage_not_pass1():
    # the whole point: selecting on pass@1 would pick temp 0.8 and depress coverage; the
    # default coverage criterion (largest-k pass@k = pass@8) picks temp 1.2.
    best = select_best_setting(_calib_df())
    assert best["base"]["temperature"] == 1.2
    assert best["base"]["top_p"] == 1.0 and best["base"]["min_p"] == 0.0

def test_explicit_pass1_criterion_overrides():
    best = select_best_setting(_calib_df(), criterion="pass@1")
    assert best["base"]["temperature"] == 0.8

def test_rejects_eval_split_rows():
    df = _calib_df()
    df.loc[0, "split"] = "eval"   # contaminate with an eval-split row
    with pytest.raises(ValueError):
        select_best_setting(df)

def test_per_model_selection_on_coverage():
    df = _calib_df()
    extra = df.copy()
    extra["model"] = "rl"
    extra["pass@8"] = [0.9, 0.3, 0.9, 0.3]  # for "rl", coverage peaks at temp 0.8
    both = pd.concat([df, extra], ignore_index=True)
    best = select_best_setting(both)
    assert best["base"]["temperature"] == 1.2
    assert best["rl"]["temperature"] == 0.8

def test_write_selection_roundtrip(tmp_path):
    best = {"base": {"temperature": 0.8, "top_p": 1.0, "min_p": 0.0}}
    path = tmp_path / "selection.json"
    write_selection(best, str(path), surface_path="data/surface.parquet")
    data = json.loads(path.read_text())
    assert data["selection"]["base"]["temperature"] == 0.8
    assert data["surface"] == "data/surface.parquet"
    assert "sha256" in data
