import pytest
from passk.eval.grid import run_grid, default_settings, SURFACE_COLUMNS

PROBLEMS = [
    {"id": "p1", "problem": "1+1?", "answer": "2"},
    {"id": "p2", "problem": "2+2?", "answer": "4"},
]

def _fake_sample_fn(prompts, setting, n):
    # temp 0.6 -> always the correct boxed answer; temp 1.2 -> always wrong.
    correct = setting["temperature"] < 1.0
    out = []
    for pr in prompts:
        gold = "2" if "1+1" in pr else "4"
        token = f"\\boxed{{{gold}}}" if correct else "\\boxed{0}"
        out.append([token] * n)
    return out

def test_surface_has_required_columns():
    df = run_grid("base", PROBLEMS, _fake_sample_fn,
                  settings=[{"temperature": 0.6, "top_p": 1.0, "min_p": 0.0}],
                  n=8, ks=(1, 2, 4, 8))
    for col in SURFACE_COLUMNS:
        assert col in df.columns
    assert "pass@1" in df.columns

def test_one_row_per_problem_per_setting():
    settings = [{"temperature": 0.6, "top_p": 1.0, "min_p": 0.0},
                {"temperature": 1.2, "top_p": 1.0, "min_p": 0.0}]
    df = run_grid("base", PROBLEMS, _fake_sample_fn, settings=settings, n=8, ks=(1, 8))
    assert len(df) == len(PROBLEMS) * len(settings)

def test_correct_setting_scores_full_and_wrong_scores_zero():
    settings = [{"temperature": 0.6, "top_p": 1.0, "min_p": 0.0},
                {"temperature": 1.2, "top_p": 1.0, "min_p": 0.0}]
    df = run_grid("base", PROBLEMS, _fake_sample_fn, settings=settings, n=8, ks=(1,))
    hot = df[df["temperature"] == 0.6]
    cold = df[df["temperature"] == 1.2]
    assert (hot["c"] == 8).all() and (hot["pass@1"] == 1.0).all()
    assert (cold["c"] == 0).all() and (cold["pass@1"] == 0.0).all()

def test_default_settings_are_temperature_only():
    settings = default_settings()
    assert [s["temperature"] for s in settings] == [0.6, 0.8, 1.0, 1.2]
    assert all(s["top_p"] == 1.0 and s["min_p"] == 0.0 for s in settings)

def test_writes_parquet(tmp_path):
    out = tmp_path / "surface.parquet"
    run_grid("base", PROBLEMS, _fake_sample_fn,
             settings=[{"temperature": 0.8, "top_p": 1.0, "min_p": 0.0}],
             n=4, ks=(1, 4), out=str(out))
    assert out.exists()
