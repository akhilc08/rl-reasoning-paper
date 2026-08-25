import numpy as np
import pytest

from passk.analysis.trajectory import delta_rows, gain_loss, summarize, turnover_step

N = 128


def test_delta_rows_signs_and_shape():
    """RL solving strictly more than base gives a positive delta at every k and step."""
    base = np.full(50, 10.0)
    steps = {10: np.full(50, 20.0), 20: np.full(50, 40.0)}
    rows = delta_rows(base, steps, n=N, ks=(1, 8), reps=200)
    assert set(rows) == {1, 8}
    for k in (1, 8):
        assert [r[0] for r in rows[k]] == [10, 20]          # steps ascending
        assert all(r[1] > 0 for r in rows[k])               # RL ahead of base
    # a bigger jump in c produces a bigger pass@1 delta
    assert rows[1][1][1] > rows[1][0][1]


def test_delta_rows_rejects_unpaired_surfaces():
    with pytest.raises(ValueError, match="paired on problem_id"):
        delta_rows(np.full(50, 10.0), {10: np.full(49, 10.0)}, n=N, ks=(1,), reps=10)


def test_delta_rows_zero_when_identical():
    base = np.array([0.0, 5.0, 64.0, 128.0])
    rows = delta_rows(base, {10: base.copy()}, n=N, ks=(1, 64), reps=100)
    for k in (1, 64):
        assert rows[k][0][1] == pytest.approx(0.0)


def test_turnover_monotone_decay_is_one_process():
    rows = [(10, 5.0, 4, 6), (20, 3.0, 2, 4), (30, 1.0, 0, 2), (40, -1.0, -2, 0)]
    t = turnover_step(rows)
    assert t["monotone_decay"] is True
    assert t["peak_step"] == 10 and t["peak_delta"] == 5.0
    assert t["final_delta"] == -1.0
    assert t["declined_by"] == pytest.approx(6.0)


def test_turnover_later_peak_is_two_process():
    rows = [(10, 1.0, 0, 2), (20, 3.0, 2, 4), (30, 5.0, 4, 6), (40, 2.0, 1, 3)]
    t = turnover_step(rows)
    assert t["monotone_decay"] is False
    assert t["peak_step"] == 30 and t["peak_delta"] == 5.0
    assert t["declined_by"] == pytest.approx(3.0)


def test_turnover_flat_trajectory_counts_as_monotone():
    """A perfectly flat delta must not be called a late peak (argmax would pick index 0)."""
    rows = [(10, 2.0, 1, 3), (20, 2.0, 1, 3), (30, 2.0, 1, 3)]
    assert turnover_step(rows)["monotone_decay"] is True


def test_turnover_needs_two_steps():
    with pytest.raises(ValueError, match=">= 2 steps"):
        turnover_step([(10, 1.0, 0, 2)])


def test_gain_loss_partitions_all_problems():
    base = np.array([0.0, 128.0, 0.0, 128.0])
    rl = np.array([0.0, 0.0, 128.0, 128.0])
    g = gain_loss(base, rl, n=N, k=8)
    assert g == {"base_only": 1, "rl_only": 1, "both": 1, "neither": 1}
    assert sum(g.values()) == 4


def test_gain_loss_ignores_the_single_lucky_sample():
    """c=1 of 128 is not 'reachable at k=8' -- the c>0 indicator would wrongly say it is."""
    base, rl = np.array([1.0]), np.array([0.0])
    assert gain_loss(base, rl, n=N, k=8) == {"base_only": 0, "rl_only": 0,
                                            "both": 0, "neither": 1}
    # but a problem solved half the time IS reachable at k=8
    assert gain_loss(np.array([64.0]), np.array([0.0]), n=N, k=8)["base_only"] == 1


def test_summarize_labels_both_signatures():
    base = np.full(30, 10.0)
    rows = delta_rows(base, {10: np.full(30, 30.0), 20: np.full(30, 20.0)},
                      n=N, ks=(1,), reps=100)
    text = "\n".join(summarize(rows, ks=(1,)))
    assert "ONE-process" in text and "step   10" in text and "step   20" in text
