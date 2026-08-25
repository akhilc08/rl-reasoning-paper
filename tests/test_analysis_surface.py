import numpy as np
import pandas as pd
import pytest

from passk.analysis.power import benchmark_power, min_attainable_p, saturation_curve
from passk.analysis.prereg import repeated_prereg, summarize
from passk.analysis.surface import (assert_paired, counts_by_temperature, exact_mcnemar,
                                    pass_at_k, paired_bootstrap)
from passk.eval.estimator import pass_at_k as scalar_pass_at_k

TEMPS = (0.6, 0.8, 1.0, 1.2)


def _surface(model, counts_by_temp, n=16):
    """Build a minimal surface DataFrame: {temp: [c per problem]}."""
    rows = []
    for t, cs in counts_by_temp.items():
        for i, c in enumerate(cs):
            rows.append({"problem_id": f"p{i}", "model": model, "temperature": t,
                         "top_p": 1.0, "min_p": 0.0, "n": n, "c": c})
    return pd.DataFrame(rows)


# --- pass_at_k agrees with the scalar reference implementation -------------------------

@pytest.mark.parametrize("n,k", [(16, 1), (16, 4), (16, 16), (256, 8), (256, 64)])
def test_vectorized_matches_scalar_estimator(n, k):
    cs = np.array([0, 1, 2, 5, n // 2, n - 1, n])
    got = pass_at_k(cs, n, k)
    want = np.array([scalar_pass_at_k(n, int(c), k) for c in cs])
    assert np.allclose(got, want, atol=1e-12)


def test_pass_at_k_at_k_equals_n_is_the_coverage_indicator():
    n = 16
    cs = np.array([0, 1, 8, 16])
    assert np.array_equal(pass_at_k(cs, n, n), (cs > 0).astype(float))


def test_pass_at_k_rejects_bad_k_and_c():
    with pytest.raises(ValueError):
        pass_at_k([0], 8, 9)
    with pytest.raises(ValueError):
        pass_at_k([9], 8, 1)


# --- pivoting and pairing --------------------------------------------------------------

def test_counts_by_temperature_sorts_ids_and_orders_temps():
    df = _surface("m", {t: [1, 2, 3] for t in TEMPS})
    mat = counts_by_temperature(df)
    assert list(mat.columns) == list(TEMPS)
    assert list(mat.index) == ["p0", "p1", "p2"]


def test_counts_by_temperature_raises_on_missing_temperature():
    df = _surface("m", {0.6: [1, 2], 0.8: [1, 2]})
    with pytest.raises(ValueError):
        counts_by_temperature(df)


def test_assert_paired_rejects_mismatched_problem_sets():
    a = counts_by_temperature(_surface("a", {t: [1, 2, 3] for t in TEMPS}))
    b = counts_by_temperature(_surface("b", {t: [1, 2] for t in TEMPS}))
    with pytest.raises(ValueError):
        assert_paired(a, b)


# --- inference -------------------------------------------------------------------------

def test_paired_bootstrap_brackets_the_mean():
    diff = np.full(200, 2.0)
    mean, lo, hi = paired_bootstrap(diff, reps=200)
    assert mean == pytest.approx(2.0)
    assert lo <= mean <= hi


def test_exact_mcnemar_uses_only_discordant_pairs():
    # 10 concordant successes must not affect the test; only the 1-vs-0 discordance counts.
    a = np.array([True] * 10 + [True, False])
    b = np.array([True] * 10 + [False, False])
    a_only, b_only, p = exact_mcnemar(a, b)
    assert (a_only, b_only) == (1, 0)
    assert p == pytest.approx(1.0)


def test_exact_mcnemar_no_discordance_is_p_one():
    v = np.array([True, False, True])
    assert exact_mcnemar(v, v) == (0, 0, 1.0)


def test_exact_mcnemar_six_one_way_reaches_significance():
    a = np.array([True] * 6)
    b = np.array([False] * 6)
    _, _, p = exact_mcnemar(a, b)
    assert p < 0.05


# --- power -----------------------------------------------------------------------------

def test_benchmark_power_flags_a_saturated_benchmark():
    # every problem solved abundantly by both models -> nothing can flip
    base = np.full(100, 200)
    rl = np.full(100, 210)
    out = benchmark_power(base, rl, n=256)
    assert out["immovable"] == 100
    assert out["at_risk"] == 0
    assert out["max_one_way"] == 0
    assert out["significance_attainable"] is False


def test_benchmark_power_counts_lost_and_gained():
    base = np.array([5, 0, 100, 3])
    rl = np.array([0, 4, 120, 9])
    out = benchmark_power(base, rl, n=256)
    assert (out["lost"], out["gained"]) == (1, 1)
    assert out["base_coverage"] == pytest.approx(0.75)


def test_benchmark_power_requires_paired_input():
    with pytest.raises(ValueError):
        benchmark_power(np.array([1, 2]), np.array([1]), n=8)


def _split(lost: int, gained: int, immovable: int = 20):
    """Paired count vectors realising exactly this discordant split."""
    base = np.array([3] * lost + [0] * gained + [9] * immovable)
    rl = np.array([0] * lost + [3] * gained + [9] * immovable)
    return base, rl


def test_significance_is_attainable_on_a_lopsided_split_with_an_adequate_total():
    """docs/results-audit.md D14: MATH-500 pooled is 5 v 1. Six pairs can reach p<0.05, so the
    comparison was powered; the old criterion read `max(lost, gained) >= 6` off the observed
    split and reported that it was not."""
    out = benchmark_power(*_split(5, 1), n=64)
    assert (out["lost"], out["gained"], out["max_one_way"]) == (5, 1, 5)
    assert out["n_discordant"] == 6
    assert out["min_attainable_p"] == pytest.approx(0.03125)
    assert out["significance_attainable"] is True


def test_significance_attainable_depends_on_the_total_and_not_on_the_split():
    for lost, gained in ((6, 0), (5, 1), (4, 2), (3, 3)):
        out = benchmark_power(*_split(lost, gained), n=64)
        assert out["n_discordant"] == 6
        assert out["min_attainable_p"] == pytest.approx(0.03125)
        assert out["significance_attainable"] is True


def test_five_discordant_pairs_cannot_reach_significance_however_they_split():
    for lost, gained in ((5, 0), (4, 1), (3, 2)):
        out = benchmark_power(*_split(lost, gained), n=64)
        assert out["n_discordant"] == 5
        assert out["min_attainable_p"] == pytest.approx(0.0625)
        assert out["significance_attainable"] is False


def test_min_attainable_p_is_the_exact_sign_test_at_the_all_one_way_split():
    for n_d in (1, 3, 6, 12):
        a = np.array([True] * n_d + [False] * 5)
        b = np.array([False] * n_d + [False] * 5)
        assert min_attainable_p(n_d) == pytest.approx(exact_mcnemar(a, b)[2])


def test_min_attainable_p_edges():
    assert min_attainable_p(0) == 1.0
    assert min_attainable_p(1) == 1.0          # 2 * 0.5 capped at 1
    with pytest.raises(ValueError):
        min_attainable_p(-1)


def test_saturation_curve_detects_a_ceiling():
    # everything solved -> pass@k pinned at 1.0, increments zero
    out = saturation_curve(np.full(50, 64), n=64, ks=(8, 16, 32, 64))
    assert out["saturated"] is True
    assert all(abs(i) < 1e-9 for i in out["per_doubling_increment"])


# --- pre-registered selection ----------------------------------------------------------

def test_repeated_prereg_selects_each_model_own_temperature():
    """Base is best at T=0.6, RL is best at T=1.2; selection must find both out of sample."""
    n = 16
    base = counts_by_temperature(_surface("base", {0.6: [12] * 40, 0.8: [8] * 40,
                                                   1.0: [4] * 40, 1.2: [1] * 40}, n=n), )
    rl = counts_by_temperature(_surface("rl", {0.6: [2] * 40, 0.8: [4] * 40,
                                               1.0: [8] * 40, 1.2: [14] * 40}, n=n))
    res = repeated_prereg(base, rl, n=n, ks=(1, 4), criterion_k=4, reps=20)
    assert res["selected"]["base"].most_common(1)[0][0] == 0.6
    assert res["selected"]["rl"].most_common(1)[0][0] == 1.2
    # RL (14/16) beats base (12/16) at its own best temperature
    assert res["deltas"][1].mean() > 0


def test_summarize_marks_significance():
    n = 16
    base = counts_by_temperature(_surface("base", {t: [2] * 30 for t in TEMPS}, n=n))
    rl = counts_by_temperature(_surface("rl", {t: [14] * 30 for t in TEMPS}, n=n))
    rows = summarize(repeated_prereg(base, rl, n=n, ks=(1,), criterion_k=4, reps=10), ks=(1,))
    k, b, r, delta, lo, hi, sig = rows[0]
    assert k == 1 and delta > 0 and sig is True
