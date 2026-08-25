"""Tests for passk.analysis.nulls.

The load-bearing test is `test_dp_matches_brute_force_enumeration`: the exact null pmf is computed
by dynamic programming, and the only way to trust it is to enumerate the whole conditional sample
space on a problem small enough to enumerate and check every tail probability against it.
"""
import itertools
from math import comb

import numpy as np
import pytest

from passk.analysis import nulls
from passk.analysis.surface import exact_mcnemar


def _brute_force_conditional(c_a, c_b, n_a, n_b, statistic):
    """Enumerate the exact conditional distribution by summing over every hypergeometric outcome."""
    totals = np.asarray(c_a) + np.asarray(c_b)

    def hyp(x, t):
        if x < 0 or x > t or x > n_a or (t - x) > n_b:
            return 0.0
        return comb(n_a, x) * comb(n_b, t - x) / comb(n_a + n_b, t)

    dist = {}
    for combo in itertools.product(*[range(t + 1) for t in totals]):
        pr = 1.0
        for x, t in zip(combo, totals):
            pr *= hyp(x, t)
        if pr == 0.0:
            continue
        lost = sum(1 for x, t in zip(combo, totals) if x > 0 and t - x == 0)
        gained = sum(1 for x, t in zip(combo, totals) if x == 0 and t - x > 0)
        v = {"total": lost + gained, "asymmetry": lost - gained, "lost": lost}[statistic]
        dist[v] = dist.get(v, 0.0) + pr
    return dist


@pytest.mark.parametrize("statistic", nulls.STATISTICS)
@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_dp_matches_brute_force_enumeration(statistic, alternative):
    """Every tail probability, mean and sd from the DP equals full enumeration of the sample space."""
    n_a, n_b = 6, 4
    c_a = np.array([3, 1, 0, 2, 1])
    c_b = np.array([0, 0, 1, 1, 0])
    dist = _brute_force_conditional(c_a, c_b, n_a, n_b, statistic)
    obs = nulls.churn_counts(c_a, c_b)[statistic]

    upper = sum(v for k, v in dist.items() if k >= obs)
    lower = sum(v for k, v in dist.items() if k <= obs)
    want = {"greater": upper, "less": lower, "two-sided": min(1.0, 2 * min(upper, lower))}[alternative]

    got = nulls.exact_conditional_churn_test(c_a, c_b, n_a, n_b, statistic, alternative)
    assert got["p"] == pytest.approx(want, abs=1e-12)

    mean = sum(k * v for k, v in dist.items())
    sd = (sum(k * k * v for k, v in dist.items()) - mean ** 2) ** 0.5
    assert got["expected"] == pytest.approx(mean, abs=1e-12)
    assert got["sd"] == pytest.approx(sd, abs=1e-9)


def test_pmf_is_a_probability_distribution():
    """The DP must produce a normalized pmf -- a silent normalization bug would bias every p-value."""
    rng = np.random.default_rng(0)
    c_a, c_b = rng.integers(0, 4, 60), rng.integers(0, 4, 60)
    ql, qg = nulls.conditional_flip_probs(c_a + c_b, 64, 64)
    for statistic in nulls.STATISTICS:
        pmf, _, _, _ = nulls._null_pmf(ql, qg, statistic)
        assert pmf.sum() == pytest.approx(1.0, abs=1e-12)
        assert (pmf >= -1e-15).all()


def test_single_success_must_churn_under_the_conditional_null():
    """t == 1 is the whole mechanism: the correct null puts probability 1 on churn, the plug-in ~0.48."""
    q_lost, q_gained = nulls.conditional_flip_probs([1], 256, 256)
    assert q_lost[0] == pytest.approx(0.5)
    assert q_gained[0] == pytest.approx(0.5)
    assert q_lost[0] + q_gained[0] == pytest.approx(1.0)

    p_lost, p_gained = nulls.plugin_flip_probs([1], 256, 256)
    assert p_lost[0] + p_gained[0] == pytest.approx(0.477429, abs=1e-6)

    # The deficit per t == 1 problem is what drives the whole type-I failure.
    assert 1.0 - (p_lost[0] + p_gained[0]) == pytest.approx(0.5226, abs=1e-4)


def test_zero_total_can_never_churn():
    q_lost, q_gained = nulls.conditional_flip_probs([0, 0], 256, 256)
    assert (q_lost == 0).all() and (q_gained == 0).all()
    r = nulls.exact_conditional_churn_test([0, 0, 5], [0, 0, 5], 256)
    assert r["expected"] == pytest.approx(2 * nulls._all_in_one_arm(10, 256, 512))


def test_unequal_budgets_give_asymmetric_flip_probabilities():
    """With n_A = 256 and n_B = 128 a lone success lands in A two thirds of the time."""
    q_lost, q_gained = nulls.conditional_flip_probs([1], 256, 128)
    assert q_lost[0] == pytest.approx(256 / 384)
    assert q_gained[0] == pytest.approx(128 / 384)
    assert q_lost[0] + q_gained[0] == pytest.approx(1.0)


def test_exact_plugin_agrees_with_its_monte_carlo_version():
    """The defect is in the null, not in the p-value convention -- exact and simulated agree."""
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 6 / 256, 300)
    c_a, c_b = rng.binomial(256, p), rng.binomial(256, p)
    exact = nulls.shared_p_binomial_churn_test(c_a, c_b, 256)
    mc = nulls.shared_p_binomial_churn_test(c_a, c_b, 256, B=4000, seed=1)
    assert mc["expected"] == pytest.approx(exact["expected"], rel=0.05)
    assert mc["p"] == pytest.approx(exact["p"], abs=0.02)


def test_conditional_asymmetry_reduces_to_mcnemar_when_every_total_is_one():
    """McNemar is the special case in which discordance is certain; the conditional test generalizes it."""
    rng = np.random.default_rng(11)
    t = rng.choice([0, 1], size=200, p=[0.7, 0.3])
    side = rng.integers(0, 2, 200)
    c_a, c_b = side * t, (1 - side) * t
    got = nulls.exact_conditional_churn_test(c_a, c_b, 256, statistic="asymmetry",
                                             alternative="two-sided")["p"]
    assert got == pytest.approx(exact_mcnemar(c_a > 0, c_b > 0)[2], abs=1e-12)


def test_mid_p_sits_between_the_two_one_sided_tails():
    rng = np.random.default_rng(5)
    p = rng.uniform(0, 6 / 256, 200)
    c_a, c_b = rng.binomial(256, p), rng.binomial(256, p)
    plain = nulls.exact_conditional_churn_test(c_a, c_b, 256)["p"]
    mid = nulls.exact_conditional_churn_test(c_a, c_b, 256, mid_p=True)["p"]
    assert 0.0 < mid <= plain <= 1.0


def test_plugin_is_anticonservative_and_conditional_is_calibrated():
    """The headline. Under two TRULY IDENTICAL models the plug-in rejects far above nominal.

    Deliberately uses a low-count fringe, because that is where churn lives and where the defect
    bites. The conditional test is exact, so it may only be at-or-below nominal.
    """
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 2 / 256, 400)
    out = nulls.simulate_type_i(p, 256, reps=300, alpha=0.05, seed=1)
    assert out["conditional"] <= 0.05 + 1e-9
    assert out["plugin"] > 0.5
    # The closed form must recognize the failure it is meant to predict.
    assert out["forecast"] > 0.5


def test_conditional_stays_calibrated_on_a_saturated_benchmark():
    """No churn to be had -- both tests must be quiet. Guards against a test that always rejects."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0.8, 1.0, 200)
    out = nulls.simulate_type_i(p, 256, reps=200, alpha=0.05, seed=4)
    assert out["conditional"] <= 0.05 + 1e-9
    assert out["plugin"] <= 0.05 + 1e-9


def test_forecast_tracks_the_count_of_single_success_problems():
    """`delta` is ~0.5226 per t == 1 problem and near zero otherwise -- the one-number diagnostic."""
    c_a = np.array([1] * 50 + [0] * 150)
    c_b = np.zeros(200, dtype=int)
    f = nulls.plugin_size_forecast(c_a, c_b, 256)
    assert f["n_t1"] == 50
    assert f["t1_share"] == pytest.approx(0.25)
    assert f["delta"] == pytest.approx(50 * 0.5226, abs=0.05)
    assert f["danger"] is True

    quiet = nulls.plugin_size_forecast(np.full(200, 40), np.full(200, 40), 256)
    assert quiet["n_t1"] == 0
    assert quiet["delta"] == pytest.approx(0.0, abs=1e-6)
    assert quiet["danger"] is False


def test_conditional_test_has_power_against_a_real_difference():
    """Calibrated is not the same as useless: a one-directional loss must be detected."""
    rng = np.random.default_rng(7)
    p_a = rng.uniform(0, 6 / 256, 400)
    p_b = p_a.copy()
    p_b[rng.choice(400, 60, replace=False)] = 0.0
    out = nulls.simulate_power(p_a, p_b, 256, reps=200, seed=8)
    assert out["power"] > 0.8


def test_churn_counts_and_input_validation():
    c = nulls.churn_counts([5, 0, 0, 3], [0, 2, 0, 7])
    assert c == {"lost": 1, "gained": 1, "total": 2, "asymmetry": 0, "n_problems": 4}

    with pytest.raises(ValueError, match="paired and equal length"):
        nulls.churn_counts([1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="statistic must be one of"):
        nulls.exact_conditional_churn_test([1], [0], 8, statistic="churn")
    with pytest.raises(ValueError, match="unknown alternative"):
        nulls.exact_conditional_churn_test([1], [0], 8, alternative="bigger")
    with pytest.raises(ValueError, match="paired and equal length"):
        nulls.simulate_power([0.1, 0.2], [0.1], 8, reps=1)


def _pooled_imo_fixture():
    """The pooled IMO-400 comparison that produced docs/STATUS.md's churn claim, rebuilt exactly.

    Base vs seed1-step150, counts summed over the four temperatures (n = 1024 per arm). Both nulls
    depend on the data only through the vector of per-problem totals and the observed statistic, so
    the real surfaces are reproduced here from their totals histogram -- verified to give both
    p-values to six decimals -- and the test needs no S3 access. Problems above t = 20 contribute
    under 0.02 of expected churn between them, so they are lumped at a single high total.
    """
    hist = {0: 158, 1: 23, 2: 23, 3: 8, 4: 6, 5: 4, 6: 4, 7: 6, 8: 3, 9: 4, 10: 5, 11: 2,
            12: 3, 13: 3, 14: 3, 15: 1, 16: 2, 17: 1, 18: 1, 19: 2, 20: 1}
    totals = [t for t, count in hist.items() for _ in range(count)] + [200] * 137
    # The 40 churned problems and the totals they sit at, read off the real surfaces.
    churn_totals = [1] * 23 + [2] * 13 + [3] + [4] * 2 + [6]
    c_a, c_b, taken = [], [], []
    pool = list(totals)
    for t in churn_totals:
        pool.remove(t)
        taken.append(t)
    for i, t in enumerate(taken):          # 17 solved by base only, then 23 by RL only
        c_a.append(t if i < 17 else 0)
        c_b.append(0 if i < 17 else t)
    for t in pool:                          # everything else concordant
        c_a.append(max(t // 2, 1) if t else 0)
        c_b.append(t - max(t // 2, 1) if t else 0)
    return np.array(c_a), np.array(c_b)


def test_reproduces_the_imo_churn_correction():
    """Regression lock on the project's own result: p = 0.0014 under the plug-in, 0.271 corrected."""
    c_a, c_b = _pooled_imo_fixture()
    cond = nulls.exact_conditional_churn_test(c_a, c_b, 1024)
    plug = nulls.shared_p_binomial_churn_test(c_a, c_b, 1024)
    assert (cond["lost"], cond["gained"], cond["n_problems"]) == (17, 23, 400)
    assert cond["value"] == 40
    assert cond["expected"] == pytest.approx(37.7575, abs=1e-3)
    assert cond["p"] == pytest.approx(0.271285, abs=1e-5)
    # The plug-in null expects only 27.5 of the 40 observed flips and so rejects.
    assert plug["expected"] == pytest.approx(27.4827, abs=1e-3)
    assert plug["p"] == pytest.approx(0.001425, abs=1e-5)


def test_forecast_flags_the_imo_comparison_as_unsafe():
    """The one-number diagnostic must catch the real case it was built for, without simulating."""
    f = nulls.plugin_size_forecast(*_pooled_imo_fixture(), 1024)
    assert f["n_t1"] == 23
    assert f["danger"] is True
    assert f["delta"] == pytest.approx(10.27, abs=0.05)   # ~0.5226 x 23 single-success problems
    assert f["forecast_type_i"] > 0.5
