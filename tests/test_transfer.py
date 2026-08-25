import numpy as np
import pandas as pd
import pytest

from passk.analysis.surface import counts_by_temperature
from passk.analysis.transfer import (benchmark_effects, credible_incidence, fisher_exact_p,
                                     incidence_under_transfer, incidence_vs_full_transfer,
                                     recovery_curve, repeated_transfer, select_arm, summarize,
                                     tau_ratio_of_means, temperature_sensitivity)

TEMPS = (0.6, 0.8, 1.0, 1.2)


def _arm(counts_by_temp, n=256, n_problems=40):
    """Build one {temperature: constant count} arm as a problem_id x temperature matrix."""
    rows = []
    for t, c in counts_by_temp.items():
        for i in range(n_problems):
            rows.append({"problem_id": f"p{i:03d}", "model": "m", "temperature": t,
                         "top_p": 1.0, "min_p": 0.0, "n": n, "c": c})
    return counts_by_temperature(pd.DataFrame(rows))


def _flat(c, **kw):
    return _arm({t: c for t in TEMPS}, **kw)


ALL = np.arange(40)


# --- selection happens on the calibration split, over format AND temperature ---------------

def test_select_arm_picks_the_best_format_and_temperature_jointly():
    arms = {"bare": _arm({0.6: 10, 0.8: 8, 1.0: 4, 1.2: 1}),
            "boxed": _arm({0.6: 20, 0.8: 30, 1.0: 6, 1.2: 1})}
    assert select_arm(arms, n=256, criterion_k=1, idx=ALL) == ("boxed", 0.8)


def test_select_arm_only_sees_the_problems_it_is_given():
    """Half the problems favour bare, the other half boxed; selection must follow the subset."""
    lo = pd.DataFrame([{"problem_id": f"p{i:03d}", "model": "m", "temperature": t,
                        "top_p": 1.0, "min_p": 0.0, "n": 256,
                        "c": (30 if i < 20 else 1)} for i in range(40) for t in TEMPS])
    hi = pd.DataFrame([{"problem_id": f"p{i:03d}", "model": "m", "temperature": t,
                        "top_p": 1.0, "min_p": 0.0, "n": 256,
                        "c": (1 if i < 20 else 30)} for i in range(40) for t in TEMPS])
    arms = {"bare": counts_by_temperature(lo), "boxed": counts_by_temperature(hi)}
    assert select_arm(arms, 256, 1, np.arange(0, 20))[0] == "bare"
    assert select_arm(arms, 256, 1, np.arange(20, 40))[0] == "boxed"


def test_benchmark_effects_refuses_overlapping_calibration_and_eval():
    arms = {"a": _flat(10)}
    with pytest.raises(ValueError):
        benchmark_effects(arms, arms, n=256, calib_idx=[0, 1, 2], eval_idx=[2, 3, 4])


# --- the two effect definitions -------------------------------------------------------------

def test_temperature_sensitivity_is_zero_for_a_flat_model():
    arms = {"a": _flat(64)}
    s = temperature_sensitivity(arms, ("a", 0.6), n=256, idx=ALL)
    assert s == pytest.approx(0.0)


def test_temperature_sensitivity_pooled_matches_the_hand_computed_mixture_cost():
    # rates .5 / .25 / .25 / .0 -> mean .25, reference .5 -> half the success rate is lost
    arms = {"a": _arm({0.6: 128, 0.8: 64, 1.0: 64, 1.2: 0})}
    assert temperature_sensitivity(arms, ("a", 0.6), 256, ALL) == pytest.approx(0.5)


def test_temperature_sensitivity_endpoint_uses_only_the_hottest_temperature():
    arms = {"a": _arm({0.6: 128, 0.8: 64, 1.0: 64, 1.2: 32})}
    assert temperature_sensitivity(arms, ("a", 0.6), 256, ALL, mode="endpoint") == pytest.approx(0.75)


def test_temperature_sensitivity_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        temperature_sensitivity({"a": _flat(64)}, ("a", 0.6), 256, ALL, mode="slope")


def test_temperature_sensitivity_undefined_at_a_zero_reference():
    with pytest.raises(ValueError):
        temperature_sensitivity({"a": _flat(0)}, ("a", 0.6), 256, ALL)


def test_benchmark_effects_reports_both_sharpening_scales():
    base = {"a": _flat(32)}   # p = 0.125
    rl = {"a": _flat(64)}     # p = 0.250
    e = benchmark_effects(base, rl, 256, calib_idx=ALL[:10], eval_idx=ALL[10:])
    assert e["sharp_pp"] == pytest.approx(12.5)
    assert e["sharp_log"] == pytest.approx(np.log(2.0))
    assert e["harden"] == pytest.approx(0.0)  # both models flat in temperature


# --- the transfer ratio ----------------------------------------------------------------------

def test_repeated_transfer_recovers_a_planted_ratio():
    """ID doubles the rate, OOD multiplies it by 1.5: log-scale transfer = ln1.5/ln2."""
    n = 256
    id_base, id_rl = {"a": _flat(40)}, {"a": _flat(80)}
    ood_base, ood_rl = {"a": _flat(40)}, {"a": _flat(60)}
    res = repeated_transfer(id_base, id_rl, ood_base, ood_rl, n=n, reps=8)
    v = res["values"]
    assert np.allclose(v["tau_log"], np.log(1.5) / np.log(2.0))
    assert np.allclose(v["tau_pp"], (60 - 40) / (80 - 40))
    assert res["selected"]["id_rl"].most_common(1)[0][1] == 8
    # every arm here is temperature-flat, so there is no hardening to take a ratio of
    assert np.all(np.isnan(v["tau_harden"]))


def test_repeated_transfer_is_not_fooled_by_a_temperature_the_model_cannot_use():
    """The base is only good at T=0.6; a protocol that read it at T=1.2 would invent a gain."""
    n = 256
    base = {"a": _arm({0.6: 100, 0.8: 50, 1.0: 20, 1.2: 1})}
    rl = {"a": _flat(100)}
    res = repeated_transfer(base, rl, base, rl, n=n, reps=8)
    assert res["selected"]["id_base"].most_common(1)[0][0] == ("a", 0.6)
    assert np.allclose(res["values"]["id_sharp_pp"], 0.0)      # equal at each model's own best T
    assert np.all(res["values"]["id_harden"] > 0.4)            # but the base is far more fragile
    assert np.allclose(res["values"]["tau_harden"], 1.0)       # same benchmark twice -> full transfer


def test_repeated_transfer_requires_paired_problem_ids_within_a_benchmark():
    base = {"a": _flat(10, n_problems=40)}
    rl = {"a": _flat(20, n_problems=30)}
    with pytest.raises(ValueError):
        repeated_transfer(base, rl, base, base, n=256, reps=2)


def test_summarize_returns_percentile_bounds_around_the_mean():
    fragile = {"a": _arm({0.6: 40, 0.8: 30, 1.0: 20, 1.2: 4})}
    ood_fragile = {"a": _arm({0.6: 40, 0.8: 34, 1.0: 28, 1.2: 12})}
    res = repeated_transfer(fragile, {"a": _flat(80)}, ood_fragile, {"a": _flat(60)},
                            n=256, reps=8)
    rows = summarize(res)
    assert {r[0] for r in rows} >= {"tau_pp", "tau_log", "tau_harden"}
    for name, mean, lo, hi, n_valid in rows:
        assert not np.isnan(mean)
        assert lo <= mean <= hi
        assert n_valid == 8            # every repetition usable; a drop would be hidden otherwise


# --- the exact conditional test and the incidence reading -------------------------------------

def test_fisher_exact_p_matches_the_textbook_tea_tasting_table():
    assert fisher_exact_p(3, 4, 1, 4) == pytest.approx(0.4857142857, abs=1e-9)


def test_fisher_exact_p_is_one_when_no_split_is_possible():
    assert fisher_exact_p(0, 100, 0, 100) == 1.0
    assert fisher_exact_p(100, 100, 100, 100) == 1.0


def test_fisher_exact_p_is_symmetric_under_swapping_the_arms():
    assert fisher_exact_p(10, 256, 25, 256) == pytest.approx(fisher_exact_p(25, 256, 10, 256))


def test_fisher_exact_p_known_value_at_the_eval_budget():
    # 10/256 vs 25/256, computed independently against scipy.stats.fisher_exact
    assert fisher_exact_p(10, 256, 25, 256) == pytest.approx(0.0131918944, abs=1e-9)


def test_credible_incidence_applies_bonferroni_and_signs_the_effect():
    base = np.array([10] * 50)
    rl = np.array([60] + [10] * 49)   # one huge improvement, 49 exact ties
    out = credible_incidence(base, rl, 256)
    assert (out["improved"], out["hurt"]) == (1, 0)
    assert out["threshold"] == pytest.approx(0.001)
    flipped = credible_incidence(rl, base, 256)
    assert (flipped["improved"], flipped["hurt"]) == (0, 1)


def test_credible_incidence_requires_paired_input():
    with pytest.raises(ValueError):
        credible_incidence(np.array([1, 2]), np.array([1]), 256)


def test_incidence_is_power_limited_not_effect_limited():
    """The SAME multiplicative effect is invisible on a benchmark with a low base rate.

    This is the whole objection to reading "N% of OOD problems improved" as a transfer measure.
    """
    easy = np.full(200, 80)   # base solves 31% of samples
    hard = np.full(200, 2)    # base solves 0.8% of samples
    ratio = 1.6
    e = incidence_under_transfer(easy, 256, ratio, reps=12, seed=0)
    h = incidence_under_transfer(hard, 256, ratio, reps=12, seed=0)
    assert e["mean_improved_frac"] > 0.5
    assert h["mean_improved_frac"] < 0.1


def test_incidence_vs_full_transfer_reads_full_transfer_as_one():
    """Two benchmarks, one multiplicative effect, different difficulty -> statistic ~= 1.

    The effect transfers PERFECTLY by construction (both benchmarks get exactly 2x), yet the
    naive incidence reading calls it ~14% transfer. That gap is the whole point of the statistic.
    """
    rng = np.random.default_rng(0)
    id_base = rng.binomial(256, 0.30, 300)
    ood_base = rng.binomial(256, 0.08, 300)
    id_rl = rng.binomial(256, 0.60, 300)
    ood_rl = rng.binomial(256, 0.16, 300)
    out = incidence_vs_full_transfer(id_base, id_rl, ood_base, ood_rl, n=256, reps=12)
    assert out["raw"] < 0.25                     # the naive reading says "barely transfers"
    assert out["statistic"] == pytest.approx(1.0, abs=0.35)
    assert out["lo"] <= out["statistic"] <= out["hi"]


def test_the_statistic_is_the_ood_incidence_over_the_ceiling_with_the_id_arm_cancelling():
    """Documented algebraic identity: the ID incidence plays no part beyond the rate ratio."""
    rng = np.random.default_rng(3)
    id_base, id_rl = rng.binomial(256, 0.30, 200), rng.binomial(256, 0.45, 200)
    ood_base, ood_rl = rng.binomial(256, 0.08, 200), rng.binomial(256, 0.12, 200)
    out = incidence_vs_full_transfer(id_base, id_rl, ood_base, ood_rl, n=256, reps=8)
    assert out["statistic"] == pytest.approx(
        out["ood_incidence"] / out["ood_incidence_at_full_transfer"], rel=1e-12)


def test_recovery_curve_is_monotone_and_convex_so_the_statistic_is_not_a_percentage():
    """The calibration that stops anyone reading the statistic as a transfer fraction.

    Monotone in the true transfer, so it is a valid test statistic; but a true half-transfer
    reads far below a half, so it is not an estimate of one.
    """
    rng = np.random.default_rng(0)
    ood_base = rng.binomial(256, 0.08, 300)
    rows = recovery_curve(ood_base, n=256, rate_ratio=2.0, taus=(0.0, 0.5, 1.0), reps=6)
    by_tau = {t: m for t, m, _, _ in rows}
    assert by_tau[0.0] < by_tau[0.5] < by_tau[1.0]
    assert by_tau[1.0] == pytest.approx(1.0, abs=0.35)
    assert by_tau[0.5] < 0.4               # a true 0.50 does NOT read as 0.50


def test_incidence_under_transfer_refuses_a_benchmark_the_model_does_not_fit():
    """Clipping at p=1 silently truncates the multiplicative model on an easy benchmark."""
    easy = np.full(100, 200)               # base already solves 78% of samples
    with pytest.raises(ValueError, match="clip"):
        incidence_under_transfer(easy, 256, rate_ratio=2.0, reps=4)
    out = incidence_under_transfer(np.full(100, 8), 256, rate_ratio=2.0, reps=4)
    assert out["clipped_frac"] == 0.0


def test_tau_ratio_of_means_agrees_with_the_mean_of_ratios_when_effects_are_stable():
    res = repeated_transfer({"a": _flat(40)}, {"a": _flat(80)},
                            {"a": _flat(40)}, {"a": _flat(60)}, n=256, reps=8)
    assert tau_ratio_of_means(res)["tau_pp"] == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [(-1, 10, 5, 10), (11, 10, 5, 10), (5, 10, 11, 10), (5, 0, 0, 10)])
def test_fisher_exact_p_rejects_impossible_tables(bad):
    with pytest.raises(ValueError):
        fisher_exact_p(*bad)


@pytest.mark.parametrize("args,expected", [
    ((10, 1024, 40, 1024), 1.9113517789629852e-05),
    ((3, 1024, 0, 1024), 0.24963361016121155),
    ((512, 1024, 600, 1024), 1.1272882372642939e-04),
])
def test_fisher_exact_p_at_the_pooled_budget(args, expected):
    """n=1024 is the budget the paper pools to; lgamma error grows with n, so pin it here.

    Reference values from scipy.stats.fisher_exact, which is not a project dependency. The
    tolerance is 2e-12 rather than the 1e-13 that holds at n=256 (docs/results-audit.md C4).
    """
    assert fisher_exact_p(*args) == pytest.approx(expected, abs=2e-12)
