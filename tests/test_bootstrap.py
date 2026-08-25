import pytest
from passk.analysis.bootstrap import (
    aggregate_curve,
    paired_bootstrap,
    paired_condition_contrast,
    holm_correction,
)

def test_aggregate_curve_is_mean_over_problems():
    # two problems, both (n=4, c=2) -> pass@1 = 0.5 each -> mean 0.5
    curve = aggregate_curve([(4, 2), (4, 2)], ks=[1, 2])
    assert curve[1] == pytest.approx(0.5)

def test_paired_bootstrap_area_positive_when_base_dominates():
    # base solves more per problem than RL at every problem -> area > 0 with CI > 0
    base_pp = [(8, 6)] * 40   # pass@1 = 0.75
    rl_pp = [(8, 3)] * 40     # pass@1 = 0.375
    out = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8],
                           statistic="area", B=200, seed=0)
    assert out["point"] > 0
    assert out["lo"] is not None and out["lo"] <= out["point"] <= out["hi"]

def test_paired_bootstrap_is_deterministic_with_seed():
    base_pp = [(8, 5)] * 20
    rl_pp = [(8, 4)] * 20
    a = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8], statistic="area", B=100, seed=7)
    b = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8], statistic="area", B=100, seed=7)
    assert a == b

def test_paired_bootstrap_large_k_delta_statistic():
    # n=16 so k=8 < n. (At k == n the pass@k curve saturates to 1.0 for any c >= 1,
    # so base and RL would both be 1.0 and the delta would be exactly 0.)
    base_pp = [(16, 7)] * 30
    rl_pp = [(16, 2)] * 30
    out = paired_bootstrap(base_pp, rl_pp, ks=[1, 8], statistic="large_k_delta:8",
                           B=100, seed=1)
    assert out["point"] > 0

def test_paired_bootstrap_handles_multiple_seeds():
    # each problem carries 3 seeds; base dominates rl at every seed -> area > 0.
    # exercises the seed-resampling axis (ADR-0004 rev #2: bootstrap over problems AND seeds).
    base_pp = [[(8, 6), (8, 7), (8, 5)]] * 20
    rl_pp = [[(8, 2), (8, 3), (8, 1)]] * 20
    out = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8], statistic="area",
                           B=100, seed=0)
    assert out["point"] > 0
    assert out["lo"] is not None

def test_paired_bootstrap_length_mismatch_raises():
    with pytest.raises(ValueError):
        paired_bootstrap([(8, 4)], [(8, 4), (8, 3)], ks=[1], statistic="area")

def test_holm_correction_known_values():
    # pvals [0.01, 0.04, 0.03] -> Holm-adjusted [0.03, 0.06, 0.06]
    adj = holm_correction([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])

def test_holm_caps_at_one():
    adj = holm_correction([0.9, 0.95])
    assert all(a <= 1.0 for a in adj)


# --- bootstrap p-value (audit T1.3: claims need a significance test, not just a CI) ---

def test_area_pvalue_small_when_base_strongly_dominates():
    base_pp = [(8, 7)] * 40
    rl_pp = [(8, 1)] * 40
    out = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8], statistic="area", B=300, seed=0)
    assert out["p"] is not None and out["p"] < 0.05


def test_crossing_pvalue_is_none():
    # crossing drops no-crossing replicates, so a bootstrap p on it would be selection-biased;
    # the API returns None to force area/large_k_delta as the inferential statistic (T1.5).
    base_pp, rl_pp = [(8, 4)] * 20, [(8, 4)] * 20
    out = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8], statistic="crossing", B=50, seed=0)
    assert out["p"] is None


# --- run-level cluster bootstrap (audit C1: seeds are runs, not per-problem draws) ---

def test_multi_seed_cluster_bootstrap_runs_and_signs_correctly():
    # rectangular problem x seed grid; base dominates rl at every seed -> area > 0, p small.
    base_pp = [[(8, 6), (8, 7), (8, 5)]] * 25
    rl_pp = [[(8, 2), (8, 1), (8, 3)]] * 25
    out = paired_bootstrap(base_pp, rl_pp, ks=[1, 2, 4, 8], statistic="area", B=200, seed=0)
    assert out["point"] > 0 and out["p"] < 0.05


# --- condition contrast: the headline difference-of-differences (audit T1.1) ---

def test_condition_contrast_positive_when_a_collapses_more():
    # rl_a collapses hard, rl_b barely -> area(base,rl_a) > area(base,rl_b) -> contrast > 0.
    base = [(8, 6)] * 40
    rl_a = [(8, 1)] * 40   # big collapse
    rl_b = [(8, 5)] * 40   # small collapse
    out = paired_condition_contrast(base, rl_a, rl_b, ks=[1, 2, 4, 8], statistic="area",
                                    B=300, seed=0)
    assert out["point"] > 0
    assert out["p"] is not None and out["p"] < 0.05


def test_condition_contrast_is_zero_for_identical_conditions():
    # same RL model in both arms -> no difference -> contrast 0, not significant.
    base = [(8, 6)] * 30
    rl = [(8, 3)] * 30
    out = paired_condition_contrast(base, rl, rl, ks=[1, 2, 4, 8], statistic="area",
                                    B=200, seed=0)
    assert out["point"] == pytest.approx(0.0)
    assert out["p"] == pytest.approx(1.0)


def test_condition_contrast_length_mismatch_raises():
    with pytest.raises(ValueError):
        paired_condition_contrast([(8, 4)], [(8, 4)], [(8, 4), (8, 3)], ks=[1], statistic="area")


def test_holm_wired_to_a_contrast_family():
    # the multiple-comparison correction must actually be CALLED on a family of contrasts
    # (audit T1.3: holm_correction previously had zero callers). End-to-end smoke.
    base = [(8, 6)] * 40
    families = {
        "C4-C0": ([(8, 1)] * 40, [(8, 5)] * 40),   # real difference
        "C2-C0": ([(8, 5)] * 40, [(8, 5)] * 40),   # no difference
    }
    pvals = [paired_condition_contrast(base, a, b, ks=[1, 2, 4, 8], B=200, seed=0)["p"]
             for a, b in families.values()]
    adj = holm_correction(pvals)
    assert len(adj) == 2 and all(0.0 <= a <= 1.0 for a in adj)
