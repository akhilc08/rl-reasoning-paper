import numpy as np
import pandas as pd
import pytest

from passk.analysis.portfolio import (alloc_greedy, alloc_proportional, alloc_uniform,
                                      cell_disagreement, cell_rates, cells_from_frame,
                                      cell_sensitivity, check_allocation, compare, log_miss,
                                      portfolio_pass_at_k, repeated_compare, same_policy_null,
                                      select_single_cell, sensitivity_over_training)
from passk.analysis.surface import pass_at_k

N = 64
TEMPS = (0.6, 0.8, 1.0, 1.2)


def _cells(spec, size=None):
    """{name: per-problem count vector} from {name: list-or-scalar of counts}."""
    size = size or max(len(v) for v in spec.values() if np.ndim(v))
    return {k: np.full(size, v, dtype=int) if not np.ndim(v) else np.asarray(v, dtype=int)
            for k, v in spec.items()}


def _frame(spec, n=N, temps=TEMPS, n_problems=20):
    """A long surface frame: {model: {temperature: count}} -> rows with problem_id/model/n/c."""
    return pd.DataFrame([{"problem_id": f"p{i:03d}", "model": m, "temperature": t,
                          "top_p": 1.0, "min_p": 0.0, "n": n, "c": c}
                         for m, per_t in spec.items() for t, c in per_t.items()
                         for i in range(n_problems)])


# --- the estimator: one cell must reproduce the reference implementation exactly -------------

@pytest.mark.parametrize("k", [1, 2, 7, 32])
def test_single_cell_portfolio_equals_pass_at_k(k):
    c = np.arange(0, N + 1)
    cells = {"only": c}
    assert np.allclose(portfolio_pass_at_k(cells, N, {"only": k}), pass_at_k(c, N, k), atol=1e-12)


def test_log_miss_is_the_log_of_one_minus_pass_at_k():
    c = np.array([0, 1, 5, 30, 63])
    got = np.exp(log_miss(c, N, 8))
    assert np.allclose(got, 1.0 - pass_at_k(c, N, 8), atol=1e-12)


def test_a_cell_with_no_correct_samples_never_contributes():
    """c = 0 must give miss probability exactly 1, at every k, with no floating-point drift."""
    assert np.all(log_miss(np.zeros(5, int), N, 32) == 0.0)


def test_a_cell_with_fewer_than_k_wrong_samples_is_certain_success():
    c = np.array([N - 3, N])
    assert np.all(np.isneginf(log_miss(c, N, 8)))
    assert np.allclose(portfolio_pass_at_k({"a": c}, N, {"a": 8}), 1.0)


def test_zero_draws_is_a_no_op_cell():
    c = np.array([3, 10, 40])
    assert np.allclose(portfolio_pass_at_k({"a": c, "b": c}, N, {"a": 4, "b": 0}),
                       portfolio_pass_at_k({"a": c}, N, {"a": 4}))


def test_cells_multiply_independently():
    """Two cells at 4 draws each must equal the product of their individual miss probabilities."""
    a, b = np.array([5, 20]), np.array([9, 1])
    both = portfolio_pass_at_k({"a": a, "b": b}, N, {"a": 4, "b": 4})
    expect = 1.0 - (1.0 - pass_at_k(a, N, 4)) * (1.0 - pass_at_k(b, N, 4))
    assert np.allclose(both, expect, atol=1e-12)


def test_log_miss_rejects_out_of_range_counts_and_budgets():
    with pytest.raises(ValueError):
        log_miss(np.array([N + 1]), N, 4)
    with pytest.raises(ValueError):
        log_miss(np.array([1]), N, N + 1)


def test_idx_selects_problems_and_preserves_pairing():
    c = np.arange(0, 10)
    v = portfolio_pass_at_k({"a": c}, N, {"a": 4}, idx=[2, 5])
    assert np.allclose(v, pass_at_k(np.array([2, 5]), N, 4))


# --- the budget guard: the failure mode this module exists to prevent ------------------------

def test_check_allocation_rejects_an_unmatched_budget():
    with pytest.raises(ValueError, match="matched budget"):
        check_allocation({"a": 4, "b": 4}, N, k=4)


def test_check_allocation_rejects_k_above_half_of_n():
    check_allocation({"a": N // 2}, N, k=N // 2)
    with pytest.raises(ValueError, match="coverage"):
        check_allocation({"a": N // 2 + 1}, N, k=N // 2 + 1)


def test_check_allocation_rejects_unknown_cells_and_negative_draws():
    with pytest.raises(ValueError, match="do not exist"):
        check_allocation({"ghost": 4}, N, 4, cells={"a": np.zeros(3, int)})
    with pytest.raises(ValueError, match="non-negative"):
        check_allocation({"a": 6, "b": -2}, N, 4)


# --- allocation rules -----------------------------------------------------------------------

def test_uniform_spends_the_whole_budget_evenly():
    alloc = alloc_uniform(_cells({"a": 1, "b": 1, "c": 1}, size=4), N, [0, 1], k=10)
    assert sum(alloc.values()) == 10
    assert sorted(alloc.values()) == [3, 3, 4]


def test_proportional_follows_calibration_solve_rates():
    cells = _cells({"good": 40, "bad": 4}, size=6)
    assert cell_rates(cells, N)["good"] == 40 / N
    alloc = alloc_proportional(cells, N, np.arange(6), k=22)
    assert alloc["good"] == 20 and alloc["bad"] == 2


def test_proportional_ignores_a_cell_that_solves_nothing():
    alloc = alloc_proportional(_cells({"live": 10, "dead": 0}, size=6), N, np.arange(6), k=8)
    assert alloc == {"live": 8}


def test_greedy_puts_everything_in_one_cell_when_cells_are_identical_and_disjointness_is_absent():
    """With one strictly dominant cell and no complementarity, spreading cannot help."""
    cells = _cells({"strong": 30, "weak": 1}, size=8)
    alloc = alloc_greedy(cells, N, np.arange(8), k=6)
    assert alloc == {"strong": 6}


def test_greedy_spreads_when_cells_solve_disjoint_problems():
    """Half the problems are only solvable in cell A, half only in cell B: the optimum is a split."""
    a = np.array([20] * 10 + [0] * 10)
    b = np.array([0] * 10 + [20] * 10)
    alloc = alloc_greedy({"a": a, "b": b}, N, np.arange(20), k=8)
    assert alloc == {"a": 4, "b": 4}
    split = portfolio_pass_at_k({"a": a, "b": b}, N, alloc).mean()
    assert split > portfolio_pass_at_k({"a": a, "b": b}, N, {"a": 8}).mean()


def test_greedy_only_sees_the_calibration_positions_it_is_given():
    a = np.array([20] * 10 + [0] * 10)
    b = np.array([0] * 10 + [20] * 10)
    assert alloc_greedy({"a": a, "b": b}, N, np.arange(0, 10), k=4) == {"a": 4}
    assert alloc_greedy({"a": a, "b": b}, N, np.arange(10, 20), k=4) == {"b": 4}


def test_every_rule_spends_exactly_the_budget():
    cells = _cells({"a": 30, "b": 12, "c": 3}, size=12)
    for rule in (alloc_uniform, alloc_proportional, alloc_greedy):
        alloc = rule(cells, N, np.arange(12), k=7)
        assert sum(alloc.values()) == 7, rule.__name__


def test_allocations_are_deterministic():
    cells = _cells({"a": 10, "b": 10, "c": 10}, size=12)
    for rule in (alloc_uniform, alloc_proportional, alloc_greedy):
        assert rule(cells, N, np.arange(12), 5) == rule(cells, N, np.arange(12), 5)


# --- baselines and the comparison -----------------------------------------------------------

def test_select_single_cell_picks_the_best_cell_on_the_given_positions():
    a = np.array([20] * 10 + [0] * 10)
    b = np.array([0] * 10 + [20] * 10)
    assert select_single_cell({"a": a, "b": b}, N, np.arange(0, 10), 4)[0] == "a"
    assert select_single_cell({"a": a, "b": b}, N, np.arange(10, 20), 4)[0] == "b"


def test_compare_refuses_overlapping_calibration_and_eval():
    cells = _cells({"a": 10, "b": 10}, size=10)
    with pytest.raises(ValueError, match="circular"):
        compare(cells, N, 4, calib_idx=[0, 1, 2], eval_idx=[2, 3, 4])


def test_compare_finds_the_gain_when_cells_are_complementary():
    """Alternating problems solvable in only one cell: every rule must beat the best single cell."""
    a = np.array([20 if i % 2 == 0 else 0 for i in range(40)])
    b = np.array([0 if i % 2 == 0 else 20 for i in range(40)])
    res = compare({"a": a, "b": b}, N, 8, np.arange(0, 12), np.arange(12, 40), reps=200)
    for row in res["rows"]:
        assert row["gain_vs_honest"][0] > 0, row["rule"]
        assert row["gain_vs_honest"][1] > 0, row["rule"]  # lower bound clears zero


def test_compare_reports_no_gain_when_one_cell_dominates_everywhere():
    """A strictly better cell everywhere: spreading must LOSE, and the module must say so."""
    cells = _cells({"strong": 30, "weak": 2}, size=40)
    res = compare(cells, N, 8, np.arange(0, 12), np.arange(12, 40), reps=200)
    by = {r["rule"]: r for r in res["rows"]}
    assert by["uniform"]["gain_vs_honest"][0] < 0
    assert by["greedy"]["gain_vs_honest"][0] == pytest.approx(0.0, abs=1e-12)
    assert res["honest_cell"] == "strong"


def test_compare_reports_both_baselines_and_the_selection_premium():
    """The oracle cell is chosen in-sample, so it can never be worse than the honest one."""
    a = np.array([20] * 20 + [0] * 20)
    b = np.array([1] * 20 + [19] * 20)
    res = compare({"a": a, "b": b}, N, 8, np.arange(0, 12), np.arange(12, 40), reps=200)
    assert res["selection_premium"] >= 0
    assert res["oracle_pass_at_k"] >= res["honest_pass_at_k"]
    assert "generation variance" in res["caveat"]


def test_compare_rows_carry_a_matched_budget_allocation():
    cells = _cells({"a": 20, "b": 8, "c": 2}, size=40)
    res = compare(cells, N, 6, np.arange(0, 12), np.arange(12, 40), reps=50)
    for row in res["rows"]:
        assert sum(row["alloc"].values()) == 6


def test_repeated_compare_varies_the_split_and_reports_selection_stability():
    a = np.array([20 if i % 2 == 0 else 0 for i in range(40)])
    b = np.array([0 if i % 2 == 0 else 20 for i in range(40)])
    ids = [f"p{i:03d}" for i in range(40)]
    res = repeated_compare({"a": a, "b": b}, N, 8, ids, reps=5)
    assert res["gains"]["greedy"].shape == (5,)
    assert res["gains"]["greedy"].mean() > 0
    assert sum(res["honest_cell_counts"].values()) == 5


# --- overlap structure and its null ---------------------------------------------------------

def test_disagreement_is_zero_for_identical_cells():
    d = cell_disagreement(_cells({"a": 20, "b": 20}, size=30), N, k=8)
    assert d["disputed"] == 0.0
    assert d["mean_spread"] == pytest.approx(0.0)


def test_disagreement_finds_fully_disjoint_cells():
    """Half the problems solved only by a, half only by b: every problem is disputed."""
    a = np.array([40] * 10 + [0] * 10)
    b = np.array([0] * 10 + [40] * 10)
    d = cell_disagreement({"a": a, "b": b}, N, k=8)
    assert d["disputed"] == 1.0
    assert d["all_solve"] == 0.0 and d["none_solve"] == 0.0
    assert d["union_gain"] == pytest.approx(0.5, abs=1e-3)  # each cell is at pass@8 = 0.9998


def test_disagreement_counts_problems_nobody_solves():
    cells = _cells({"a": np.array([40] * 10 + [0] * 10), "b": np.array([40] * 10 + [0] * 10)})
    d = cell_disagreement(cells, N, k=8)
    assert d["none_solve"] == 0.5 and d["all_solve"] == 0.5 and d["disputed"] == 0.0


def test_union_gain_is_never_negative_and_the_union_dominates_the_best_cell():
    rng = np.random.default_rng(0)
    cells = {f"c{i}": rng.integers(0, N + 1, 50) for i in range(3)}
    d = cell_disagreement(cells, N, k=16)
    assert d["union_mean"] >= d["best_cell_mean"]
    assert d["union_gain"] >= 0


def test_disagreement_needs_two_cells():
    with pytest.raises(ValueError):
        cell_disagreement(_cells({"a": 10}, size=5), N, k=4)


def test_same_policy_null_reproduces_the_statistic_on_resampled_cells():
    c = np.full(60, N // 2)
    vals = same_policy_null(c, N, 3, lambda cells: cell_disagreement(cells, N, 4)["mean_spread"],
                            reps=20, seed=0)
    assert vals.shape == (20,) and np.all(vals > 0)  # identical policies still differ at finite n


def test_same_policy_null_is_seeded_and_reproducible():
    c = np.full(30, 10)
    f = lambda cells: cell_disagreement(cells, N, 4)["union_gain"]
    assert np.allclose(same_policy_null(c, N, 3, f, reps=10, seed=1),
                       same_policy_null(c, N, 3, f, reps=10, seed=1))


def test_same_policy_null_reports_a_positive_gain_for_a_procedure_that_selects_on_noise():
    """The point of the control: cell selection plus fitting manufactures gain out of nothing."""
    rng = np.random.default_rng(3)
    c = rng.integers(5, N - 5, 60)
    calib, ev = np.arange(0, 20), np.arange(20, 60)

    def gain(cells):
        honest, _ = select_single_cell(cells, N, calib, 8)
        alloc = alloc_greedy(cells, N, calib, 8)
        return float((portfolio_pass_at_k(cells, N, alloc, ev)
                      - portfolio_pass_at_k(cells, N, {honest: 8}, ev)).mean())

    assert same_policy_null(c, N, 3, gain, reps=40, seed=0).mean() > 0


def test_same_policy_null_validates_its_inputs():
    with pytest.raises(ValueError):
        same_policy_null(np.array([N + 1]), N, 3, lambda cells: 0.0, reps=2)
    with pytest.raises(ValueError):
        same_policy_null(np.array([1]), N, 1, lambda cells: 0.0, reps=2)


# --- cell sensitivity and its curve over training --------------------------------------------

def test_level_sensitivity_is_zero_for_a_policy_whose_cells_are_identical():
    s = cell_sensitivity(_cells({"a": 20, "b": 20, "c": 20}, size=30), N, k=12)
    assert s["level_pp"] == pytest.approx(0.0)
    assert s["level_ratio"] == pytest.approx(1.0)


def test_spreading_over_identical_cells_costs_the_without_replacement_advantage():
    """A small structural bias AGAINST spreading, and the reason the null is not centred on zero.

    k draws from ONE recorded pool are without replacement and so cannot repeat; the same k split
    across pools can. Identical cells therefore mix to slightly LESS than the single cell, with
    no complementarity involved. It shrinks with the pool: 0.33 pp at n=64, under 0.27 pp at
    n=256, and the same-policy null absorbs it because the null mixes cells that differ by
    nothing but noise.
    """
    s = cell_sensitivity(_cells({"a": 20, "b": 20, "c": 20}, size=30), N, k=12)
    assert -1.0 < s["mix_pp"] < 0.0
    null = same_policy_null(np.full(30, 20), N, 3,
                            lambda cs: cell_sensitivity(cs, N, 12)["mix_pp"], reps=30)
    assert null.mean() < 0.0


def test_level_sensitivity_measures_the_gap_between_the_best_and_worst_cell():
    s = cell_sensitivity(_cells({"good": 40, "bad": 2}, size=30), N, k=8)
    good = pass_at_k(np.full(30, 40), N, 8).mean()
    bad = pass_at_k(np.full(30, 2), N, 8).mean()
    assert s["level_pp"] == pytest.approx((good - bad) * 100)
    assert s["level_ratio"] == pytest.approx((1 - bad) / (1 - good))


def test_mixing_gain_is_negative_when_cells_differ_only_in_quality():
    """No complementarity, just a worse cell: spending half the budget there must cost."""
    s = cell_sensitivity(_cells({"good": 40, "bad": 2}, size=30), N, k=8)
    assert s["mix_pp"] < 0 and s["mix_ratio"] < 0


def test_mixing_gain_is_positive_when_cells_are_complementary():
    a = np.array([30] * 15 + [0] * 15)
    b = np.array([0] * 15 + [30] * 15)
    s = cell_sensitivity({"a": a, "b": b}, N, k=8)
    assert s["level_pp"] == pytest.approx(0.0, abs=1e-9)   # equal quality
    assert s["mix_pp"] > 0 and s["mix_ratio"] > 0          # different problems


def test_the_two_scales_differ_by_exactly_the_coverage_level():
    """Why neither scale normalises: the ratio IS the point gain divided by remaining headroom.

    So two policies with the identical point gain report different ratios purely because one is
    closer to its ceiling. This identity is the confound, stated exactly.
    """
    cells = {"a": np.array([30] * 15 + [2] * 15), "b": np.array([2] * 15 + [30] * 15)}
    s = cell_sensitivity(cells, N, 8)
    assert s["mix_ratio"] == pytest.approx((s["mix_pp"] / 100.0) / (1.0 - s["best_mean"]))


def test_ratios_are_nan_when_the_best_cell_never_fails():
    s = cell_sensitivity(_cells({"a": N, "b": N - 1}, size=10), N, k=4)
    assert np.isnan(s["level_ratio"]) and np.isnan(s["mix_ratio"])


def test_sensitivity_refuses_a_budget_it_cannot_spread():
    with pytest.raises(ValueError, match="matched depth"):
        cell_sensitivity(_cells({"a": 10, "b": 10, "c": 10}, size=5), N, k=2)


def test_sensitivity_needs_two_cells():
    with pytest.raises(ValueError):
        cell_sensitivity(_cells({"a": 10}, size=5), N, k=4)


def test_training_curve_reports_an_excess_over_each_stage_own_null():
    """A stage whose cells are genuinely complementary must show excess above its own null."""
    flat = _cells({"a": 20, "b": 20}, size=40)
    split = {"a": np.array([30] * 20 + [0] * 20), "b": np.array([0] * 20 + [30] * 20)}
    rows = sensitivity_over_training({"early": split, "late": flat}, N, k=8, reps=30)
    by = {r["stage"]: r for r in rows}
    assert [r["stage"] for r in rows] == ["early", "late"]  # caller's order is preserved
    assert by["early"]["excess"]["mix_pp"] > by["late"]["excess"]["mix_pp"]
    assert by["late"]["excess"]["mix_pp"] == pytest.approx(0.0, abs=0.5)
    lo, hi = by["late"]["null"]["mix_pp"][1:]
    assert lo <= by["late"]["mix_pp"] <= hi


def test_training_curve_refuses_a_stage_with_only_one_cell():
    """The trajectory bundle's actual shape: `boxed` exists at base and step150 only, so every
    intermediate step has a single cell and no cell axis at all."""
    with pytest.raises(ValueError, match="single cell"):
        sensitivity_over_training({"base": _cells({"abel": 10, "boxed": 12}, size=10),
                                   "step60": _cells({"abel": 10}, size=10)}, N, k=8, reps=5)


def test_training_curve_handles_the_two_stage_two_cell_comparison():
    """The comparison the trajectory bundle can actually support: base vs step150, m = 2."""
    base = _cells({"abel": 30, "boxed": 4}, size=20)   # formats far apart, as at the base model
    late = _cells({"abel": 20, "boxed": 20}, size=20)  # RL has equalised them
    rows = sensitivity_over_training({"base": base, "step150": late}, N, k=8, reps=20)
    assert [r["n_cells"] for r in rows] == [2, 2]
    assert rows[0]["excess"]["level_pp"] > rows[1]["excess"]["level_pp"]


def test_training_curve_refuses_stages_with_different_cell_counts():
    """More cells means a bigger null, so an uneven curve would decay for combinatorial reasons."""
    with pytest.raises(ValueError, match="different cell counts"):
        sensitivity_over_training({"a": _cells({"x": 10, "y": 10}, size=10),
                                   "b": _cells({"x": 10, "y": 10, "z": 10}, size=10)},
                                  N, k=8, reps=5)


def test_the_null_grows_with_the_number_of_cells():
    """Why the guard above exists: identical policies look more sensitive with more cells."""
    c = np.full(60, 20)
    f = lambda cells: cell_sensitivity(cells, N, 8)["level_pp"]
    assert same_policy_null(c, N, 6, f, reps=40).mean() > same_policy_null(c, N, 2, f, reps=40).mean()


def test_median_reference_keeps_the_null_off_the_best_cell():
    """The null must not be seeded from the in-sample best cell, or it inherits that bias."""
    cells = _cells({"a": 5, "b": 20, "c": 40}, size=30)
    rows = sensitivity_over_training({"s": cells}, N, k=8, reps=20)
    assert rows[0]["null"]["level_pp"][0] < rows[0]["level_pp"]  # real gap exceeds the noise gap


# --- building cells from a surface frame ----------------------------------------------------

def test_cells_from_frame_keys_on_the_requested_axes():
    df = _frame({"base": {0.6: 10, 1.0: 4}, "rl": {0.6: 20, 1.0: 18}})
    cells, ids, n = cells_from_frame(df, by=("model", "temperature"))
    assert n == N and len(ids) == 20
    assert set(cells) == {("base", 0.6), ("base", 1.0), ("rl", 0.6), ("rl", 1.0)}
    assert np.all(cells[("rl", 0.6)] == 20)


def test_cells_from_frame_rejects_unpaired_cells():
    df = _frame({"base": {0.6: 10}, "rl": {0.6: 20}})
    df = df[~((df["model"] == "rl") & (df["problem_id"] == "p000"))]
    with pytest.raises(ValueError, match="unpaired"):
        cells_from_frame(df, by=("model", "temperature"))


def test_cells_from_frame_rejects_mixed_sample_depth():
    df = pd.concat([_frame({"a": {0.6: 10}}, n=64), _frame({"b": {0.6: 10}}, n=32)])
    with pytest.raises(ValueError, match="different sample depths"):
        cells_from_frame(df, by=("model", "temperature"))


def test_cells_from_frame_supports_a_single_axis():
    df = _frame({"base": {0.6: 10}, "rl": {0.6: 20}})
    cells, _, _ = cells_from_frame(df[df["temperature"] == 0.6], by=("model",))
    assert set(cells) == {"base", "rl"}
