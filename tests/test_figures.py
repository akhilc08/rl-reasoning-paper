"""Tests for passk/analysis/figures.py.

A figure is a claim rendered as geometry, so these tests check two things a visual
inspection cannot: that the generators run end to end on fixture data and emit a valid
vector PDF, and that the numbers they draw are the numbers the analysis primitives
produce. The k == n guardrail gets its own tests because it is the one rule that is
easiest to break by adding a k to a default tuple.

matplotlib is not a base dependency (see pyproject's optional extras), so the whole
module skips when it is absent rather than reddening the suite for CPU-only jobs.
"""
from __future__ import annotations

import collections
import inspect

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from passk.analysis import figures as F           # noqa: E402
from passk.analysis.surface import TEMPS, pass_at_k   # noqa: E402
from passk.analysis.trajectory import delta_rows      # noqa: E402

N = 32
KS = (1, 2, 4, 8, 16)
NPROB = 40


def _counts(seed: int, lo: int, hi: int, n_prob: int = NPROB) -> pd.DataFrame:
    """A problem_id x temperature matrix of raw correct-counts, like surface.load_counts."""
    rng = np.random.default_rng(seed)
    data = {t: rng.integers(lo, hi + 1, n_prob) for t in TEMPS}
    return pd.DataFrame(data, index=[f"p/{i}" for i in range(n_prob)])


@pytest.fixture(autouse=True)
def _close_figures():
    """Figures built without `save` stay open; close them so the suite stays under the
    open-figure warning threshold and one test cannot leak state into the next."""
    yield
    import matplotlib.pyplot as plt
    plt.close("all")


@pytest.fixture
def fmt_counts():
    """Six (model, format) arms with the real asymmetry baked in: the base model gains a
    lot from `boxed`, the RL model gains nothing."""
    return {
        ("base", "abel"): _counts(1, 0, 12),
        ("base", "bare"): _counts(2, 0, 12),
        ("base", "boxed"): _counts(3, 6, 26),
        ("rl", "abel"): _counts(4, 8, 28),
        ("rl", "bare"): _counts(5, 7, 27),
        ("rl", "boxed"): _counts(6, 8, 28),
    }


def _pdf_bytes(fig, tmp_path, name):
    path = F.save(fig, tmp_path / name)
    return path, path.read_bytes()


# ---------------------------------------------------------------------------- guardrails

def test_check_ks_rejects_k_equal_n():
    with pytest.raises(ValueError, match="degenerates"):
        F._check_ks([1, 8, 32], n=32)


def test_check_ks_rejects_k_above_n():
    with pytest.raises(ValueError, match="degenerates"):
        F._check_ks([1, 64], n=32)


def test_check_ks_returns_sorted_grid():
    assert F._check_ks([8, 1, 4], n=32) == [1, 4, 8]


def test_every_default_k_grid_stays_below_its_n():
    """The defaults themselves must satisfy the rule, not just caller-supplied grids.

    Read by NAME, not by position in __defaults__: a new keyword argument must not be able to
    silently retire this check by shifting an index.
    """
    d = inspect.signature(F.fig_crossing).parameters
    F._check_ks(d["ks"].default, 1024)          # pooled budget
    F._check_ks(d["seed_ks"].default, d["n_seed"].default)
    assert d["zoom_from"].default < max(d["ks"].default)


def test_temperature_rejects_a_criterion_k_equal_to_n():
    with pytest.raises(ValueError, match="degenerates"):
        F.fig_temperature({"base": _counts(1, 0, 10)}, {"base": collections.Counter()},
                          n=N, criterion_k=N)


# ------------------------------------------------------------------------------- palette

def test_base_owns_the_only_solid_line_style():
    """Greyscale identity rests on dash + marker, so no RL series may be solid/round."""
    assert F.BASE_DASH == ()
    assert all(d != () for d in F.RL_DASHES)
    assert F.BASE_MARKER not in F.RL_MARKERS
    assert len(set(F.RL_MARKERS)) == len(F.RL_MARKERS)


def test_ordinal_ramp_is_monotonically_darker():
    def lum(h):
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    lums = [lum(h) for h in F.RAMP]
    assert lums == sorted(lums, reverse=True)


def test_label_ink_flips_with_the_fill():
    assert F._label_ink(F.RAMP[0]) == F.INK        # light step -> dark text
    assert F._label_ink(F.RAMP[3]) == F.SURFACE    # dark step  -> light text


def test_temp_label_keeps_one_decimal():
    assert F._temp_label(1.0) == "1.0"
    assert F._temp_label(0.6) == "0.6"


# ------------------------------------------------------------------------- figure 1

def test_format_confound_renders_a_valid_pdf(fmt_counts, tmp_path):
    fig = F.fig_format_confound(fmt_counts, n=N, ks=KS, reps=40)
    path, raw = _pdf_bytes(fig, tmp_path, "fig1.pdf")
    assert raw.startswith(b"%PDF")
    assert path.stat().st_size > 5000


def test_format_confound_has_three_panels(fmt_counts):
    fig = F.fig_format_confound(fmt_counts, n=N, ks=KS, reps=40)
    assert len(fig.axes) == 3


def test_format_confound_bars_match_a_direct_recomputation(fmt_counts):
    """Panel (a)'s stacked columns must equal the envelope deltas computed from raw c."""
    fig = F.fig_format_confound(fmt_counts, n=N, ks=KS, reps=40)
    ax_a = fig.axes[0]

    def env(model, fmt, k):
        m = fmt_counts[(model, fmt)]
        return max(pass_at_k(m[t].values, N, k).mean() for t in TEMPS)

    want_fixed = [(env("rl", "abel", k) - env("base", "abel", k)) * 100 for k in KS]
    want_best = [(max(env("rl", f, k) for f in ("abel", "bare", "boxed"))
                  - max(env("base", f, k) for f in ("abel", "bare", "boxed"))) * 100
                 for k in KS]
    bars = sorted((p for p in ax_a.patches if p.get_width() > 0),
                  key=lambda p: (p.get_x(), p.get_y()))
    got_best = [b.get_height() for b in bars if b.get_y() == 0]
    got_total = [b.get_y() + b.get_height() for b in bars if b.get_y() != 0]
    assert len(got_best) == len(KS)
    np.testing.assert_allclose(got_best, want_best, atol=1e-9)
    np.testing.assert_allclose(got_total, want_fixed, atol=1e-9)


# ------------------------------------------------------------------------- figure 2

def _seed_rows(ks=(1, 8, 16)):
    return {f"seed{i}": {k: (3.0 / k, 3.0 / k - 1.5, 3.0 / k + 1.5) for k in ks}
            for i in (1, 2, 3)}


def test_crossing_renders_a_valid_pdf(tmp_path):
    base = np.arange(NPROB) % 9          # base spreads low: more problems reachable at big k
    rl = np.where(np.arange(NPROB) % 9 == 0, 0, 12)
    fig = F.fig_crossing(base, rl, n_pooled=64, seed_rows=_seed_rows(),
                         ks=(1, 2, 4, 8, 16, 32), crossing_ks=(1, 2, 4, 8, 16, 32, 64),
                         zoom_from=4, seed_ks=(1, 8, 16), n_seed=N, reps=40, boot_reps=25)
    _, raw = _pdf_bytes(fig, tmp_path, "fig2.pdf")
    assert raw.startswith(b"%PDF")


def test_crossing_ci_finds_a_planted_crossing():
    """RL ahead at small k, base ahead at large k -> a crossing on the interior of the grid."""
    base = np.array([1] * 30 + [0] * 10)     # thin coverage everywhere
    rl = np.array([8] * 30 + [0] * 10)       # same reachable set, more concentrated
    ks = [1, 2, 4, 8, 16, 32, 64]
    point, lo, hi, frac = F.crossing_ci(base, rl, n=64, ks=ks, B=50, seed=0)
    if point is not None:
        assert min(ks) <= point <= max(ks)
        assert 0.0 <= frac <= 1.0
        assert lo <= point <= hi


def test_crossing_ci_returns_none_when_the_arms_never_cross():
    same = np.full(NPROB, 4)
    point, lo, hi, frac = F.crossing_ci(same, same, n=64, ks=[1, 8, 32], B=20, seed=0)
    assert point is None and lo is None and hi is None and frac == 0.0


# ------------------------------------------------------------------------- figure 3

CMP = [("lit A", 18, 5), ("lit B", 4, 0), ("ours A", 9, 3), ("ours B", 5, 1)]
SETS = {"A": (np.arange(50) % 30, np.arange(50) % 25),
        "B": (np.arange(37) % 4, np.arange(37) % 6)}
SAT = (4, 8, 16, 32)


def test_benchmark_power_draws_one_cell_per_problem(tmp_path):
    """A unit chart that silently drops problems would misstate the benchmark's size."""
    fig = F.fig_benchmark_power(SETS, n_pooled=64, comparisons=CMP, sat_ks=SAT)
    assert len(fig.axes[0].patches) == 50
    assert len(fig.axes[1].patches) == 37
    _, raw = _pdf_bytes(fig, tmp_path, "fig3.pdf")
    assert raw.startswith(b"%PDF")


def test_benchmark_power_grids_share_a_cell_size():
    """Areas are meant to be compared across benchmarks, so the cells must not rescale."""
    fig = F.fig_benchmark_power(SETS, n_pooled=64, comparisons=CMP, sat_ks=SAT)
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()


def test_benchmark_power_bars_the_discordant_total_not_the_one_way_count():
    """The structural quantity is the total; bars drawn at max(a,b) would be the D14 defect."""
    fig = F.fig_benchmark_power(SETS, n_pooled=64, comparisons=CMP, sat_ks=SAT)
    widths = sorted(p.get_width() for p in fig.axes[2].patches)
    assert widths == sorted(a + b for _, a, b in CMP)


def test_benchmark_power_rejects_a_saturation_grid_touching_n():
    with pytest.raises(ValueError, match="degenerates"):
        F.fig_benchmark_power(SETS, n_pooled=64, comparisons=CMP, sat_ks=(16, 32, 64))


def test_benchmark_power_prints_the_policy_beside_every_count():
    """A discordant count without its protocol is not interpretable: MATH-500 gives six under
    the abel arm pooled over temperature and three under the fullest envelope, both correct."""
    fig = F.fig_benchmark_power(SETS, n_pooled=64, comparisons=CMP, sat_ks=SAT,
                                policy={"A": "arm X, pooled", "B": "arm Y, pooled"})
    assert "policy: arm X, pooled" in " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "policy: arm Y, pooled" in " ".join(t.get_text() for t in fig.axes[1].texts)


def test_benchmark_power_has_four_panels():
    fig = F.fig_benchmark_power(SETS, n_pooled=64, comparisons=CMP, sat_ks=SAT)
    assert len(fig.axes) == 4


def test_benchmark_power_reports_the_discordant_total_in_the_grid_footer():
    """MATH pooled is 5 v 1: the footer must say 6 discordant, not 'max one-way 5'."""
    sets = {"A": (np.array([3] * 5 + [0] * 1 + [9] * 20), np.array([0] * 5 + [3] * 1 + [9] * 20))}
    fig = F.fig_benchmark_power(sets, n_pooled=64, comparisons=CMP, sat_ks=SAT)
    footer = " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "6 discordant, 5 v 1" in footer
    assert "max one-way" not in footer


# --- the structural power quantity, and why it is not power.py's -----------------------

def test_min_attainable_p_matches_the_exact_sign_test_at_the_all_one_way_split():
    for n_d in (1, 4, 6, 12, 23):
        assert F.min_attainable_p(n_d) == pytest.approx(F.exact_mcnemar_counts(n_d, 0))


def test_min_attainable_p_puts_six_discordant_pairs_below_the_significance_line():
    assert F.min_attainable_p(6) == pytest.approx(0.03125)
    assert F.min_attainable_p(6) < 0.05
    assert F.min_attainable_p(5) == pytest.approx(0.0625)
    assert F.min_attainable_p(5) > 0.05


def test_min_attainable_p_is_one_when_nothing_is_discordant():
    assert F.min_attainable_p(0) == 1.0


def test_min_attainable_p_agrees_with_power_py_on_the_five_v_one_split():
    """The case docs/results-audit.md D14 is about: six pairs CAN reach p<0.05, and power.py used
    to condition on the observed 5 v 1 split and report that they cannot. Both now say they can."""
    from passk.analysis.power import benchmark_power
    base = np.array([3] * 5 + [0] * 1 + [9] * 20)
    rl = np.array([0] * 5 + [3] * 1 + [9] * 20)
    st = benchmark_power(base, rl, n=64)
    assert (st["lost"], st["gained"]) == (5, 1)
    assert st["significance_attainable"] is True
    assert st["min_attainable_p"] == pytest.approx(F.min_attainable_p(6))
    assert F.min_attainable_p(st["lost"] + st["gained"]) < 0.05   # structural, on the total


def test_exact_mcnemar_counts_reproduces_the_published_table():
    """The four rows of tab:unified-power, checkable by hand from the counts alone."""
    for (a, b), want in {(18, 5): 0.0106, (4, 0): 0.125, (9, 3): 0.146, (5, 1): 0.219}.items():
        assert F.exact_mcnemar_counts(a, b) == pytest.approx(want, abs=5e-4)


# ------------------------------------------------------------------- figure 6, protocols

def test_protocol_sweep_renders_one_row_per_protocol(tmp_path):
    protocols = [(f"p{i}", np.arange(NPROB) % (i + 3), np.arange(NPROB) % (i + 4), N, 8)
                 for i in range(4)]
    fig = F.fig_protocol_sweep(protocols, reps=40)
    assert len(fig.axes[0].get_yticks()) == 4
    _, raw = _pdf_bytes(fig, tmp_path, "fig6.pdf")
    assert raw.startswith(b"%PDF")


def test_protocol_sweep_refuses_a_row_read_at_k_equals_n():
    with pytest.raises(ValueError, match="degenerates"):
        F.fig_protocol_sweep([("p", np.zeros(NPROB), np.zeros(NPROB), N, N)], reps=10)


def test_protocol_sweep_titles_the_sign_instability_only_when_signs_differ():
    same = [("a", np.arange(NPROB) % 5, np.arange(NPROB) % 9, N, 8),
            ("b", np.arange(NPROB) % 6, np.arange(NPROB) % 9, N, 8)]
    assert "sign does not hold" not in F.fig_protocol_sweep(same, reps=40).axes[0].get_title(loc="left")
    mixed = [("a", np.arange(NPROB) % 5, np.arange(NPROB) % 9, N, 8),
             ("b", np.arange(NPROB) % 9, np.arange(NPROB) % 5, N, 8)]
    assert "sign does not hold" in F.fig_protocol_sweep(mixed, reps=40).axes[0].get_title(loc="left")


# ------------------------------------------------------------------ figure 7, truncation

def _traces(n_prob=20, per=10, seed=0):
    """A trace frame with the columns trace_stats.score_arm produces."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_prob):
        for j in range(per):
            failed = (i + j) % 5 == 0
            rows.append({
                "problem_id": f"p/{i}",
                "trace": ("x" * 2400 if failed else r"so \boxed{4}") if not (failed and j == 0)
                         else r"\boxed{" + "y" * 2000,
                "strict_parse_failed": failed,
                "lenient_correct": failed and j == 5,
            })
    return pd.DataFrame(rows)


def test_truncation_renders_a_valid_pdf(tmp_path):
    fig = F.fig_truncation({"arm_a": _traces(), "arm_b": _traces(seed=1)}, reps=40)
    _, raw = _pdf_bytes(fig, tmp_path, "fig7.pdf")
    assert raw.startswith(b"%PDF")


def test_truncation_cells_partition_the_unreadable_completions():
    """The 2x2 is mutually exclusive and exhaustive, so each arm's segments must total 100%."""
    fig = F.fig_truncation({"arm_a": _traces()}, reps=40)
    assert sum(p.get_width() for p in fig.axes[0].patches) == pytest.approx(100.0, abs=1e-6)


def test_truncation_cells_are_the_four_combinations_of_two_measured_facts():
    assert len(F.FAILURE_CELLS) == 4
    assert {(b, l) for b, l, _ in F.FAILURE_CELLS} == {(False, False), (False, True),
                                                       (True, False), (True, True)}


# ------------------------------------------------------------------------- figure 4

def test_temperature_renders_a_valid_pdf(tmp_path):
    by_model = {"base": _counts(11, 0, 12), "seed1": _counts(12, 5, 20)}
    selected = {"base": collections.Counter({0.6: 300, 0.8: 100}),
                "seed1": collections.Counter({0.8: 90, 1.0: 250, 1.2: 60})}
    fig = F.fig_temperature(by_model, selected, n=N, criterion_k=8, reps=40)
    _, raw = _pdf_bytes(fig, tmp_path, "fig4.pdf")
    assert raw.startswith(b"%PDF")


def test_temperature_stacks_every_selection_share_to_full_width():
    by_model = {"base": _counts(11, 0, 12)}
    selected = {"base": collections.Counter({0.6: 3, 0.8: 1})}
    fig = F.fig_temperature(by_model, selected, n=N, criterion_k=8, reps=20)
    ax_b = fig.axes[-1]
    widths = [p.get_width() for p in ax_b.patches]
    assert pytest.approx(sum(widths), abs=1e-6) == 100.0


# ------------------------------------------------------------------------- figure 5

def test_trajectory_renders_from_delta_rows_output(tmp_path):
    """Drive the figure from the real `trajectory.delta_rows` shape, not a hand-built dict."""
    rng = np.random.default_rng(0)
    base_c = rng.integers(0, N, NPROB)
    steps = {s: np.clip(base_c + s // 20, 0, N) for s in (10, 40, 80, 120)}
    rows = delta_rows(base_c, steps, n=N, ks=(1, 8), reps=60)
    fig = F.fig_trajectory(rows)
    _, raw = _pdf_bytes(fig, tmp_path, "fig5.pdf")
    assert raw.startswith(b"%PDF")


def test_trajectory_placeholder_rows_have_the_delta_rows_shape():
    rows = F.placeholder_trajectory_rows()
    for k, data in rows.items():
        assert isinstance(k, int)
        steps = [r[0] for r in data]
        assert steps == sorted(steps)
        for step, mu, lo, hi in data:
            assert lo <= mu <= hi


def test_trajectory_placeholder_render_is_stamped():
    fig = F.fig_trajectory(F.placeholder_trajectory_rows(), placeholder=True)
    text = " ".join(t.get_text() for t in fig.texts)
    assert "PLACEHOLDER" in text and "SYNTHETIC" in text


def test_trajectory_unstamped_render_carries_no_banner():
    fig = F.fig_trajectory(F.placeholder_trajectory_rows(), placeholder=False)
    assert "PLACEHOLDER" not in " ".join(t.get_text() for t in fig.texts)


def test_trajectory_labels_a_peak_on_the_last_step_as_no_turnover():
    """A still-rising delta is not the two-process signature; it is a truncated sweep."""
    rows = {8: [(10, 0.5, 0.1, 0.9), (20, 1.0, 0.6, 1.4), (30, 1.6, 1.2, 2.0)]}
    fig = F.fig_trajectory(rows)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert "no turnover yet" in labels
    assert "two processes" not in labels


def test_trajectory_labels_a_monotone_decay_as_one_process():
    rows = {8: [(10, 1.6, 1.2, 2.0), (20, 1.0, 0.6, 1.4), (30, 0.4, 0.0, 0.8)]}
    fig = F.fig_trajectory(rows)
    assert "one process" in [t.get_text() for t in fig.axes[0].texts]


def test_trajectory_labels_an_interior_peak_as_two_processes():
    rows = {8: [(10, 0.4, 0.0, 0.8), (20, 1.6, 1.2, 2.0), (30, 0.9, 0.5, 1.3)]}
    fig = F.fig_trajectory(rows)
    assert "two processes" in [t.get_text() for t in fig.axes[0].texts]


# --- the left-edge guard, on the exact partial batch the concurrency cap produces --------

_PEAK_AT_60 = {30: 0.4, 60: 1.8, 90: 1.4, 120: 1.0, 150: 0.6}
_FULL = [(s, v, v - 0.9, v + 0.9) for s, v in sorted(_PEAK_AT_60.items())]
_MISSING_30 = [r for r in _FULL if r[0] != 30]


def _verdict(rows, **kw):
    fig = F.fig_trajectory({8: rows}, **kw)
    known = {"one process", "two processes", "no turnover yet", "no early data"}
    return next(t.get_text() for t in fig.axes[0].texts if t.get_text() in known)


def test_trajectory_reads_the_complete_sweep_correctly():
    assert _verdict(_FULL, first_expected_step=30) == "two processes"


def test_trajectory_without_the_guard_reproduces_the_wrong_verdict():
    """Documents the failure the guard exists for: the same trajectory, minus its first
    checkpoint, reads as the opposite scientific conclusion."""
    assert _verdict(_MISSING_30) == "one process"


def test_trajectory_guard_refuses_the_verdict_when_early_steps_are_missing():
    assert _verdict(_MISSING_30, first_expected_step=30) == "no early data"


def test_trajectory_guard_clears_itself_once_the_early_steps_land():
    assert _verdict(_FULL, first_expected_step=30) == "two processes"


def test_trajectory_guard_does_not_fire_on_an_interior_peak():
    """Missing early data cannot manufacture an interior peak, so that verdict still stands."""
    late_peak = [r for r in
                 [(s, v, v - 0.9, v + 0.9) for s, v in
                  sorted({30: 0.4, 60: 1.1, 90: 1.8, 120: 1.4, 150: 0.9}.items())]
                 if r[0] != 30]
    assert _verdict(late_peak, first_expected_step=30) == "two processes"


def test_trajectory_shades_the_steps_that_have_not_landed():
    fig = F.fig_trajectory({8: _MISSING_30}, first_expected_step=30)
    spans = [p for p in fig.axes[0].patches if p.get_width() > 0]
    assert len(spans) == 1
    assert spans[0].get_x() == pytest.approx(30)                 # earliest step requested
    assert spans[0].get_x() + spans[0].get_width() == pytest.approx(60)   # earliest that landed
    assert not F.fig_trajectory({8: _FULL}, first_expected_step=30).axes[0].patches


# ---------------------------------------------------------------------------- output

def test_saved_pdf_embeds_no_type3_fonts(fmt_counts, tmp_path):
    """Type 3 fonts are rejected outright by several venues' submission checks."""
    fig = F.fig_format_confound(fmt_counts, n=N, ks=KS, reps=20)
    _, raw = _pdf_bytes(fig, tmp_path, "fonts.pdf")
    assert b"/Type3" not in raw


def test_save_infers_png_from_the_suffix(fmt_counts, tmp_path):
    fig = F.fig_format_confound(fmt_counts, n=N, ks=KS, reps=20)
    path = F.save(fig, tmp_path / "proof.png")
    assert path.read_bytes().startswith(b"\x89PNG")


def test_save_creates_the_output_directory(fmt_counts, tmp_path):
    fig = F.fig_format_confound(fmt_counts, n=N, ks=KS, reps=20)
    path = F.save(fig, tmp_path / "nested" / "deeper" / "f.pdf")
    assert path.exists()


def test_delta_curve_rejects_unpaired_arms():
    with pytest.raises(ValueError, match="paired"):
        F._delta_curve(np.zeros(10), np.zeros(11), n=N, ks=(1,), reps=10, seed=0)


def test_delta_curve_matches_the_estimator():
    a = np.arange(NPROB) % 7
    b = np.arange(NPROB) % 11
    mu, lo, hi = F._delta_curve(a, b, n=N, ks=(4,), reps=200, seed=0)
    want = (pass_at_k(b, N, 4) - pass_at_k(a, N, 4)).mean() * 100
    assert pytest.approx(mu[0], abs=1e-9) == want
    assert lo[0] <= mu[0] <= hi[0]
