"""Tests for the trajectory consumption path (passk/analysis/traj_cli.py).

The load-bearing property is not the arithmetic -- trajectory.py owns that and is tested
separately -- it is that a PARTIAL batch produces a correct, honestly-labelled result. The
launcher orders jobs COARSE-then-FILL precisely so an unfinished sweep is still usable, so the
tests below are mostly about holes: missing checkpoints, a missing base, a checkpoint that
covers fewer problems than the others.

Fixtures are written with the real surface schema (problem_id/model/temperature/top_p/min_p/n/c
plus denormalized pass@k columns) as produced by grid.run_grid and confirmed against a real
surface parquet from the eval bucket.
"""
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from passk.analysis.surface import pass_at_k
from passk.analysis.traj_cli import (CONFOUND_CODE, align, checkpoint_rows, coverage_report,
                                     discover, load_counts, parse_surface_name, pooled_rows,
                                     render_figure, run)

N = 128
TEMP = 1.0


def _write_surface(directory, label, fmt, counts, ids=None, n=N, temp=TEMP):
    """Write surface_traj_<label>_<fmt>.parquet with the real column set."""
    ids = ids if ids is not None else [f"omni-{i}" for i in range(len(counts))]
    rows = [{"problem_id": pid, "model": f"{label}_{fmt}", "temperature": temp,
             "top_p": 1.0, "min_p": 0.0, "n": n, "c": int(c),
             "pass@1": c / n, "pass@8": min(1.0, 8 * c / n)}
            for pid, c in zip(ids, counts)]
    p = directory / f"surface_traj_{label}_{fmt}.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    return p


def _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1, 2, 3), peak_at=90, nprob=40):
    """A sweep whose paired delta PEAKS at `peak_at` -- the TWO-process signature."""
    base = np.full(nprob, 20)
    _write_surface(tmp_path, "base", "abel", base)
    for s in seeds:
        for st in steps:
            bump = 40 - abs(st - peak_at) // 3
            _write_surface(tmp_path, f"s{s}_step{st}", "abel", base + bump + s)
    return tmp_path


# --- file naming ----------------------------------------------------------------------

def test_parse_surface_name_reads_seed_and_step():
    assert parse_surface_name("surface_traj_s2_step90_abel.parquet") == {
        "label": "s2_step90", "fmt": "abel", "seed": 2, "step": 90}


def test_parse_surface_name_handles_base_and_boxed():
    assert parse_surface_name("surface_traj_base_boxed.parquet") == {
        "label": "base", "fmt": "boxed", "seed": None, "step": None}


@pytest.mark.parametrize("name", [
    "surface_grid_base.parquet",          # a different family in the same bucket prefix
    "surface_traj_s1_step10_bare.parquet",  # a format this campaign never launched
    "traces_base_abel.parquet",
])
def test_parse_surface_name_ignores_other_files(name):
    assert parse_surface_name(name) is None


def test_discover_skips_foreign_surfaces(tmp_path):
    _write_surface(tmp_path, "base", "abel", [1, 2, 3])
    pd.DataFrame([{"problem_id": "p", "c": 1}]).to_parquet(tmp_path / "surface_grid_base.parquet")
    assert [e["label"] for e in discover(tmp_path)] == ["base"]


# --- reading and pairing --------------------------------------------------------------

def test_load_counts_reads_n_and_temperature_from_the_file(tmp_path):
    p = _write_surface(tmp_path, "base", "abel", [0, 5, 128])
    c, n, t = load_counts(p)
    assert list(c.values) == [0, 5, 128] and n == N and t == TEMP


def test_load_counts_refuses_an_ambiguous_multi_temperature_surface(tmp_path):
    a = pd.read_parquet(_write_surface(tmp_path, "base", "abel", [1, 2]))
    b = a.assign(temperature=0.6)
    pd.concat([a, b]).to_parquet(tmp_path / "surface_traj_base_abel.parquet", index=False)
    with pytest.raises(ValueError, match="pass --temperature"):
        load_counts(tmp_path / "surface_traj_base_abel.parquet")
    # ...but picking one explicitly works
    c, _, t = load_counts(tmp_path / "surface_traj_base_abel.parquet", temperature=0.6)
    assert len(c) == 2 and t == 0.6


def test_align_intersects_to_the_common_problem_set():
    a = pd.Series([1, 2, 3], index=["p1", "p2", "p3"])
    b = pd.Series([4, 5], index=["p3", "p1"])
    out, ids = align({"a": a, "b": b})
    assert ids == ["p1", "p3"]
    assert list(out["a"].index) == list(out["b"].index) == ["p1", "p3"]
    assert list(out["b"].values) == [5, 4]     # reordered, not truncated


# --- the missing-checkpoint report ------------------------------------------------------

def test_coverage_report_names_the_missing_checkpoints(tmp_path):
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    text = "\n".join(coverage_report(discover(tmp_path), seeds=(1, 2, 3)))
    assert "[abel] base: present" in text
    assert "seed 1: 3/15 checkpoints" in text
    assert "MISSING [10, 20, 40, 50, 60, 70, 80, 100, 110, 120, 130, 140]" in text
    assert "seed 2: 0/15" in text and "seed 3: 0/15" in text


# --- degrading gracefully ---------------------------------------------------------------

def test_partial_batch_still_yields_the_trajectory(tmp_path):
    """COARSE-only: 3 of 15 checkpoints landed. The result must be computed, and the holes named."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150))
    lines, df = run(tmp_path, ks=(1, 8), reps=200)
    text = "\n".join(lines)
    assert "MISSING [10, 20, 40" in text
    assert set(df["step"]) == {30, 90, 150}
    assert set(df["arm"]) == {"abel_seed1", "abel_seed2", "abel_seed3", "abel_pooled"}
    assert not df["delta_pp"].isna().any()


def test_partial_batch_finds_the_late_peak(tmp_path):
    """The science claim survives the partial batch: a peak at step 90 is reported as TWO-process."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), peak_at=90)
    lines, df = run(tmp_path, ks=(1,), reps=200)
    text = "\n".join(lines)
    assert "TWO-process" in text and "@ step 90" in text
    pooled = df[df["arm"] == "abel_pooled"].set_index("step")["delta_pp"]
    assert pooled[90] > pooled[30] and pooled[90] > pooled[150]


def test_monotone_decay_is_reported_as_one_process(tmp_path):
    """And it must be able to say the opposite: an immediate peak is the ONE-process signature."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), peak_at=30)
    text = "\n".join(run(tmp_path, ks=(1,), reps=200)[0])
    assert "monotone decay" in text and "later peak" not in text


def test_seed_with_one_checkpoint_reports_a_delta_but_no_turnover(tmp_path):
    _trajectory_dir(tmp_path, steps=(150,), seeds=(1,))
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert "1 checkpoint: too few to locate a turnover" in text
    assert "monotone decay" not in text and "later peak" not in text
    assert len(df) == 1


def test_two_checkpoints_report_deltas_but_withhold_the_turnover_verdict(tmp_path):
    """With two points every rise 'peaks' at the second one, so the label would be vacuous."""
    _trajectory_dir(tmp_path, steps=(30, 150), seeds=(1,), peak_at=150)
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert "2 checkpoints: too few to locate a turnover" in text
    assert "monotone decay" not in text and "later peak" not in text
    assert set(df["step"]) == {30, 150}       # the deltas themselves are still reported


def test_three_checkpoints_are_enough_for_the_verdict(tmp_path):
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,), peak_at=90)
    text = "\n".join(run(tmp_path, ks=(1,), reps=100)[0])
    assert "TWO-process" in text and "too few to locate a turnover" not in text


def test_monotone_decay_is_caveated_when_the_early_checkpoints_are_missing(tmp_path):
    """A peak at the earliest AVAILABLE checkpoint is not a peak at the earliest one.

    Same underlying trajectory, twice: the seed that has step 30 reads TWO-process, the seed
    whose step 30 is still queued reads ONE-process. The label must not stand unqualified.
    """
    base = np.full(30, 20)
    _write_surface(tmp_path, "base", "abel", base)
    shape = {30: 11, 90: 15, 120: 13, 150: 11}          # peaks at 90
    for st, bump in shape.items():
        _write_surface(tmp_path, f"s1_step{st}", "abel", base + bump)
    for st in (90, 120, 150):                            # seed 2 is missing step 30
        _write_surface(tmp_path, f"s2_step{st}", "abel", base + shape[st])
    lines, _ = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)

    seed1, seed2 = text.split("-- seed 2")[0], text.split("-- seed 2")[1]
    assert "later peak" in seed1 and "CAUTION: monotone decay" not in seed1
    assert "monotone decay" in seed2
    assert "this trajectory starts at step 90, not 10" in seed2
    assert "ONE-process reading is NOT supported" in seed2


def test_still_rising_at_the_last_step_is_not_a_located_turnover(tmp_path):
    """The right-edge mirror: a delta still climbing at the last checkpoint has no turnover.

    `summarize` calls any non-index-0 peak "TWO-process (later peak)", which on a truncated
    x-axis is a result read out of an unfinished sweep. Semantics matched to
    figures.fig_trajectory's "no turnover yet" panel label.
    """
    _trajectory_dir(tmp_path, steps=(10, 20, 30), seeds=(1,), peak_at=30)
    text = "\n".join(run(tmp_path, ks=(1,), reps=100)[0])
    assert "later peak" in text                      # trajectory.summarize still says its piece
    assert "the peak sits on step 30, the LAST one present" in text
    assert "no turnover has been located" in text


def test_no_open_ended_caveat_when_the_peak_is_interior(tmp_path):
    _trajectory_dir(tmp_path, steps=(10, 20, 30), seeds=(1,), peak_at=20)
    text = "\n".join(run(tmp_path, ks=(1,), reps=100)[0])
    assert "later peak" in text and "LAST one present" not in text


def test_both_edge_caveats_can_fire_at_once(tmp_path):
    """Mid-batch reality: a trajectory that starts late AND has not finished."""
    base = np.full(30, 20)
    _write_surface(tmp_path, "base", "abel", base)
    for st, bump in {90: 11, 120: 13, 150: 15}.items():   # starts at 90, still rising at 150
        _write_surface(tmp_path, f"s1_step{st}", "abel", base + bump)
    text = "\n".join(run(tmp_path, ks=(1,), reps=100)[0])
    assert "the peak sits on step 150, the LAST one present" in text
    # a still-rising delta peaks at the end, so monotone_decay is False and only this one fires
    assert "CAUTION: monotone decay" not in text


def test_no_caveat_once_the_trajectory_starts_where_it_should(tmp_path):
    _trajectory_dir(tmp_path, steps=(10, 20, 30), seeds=(1,), peak_at=10)
    text = "\n".join(run(tmp_path, ks=(1,), reps=100)[0])
    assert "monotone decay" in text and "CAUTION: monotone decay" not in text


def test_wave_one_partial_batch(tmp_path):
    """The batch shape the 16-slot concurrency cap actually produces tonight.

    Running (will land): base-abel; s1 30/90/120/150, s2 90/120/150, s3 30/90/120/150; and the
    boxed endpoints for all three seeds. Pending (will not): step 60 on every seed, s2 step 30,
    and traj-base-boxed. So the abel trajectory has a real hole at 60, seed 2 has a second hole
    at 30, and the boxed family has endpoints but no base to pair them against.
    """
    base = np.full(60, 20)
    _write_surface(tmp_path, "base", "abel", base)
    landed = {1: (30, 90, 120, 150), 2: (90, 120, 150), 3: (30, 90, 120, 150)}
    for s, steps in landed.items():
        for st in steps:
            _write_surface(tmp_path, f"s{s}_step{st}", "abel", base + 30 - abs(st - 90) // 4)
        _write_surface(tmp_path, f"s{s}_step150", "boxed", base + 12)
    lines, df = run(tmp_path, ks=(1, 8), reps=300)
    text = "\n".join(lines)

    # the holes are named, not interpolated over
    assert "seed 1: 4/15 checkpoints" in text and "seed 2: 3/15" in text
    assert all(f"MISSING [10, 20, {'30, ' if s == 2 else ''}40, 50, 60, 70, 80," in text
               for s in (1, 2, 3))
    assert 60 not in set(df["step"])

    # the abel trajectory is still computed, seed-averaged over the steps all three seeds have
    assert set(df[df["arm"] == "abel_pooled"]["step"]) == {90, 120, 150}
    assert set(df[df["arm"] == "abel_seed1"]["step"]) == {30, 90, 120, 150}

    # ...and the boxed family refuses to produce a fair-format number without its base
    assert "[boxed] base: MISSING" in text
    assert "surface_traj_base_boxed.parquet) has not landed" in text
    assert not df["arm"].str.startswith("boxed").any()


def test_missing_base_is_named_not_crashed(tmp_path):
    for st in (30, 150):
        _write_surface(tmp_path, f"s1_step{st}", "abel", np.full(20, 30))
    lines, df = run(tmp_path, ks=(1,), reps=50)
    text = "\n".join(lines)
    assert "surface_traj_base_abel.parquet) has not landed" in text
    assert df.empty


def test_unreadable_surface_is_skipped_not_fatal(tmp_path):
    """A half-copied parquet must cost one checkpoint, not the whole report."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    (tmp_path / "surface_traj_s1_step90_abel.parquet").write_bytes(b"")
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert "UNREADABLE, skipped" in text and "surface_traj_s1_step90_abel.parquet" in text
    assert set(df["step"]) == {30, 150}


def test_unreadable_base_is_treated_as_not_landed(tmp_path):
    _trajectory_dir(tmp_path, steps=(30, 150), seeds=(1,))
    (tmp_path / "surface_traj_base_abel.parquet").write_bytes(b"")
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert "UNREADABLE, skipped" in text and "has not landed" in text
    assert df.empty


def test_empty_directory_says_so(tmp_path):
    lines, df = run(tmp_path, ks=(1,), reps=50)
    assert "nothing to analyse yet." in "\n".join(lines) and df.empty


def test_short_checkpoint_is_intersected_and_flagged(tmp_path):
    """A checkpoint that only got through part of the eval set stays paired, over fewer problems."""
    base = np.full(40, 20)
    _write_surface(tmp_path, "base", "abel", base)
    _write_surface(tmp_path, "s1_step30", "abel", base + 10)
    _write_surface(tmp_path, "s1_step150", "abel", (base + 10)[:25],
                   ids=[f"omni-{i}" for i in range(25)])
    lines, df = run(tmp_path, ks=(1,), reps=200)
    text = "\n".join(lines)
    assert "paired problems=25" in text and "intersected down to 25" in text
    assert (df["n_problems"] == 25).all()


def test_mismatched_n_is_rejected(tmp_path):
    """pass@k from n=128 and n=64 surfaces is not the same quantity; refuse rather than mix."""
    _write_surface(tmp_path, "base", "abel", np.full(10, 20))
    _write_surface(tmp_path, "s1_step30", "abel", np.full(10, 20), n=64)
    with pytest.raises(ValueError, match="mix n="):
        run(tmp_path, ks=(1,), reps=50)


def test_k_equals_n_is_refused(tmp_path):
    """At k == n pass@k is the coverage indicator, not an estimate (docs/STATUS.md)."""
    _trajectory_dir(tmp_path, steps=(30, 150), seeds=(1,))
    with pytest.raises(ValueError, match="coverage indicator"):
        run(tmp_path, ks=(1, N), reps=50)


def test_output_states_what_the_interval_resampled(tmp_path):
    """The CI's unit and its known optimism travel with the numbers, not just in the source."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    text = "\n".join(run(tmp_path, ks=(1, 64), reps=100)[0])
    assert "paired bootstrap over PROBLEMS (100 resamples, seed 0)" in text
    assert "generation variance in c is NOT resampled" in text
    # k=64 at n=128 is the claim the sweep was sized for, so it must NOT be flagged
    assert "exceeds n/2" not in text
    # ...but a k above n/2 is where the interval stops being trustworthy
    assert "k=[96] exceeds n/2=64" in "\n".join(run(tmp_path, ks=(1, 96), reps=100)[0])


def test_mismatched_temperature_is_rejected(tmp_path):
    """A checkpoint decoded at a different temperature than the base is the STATUS.md confound."""
    _write_surface(tmp_path, "base", "abel", np.full(10, 20))
    _write_surface(tmp_path, "s1_step30", "abel", np.full(10, 20), temp=0.6)
    with pytest.raises(ValueError, match="mix temperatures"):
        run(tmp_path, ks=(1,), reps=50)


def test_boxed_endpoint_family_is_reported_separately(tmp_path):
    _trajectory_dir(tmp_path, steps=(30, 150))
    _write_surface(tmp_path, "base", "boxed", np.full(40, 30))
    _write_surface(tmp_path, "s1_step150", "boxed", np.full(40, 45))
    lines, df = run(tmp_path, ks=(1,), reps=200)
    text = "\n".join(lines)
    assert "boxed family" in text and "[boxed] endpoints: [(1, 150)]" in text
    assert set(df[df["arm"].str.startswith("boxed")]["arm"]) == {"boxed_seed1"}


# --- the temperature confound ------------------------------------------------------------

def test_base_vs_rl_levels_carry_the_temperature_caution(tmp_path):
    """T=1.0 is the RL optimum and a temperature the base selects in 0 of 400 splits."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    text = "\n".join(run(tmp_path, ks=(1,), reps=100)[0])
    assert "PROTOCOL CAUTION" in text and CONFOUND_CODE in text
    assert "T=0.6 in 257/400" in text
    assert "Do NOT quote 'coverage erodes by X pp relative" in text
    # ...and it must say what survives, or the whole campaign reads as spoiled
    assert "WHAT STANDS: differences BETWEEN steps" in text


def test_caution_clears_at_a_temperature_the_base_actually_selects(tmp_path):
    """Self-clearing: the follow-up base fill at T=0.6 removes the confound and the warning."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    for p in tmp_path.glob("surface_traj_*.parquet"):          # re-stamp the whole family at 0.6
        df = pd.read_parquet(p)
        df.assign(temperature=0.6).to_parquet(p, index=False)
    lines, df = run(tmp_path, ks=(1,), reps=100)
    assert "PROTOCOL CAUTION" not in "\n".join(lines)
    assert df["level_protocol_valid"].all()


def test_confound_status_travels_in_the_csv_not_just_the_log(tmp_path):
    """A consumer reading the CSV later has no terminal output; the status must be in the data."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    _, df = run(tmp_path, ks=(1,), reps=100)
    base_rel = df[df["comparison"] == "rl_minus_base"]
    assert len(base_rel) and not base_rel["level_protocol_valid"].any()
    assert (base_rel["caveat"] == CONFOUND_CODE).all()


def test_protocol_valid_checkpoint_comparison_is_offered(tmp_path):
    """The valid number must be available, or the confounded one is the only one reachable."""
    _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert "checkpoint-vs-checkpoint, base removed (protocol-valid at T=1.0)" in text
    ck = df[df["comparison"] == "rl_minus_step30"]
    assert ck["level_protocol_valid"].all()
    assert ck.set_index("step").loc[30, "delta_pp"] == 0.0     # reads from its own origin
    assert "early checkpoints' optima are unmeasured" in text


def test_checkpoint_comparison_removes_the_base_term_exactly():
    """rl(step) - rl(ref) must not depend on the base surface at all."""
    counts = {30: np.full(40, 30.0), 90: np.full(40, 50.0), 150: np.full(40, 40.0)}
    rows = checkpoint_rows(counts, n=N, ks=(1,), reps=100)
    steps = [r[0] for r in rows[1]]
    deltas = dict(zip(steps, (r[1] for r in rows[1])))
    assert deltas[30] == 0.0 and deltas[90] > 0 and 0 < deltas[150] < deltas[90]
    expected = (pass_at_k(counts[90], N, 1) - pass_at_k(counts[30], N, 1)).mean() * 100
    assert deltas[90] == pytest.approx(expected)


def test_boxed_family_is_not_treated_as_a_rescue(tmp_path):
    """The boxed arms fix the format axis, not the temperature one -- they are T=1.0 too."""
    base = np.full(30, 20)
    _write_surface(tmp_path, "base", "boxed", base)
    _write_surface(tmp_path, "s1_step150", "boxed", base + 10)
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert text.count("PROTOCOL CAUTION") == 1                  # fires on the boxed family too
    assert not df[df["comparison"] == "rl_minus_base"]["level_protocol_valid"].any()


# --- pooling ---------------------------------------------------------------------------

def test_seeds_with_no_step_in_common_fall_back_to_per_seed(tmp_path):
    """Different seeds' COARSE jobs can finish out of order; the pooled curve is then undefined."""
    base = np.full(20, 20)
    _write_surface(tmp_path, "base", "abel", base)
    _write_surface(tmp_path, "s1_step30", "abel", base + 5)
    _write_surface(tmp_path, "s2_step150", "abel", base + 9)
    lines, df = run(tmp_path, ks=(1,), reps=100)
    text = "\n".join(lines)
    assert "steps shared by all: none" in text
    assert "no step has landed for every seed yet" in text
    assert set(df["arm"]) == {"abel_seed1", "abel_seed2"}


def test_pooled_rows_only_uses_steps_every_seed_has():
    base = np.full(30, 20.0)
    by_seed = {1: {30: np.full(30, 40.0), 90: np.full(30, 50.0)},
               2: {30: np.full(30, 60.0)}}
    rows = pooled_rows(base, by_seed, n=N, ks=(1,), reps=100)
    assert [r[0] for r in rows[1]] == [30]


def test_pooled_delta_is_the_mean_of_the_per_seed_deltas():
    """Averaging pass@k across seeds, not counts -- the two differ because pass@k is concave."""
    from passk.analysis.trajectory import delta_rows

    base = np.array([10.0, 40.0, 90.0] * 8)
    by_seed = {1: {30: base + 5}, 2: {30: base + 25}}
    pooled = pooled_rows(base, by_seed, n=N, ks=(8,), reps=100)[8][0][1]
    per_seed = [delta_rows(base, by_seed[s], n=N, ks=(8,), reps=100)[8][0][1] for s in (1, 2)]
    assert pooled == pytest.approx(np.mean(per_seed), abs=1e-9)
    assert pooled != pytest.approx(delta_rows(base, {30: base + 15}, n=N, ks=(8,),
                                              reps=100)[8][0][1], abs=1e-6)


# --- outputs -----------------------------------------------------------------------------

def test_csv_and_figure_are_written(tmp_path):
    d = _trajectory_dir(tmp_path, steps=(30, 90, 150))
    csv, fig = tmp_path / "out" / "traj.csv", tmp_path / "out" / "traj.pdf"
    lines, df = run(d, ks=(1, 8), reps=100, out_csv=csv, out_fig=fig)
    assert csv.exists() and fig.exists() and fig.stat().st_size > 1000
    back = pd.read_csv(csv)
    assert list(back.columns) == ["arm", "comparison", "k", "step", "delta_pp", "lo", "hi",
                                  "n_problems", "level_protocol_valid", "caveat"]
    assert len(back) == len(df)
    assert "seed-averaged over 3 seeds" in "\n".join(lines)


def test_render_figure_writes_a_real_raster_proof(tmp_path):
    """The delegation actually renders: exercised against the real figures module, not a mock."""
    rows = {1: [(30, 4.0, 3.0, 5.0), (90, 6.0, 5.0, 7.0), (150, 2.0, 1.0, 3.0)]}
    out = render_figure(rows, (1,), tmp_path / "proof.png")
    assert Path(out).exists() and Path(out).stat().st_size > 1000


def test_figure_is_rendered_by_the_shared_figures_module(tmp_path):
    """One trajectory plotting implementation in the repo: this CLI supplies data to it."""
    calls = {}

    def fake_fig_trajectory(rows, ks=None, placeholder=False):
        calls.update(rows=rows, ks=ks, placeholder=placeholder)
        return "FIG"

    def fake_save(fig, path):
        calls["saved"] = (fig, Path(path))
        Path(path).write_text("rendered")
        return path

    import passk.analysis.figures as figures
    with mock.patch.object(figures, "fig_trajectory", fake_fig_trajectory), \
         mock.patch.object(figures, "save", fake_save):
        _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
        run(tmp_path, ks=(1, 8), reps=50, out_fig=tmp_path / "t.pdf")

    # the exact {k: [(step, delta, lo, hi), ...]} contract fig_trajectory documents
    assert sorted(calls["rows"]) == [1, 8]
    assert [r[0] for r in calls["rows"][1]] == [30, 90, 150]
    assert len(calls["rows"][1][0]) == 4
    assert calls["placeholder"] is False
    assert calls["saved"][1] == tmp_path / "t.pdf"


def test_placeholder_flag_stamps_a_rehearsal_render(tmp_path):
    """A figure built from synthetic surfaces must not be mistakable for a result."""
    seen = {}

    def fake_fig_trajectory(rows, ks=None, placeholder=False):
        seen["placeholder"] = placeholder
        return "FIG"

    import passk.analysis.figures as figures
    with mock.patch.object(figures, "fig_trajectory", fake_fig_trajectory), \
         mock.patch.object(figures, "save", lambda f, p: Path(p).write_text("x")):
        _trajectory_dir(tmp_path, steps=(30, 90, 150), seeds=(1,))
        lines, _ = run(tmp_path, ks=(1,), reps=50, out_fig=tmp_path / "t.pdf", placeholder=True)
    assert seen["placeholder"] is True
    assert "STAMPED PLACEHOLDER" in "\n".join(lines)


def test_figure_falls_back_to_the_richest_seed_when_seeds_are_uneven(tmp_path):
    """The normal mid-batch state: one seed several checkpoints ahead. The seed-averaged curve
    is too short to draw, so the figure must come from the seed that has a trajectory."""
    base = np.full(30, 20)
    _write_surface(tmp_path, "base", "abel", base)
    for st in (30, 90, 150):
        _write_surface(tmp_path, f"s1_step{st}", "abel", base + st // 10)
    _write_surface(tmp_path, "s2_step150", "abel", base + 15)
    fig = tmp_path / "traj.pdf"
    lines, _ = run(tmp_path, ks=(1,), reps=100, out_fig=fig)
    assert fig.exists()
    assert "seed 1 only ([30, 90, 150])" in "\n".join(lines)
    assert "steps shared by all: [150]" in "\n".join(lines)


def test_no_figure_when_there_is_no_trajectory_to_draw(tmp_path):
    _trajectory_dir(tmp_path, steps=(150,), seeds=(1,))
    fig = tmp_path / "traj.pdf"
    lines, _ = run(tmp_path, ks=(1,), reps=50, out_fig=fig)
    assert not fig.exists()
    assert "no figure written" in "\n".join(lines)
