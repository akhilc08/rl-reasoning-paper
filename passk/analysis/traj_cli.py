"""Turn the `surface_traj_*` family into the trajectory result: WHEN does coverage turn over?

This is the consumption end of scripts/aws_trajectory_eval.sh. That script launches COARSE
(150/90/30/120/60) before FILL (the other ten steps) precisely so a batch that is stopped, or
merely not finished yet, still leaves a usable trajectory. So this CLI is built around the
partial batch as the NORMAL case: it computes the correct result from whatever subset has
landed and prints exactly which checkpoints are missing, rather than failing or -- worse --
silently reporting a trajectory with holes in it as if it were complete.

The statistics are not implemented here. `passk.analysis.trajectory` owns them (delta_rows,
turnover_step) and `passk.analysis.surface` owns pass@k and the paired bootstrap; this module
only locates files, pairs them on problem_id, and renders.

    # from S3 (read-only sync of just the traj surfaces), or from a local directory
    python -m passk.analysis.traj_cli --s3 s3://passk-checkpoints/eval/
    python -m passk.analysis.traj_cli --dir /tmp/surfaces --out-csv traj.csv --out-svg traj.svg
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from passk.analysis.surface import paired_bootstrap, pass_at_k
from passk.analysis.trajectory import DEFAULT_KS, delta_rows, summarize, turnover_step

SURFACE_RE = re.compile(r"^surface_traj_(?P<label>.+)_(?P<fmt>abel|boxed)\.parquet$")
LABEL_RE = re.compile(r"^s(?P<seed>\d+)_step(?P<step>\d+)$")
DEFAULT_STEPS = tuple(range(10, 160, 10))
DEFAULT_SEEDS = (1, 2, 3)

# Temperatures the BASE model actually selects out of sample: 257/400 calibration splits pick
# 0.6 and the remaining 143 pick 0.8. It picks 1.0 in none of them. The whole Omni-MATH sweep
# runs at T=1.0 -- the RL optimum -- so every base-vs-RL LEVEL from it compares the base at a
# temperature it would never choose against checkpoints at their own. That is the protocol error
# this paper exists to document, so the tool must not let a reader produce it by accident.
BASE_SELECTED_TEMPS = (0.6, 0.8)
CONFOUND_CODE = "base_temperature_confound"


# --- locating and reading surfaces ----------------------------------------------------

def parse_surface_name(name: str) -> dict | None:
    """`surface_traj_s2_step90_abel.parquet` -> {label, fmt, seed, step}; None if not ours.

    Returns seed=step=None for the base arm. Anything that does not match the launcher's
    naming (including other surface families in the same bucket prefix) is None, so a
    directory holding the whole eval/ prefix can be pointed at directly.
    """
    m = SURFACE_RE.match(name)
    if not m:
        return None
    label, fmt = m["label"], m["fmt"]
    if label == "base":
        return {"label": label, "fmt": fmt, "seed": None, "step": None}
    lm = LABEL_RE.match(label)
    if not lm:
        return None
    return {"label": label, "fmt": fmt, "seed": int(lm["seed"]), "step": int(lm["step"])}


def discover(directory) -> list[dict]:
    """Every traj surface in `directory`, as parsed entries carrying their path."""
    out = []
    for p in sorted(Path(directory).glob("surface_traj_*.parquet")):
        meta = parse_surface_name(p.name)
        if meta:
            out.append({**meta, "path": p})
    return out


def _aws_bin() -> str:
    return os.environ.get("AWS_BIN") or shutil.which("aws") or str(Path(sys.prefix) / "bin" / "aws")


def sync_from_s3(uri: str, dest, quiet: bool = True) -> Path:
    """Read-only `aws s3 sync` of the traj surfaces only. Never writes to the bucket."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [_aws_bin(), "s3", "sync", uri.rstrip("/") + "/", str(dest),
           "--exclude", "*", "--include", "surface_traj_*.parquet"]
    if quiet:
        cmd.append("--quiet")
    subprocess.run(cmd, check=True)
    return dest


def load_counts(path, temperature: float | None = None) -> tuple[pd.Series, int, float]:
    """Read one surface -> (per-problem `c` indexed by problem_id, n, temperature).

    The trajectory sweep runs a single temperature (TEMPS=1.0), so surface.counts_by_temperature
    -- which demands the full four-temperature grid -- does not apply; the temperature is read
    off the file instead of assumed, and an ambiguous multi-temperature surface must be
    disambiguated explicitly rather than silently averaged.
    """
    df = pd.read_parquet(path)
    temps = sorted(df["temperature"].unique())
    if temperature is None:
        if len(temps) != 1:
            raise ValueError(f"{Path(path).name} holds temperatures {temps}; pass --temperature")
        temperature = float(temps[0])
    sub = df[df["temperature"] == temperature]
    if sub.empty:
        raise ValueError(f"{Path(path).name} has no rows at temperature {temperature} (has {temps})")
    ns = sub["n"].unique()
    if len(ns) != 1:
        raise ValueError(f"{Path(path).name} mixes n={sorted(ns)} at one temperature")
    s = sub.set_index("problem_id")["c"].astype(float).sort_index()
    if s.index.has_duplicates:
        raise ValueError(f"{Path(path).name} has duplicate problem_ids at temperature {temperature}")
    return s, int(ns[0]), float(temperature)


def align(series_by_key: dict) -> tuple[dict, list]:
    """Restrict every count series to the problem_ids they all share, in one common order.

    A checkpoint whose eval died partway through still has a valid surface over the problems it
    reached; dropping the whole checkpoint would lose a trajectory point, and comparing it
    unpaired would be wrong. The intersection keeps the comparison paired (ADR pairing rule) at
    the cost of problems, and the caller reports the cost.
    """
    common = None
    for s in series_by_key.values():
        idx = set(s.index)
        common = idx if common is None else (common & idx)
    ids = sorted(common or [])
    return {k: s.reindex(ids) for k, s in series_by_key.items()}, ids


# --- the seed-averaged trajectory -----------------------------------------------------

def pooled_rows(base_c, counts_by_seed: dict[int, dict[int, np.ndarray]], n: int,
                ks=DEFAULT_KS, reps: int = 4000, seed: int = 0):
    """Seed-averaged paired delta, over the steps every seed actually has.

    Each problem's delta is averaged ACROSS SEEDS first and the bootstrap then resamples
    problems, so the interval is a paired problem-level interval on the mean-over-seeds effect.
    Averaging pass@k (not `c`) is deliberate: pass@k is concave in c, so pooling counts first
    would bias the pooled curve upward at large k relative to the per-seed curves it summarizes.

    Same row shape as trajectory.delta_rows, so turnover_step/summarize consume it unchanged.
    """
    steps = sorted(set.intersection(*(set(v) for v in counts_by_seed.values()))) if counts_by_seed else []
    base_c = np.asarray(base_c, dtype=float)
    out = {}
    for k in ks:
        pb = pass_at_k(base_c, n, k)
        row = []
        for step in steps:
            per_seed = [pass_at_k(np.asarray(counts_by_seed[s][step], dtype=float), n, k) - pb
                        for s in sorted(counts_by_seed)]
            d = np.mean(per_seed, axis=0) * 100.0
            mean, lo, hi = paired_bootstrap(d, reps=reps, seed=seed)
            row.append((step, mean, lo, hi))
        out[k] = row
    return out


def checkpoint_rows(counts_by_step: dict[int, np.ndarray], n: int, ks=DEFAULT_KS,
                    reps: int = 4000, seed: int = 0):
    """Paired delta of every checkpoint against the EARLIEST landed checkpoint, base removed.

    This is the protocol-valid trajectory object when the base arm is decoded at a temperature
    the base would never select. Both terms here are RL checkpoints evaluated under identical
    decoding, so no arm is handicapped; what it measures is how the RL policy moves relative to
    where it already was, which is the question the trajectory campaign was designed around.

    It is offered so nobody has to reach for the confounded base-relative level to say "coverage
    erodes after step X". Rows have the same shape as trajectory.delta_rows; the reference step
    is included with a delta of exactly zero so the curve reads from its own origin.

    The residual caveat is real and stated rather than buried: only the step-150 checkpoints are
    known to select T=1.0 out of sample. The early checkpoints' optima have never been measured
    and may sit nearer the base's, so the earliest points carry some of the same confound.
    """
    steps = sorted(counts_by_step)
    if not steps:
        return {k: [] for k in ks}
    ref = np.asarray(counts_by_step[steps[0]], dtype=float)
    out = {}
    for k in ks:
        pr = pass_at_k(ref, n, k)
        row = []
        for step in steps:
            d = (pass_at_k(np.asarray(counts_by_step[step], dtype=float), n, k) - pr) * 100.0
            mean, lo, hi = paired_bootstrap(d, reps=reps, seed=seed)
            row.append((step, mean, lo, hi))
        out[k] = row
    return out


# --- rendering ------------------------------------------------------------------------

def temperature_caution(temp: float, ks) -> list[str]:
    """The hard caution that must sit above any base-vs-RL level from a fixed-temperature sweep.

    Self-clearing: it disappears the moment a surface is read at a temperature the base actually
    selects, which is what the follow-up base fill will produce.
    """
    if temp in BASE_SELECTED_TEMPS:
        return []
    return [
        f"!! PROTOCOL CAUTION -- base-vs-RL LEVELS below are confounded ({CONFOUND_CODE}).",
        f"   Every arm here is decoded at T={temp}. The base model selects T=0.6 in 257/400",
        "   calibration splits and T=0.8 in the other 143; it selects T=1.0 in none of them. So",
        "   the base is being evaluated at a temperature it would never choose while the RL",
        "   checkpoints sit at their own optimum. Do NOT quote 'coverage erodes by X pp relative",
        "   to base' off these arms -- that number is the temperature confound, not a result.",
        "   The boxed arms do not rescue it: they fix the FORMAT axis and are also T=1.0 only.",
        "   WHAT STANDS: differences BETWEEN steps -- peak_step, declined_by, and the ONE- vs",
        "   TWO-process reading. The base offset is common to every step and cancels out of them.",
        "   The checkpoint-vs-checkpoint section below removes the base term entirely.",
    ]

def coverage_report(entries, steps=DEFAULT_STEPS, seeds=DEFAULT_SEEDS) -> list[str]:
    """Which of the launched jobs have landed, and which have not. Printed before any number."""
    lines = []
    for fmt in ("abel", "boxed"):
        fam = [e for e in entries if e["fmt"] == fmt]
        have_base = any(e["seed"] is None for e in fam)
        lines.append(f"[{fmt}] base: {'present' if have_base else 'MISSING'}")
        if fmt == "boxed":
            got = sorted((e["seed"], e["step"]) for e in fam if e["seed"] is not None)
            lines.append(f"[{fmt}] endpoints: {got or 'none'}")
            continue
        for s in seeds:
            got = sorted(e["step"] for e in fam if e["seed"] == s)
            missing = [st for st in steps if st not in got]
            lines.append(f"[{fmt}] seed {s}: {len(got)}/{len(steps)} checkpoints"
                         + (f"  MISSING {missing}" if missing else "  complete"))
        extra = sorted({e["seed"] for e in fam if e["seed"] is not None} - set(seeds))
        if extra:
            lines.append(f"[{fmt}] unexpected seeds present: {extra}")
    return lines


def render_figure(rows, ks, path, placeholder: bool = False):
    """Render the trajectory figure by delegating to passk.analysis.figures.

    One trajectory plotting implementation in the repo, not two: `figures.fig_trajectory`
    already takes exactly the `{k: [(step, delta, lo, hi), ...]}` shape produced here, and it
    owns the paper's typography, the PDF font requirements and the "peak on the last step is
    not a turnover" guard. This CLI's job is to supply correct, honestly-scoped data to it.

    placeholder stamps the render as synthetic; pass it whenever the input surfaces are not
    real eval output, because an unstamped figure is indistinguishable from a result once it
    is a PDF in a directory.
    """
    from passk.analysis import figures

    fig = figures.fig_trajectory(rows, ks=[k for k in ks if k in rows and rows[k]],
                                 placeholder=placeholder)
    return figures.save(fig, Path(path))


# --- driver ---------------------------------------------------------------------------

def _tidy(arm, ks, rows, n_problems, comparison, level_valid, caveat=""):
    """Tidy rows carrying their own protocol status.

    `comparison` and `level_valid` travel IN THE DATA, not only in the log: a consumer reading
    the CSV a week from now must be able to see that a base-relative level from a fixed-T sweep
    is not a protocol-valid number, without having the terminal output that came with it.
    """
    return [{"arm": arm, "comparison": comparison, "k": k, "step": st, "delta_pp": d,
             "lo": lo, "hi": hi, "n_problems": n_problems,
             "level_protocol_valid": level_valid, "caveat": caveat}
            for k in ks if k in rows for st, d, lo, hi in rows[k]]


def run(directory, ks=DEFAULT_KS, reps: int = 4000, boot_seed: int = 0,
        temperature: float | None = None, steps=DEFAULT_STEPS, seeds=DEFAULT_SEEDS,
        out_csv=None, out_fig=None, placeholder: bool = False):
    """Print the trajectory report; return (lines, tidy DataFrame)."""
    entries = discover(directory)
    lines = [f"surfaces found: {len(entries)} in {directory}", *coverage_report(entries, steps, seeds)]
    if not entries:
        return lines + ["nothing to analyse yet."], pd.DataFrame()

    tidy, figure, fig_source = [], {}, ""
    for fmt in ("abel", "boxed"):
        fam = [e for e in entries if e["fmt"] == fmt]
        base = next((e for e in fam if e["seed"] is None), None)
        ckpts = [e for e in fam if e["seed"] is not None]
        if not fam:
            continue
        lines.append(f"\n{'=' * 92}\n{fmt} family\n{'=' * 92}")

        # An unreadable file is not a reason to lose the other checkpoints: a surface can be
        # truncated or half-written while its job is still copying, and this CLI is expected to
        # run repeatedly against a batch in flight. Name it and carry on.
        loaded, unreadable = {}, []
        for key, e in [("base", base)] + [((e["seed"], e["step"]), e) for e in ckpts]:
            if e is None:
                continue
            try:
                loaded[key] = load_counts(e["path"], temperature)
            except (ValueError, OSError) as err:   # ArrowInvalid on a truncated file is a ValueError
                unreadable.append(f"{e['path'].name} ({type(err).__name__}: {err})")
        if unreadable:
            lines.append("UNREADABLE, skipped (re-run once their jobs finish copying):")
            lines += [f"  {u}" for u in unreadable]

        if "base" not in loaded:
            lines.append(f"base surface (surface_traj_base_{fmt}.parquet) has not landed; "
                         "every delta is paired against it, so nothing can be computed for this "
                         "family yet.")
            continue
        if len(loaded) == 1:
            lines.append("base only so far; no checkpoint to compare it against.")
            continue
        ns = {v[1] for v in loaded.values()}
        if len(ns) != 1:
            raise ValueError(f"{fmt} surfaces mix n={sorted(ns)}; pass@k is not comparable across n")
        n = ns.pop()
        temps = {v[2] for v in loaded.values()}
        if len(temps) != 1:
            # Comparing a checkpoint decoded at one temperature to a base decoded at another is
            # the confound docs/STATUS.md exists to warn about; refuse rather than print it.
            raise ValueError(f"{fmt} surfaces mix temperatures {sorted(temps)}; "
                             "pass --temperature to pick one common to all of them")
        # docs/STATUS.md: at k == n pass@k degenerates to the coverage indicator 1{c > 0}, a count
        # with no variance reduction. figures.py refuses to plot it; refuse to tabulate it too.
        if any(k == n for k in ks):
            raise ValueError(f"k == n ({n}) is the coverage indicator, not a pass@k estimate; "
                             "drop it from --ks (the sweep runs n=128 so that k=64 is claimable)")
        sizes = {k: len(v[0]) for k, v in loaded.items()}
        counts, ids = align({k: v[0] for k, v in loaded.items()})
        lines.append(f"n={n}  temperature(s)={sorted(temps)}  paired problems={len(ids)}"
                     f" (per-surface {min(sizes.values())}-{max(sizes.values())})")
        # Say what the interval is, in the output that carries it -- a reader must not have to
        # open trajectory.py to learn what was resampled.
        lines.append(f"CIs: paired bootstrap over PROBLEMS ({reps} resamples, seed {boot_seed}); "
                     "generation variance in c is NOT resampled, so intervals are optimistic, "
                     "increasingly so as k approaches n.")
        near = [k for k in ks if k > n // 2]
        if near:
            lines.append(f"  k={near} exceeds n/2={n // 2}: treat those intervals as a lower bound "
                         "on the true width.")
        if len(ids) < max(sizes.values()):
            short = [str(k) for k, v in sizes.items() if v > len(ids)]
            lines.append(f"  NOTE: intersected down to {len(ids)} problems; surfaces larger than "
                         f"the common set: {', '.join(short)}")
        if not ids:
            lines.append("  surfaces share no problem_ids; refusing to compare unpaired.")
            continue
        temp = next(iter(temps))
        caution = temperature_caution(temp, ks)
        confounded = bool(caution)
        if caution:
            lines += ["", *caution]

        base_c = counts["base"].values
        by_seed: dict[int, dict[int, np.ndarray]] = {}
        for (s, st) in [k for k in counts if k != "base"]:
            by_seed.setdefault(s, {})[st] = counts[(s, st)].values

        by_seed_rows = {}
        for s in sorted(by_seed):
            rows = delta_rows(base_c, by_seed[s], n=n, ks=ks, reps=reps, seed=boot_seed)
            by_seed_rows[s] = rows
            lines.append(f"\n-- seed {s} ({len(by_seed[s])} checkpoints: "
                         f"{sorted(by_seed[s])}) --")
            lines += (summarize(rows, ks=ks) if len(by_seed[s]) >= MIN_STEPS_FOR_TURNOVER
                      else _short_trajectory(rows, ks))
            lines += _early_gap_caveat(rows, ks, sorted(by_seed[s]), steps)
            lines += _open_ended_caveat(rows, ks)
            tidy += _tidy(f"{fmt}_seed{s}", ks, rows, len(ids), "rl_minus_base",
                           not confounded, CONFOUND_CODE if confounded else "")

        prow, shared = None, []
        if len(by_seed) > 1:
            prow = pooled_rows(base_c, by_seed, n=n, ks=ks, reps=reps, seed=boot_seed)
            shared = sorted(set.intersection(*(set(v) for v in by_seed.values())))
            lines.append(f"\n-- seed-averaged ({len(by_seed)} seeds, steps shared by all: "
                         f"{shared or 'none'}) --")
            if not shared:
                lines.append("    no step has landed for every seed yet; the per-seed "
                             "trajectories above are the usable result.")
            else:
                lines += (summarize(prow, ks=ks) if len(shared) >= MIN_STEPS_FOR_TURNOVER
                          else _short_trajectory(prow, ks))
                lines += _early_gap_caveat(prow, ks, shared, steps)
                lines += _open_ended_caveat(prow, ks)
            tidy += _tidy(f"{fmt}_pooled", ks, prow, len(ids), "rl_minus_base",
                           not confounded, CONFOUND_CODE if confounded else "")

        if confounded:
            # Give the protocol-VALID comparison its own section, so the only way to say
            # "coverage moves after step X" is not to reach for the confounded base-relative
            # level. Both terms are RL checkpoints under identical decoding; the base drops out.
            lines.append(f"\n-- checkpoint-vs-checkpoint, base removed (protocol-valid at "
                         f"T={temp}) --")
            for s in sorted(by_seed):
                if len(by_seed[s]) < 2:
                    continue
                crows = checkpoint_rows(by_seed[s], n=n, ks=ks, reps=reps, seed=boot_seed)
                ref = min(by_seed[s])
                lines.append(f"  seed {s}, relative to its earliest landed checkpoint (step {ref}):")
                for k in ks:
                    for st, d, lo, hi in crows.get(k, []):
                        if st == ref:
                            continue
                        lines.append(f"    k={k:<4} step {st:>4}  {d:+6.2f} "
                                     f"[{lo:+6.2f}, {hi:+6.2f}]{'*' if (lo > 0 or hi < 0) else ''}")
                tidy += _tidy(f"{fmt}_seed{s}", ks, crows, len(ids), f"rl_minus_step{ref}", True,
                              "early checkpoints' own best temperature is unmeasured")
            lines.append("  (only the step-150 checkpoints are KNOWN to select T=1.0 out of "
                         "sample; early checkpoints' optima are unmeasured, so the earliest "
                         "points here carry some of the same confound.)")

        if fmt == "abel":
            # Prefer the seed-averaged trajectory, but seeds land at different rates: early in a
            # batch one seed is typically several checkpoints ahead of the others, and the
            # seed-averaged curve is then too short to draw. Fall back to the richest single seed
            # rather than emitting no figure.
            if prow is not None and len(shared) > 1:
                figure = {k: prow[k] for k in ks if k in prow}
                fig_source = f"seed-averaged over {len(by_seed)} seeds, steps {shared}"
            elif by_seed:
                best = max(by_seed, key=lambda s: len(by_seed[s]))
                if len(by_seed[best]) > 1:
                    figure = {k: by_seed_rows[best][k] for k in ks if k in by_seed_rows[best]}
                    fig_source = f"seed {best} only ({sorted(by_seed[best])})"

    df = pd.DataFrame(tidy)
    if out_csv is not None and not df.empty:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        lines.append(f"\nwrote {out_csv} ({len(df)} rows)")
    if out_fig is not None:
        if figure:
            render_figure(figure, ks, out_fig, placeholder=placeholder)
            lines.append(f"wrote {out_fig} ({fig_source}"
                         + (", STAMPED PLACEHOLDER" if placeholder else "") + ")")
        else:
            lines.append("no figure written: need >= 2 checkpoints on a seed's abel trajectory")
    return lines, df


MIN_STEPS_FOR_TURNOVER = 3


def _early_gap_caveat(rows, ks, steps_present, steps_expected) -> list[str]:
    """Refuse a ONE-process label when the early checkpoints have not landed.

    `turnover_step` calls it monotone decay -- the ONE-process signature -- when the delta peaks
    at the FIRST row it was given and never improves after. That reading assumes the first row is
    the start of training. On a partial batch it often is not: the 16-slot concurrency cap put
    step 60 and one seed's step 30 in the pending tail, so a seed can begin at step 90. Its peak
    then lands at index 0 by construction and the same underlying trajectory that reads
    TWO-process on a seed with step 30 reads ONE-process on the seed without it.

    Observed exactly that on the wave-1 rehearsal, which is why this is a hard caveat rather
    than a footnote: a peak at the first AVAILABLE checkpoint is not a peak at the first one.
    """
    if not steps_present or not steps_expected:
        return []
    first_present, first_expected = min(steps_present), min(steps_expected)
    if first_present <= first_expected:
        return []
    flagged = [k for k in ks if k in rows and len(rows[k]) >= MIN_STEPS_FOR_TURNOVER
               and turnover_step(rows[k])["monotone_decay"]]
    if not flagged:
        return []
    return [f"    CAUTION: monotone decay is reported at k={flagged} but this trajectory starts "
            f"at step {first_present}, not {first_expected}. A peak at the earliest AVAILABLE "
            "checkpoint cannot be distinguished from a peak before it, so the ONE-process "
            "reading is NOT supported until the earlier checkpoints land."]


def _open_ended_caveat(rows, ks) -> list[str]:
    """Refuse a TWO-process label when the peak is sitting on the LAST step present.

    `turnover_step` reports monotone_decay=False whenever the peak is not at index 0, and
    trajectory.summarize renders that as "TWO-process (later peak)". But a delta that is still
    RISING at the last checkpoint has no located turnover at all -- the sweep simply has not run
    past it, and calling that two processes reads a result out of a truncated x-axis. Three-way
    split, matching what figures.fig_trajectory prints per panel ("no turnover yet"); credit to
    `figures` for the semantics, which apply to the text output for exactly the same reason.

    This is the right-edge mirror of `_early_gap_caveat`: one guard for a missing beginning, one
    for an unfinished end. On a partial batch both are live at once.
    """
    flagged = [k for k in ks if k in rows and len(rows[k]) >= MIN_STEPS_FOR_TURNOVER
               and turnover_step(rows[k])["peak_step"] == rows[k][-1][0]]
    if not flagged:
        return []
    last = rows[flagged[0]][-1][0]
    return [f"    CAUTION: at k={flagged} the peak sits on step {last}, the LAST one present, so "
            "the delta is still rising -- no turnover has been located. Read the 'TWO-process "
            "(later peak)' label above as 'no turnover yet', not as a located separation point."]


def _short_trajectory(rows, ks):
    """Fewer than three checkpoints: report the deltas, withhold the turnover verdict.

    trajectory.summarize would call any two-point rise "TWO-process (later peak)", which is
    vacuous -- with two points every non-decreasing pair peaks at the second one. The ONE- vs
    TWO-process reading is a claim about the SHAPE of the trajectory and needs at least three
    checkpoints, so on a partial batch the deltas are reported without it. Withholding the label
    is the point: an interim run must not hand anyone a headline the data cannot support.
    """
    out, n_steps = [], max((len(rows[k]) for k in ks if k in rows), default=0)
    for k in ks:
        for st, d, lo, hi in rows.get(k, []):
            out.append(f"k={k:<4} step {st:>4}  {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]"
                       f"{'*' if (lo > 0 or hi < 0) else ''}")
    out.append(f"    ({n_steps} checkpoint{'s' if n_steps != 1 else ''}: too few to locate a "
               f"turnover; {MIN_STEPS_FOR_TURNOVER} are needed before the ONE- vs TWO-process "
               "reading means anything)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Trajectory report from the surface_traj_* family.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", help="local directory holding surface_traj_*.parquet")
    src.add_argument("--s3", help="S3 prefix to sync surfaces FROM (read-only)")
    ap.add_argument("--cache", default="/tmp/traj_surfaces", help="download target for --s3")
    ap.add_argument("--ks", default=",".join(str(k) for k in DEFAULT_KS))
    ap.add_argument("--reps", type=int, default=4000, help="paired-bootstrap resamples")
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None,
                    help="required only if a surface holds more than one temperature")
    ap.add_argument("--steps", default=",".join(str(s) for s in DEFAULT_STEPS),
                    help="checkpoints the launcher was asked for, for the missing-jobs report")
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-fig", default=None,
                    help="render the trajectory figure here via passk.analysis.figures "
                         "(.pdf for the paper, .png for a proof)")
    ap.add_argument("--placeholder", action="store_true",
                    help="stamp the figure as synthetic; use whenever the surfaces are not real "
                         "eval output, so a rehearsal render cannot be mistaken for a result")
    a = ap.parse_args(argv)

    directory = sync_from_s3(a.s3, a.cache) if a.s3 else a.dir
    lines, df = run(directory,
                    ks=tuple(int(k) for k in a.ks.split(",") if k.strip()),
                    reps=a.reps, boot_seed=a.boot_seed, temperature=a.temperature,
                    steps=tuple(int(s) for s in a.steps.split(",") if s.strip()),
                    seeds=tuple(int(s) for s in a.seeds.split(",") if s.strip()),
                    out_csv=a.out_csv, out_fig=a.out_fig, placeholder=a.placeholder)
    print("\n".join(lines))
    return df


if __name__ == "__main__":
    main()
