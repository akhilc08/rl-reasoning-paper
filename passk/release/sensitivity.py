"""How much does the headline move when you vary only the choices nobody reports?

Every other check in this repository asks whether a published number is *right*. None asks
whether it is the *right number*. A pass@k comparison is not a measurement until four things are
fixed, and no published protocol we are aware of reports all four:

    menu       which (prompt format, temperature) configurations an arm is allowed
    policy     how one configuration is chosen from that menu, or whether they are pooled
    criterion  the k that the choice is made on, when a choice is made
    k          the k the result is reported at
    units      percentage points of difference, or difference relative to the base

This module enumerates the cross-product of defensible settings on those axes, recomputes the
headline under each, and reports the spread. That is the paper's thesis in executable form: a
reader can point it at their own two surfaces and find out what their own headline is worth.

    from passk.release.sensitivity import Arm, sweep
    result = sweep(base_arm, rl_arm)
    print(result.report())

Nothing here is specific to this project's models. `Arm` takes a mapping of prompt format to a
`problem_id x temperature` matrix of raw correct-counts, which is what any pass@k evaluation
already has. `arms_from_manifest` is a convenience for our own surfaces and nothing depends on it.

CLI:  python -m passk.release.sensitivity --dir /path/to/surfaces
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from passk.analysis.surface import pass_at_k
from passk.eval.splits import split_ids

#: Reporting k values. 256 is the coverage indicator at k=n and is included precisely because
#: published practice reports it, not because we would.
DEFAULT_KS = (1, 8, 32, 64, 128, 256)

#: k values a selection may be made on.
DEFAULT_CRITERIA = (1, 8, 32, 64, 128, 256)

#: Calibration/eval partitions for the `calibrated` policy. Lower than the 400 used for the
#: paper's headline table because the sweep evaluates thousands of cells; the resulting Monte
#: Carlo noise (~0.1 pp) is an order of magnitude below the spreads this tool exists to measure.
DEFAULT_REPS = 100

#: Calibration fractions offered by the `calibrated` policy. This is itself an unreported choice:
#: 0.2 is what this project's pre-registered protocol uses, 0.5 is the obvious alternative, and
#: nothing in the literature we have read states which was used. Including it as an axis value
#: rather than hardcoding one is the whole point of the exercise.
CALIB_FRACTIONS = (0.2, 0.5)

UNITS = ("pp", "relative")


@dataclass(frozen=True)
class Arm:
    """One model's measured surfaces, keyed by prompt format.

    counts: {prompt_format: DataFrame indexed by problem_id, columns = temperatures, values = c}
    Every matrix must share one problem_id index, in one order, or comparisons are not paired.
    """

    name: str
    counts: dict[str, pd.DataFrame]
    n: int

    @property
    def formats(self) -> tuple[str, ...]:
        return tuple(self.counts)

    @property
    def temperatures(self) -> tuple[float, ...]:
        return tuple(next(iter(self.counts.values())).columns)

    def cell(self, fmt: str, temp: float) -> np.ndarray:
        return self.counts[fmt][temp].values


@dataclass(frozen=True)
class Choice:
    """One fully-specified measurement protocol."""

    menu: str  # a single format name, or "all-formats"
    policy: str
    criterion: int | None
    k: int
    units: str

    def label(self) -> str:
        sel = f"@{self.criterion}" if self.criterion is not None else ""
        return f"{self.menu}/{self.policy}{sel}/k={self.k}/{self.units}"


def _menu_cells(arm: Arm, menu: str) -> list[tuple[str, float]]:
    formats = arm.formats if menu == "all-formats" else (menu,)
    return [(f, t) for f in formats for t in arm.temperatures]


def _fixed_temp_policies(temperatures) -> tuple[str, ...]:
    return tuple(f"fixed:T={t}" for t in temperatures)


def _arm_value(arm: Arm, choice: Choice, rng_splits) -> float:
    """Mean pass@k for one arm under one choice. The whole semantics of the sweep lives here."""
    cells = _menu_cells(arm, choice.menu)

    if choice.policy == "pooled":
        # Pooling sums counts across the menu, which multiplies the sampling budget.
        pooled = sum(arm.cell(f, t) for f, t in cells)
        n = arm.n * len(cells)
        return float(pass_at_k(pooled, n, min(choice.k, n)).mean())

    if choice.policy.startswith("fixed:T="):
        temp = float(choice.policy.split("=")[1])
        fmt = cells[0][0]
        return float(pass_at_k(arm.cell(fmt, temp), arm.n, choice.k).mean())

    per_cell = {c: pass_at_k(arm.cell(*c), arm.n, choice.k) for c in cells}
    crit = {c: pass_at_k(arm.cell(*c), arm.n, choice.criterion) for c in cells}

    if choice.policy == "max-in-sample":
        # Selected on the same data it is reported on: biased upward, and the most common
        # protocol in the literature.
        best = max(cells, key=lambda c: crit[c].mean())
        return float(per_cell[best].mean())

    if choice.policy.startswith("calibrated:"):
        # Selected on a calibration split, reported on the disjoint remainder, averaged over
        # partitions. Same convention as passk.analysis.prereg.repeated_prereg.
        frac = float(choice.policy.split(":")[1])
        vals = []
        for calib_idx, eval_idx in rng_splits[frac]:
            best = max(cells, key=lambda c: crit[c][calib_idx].mean())
            vals.append(per_cell[best][eval_idx].mean())
        return float(np.mean(vals))

    raise ValueError(f"unknown policy {choice.policy!r}")


def _splits(index, reps: int, fractions=CALIB_FRACTIONS):
    """{fraction: [(calibration_idx, eval_idx), ...]} -- seeded, so the sweep is deterministic."""
    ids = list(index)
    pos = {pid: i for i, pid in enumerate(ids)}
    out = {}
    for frac in fractions:
        pairs = []
        for rep in range(reps):
            calib, ev = split_ids(ids, calib_frac=frac, seed=rep)
            pairs.append((np.array([pos[x] for x in calib]),
                          np.array([pos[x] for x in ev])))
        out[frac] = pairs
    return out


def enumerate_choices(arm: Arm, ks=DEFAULT_KS, criteria=DEFAULT_CRITERIA,
                      units=UNITS) -> list[Choice]:
    """Every meaningful combination of the axes. Meaningless ones are skipped, not counted.

    A `fixed` or `pooled` policy makes no selection, so a selection criterion does not apply and
    would otherwise multiply the same number six times and flatter the apparent agreement. A
    `fixed:T=` policy over the all-formats menu is also skipped: fixing the temperature but not
    the format is not a protocol anyone runs.
    """
    menus = list(arm.formats) + (["all-formats"] if len(arm.formats) > 1 else [])
    policies = ["max-in-sample", *(f"calibrated:{c}" for c in CALIB_FRACTIONS), "pooled",
                *_fixed_temp_policies(arm.temperatures)]
    out = []
    for menu, policy, k, unit in itertools.product(menus, policies, ks, units):
        selects = policy == "max-in-sample" or policy.startswith("calibrated:")
        if policy.startswith("fixed:T=") and menu == "all-formats":
            continue
        for crit in (criteria if selects else (None,)):
            out.append(Choice(menu, policy, crit, k, unit))
    return out


@dataclass
class SweepResult:
    """Every headline the two arms support, with the choice that produced each."""

    frame: pd.DataFrame
    base_name: str
    rl_name: str
    #: The choices a paper does not report. These are what the sweep is about.
    protocol_axes: tuple[str, ...] = ("menu", "policy", "criterion")
    #: The choices a paper does state. Held fixed when attributing movement, because varying
    #: them is not a hidden degree of freedom -- pass@1 and pass@256 are openly different
    #: quantities, and letting k vary would swamp every protocol effect with a truism.
    reporting_axes: tuple[str, ...] = ("k", "units")
    meta: dict = field(default_factory=dict)

    @property
    def axes(self) -> tuple[str, ...]:
        return self.protocol_axes + self.reporting_axes

    def at(self, units: str = "pp", k: int | None = None) -> pd.DataFrame:
        f = self.frame[self.frame["units"] == units]
        return f if k is None else f[f["k"] == k]

    def spread(self, units: str = "pp") -> pd.DataFrame:
        """Per-k min / max / range / median of the headline, and whether the sign flips."""
        rows = []
        for k, g in self.at(units).groupby("k"):
            v = g["value"]
            rows.append({"k": k, "n_choices": len(v), "min": v.min(), "max": v.max(),
                         "range": v.max() - v.min(), "median": v.median(),
                         "sign_flips": bool((v > 0).any() and (v < 0).any()),
                         "argmin": g.loc[v.idxmin(), "choice"],
                         "argmax": g.loc[v.idxmax(), "choice"]})
        return pd.DataFrame(rows).set_index("k")

    def by_axis(self, units: str = "pp") -> pd.DataFrame:
        """How much each axis moves the headline on its own.

        For every axis, hold the other axes fixed at each of their combinations, vary this axis
        alone, and record the resulting range. Reported as the median and worst such range, so
        "prompt format alone moves the headline by X" is a statement about a controlled
        comparison rather than about the unconditional spread.
        """
        f = self.at(units)
        rows = []
        for axis in self.protocol_axes:
            others = [a for a in self.axes if a != axis]
            ranges = []
            for _, g in f.groupby(others, dropna=False):
                if g[axis].nunique() > 1:
                    ranges.append(g["value"].max() - g["value"].min())
            if ranges:
                rows.append({"axis": axis, "comparisons": len(ranges),
                             "median_range": float(np.median(ranges)),
                             "max_range": float(np.max(ranges))})
        # All protocol axes at once: the total width available to a protocol at a fixed k.
        joint = [g["value"].max() - g["value"].min()
                 for _, g in f.groupby(list(self.reporting_axes), dropna=False)
                 if len(g) > 1]
        if joint:
            rows.append({"axis": "ALL (joint)", "comparisons": len(joint),
                         "median_range": float(np.median(joint)),
                         "max_range": float(np.max(joint))})
        return pd.DataFrame(rows).sort_values("max_range", ascending=False).set_index("axis")

    def sign_flips(self, units: str = "pp") -> pd.DataFrame:
        """Controlled comparisons where varying one axis alone changes the sign of the headline.

        Sign instability is a stronger finding than magnitude instability: a reader who disagrees
        about how big the effect is still agrees it exists, whereas a sign flip means the two
        protocols disagree about the direction.
        """
        f = self.at(units)
        rows = []
        for axis in self.protocol_axes:
            others = [a for a in self.axes if a != axis]
            flips = 0
            total = 0
            examples = []
            for key, g in f.groupby(others, dropna=False):
                if g[axis].nunique() < 2:
                    continue
                total += 1
                if (g["value"] > 0).any() and (g["value"] < 0).any():
                    flips += 1
                    if len(examples) < 3:
                        lo = g.loc[g["value"].idxmin()]
                        hi = g.loc[g["value"].idxmax()]
                        examples.append(f"{lo['choice']} = {lo['value']:+.2f} vs "
                                        f"{hi['choice']} = {hi['value']:+.2f}")
            rows.append({"axis": axis, "comparisons": total, "sign_flips": flips,
                         "flip_rate": flips / total if total else 0.0,
                         "examples": " | ".join(examples)})
        return pd.DataFrame(rows).sort_values("sign_flips", ascending=False).set_index("axis")

    def units_effect(self) -> pd.DataFrame:
        """The same comparison, at the same k, expressed both ways.

        Units are the cheapest axis to vary and the least often justified. A gain of `+12.29 pp`
        and a gain of `+21.8%` are the same measurement; which one appears in an abstract is a
        presentational choice with no methodological content and a large effect on how the result
        reads. Reported per k as the range each unit system spans.
        """
        rows = []
        for k, g in self.frame.groupby("k"):
            pp = g[g["units"] == "pp"]["value"]
            rel = g[g["units"] == "relative"]["value"]
            if pp.empty or rel.empty:
                continue
            rows.append({"k": k,
                         "pp_min": pp.min(), "pp_max": pp.max(),
                         "rel_min": rel.min(), "rel_max": rel.max(),
                         "ratio_of_ranges": (rel.max() - rel.min()) / (pp.max() - pp.min())
                         if pp.max() != pp.min() else float("nan")})
        return pd.DataFrame(rows).set_index("k")

    def report(self, units: str = "pp") -> str:
        unit_label = "percentage points" if units == "pp" else "percent of the base rate"
        out = ["=" * 100,
               f"MEASUREMENT SENSITIVITY: {self.rl_name} minus {self.base_name}, in {unit_label}",
               "=" * 100,
               f"{len(self.at(units))} defensible protocols over "
               f"{len(self.axes)} axes.  Every one of them is a choice no published "
               "pass@k comparison we know of reports in full.", ""]

        out.append("Spread of the headline at each reporting k")
        out.append("-" * 100)
        sp = self.spread(units)
        out.append(f"  {'k':>5} {'choices':>8} {'min':>9} {'max':>9} {'range':>9} {'median':>9}"
                   f"  {'sign flips':>10}")
        for k, r in sp.iterrows():
            out.append(f"  {k:>5} {int(r['n_choices']):>8} {r['min']:>+9.2f} {r['max']:>+9.2f} "
                       f"{r['range']:>9.2f} {r['median']:>+9.2f}  "
                       f"{'YES' if r['sign_flips'] else 'no':>10}")
        widest = sp["range"].idxmax()
        out += ["", f"  Widest at k={widest}: {sp.loc[widest, 'range']:.2f} {units} between",
                f"    min  {sp.loc[widest, 'argmin']}",
                f"    max  {sp.loc[widest, 'argmax']}", ""]

        out.append("How much each unreported choice moves the headline on its own")
        out.append("-" * 100)
        out.append("  (k and units held fixed throughout -- those are stated in any paper.)")
        out.append(f"  {'axis':>12} {'comparisons':>12} {'median range':>14} {'max range':>12}")
        for axis, r in self.by_axis(units).iterrows():
            out.append(f"  {axis:>12} {int(r['comparisons']):>12} {r['median_range']:>14.2f} "
                       f"{r['max_range']:>12.2f}")
        out.append("")

        out.append("The same measurement in both unit systems")
        out.append("-" * 100)
        out.append(f"  {'k':>5} {'pp range':>24} {'relative range':>26}")
        for k, r in self.units_effect().iterrows():
            out.append(f"  {k:>5} {r['pp_min']:>+10.2f} to {r['pp_max']:>+9.2f} pp "
                       f"{r['rel_min']:>+11.1f} to {r['rel_max']:>+9.1f} %")
        out.append("")

        out.append("Sign instability: varying ONE axis alone reverses the direction")
        out.append("-" * 100)
        fl = self.sign_flips(units)
        out.append(f"  {'axis':>12} {'comparisons':>12} {'flips':>8} {'rate':>8}")
        for axis, r in fl.iterrows():
            out.append(f"  {axis:>12} {int(r['comparisons']):>12} {int(r['sign_flips']):>8} "
                       f"{r['flip_rate'] * 100:>7.1f}%")
        worst = fl.index[0]
        if fl.loc[worst, "examples"]:
            out += ["", f"  Examples on the {worst} axis:"]
            out += [f"    {e}" for e in fl.loc[worst, "examples"].split(" | ")]
        return "\n".join(out)


def sweep(base: Arm, rl: Arm, ks=DEFAULT_KS, criteria=DEFAULT_CRITERIA, units=UNITS,
          reps: int = DEFAULT_REPS) -> SweepResult:
    """Recompute the headline under every defensible protocol and return the distribution."""
    if base.formats != rl.formats:
        raise ValueError(f"arms expose different formats: {base.formats} vs {rl.formats}")
    if base.n != rl.n:
        raise ValueError(f"arms have different sampling budgets: {base.n} vs {rl.n}")
    index = next(iter(base.counts.values())).index
    for arm in (base, rl):
        for fmt, mat in arm.counts.items():
            if not mat.index.equals(index):
                raise ValueError(
                    f"{arm.name}/{fmt} is not aligned on problem_id; comparisons would be unpaired")

    splits = _splits(index, reps)
    rows = []
    for choice in enumerate_choices(base, ks=ks, criteria=criteria, units=units):
        b = _arm_value(base, choice, splits)
        r = _arm_value(rl, choice, splits)
        if choice.units == "pp":
            value = (r - b) * 100.0
        else:
            value = float("nan") if b == 0 else (r / b - 1.0) * 100.0
        rows.append({"menu": choice.menu, "policy": choice.policy,
                     "criterion": choice.criterion, "k": choice.k, "units": choice.units,
                     "base": b * 100, "rl": r * 100, "value": value, "choice": choice.label()})
    frame = pd.DataFrame(rows).dropna(subset=["value"])
    return SweepResult(frame, base.name, rl.name,
                       meta={"reps": reps, "n": base.n, "formats": list(base.formats)})


def arms_from_manifest(directory=None, base_surfaces=None, rl_surfaces=None,
                       base_name="base", rl_name="step150"):
    """Build the two MATH-500 arms from this project's released surfaces.

    A convenience for our data only. Everything above works on any `Arm`.
    """
    from passk.release.loader import load_counts_for

    base_surfaces = base_surfaces or {"abel": "surface_grid_base",
                                      "bare": "surface_fmt_base_bare",
                                      "boxed": "surface_fmt_base_boxed"}
    rl_surfaces = rl_surfaces or {"abel": "surface_grid_s1_step150",
                                  "bare": "surface_fmt_s1_step150_bare",
                                  "boxed": "surface_fmt_s1_step150_boxed"}
    base = Arm(base_name, {f: load_counts_for(s, directory) for f, s in base_surfaces.items()}, 256)
    rl = Arm(rl_name, {f: load_counts_for(s, directory) for f, s in rl_surfaces.items()}, 256)
    return base, rl


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=None, help="directory of surface parquets")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS,
                    help=f"half-splits for the calibrated policy (default {DEFAULT_REPS})")
    ap.add_argument("--units", default="pp", choices=UNITS)
    ap.add_argument("--csv", help="write every protocol and its headline to this path")
    a = ap.parse_args(argv)

    base, rl = arms_from_manifest(a.dir)
    result = sweep(base, rl, reps=a.reps)
    print(result.report(a.units))
    if a.csv:
        result.frame.to_csv(a.csv, index=False)
        print(f"\n  wrote {a.csv} ({len(result.frame)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
