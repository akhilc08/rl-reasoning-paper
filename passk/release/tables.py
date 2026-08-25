"""Recompute every numbered table in `paper/` from the released surfaces.

One builder per table. Each returns a `Table` carrying both the recomputed values and the
values currently printed in the `.tex` source, so `report.py` can diff them cell by cell.
The published values are transcribed from the LaTeX and are the thing under test -- they are
never used as an input to a computation.

Everything is computed from raw `(n, c)` via `passk.analysis`, paired on `problem_id`. No
builder reads a `pass@k` column out of a parquet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# MIN_DISCORDANT_FOR_SIG is deliberately NOT imported: see min_attainable_p below.
from passk.analysis.power import benchmark_power
from passk.analysis.prereg import repeated_prereg, summarize
from passk.analysis.surface import TEMPS, exact_mcnemar, paired_bootstrap, pass_at_k
from passk.eval.splits import split_ids
from passk.release.loader import load_counts_for

KS = (1, 8, 32, 64, 128, 256)
N = 256
POOLED_N = N * len(TEMPS)  # 1024: the temperature-mixture policy
REPS = 400  # calibration/eval partitions, matching the published protocol
# Kept equal to scripts/report_surfaces.py's section A2 so the two committed paths that emit
# format-delta intervals cannot drift apart.
BOOTSTRAP_REPS = 20000
BOOTSTRAP_SEED = 0


@dataclass(frozen=True)
class Row:
    label: str
    computed: tuple
    published: tuple


@dataclass(frozen=True)
class Table:
    """One paper table, recomputed and paired against what the .tex currently prints."""

    tid: str  # stable short id used on the command line, e.g. "T1"
    label: str  # the LaTeX \label
    source: str  # the .tex file it lives in
    title: str
    columns: tuple[str, ...]
    rows: tuple[Row, ...]
    row_header: str = "row"
    notes: tuple[str, ...] = field(default_factory=tuple)
    external_inputs: tuple[str, ...] = field(default_factory=tuple)


class Ctx:
    """Directory of surfaces plus a count-matrix cache, so a full run loads each file once."""

    def __init__(self, directory: str | Path | None = None):
        self.dir = directory
        self._counts: dict[str, object] = {}
        self._prereg: dict[tuple, dict] = {}

    def counts(self, name: str, temps=None):
        key = f"{name}|{temps}"
        if key not in self._counts:
            self._counts[key] = load_counts_for(name, self.dir, temps=temps)
        return self._counts[key]

    def prereg(self, base: str, rl: str, criterion_k: int = 64, ks=KS):
        key = (base, rl, criterion_k, ks)
        if key not in self._prereg:
            self._prereg[key] = repeated_prereg(
                self.counts(base), self.counts(rl), n=N, ks=ks,
                criterion_k=criterion_k, reps=REPS)
        return self._prereg[key]


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------

def _envelope(mat, k: int, n: int = N) -> float:
    """Naive best-temperature envelope: max over T of the mean pass@k. In-sample, so biased up."""
    return max(float(pass_at_k(mat[t].values, n, k).mean()) for t in mat.columns)


def _pooled(mat) -> np.ndarray:
    """Per-problem counts under the temperature-mixture policy (sum over the four temperatures)."""
    return mat.values.sum(axis=1)


def _split_half_envelope(base_mat, rl_mat, k: int = N, reps: int = REPS) -> float:
    """Honest version of the max-over-temperature envelope, in percentage points.

    Partition the problems in half, pick each arm's temperature on one half, read coverage off
    the other, and average both directions over `reps` partitions. This is the same envelope as
    the naive one with the in-sample selection removed, which is the only difference the row is
    meant to show. Monte Carlo noise on the returned mean is roughly +/- 0.03 pp at reps=400.
    """
    ids = list(base_mat.index)
    pos = {pid: i for i, pid in enumerate(ids)}
    pb = {t: pass_at_k(base_mat[t].values, N, k) for t in base_mat.columns}
    pr = {t: pass_at_k(rl_mat[t].values, N, k) for t in rl_mat.columns}
    deltas = []
    for rep in range(reps):
        half_a, half_b = split_ids(ids, calib_frac=0.5, seed=rep)
        for calib, ev in ((half_a, half_b), (half_b, half_a)):
            ci = np.array([pos[x] for x in calib])
            ei = np.array([pos[x] for x in ev])
            tb = max(pb, key=lambda t: pb[t][ci].mean())
            tr = max(pr, key=lambda t: pr[t][ci].mean())
            deltas.append((pr[tr][ei].mean() - pb[tb][ei].mean()) * 100.0)
    return float(np.mean(deltas))


def _union_coverage(mats) -> np.ndarray:
    """Boolean per-problem 'solved at least once anywhere in this set of surfaces'."""
    out = None
    for mat in mats:
        solved = (mat.values > 0).any(axis=1)
        out = solved if out is None else (out | solved)
    return out


# ---------------------------------------------------------------------------------------
# T1  tab:format-grid
# ---------------------------------------------------------------------------------------
_MATH_FMT = {
    ("base", "abel"): "surface_grid_base",
    ("base", "bare"): "surface_fmt_base_bare",
    ("base", "boxed"): "surface_fmt_base_boxed",
    ("step150", "abel"): "surface_grid_s1_step150",
    ("step150", "bare"): "surface_fmt_s1_step150_bare",
    ("step150", "boxed"): "surface_fmt_s1_step150_boxed",
}
_IMO_FMT = {
    ("base", "bare"): "surface_imo_base_full",
    ("base", "boxed"): "surface_imo_base_boxed",
    ("step150", "bare"): "surface_imo_s1_step150_full",
    ("step150", "boxed"): "surface_imo_s1_step150_boxed",
}

_T1_PUBLISHED = {
    ("base", "abel"): (32.06, 77.81, 89.67, 92.58, 94.77, 96.60),
    ("base", "bare"): (31.88, 74.61, 89.22, 92.48, 94.55, 96.20),
    ("base", "boxed"): (56.26, 82.53, 89.93, 92.33, 94.16, 95.60),
    ("step150", "abel"): (68.56, 85.96, 91.62, 93.59, 95.22, 96.60),
    ("step150", "bare"): (66.79, 85.48, 91.05, 92.76, 94.32, 96.00),
    # k >= 8 was withdrawn from the draft on 2026-08-13 and marked "under regeneration": the
    # published 91.38 / 93.21 / 94.86 EXCEEDED the maximum attainable over all four temperatures
    # in surface_fmt_s1_step150_boxed.parquet (91.29 / 93.10 / 94.81), so no selection rule could
    # produce them and the true source is unrecoverable (S3 versioning was never enabled).
    # None = the paper makes no claim, so there is nothing to check. The regenerated values are
    # printed by scripts/report_surfaces.py section A and reported in docs/artifact/release-spec.md.
    ("step150", "boxed"): (67.62, None, None, None, None, None),
}


def table_format_grid(ctx: Ctx) -> Table:
    """tab:format-grid  (sec. IV) -- MATH-500 pass@k by prompt format"""
    rows = []
    for key, name in _MATH_FMT.items():
        mat = ctx.counts(name)
        computed = tuple(_envelope(mat, k) * 100 for k in KS)
        rows.append(Row(f"{key[0]} / {key[1]}", computed, _T1_PUBLISHED[key]))
    return Table(
        "T1", "tab:format-grid", "paper/sections/04-prompt-format.tex",
        "MATH-500 pass@k by prompt format, n=256, each row at its own best temperature",
        tuple(f"k={k}" for k in KS), tuple(rows), row_header="model / format",
        notes=("Each cell is the naive max over the four temperatures, i.e. an in-sample "
               "maximum over four correlated estimates. This is what the paper prints; the "
               "honest split-half version of the same quantity is T4 row 2.",
               "The k=256 column is the coverage indicator 1{c>0} at k=n and carries no "
               "variance reduction."),
    )


# ---------------------------------------------------------------------------------------
# T2  tab:headline-correction
# ---------------------------------------------------------------------------------------
_T2_PUBLISHED = {
    1: (36.50, 12.29, -24.21),
    8: (8.15, 3.43, -4.72),
    32: (1.95, 1.69, -0.26),
    64: (1.01, 1.01, 0.00),
    128: (0.45, 0.45, 0.00),
    256: (0.00, 0.00, 0.00),
}


def table_headline_correction(ctx: Ctx) -> Table:
    """tab:headline-correction  (sec. IV) -- the +36.50 -> +12.29 correction"""
    fmts = ("abel", "bare", "boxed")
    env = {(m, f, k): _envelope(ctx.counts(_MATH_FMT[(m, f)]), k)
           for m in ("base", "step150") for f in fmts for k in KS}
    rows = []
    for k in KS:
        fixed = (env[("step150", "abel", k)] - env[("base", "abel", k)]) * 100
        best = (max(env[("step150", f, k)] for f in fmts)
                - max(env[("base", f, k)] for f in fmts)) * 100
        rows.append(Row(f"k={k}",
                        (fixed, best, best - fixed),
                        _T2_PUBLISHED[k]))
    return Table(
        "T2", "tab:headline-correction", "paper/sections/04-prompt-format.tex",
        "Recomputing the headline with each model at its own best format and temperature "
        "(RL minus base, percentage points, MATH-500, seed 1)",
        ("fixed abel", "best format per model", "change"), tuple(rows), row_header="k",
        notes=("'best format per model' takes each arm's max over BOTH format and temperature, "
               "so it is doubly in-sample. It is the correct comparison to make against the "
               "fixed-format protocol, not an estimate of either arm's true best.",),
    )


# ---------------------------------------------------------------------------------------
# T3  tab:three-seed
# ---------------------------------------------------------------------------------------
_MATH_SEEDS = {"seed1": "surface_grid_s1_step150",
               "seed2": "surface_grid_s2_step150",
               "seed3": "surface_grid_s3_step150"}
_T3_PUBLISHED = {
    ("seed1", 1): (35.36, 28.37, 42.51), ("seed2", 1): (35.73, 26.89, 42.88),
    ("seed3", 1): (35.71, 27.27, 43.52),
    ("seed1", 8): (9.26, 6.15, 13.03), ("seed2", 8): (9.33, 5.64, 13.11),
    ("seed3", 8): (9.49, 5.76, 13.26),
    ("seed1", 32): (2.06, 1.10, 3.20), ("seed2", 32): (1.94, 0.62, 3.17),
    ("seed3", 32): (2.07, 0.90, 3.18),
    ("seed1", 64): (0.94, 0.20, 1.66), ("seed2", 64): (0.61, -0.19, 1.36),
    ("seed3", 64): (0.74, -0.00, 1.53),
    ("seed1", 128): (0.36, -0.55, 1.12), ("seed2", 128): (-0.00, -0.80, 0.81),
    ("seed3", 128): (-0.03, -0.85, 0.89),
    ("seed1", 256): (-0.15, -1.50, 1.00), ("seed2", 256): (-0.24, -1.75, 1.00),
    ("seed3", 256): (-0.62, -1.75, 0.50),
}


def table_three_seed(ctx: Ctx) -> Table:
    """tab:three-seed  (sec. V) -- three-seed pre-registered replication"""
    summaries = {seed: {r[0]: r for r in summarize(ctx.prereg("surface_grid_base", f), ks=KS)}
                 for seed, f in _MATH_SEEDS.items()}
    rows = []
    for k in KS:
        for seed in _MATH_SEEDS:
            _, _, _, delta, lo, hi, _ = summaries[seed][k]
            rows.append(Row(f"k={k} {seed}",
                            (delta, lo, hi),
                            _T3_PUBLISHED[(seed, k)]))
    return Table(
        "T3", "tab:three-seed", "paper/sections/05-large-k-null.tex",
        "MATH-500, RL minus base in percentage points under the pre-registered protocol "
        f"(temperature selected per arm on a calibration split, {REPS} partitions)",
        ("delta pp", "lo 2.5%", "hi 97.5%"), tuple(rows), row_header="k / seed",
        notes=("The interval is the [2.5, 97.5] range of the per-partition delta, i.e. it "
               "captures split-selection variance, not generation variance in c.",
               "Deterministic: split seeds are the partition indices 0..399."),
    )


# ---------------------------------------------------------------------------------------
# T4  tab:protocols
# ---------------------------------------------------------------------------------------
# Each protocol is also read at the largest k <= n/2 that ITS OWN budget supports: k=128 for the
# single-surface rows (n=256), k=512 for the temperature-pooled row (n=1024) and k=1536 for the
# format-and-temperature-pooled row (n=3072). That column is where two of the five rows flip sign.
_T4_PUBLISHED = {
    "naive max-over-T (abel)": (0.00, None, None, None, 0.45),
    "split-half envelope (abel)": (-0.36, None, None, None, 0.48),
    "matched T=0.6 (abel)": (-1.20, 9, 3, 0.146, -0.42),
    "union over T (abel)": (-0.80, 5, 1, 0.219, -0.11),
    "union over T, all three formats": (-0.20, 2, 1, 1.000, -0.37),
}
_T4_FORMATS = ("abel", "bare", "boxed")


def table_protocols(ctx: Ctx) -> Table:
    """tab:protocols  (sec. V) -- coverage under five protocols, at k=n and at k <= n/2"""
    base = ctx.counts("surface_grid_base")
    rl = ctx.counts("surface_grid_s1_step150")
    half = N // 2
    rows = []

    rows.append(Row("naive max-over-T (abel)",
                    ((_envelope(rl, N) - _envelope(base, N)) * 100, None, None, None,
                     (_envelope(rl, half) - _envelope(base, half)) * 100),
                    _T4_PUBLISHED["naive max-over-T (abel)"]))

    rows.append(Row("split-half envelope (abel)",
                    (_split_half_envelope(base, rl, k=N), None, None, None,
                     _split_half_envelope(base, rl, k=half)),
                    _T4_PUBLISHED["split-half envelope (abel)"]))

    b06, r06 = base[0.6].values, rl[0.6].values
    b_only, r_only, p = exact_mcnemar(b06 > 0, r06 > 0)
    rows.append(Row("matched T=0.6 (abel)",
                    (((r06 > 0).mean() - (b06 > 0).mean()) * 100, b_only, r_only, p,
                     (pass_at_k(r06, N, half).mean() - pass_at_k(b06, N, half).mean()) * 100),
                    _T4_PUBLISHED["matched T=0.6 (abel)"]))

    # Pooling changes the budget, so "k <= n/2" moves with it: n=1024 -> k=512, n=3072 -> k=1536.
    ub, ur = _union_coverage([base]), _union_coverage([rl])
    b_only, r_only, p = exact_mcnemar(ub, ur)
    pb, pr = _pooled(base), _pooled(rl)
    rows.append(Row("union over T (abel)",
                    ((ur.mean() - ub.mean()) * 100, b_only, r_only, p,
                     (pass_at_k(pr, POOLED_N, POOLED_N // 2).mean()
                      - pass_at_k(pb, POOLED_N, POOLED_N // 2).mean()) * 100),
                    _T4_PUBLISHED["union over T (abel)"]))

    bmats = [ctx.counts(_MATH_FMT[("base", f)]) for f in _T4_FORMATS]
    rmats = [ctx.counts(_MATH_FMT[("step150", f)]) for f in _T4_FORMATS]
    ub, ur = _union_coverage(bmats), _union_coverage(rmats)
    b_only, r_only, p = exact_mcnemar(ub, ur)
    wide_n = POOLED_N * len(_T4_FORMATS)
    fb = sum(_pooled(m) for m in bmats)
    fr = sum(_pooled(m) for m in rmats)
    rows.append(Row("union over T, all three formats",
                    ((ur.mean() - ub.mean()) * 100, b_only, r_only, p,
                     (pass_at_k(fr, wide_n, wide_n // 2).mean()
                      - pass_at_k(fb, wide_n, wide_n // 2).mean()) * 100),
                    _T4_PUBLISHED["union over T, all three formats"]))

    return Table(
        "T4", "tab:protocols", "paper/sections/05-large-k-null.tex",
        "RL minus base coverage on MATH-500 under five protocols, at k=n and at the largest "
        "k <= n/2 that the same budget supports",
        ("delta at k=n", "base-only", "RL-only", "exact p", "delta at k<=n/2"), tuple(rows),
        row_header="protocol",
        notes=("Rows 1-2 report only a delta; the paper prints no counts or test for them.",
               "The last column uses each protocol's OWN budget: k=128 for the three "
               "single-surface rows (n=256), k=512 for the temperature-pooled row (n=1024), "
               "k=1536 for the format-and-temperature-pooled row (n=3072).",
               "TWO OF FIVE ROWS FLIP SIGN between the two columns -- naive envelope 0.00 -> "
               "+0.45 and split-half -0.36 -> +0.48. The k=n column is the degenerate coverage "
               "indicator, so the k<=n/2 column is the better-behaved statistic and the sign of "
               "the headline depends on which one a protocol happens to report.",
               "Row 2 is a Monte Carlo average over 400 half-splits in both directions and "
               "carries roughly +/- 0.03 pp of simulation noise; read it to one decimal."),
    )


# ---------------------------------------------------------------------------------------
# T5  tab:temp-selection
# ---------------------------------------------------------------------------------------
_T5_PUBLISHED = {"base": (257, 143, 0, 0), "seed1": (24, 73, 209, 94),
                 "seed2": (44, 134, 179, 43), "seed3": (56, 80, 201, 63)}


def table_temp_selection(ctx: Ctx) -> Table:
    """tab:temp-selection  (sec. V) -- out-of-sample temperature counts"""
    pre = {seed: ctx.prereg("surface_grid_base", f) for seed, f in _MATH_SEEDS.items()}
    rows = []
    base_sel = pre["seed1"]["selected"]["base"]
    rows.append(Row("base", tuple(int(base_sel.get(t, 0)) for t in TEMPS), _T5_PUBLISHED["base"]))
    for seed in _MATH_SEEDS:
        sel = pre[seed]["selected"]["rl"]
        rows.append(Row(seed, tuple(int(sel.get(t, 0)) for t in TEMPS), _T5_PUBLISHED[seed]))
    return Table(
        "T5", "tab:temp-selection", "paper/sections/A1-appendix.tex",
        f"Temperature selected out of sample, counts over {REPS} calibration splits, "
        "criterion coverage at pass@64",
        tuple(f"T={t}" for t in TEMPS), tuple(rows), row_header="model",
        notes=("The base row is identical across the three seed runs by construction: the base "
               "arm's selection does not depend on which RL checkpoint it is compared against.",),
    )


# ---------------------------------------------------------------------------------------
# T6  tab:imo   /   T9  tab:imo-levels
# ---------------------------------------------------------------------------------------
_T6_PUBLISHED = {1: (1.33, 0.76), 8: (2.83, 1.39), 32: (2.67, 0.57),
                 64: (2.47, -0.07), 128: (2.19, -0.87), 256: (1.75, -1.25)}
_T9_PUBLISHED = {
    ("base", "bare"): (4.33, 16.00, 27.92, 34.23, 40.35, 46.25),
    ("base", "boxed"): (5.11, 18.10, 30.96, 37.67, 43.89, 49.50),
    ("step150", "bare"): (5.66, 18.83, 30.59, 36.70, 42.55, 48.00),
    ("step150", "boxed"): (5.87, 19.49, 31.54, 37.60, 43.02, 48.25),
}


def _imo_envelopes(ctx: Ctx) -> dict:
    return {key: {k: _envelope(ctx.counts(name), k) for k in KS}
            for key, name in _IMO_FMT.items()}


def table_imo_deltas(ctx: Ctx) -> Table:
    """tab:imo  (sec. V) -- IMO RL-minus-base by prompt format"""
    env = _imo_envelopes(ctx)
    rows = []
    for k in KS:
        cells = tuple((env[("step150", f)][k] - env[("base", f)][k]) * 100
                      for f in ("bare", "boxed"))
        rows.append(Row(f"k={k}", cells, _T6_PUBLISHED[k]))
    return Table(
        "T6", "tab:imo", "paper/sections/05-large-k-null.tex",
        "IMO-AnswerBench, RL minus base in percentage points, by prompt format (base and seed 1)",
        ("bare (no instruction)", "boxed"), tuple(rows), row_header="k",
        notes=("Each cell is a difference of two max-over-temperature envelopes and is not a "
               "paired test. The paper does not claim significance for any cell here.",),
    )


def table_imo_levels(ctx: Ctx) -> Table:
    """tab:imo-levels  (appendix) -- IMO absolute pass@k levels"""
    env = _imo_envelopes(ctx)
    rows = [Row(f"{m} / {f}", tuple(env[(m, f)][k] * 100 for k in KS),
                _T9_PUBLISHED[(m, f)])
            for (m, f) in _IMO_FMT]
    return Table(
        "T9", "tab:imo-levels", "paper/sections/A1-appendix.tex",
        "IMO-AnswerBench absolute pass@k levels, percent, each cell the max over temperature",
        tuple(f"k={k}" for k in KS), tuple(rows), row_header="model / format",
    )


# ---------------------------------------------------------------------------------------
# T7  tab:power
# ---------------------------------------------------------------------------------------
_T7_PUBLISHED = {
    "MATH pooled n=1024": (37, 7, 438, 88, 6),
    "MATH T=0.6": (54, 11, 400, 80, 12),
    "IMO pooled n=1024": (260, 65, 94, 24, 40),
}


def min_attainable_p(n_discordant: int) -> float:
    """Smallest two-sided p the exact conditional test can produce from `n_d` discordant pairs.

    Attained at the all-one-way split, so it is `2 * 0.5**n_d` capped at 1. This is the
    STRUCTURAL power question -- asked before the observed split is seen -- and it is why the
    threshold for `p < 0.05` to be reachable at all is `n_d >= 6`.

    Computed here from the value rather than read off `power.py`'s MIN_DISCORDANT_FOR_SIG,
    deliberately. That constant is documented as a bound on the discordant TOTAL but was applied
    as `max(lost, gained) >= 6`, which conditions on the realised data and is circular as a power
    statement; it put a wrong verdict on two rows of tab:unified-power. A reproduction path has to
    compare values, not trust names, so this function depends on no constant at all.
    """
    if n_discordant < 0:
        raise ValueError("n_discordant must be non-negative")
    return min(1.0, 2.0 * 0.5 ** n_discordant)


def _power_row(label, base_c, rl_c, n) -> Row:
    pw = benchmark_power(base_c, rl_c, n=n)
    computed = (pw["at_risk"], round(pw["at_risk_frac"] * 100),
                pw["immovable"], round(pw["immovable_frac"] * 100),
                pw["lost"] + pw["gained"])
    return Row(label, computed, _T7_PUBLISHED[label])


def table_power(ctx: Ctx) -> Table:
    """tab:power  (sec. VI) -- structural power of each benchmark"""
    math_b, math_r = ctx.counts("surface_grid_base"), ctx.counts("surface_grid_s1_step150")
    imo_b, imo_r = ctx.counts("surface_imo_base_full"), ctx.counts("surface_imo_s1_step150_full")
    rows = (
        _power_row("MATH pooled n=1024", _pooled(math_b), _pooled(math_r), POOLED_N),
        _power_row("MATH T=0.6", math_b[0.6].values, math_r[0.6].values, N),
        _power_row("IMO pooled n=1024", _pooled(imo_b), _pooled(imo_r), POOLED_N),
    )
    nd_note = "; ".join(f"{r.label}: n_d={r.computed[4]}, p_min={min_attainable_p(r.computed[4]):.2g}"
                        for r in rows)
    return Table(
        "T7", "tab:power", "paper/sections/06-power.tex",
        "Structural power: at risk if either arm has c <= 5, immovable if both have c > 20; "
        "the last column is the discordant TOTAL, which is what bounds the attainable p",
        ("at risk", "at risk %", "immovable", "immovable %", "n_d"), tuple(rows),
        row_header="set",
        notes=("Both pooled rows use the temperature-mixture policy (sum of c over the four "
               "temperatures, n=1024) in the as-committed format: abel for MATH, bare for IMO.",
               "Percentages are rounded to whole numbers exactly as the paper prints them.",
               "n_d is lost + gained, NOT max(lost, gained). Earlier drafts printed the maximum "
               "here; the total is the structural quantity because the attainable p depends on "
               "how many pairs could have gone one way, not on how many did. " + nd_note,
               "MATH pooled sits exactly on the threshold: n_d=6 makes p<0.05 reachable, but "
               "only at a 6-0 split, and the observed split was 5-1."),
    )


# ---------------------------------------------------------------------------------------
# T8  tab:unified-power
# ---------------------------------------------------------------------------------------
#: Discordant counts reconstructed from the percentages printed in Yue et al. Table 2 (v5).
#: They are NOT recomputed from a released artifact -- see docs/prior-art-audit.md section 4.
#: The reconstruction is self-checking: the four cells sum to exactly N on both benchmarks.
_YUE_T2 = {
    "yue2025 T2, MATH500 k=128": (18, 5),
    "yue2025 T2, AIME24 k=1024": (4, 0),
}
_T8_PUBLISHED = {
    "yue2025 T2, MATH500 k=128": ("18 v 5", 23, 2.4e-7, 0.011),
    "yue2025 T2, AIME24 k=1024": ("4 v 0", 4, 0.125, 0.125),
    "ours, MATH-500 T=0.6, n=256": ("9 v 3", 12, 4.9e-4, 0.146),
    "ours, MATH-500 pooled, n=1024": ("5 v 1", 6, 0.031, 0.219),
}


def _discordant_row(label, b_only, r_only) -> Row:
    _, _, p = exact_mcnemar(np.array([True] * b_only + [False] * r_only),
                            np.array([False] * b_only + [True] * r_only))
    n_d = b_only + r_only
    computed = (f"{b_only} v {r_only}", n_d, min_attainable_p(n_d), p)
    return Row(label, computed, _T8_PUBLISHED[label])


def table_unified_power(ctx: Ctx) -> Table:
    """tab:unified-power  (sec. VI) -- every coverage comparison, exact test"""
    rows = [_discordant_row(label, b, r) for label, (b, r) in _YUE_T2.items()]

    base, rl = ctx.counts("surface_grid_base"), ctx.counts("surface_grid_s1_step150")
    b_only, r_only, _ = exact_mcnemar(base[0.6].values > 0, rl[0.6].values > 0)
    rows.append(_discordant_row("ours, MATH-500 T=0.6, n=256", b_only, r_only))

    pw = benchmark_power(_pooled(base), _pooled(rl), n=POOLED_N)
    rows.append(_discordant_row("ours, MATH-500 pooled, n=1024", pw["lost"], pw["gained"]))

    return Table(
        "T8", "tab:unified-power", "paper/sections/06-power.tex",
        "Every coverage comparison we are aware of, under the exact conditional test on its "
        "discordant pairs; n_d is the total and p_min is the smallest p that total could give",
        ("split", "n_d", "p_min", "p"), tuple(rows), row_header="comparison",
        external_inputs=(
            "The two yue2025 rows take their discordant counts (18 v 5 and 4 v 0) as INPUTS, "
            "reconstructed from percentages printed in Yue et al. arXiv 2504.13837v5 Table 2 "
            "and recorded in docs/prior-art-audit.md section 4. Only n_d, p_min and p are "
            "recomputed here. If the reconstruction is wrong, this reproduction cannot detect "
            "it -- the integrality check (four cells summing to exactly N) is the only "
            "verification available.",),
        notes=("The two 'ours' rows ARE recomputed from the released surfaces.",
               "p_min comes from `min_attainable_p`, which computes 2*0.5**n_d directly rather "
               "than consulting power.py's MIN_DISCORDANT_FOR_SIG. An earlier draft of this "
               "table carried a 'powered' column derived from that constant, which is documented "
               "as a bound on the discordant total but was applied as max(lost, gained) >= 6; "
               "that put a wrong verdict on both of the 'ours' rows. Only AIME24 is structurally "
               "incapable of significance -- n_d=4 gives p_min=0.125 whatever the split.",),
    )


# ---------------------------------------------------------------------------------------
# T10  tab:format-deltas
# ---------------------------------------------------------------------------------------
_T10_PUBLISHED = {
    ("base", "boxed - abel"): (24.21, 26.35, 25.45, 5.90),
    ("step150", "bare - abel"): (-1.77, -1.67, -1.76, -2.98),
}
_T10_CONTRASTS = (
    ("base", "boxed - abel", "surface_fmt_base_boxed", "surface_grid_base"),
    ("step150", "bare - abel", "surface_fmt_s1_step150_bare", "surface_grid_s1_step150"),
)


def table_format_deltas(ctx: Ctx) -> Table:
    """tab:format-deltas  (appendix) -- paired per-problem format deltas"""
    rows, intervals = [], {}
    for model, contrast, plus, minus in _T10_CONTRASTS:
        a, b = ctx.counts(plus), ctx.counts(minus)
        cells = []
        for t in TEMPS:
            diff = (a[t].values - b[t].values) / N * 100.0
            mean, lo, hi = paired_bootstrap(diff, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
            cells.append(mean)
            intervals[(model, t)] = (lo, hi)
        rows.append(Row(f"{model} / {contrast}", tuple(cells),
                        _T10_PUBLISHED[(model, contrast)]))
    ci_note = "; ".join(f"{m} T={t}: [{lo:+.2f}, {hi:+.2f}]"
                        for (m, t), (lo, hi) in intervals.items())
    return Table(
        "T10", "tab:format-deltas", "paper/sections/A1-appendix.tex",
        "Paired per-problem format deltas on MATH-500, percentage points of pass@1, "
        "by temperature",
        tuple(f"T={t}" for t in TEMPS), tuple(rows), row_header="model / contrast",
        notes=("The appendix flags that only the base T=0.6 cell carries a published interval. "
               f"All eight, from surface.paired_bootstrap at B={BOOTSTRAP_REPS}, "
               f"seed={BOOTSTRAP_SEED}: " + ci_note,
               "These resample problems only, so they omit generation-level variance in c.",
               "The paper's single published interval for base T=0.6 is [+22.05, +26.27]; the "
               "committed estimator gives [+22.13, +26.28]. The method matches -- the published "
               "endpoints sit inside the estimator's own seed-to-seed spread at its B=4000 "
               "default (lo +22.02..+22.23, hi +26.18..+26.37 over 40 seeds) -- but the exact "
               "number is not reproducible because no seed was recorded. Section A2 of "
               "scripts/report_surfaces.py is now the authority and pins both B and seed.",
               "Significance is an exact two-sided sign test on the per-problem direction, "
               "Holm-Bonferroni corrected over all eight comparisons: all eight survive "
               "(largest adjusted p = 3.8e-11). See scripts/report_surfaces.py section A2."),
    )


# ---------------------------------------------------------------------------------------
# T11  tab:argmax
# ---------------------------------------------------------------------------------------
_T11_PUBLISHED = {
    ("base", "abel"): (0.6, 0.6, 0.6, 0.6, 0.6, 0.6),
    ("base", "bare"): (0.6, 0.8, 0.8, 0.8, 0.8, 0.8),
    ("base", "boxed"): (0.6, 0.6, 0.6, 0.6, 0.6, 1.0),
    ("step150", "abel"): (0.6, 0.8, 1.0, 1.0, 1.2, 1.2),
    ("step150", "bare"): (0.6, 0.8, 0.8, 0.8, 1.2, 0.8),
    ("step150", "boxed"): (0.6, 0.8, 0.8, 1.2, 1.2, 1.2),
}


def _argmax_temp(mat, k: int, n: int = N) -> float:
    """Which temperature wins the envelope at this k."""
    return max(mat.columns, key=lambda t: pass_at_k(mat[t].values, n, k).mean())


def table_argmax(ctx: Ctx) -> Table:
    """tab:argmax  (appendix) -- per-cell argmax temperature behind the format grid"""
    rows = [Row(f"{m} / {f}",
                tuple(_argmax_temp(ctx.counts(_MATH_FMT[(m, f)]), k) for k in KS),
                _T11_PUBLISHED[(m, f)])
            for (m, f) in _MATH_FMT]
    return Table(
        "T11", "tab:argmax", "paper/sections/A1-appendix.tex",
        "Per-cell argmax temperature behind the MATH-500 format grid",
        tuple(f"k={k}" for k in KS), tuple(rows), row_header="model / format",
        notes=("This table is what makes T1 auditable: five of its six rows mix temperatures "
               "across k, so a T1 row is not a single decoding configuration.",
               "The +0.00 at k=256 in T2 is visible here as base abel at T=0.6 against step150 "
               "abel at T=1.2 -- two different policies, both landing on 96.60."),
    )


# ---------------------------------------------------------------------------------------
# T12  tab:headline-by-k  (the appendix restatement of T2; same quantity, same values)
# ---------------------------------------------------------------------------------------
def table_headline_by_k(ctx: Ctx) -> Table:
    """tab:headline-by-k  (appendix) -- the headline correction across k"""
    table = table_headline_correction(ctx)
    return Table(
        "T12", "tab:headline-by-k", "paper/sections/A1-appendix.tex",
        "The headline correction across k, in-sample max over format x temperature per arm",
        table.columns, table.rows, row_header="k",
        notes=("Identical in content to T2 (tab:headline-correction); the appendix restates it. "
               "Checked separately so the two cannot drift apart in the draft.",),
    )


# ---------------------------------------------------------------------------------------
# T13  tab:covertau
# ---------------------------------------------------------------------------------------
#: The paper prints "<1e-4" rather than a number below this threshold, so the recomputation
#: adopts the same convention and the cells compare as strings.
_P_FLOOR = 1e-4
_T13_TAUS = ((1 / 1024, "1/1024 (raw)"), (0.01, "0.01"), (0.05, "0.05"),
             (0.10, "0.10"), (0.25, "0.25"))
_T13_PUBLISHED = {
    "1/1024 (raw)": (98.20, 97.40, -0.80, 5, 0.219),
    "0.01": (90.80, 93.40, 2.60, 0, 0.0002),
    "0.05": (80.40, 89.20, 8.80, 0, "<1e-4"),
    "0.10": (68.40, 85.40, 17.00, 1, "<1e-4"),
    "0.25": (33.20, 77.60, 44.40, 0, "<1e-4"),
}


def table_covertau(ctx: Ctx) -> Table:
    """tab:covertau  (sec. VI-B) -- Cover@tau on MATH-500, pooled over four temperatures"""
    from passk.eval.cover_tau import cover_at_tau

    base = _pooled(ctx.counts("surface_grid_base"))
    rl = _pooled(ctx.counts("surface_grid_s1_step150"))
    base_pp = [(POOLED_N, int(c)) for c in base]
    rl_pp = [(POOLED_N, int(c)) for c in rl]

    rows = []
    for tau, label in _T13_TAUS:
        cov_b, cov_r = cover_at_tau(base_pp, tau), cover_at_tau(rl_pp, tau)
        b_only, _, p = exact_mcnemar(base / POOLED_N >= tau, rl / POOLED_N >= tau)
        rows.append(Row(label,
                        (cov_b * 100, cov_r * 100, (cov_r - cov_b) * 100, b_only,
                         "<1e-4" if p < _P_FLOOR else p),
                        _T13_PUBLISHED[label]))
    return Table(
        "T13", "tab:covertau", "paper/sections/06b-guessing.tex",
        "Cover@tau on MATH-500, pooled over four temperatures (n=1024), RL minus base",
        ("base", "RL", "delta pp", "base-only", "p"), tuple(rows), row_header="tau",
        notes=("Coverage is `cover_at_tau` from passk/eval/cover_tau.py -- the tested library "
               "implementation -- not a reimplementation here.",
               "The tau=1/1024 row is the raw coverage indicator and is the same quantity as "
               "T4's union-over-temperatures row, which is why its -0.80 pp and p=0.219 agree "
               "with it exactly. Every row above tau=1/1024 is a different, and better-powered, "
               "statistic: raising tau moves problems out of the fringe where c=0 does not imply "
               "p=0, and the base-only count collapses from 5 to 0.",
               "Exact p values below the paper's 1e-4 floor: tau=0.05 gives 1.1e-13, tau=0.10 "
               "gives 1.1e-24, tau=0.25 gives 3.0e-67."),
    )


BUILDERS = {
    "T1": table_format_grid,
    "T2": table_headline_correction,
    "T3": table_three_seed,
    "T4": table_protocols,
    "T5": table_temp_selection,
    "T6": table_imo_deltas,
    "T7": table_power,
    "T8": table_unified_power,
    "T9": table_imo_levels,
    "T10": table_format_deltas,
    "T11": table_argmax,
    "T12": table_headline_by_k,
    "T13": table_covertau,
}

#: Paper tables that carry no recomputable numbers, listed so the coverage claim is complete.
NON_NUMERIC = {
    "tab:scope": ("paper/sections/08-discussion.tex",
                  "Scope of each claim. Prose cells (evidence, scope) plus two numbers that "
                  "are quoted from T2 (-24.21 pp) and from the type-I simulation, which has "
                  "no released artifact behind it (appendix A1 marks it TODO)."),
}

#: Surfaces every builder needs, so the CLI can fail early with a useful message.
REQUIRED_SURFACES = tuple(sorted(
    set(_MATH_FMT.values()) | set(_IMO_FMT.values()) | set(_MATH_SEEDS.values())))


def build(tids=None, directory=None) -> list[Table]:
    """Build the requested tables (default: all) from surfaces in `directory`."""
    ctx = Ctx(directory)
    tids = list(BUILDERS) if tids is None else list(tids)
    unknown = [t for t in tids if t not in BUILDERS]
    if unknown:
        raise KeyError(f"unknown table id(s) {unknown}; known: {list(BUILDERS)}")
    return [BUILDERS[t](ctx) for t in tids]
