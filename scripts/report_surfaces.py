#!/usr/bin/env python
"""Regenerate every results table in docs/STATUS.md from the eval SURFACE parquets.

This is the reproducibility entry point: STATUS.md quotes numbers, this script produces them, and
it is built on `passk.analysis` so the estimator, the pairing checks and the pre-registered
selection are the tested library code rather than a one-off.

    aws s3 sync s3://passk-checkpoints/eval/ /tmp/surfaces/
    python scripts/report_surfaces.py --dir /tmp/surfaces

Sections:
  A  prompt-format grid on MATH-500 and the recomputed headline (the +36.50 -> +12.29 correction)
  A2 paired per-problem format deltas with intervals and a named, multiplicity-corrected test
  B  IMO with and without the \\boxed{} instruction (the OOD gain was a format artifact)
  C  three-seed pre-registered replication (calibration-split temperature selection)
  D  coverage at k=n on the fullest envelope, exact conditional test
  E  structural power: can these benchmarks answer the coverage question at all

Section A2 was added 2026-08-13. Before that this script imported `paired_bootstrap` and never
called it: the eight paired format deltas, the `[+22.05, +26.27]` interval and every use of the
word "significant" attached to them had NO committed code path. They came from the un-promoted
session analysis that docs/STATUS.md lists under "Not in git". The paper's reproducibility
appendix claimed otherwise. See `python scripts/reproduce.py --list` for which paper table each
section feeds.
"""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import numpy as np

from passk.analysis.power import benchmark_power, saturation_curve
from passk.analysis.prereg import repeated_prereg, summarize
from passk.analysis.surface import TEMPS, exact_mcnemar, load_counts, pass_at_k, paired_bootstrap

KS = (1, 8, 32, 64, 128, 256)
N = 256

MATH_FORMATS = {
    ("base", "abel"): "surface_grid_base.parquet",
    ("base", "bare"): "surface_fmt_base_bare.parquet",
    ("base", "boxed"): "surface_fmt_base_boxed.parquet",
    ("step150", "abel"): "surface_grid_s1_step150.parquet",
    ("step150", "bare"): "surface_fmt_s1_step150_bare.parquet",
    ("step150", "boxed"): "surface_fmt_s1_step150_boxed.parquet",
}
IMO_FORMATS = {
    ("base", "bare"): "surface_imo_base_full.parquet",
    ("base", "boxed"): "surface_imo_base_boxed.parquet",
    ("step150", "bare"): "surface_imo_s1_step150_full.parquet",
    ("step150", "boxed"): "surface_imo_s1_step150_boxed.parquet",
}
MATH_SEEDS = {"seed1": "surface_grid_s1_step150.parquet",
              "seed2": "surface_grid_s2_step150.parquet",
              "seed3": "surface_grid_s3_step150.parquet"}
IMO_SEEDS = {"seed1": "surface_imo_s1_step150_full.parquet",
             "seed2": "surface_imo_s2_step150_full.parquet",
             "seed3": "surface_imo_s3_step150_full.parquet"}

# The paired contrasts behind the appendix's tab:format-deltas, as (model, label, plus, minus).
# Each cell is the per-problem difference `plus - minus` in pass@1 percentage points.
# NOTE the arms available: `bare` and `boxed` exist for the BASE model and for seed 1 only.
# Seeds 2 and 3 were never run in any format but `abel`, so this contrast cannot be replicated
# across seeds -- the paper's headline format result is one seed. See docs/artifact/inventory.md.
FORMAT_CONTRASTS = (
    ("base", "boxed - abel",
     "surface_fmt_base_boxed.parquet", "surface_grid_base.parquet"),
    ("step150", "bare - abel",
     "surface_fmt_s1_step150_bare.parquet", "surface_grid_s1_step150.parquet"),
)
# 4000 (the paired_bootstrap default) leaves +/-0.19 pp of Monte Carlo noise on the interval
# endpoints, which is 19x the precision the paper prints them to. 20000 brings that to ~0.06 pp.
BOOTSTRAP_REPS = 20000
BOOTSTRAP_SEED = 0


def _envelope(mat, k):
    """Max over temperature of the mean pass@k (the naive best-temperature envelope)."""
    return max(pass_at_k(mat[t].values, N, k).mean() for t in TEMPS)


def _argmax_temp(mat, k):
    """Which temperature wins the envelope at this k. Printed so every cell is traceable."""
    return max(TEMPS, key=lambda t: pass_at_k(mat[t].values, N, k).mean())


def _format_grid(d: Path, files, title, formats):
    print(f"\n{'=' * 96}\n{title}\n{'=' * 96}")
    mats = {key: load_counts(d / f) for key, f in files.items()}
    best = {}
    print(f'{"model":>8} {"format":>6} | ' + " ".join(f'{"k=" + str(k):>8}' for k in KS))
    for key, mat in mats.items():
        vals = [_envelope(mat, k) for k in KS]
        for k, v in zip(KS, vals):
            best[(*key, k)] = v
        print(f"{key[0]:>8} {key[1]:>6} | " + " ".join(f"{v * 100:>8.2f}" for v in vals))
        # the winning temperature per cell, so a published row can be traced or refuted
        print(f'{"":>8} {"at T=":>6} | '
              + " ".join(f"{_argmax_temp(mat, k):>8.1f}" for k in KS))

    print(f'\n{"k":>5} | ' + " | ".join(f"{f:>14}" for f in formats) + f' | {"best-per-model":>14}')
    for k in KS:
        cells = [(best[("step150", f, k)] - best[("base", f, k)]) * 100 for f in formats]
        bp = (max(best[("step150", f, k)] for f in formats)
              - max(best[("base", f, k)] for f in formats)) * 100
        print(f"{k:>5} | " + " | ".join(f"{c:>+14.2f}" for c in cells) + f" | {bp:>+14.2f}")

    for model in ("base", "step150"):
        v = {f: best[(model, f, 1)] * 100 for f in formats}
        print(f"  {model:>8} pass@1 by format: "
              + ", ".join(f"{f}={x:.2f}" for f, x in v.items())
              + f"   -> best = {max(v, key=v.get)}")
    return mats


def _exact_sign_test(diff):
    """Exact two-sided sign test on the direction of a paired per-problem difference.

    Conditions on the problems that moved at all (ties carry no information about direction) and
    asks whether the split between improved and worsened is consistent with a fair coin. Exact,
    paired, and assumption-free about the size of the differences -- which matters here because
    the per-problem deltas are bounded counts, not anything like normal.

    Returns (n_improved, n_worsened, two_sided_p).
    """
    pos = int(np.sum(diff > 0))
    neg = int(np.sum(diff < 0))
    nd = pos + neg
    if nd == 0:
        return pos, neg, 1.0
    tail = sum(comb(nd, i) for i in range(min(pos, neg) + 1))
    # nd runs to several hundred here, so 2**nd overflows a float; do the ratio in log space.
    log2p = 1.0 + np.log2(float(tail)) - nd if tail else -np.inf
    return pos, neg, float(min(1.0, 2.0 ** log2p)) if log2p > -1000 else (pos, neg, 0.0)[2]


def _holm(pvalues):
    """Holm-Bonferroni step-down adjusted p-values, in the input order.

    Controls the family-wise error rate over the eight format comparisons at once. Uniformly
    more powerful than plain Bonferroni and makes the same assumption (none).
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted


def _format_deltas(d: Path, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED):
    """A2. Paired per-problem format deltas, with intervals and a named, corrected test.

    This is the committed code path for the appendix's tab:format-deltas and for every claim in
    the draft that a format delta is "significant". Both quantities are computed from raw (n, c),
    paired on problem_id by load_counts' sort.
    """
    print(f"\n{'=' * 96}\nA2. PAIRED PER-PROBLEM FORMAT DELTAS -- MATH-500 pass@1"
          f"\n{'=' * 96}")
    print(f"  interval: 95% percentile CI from `surface.paired_bootstrap`, B={reps}, seed={seed},")
    print("            resampling PROBLEMS only -- it omits generation-level variance in c and is")
    print("            therefore optimistic. Monte Carlo noise on the endpoints is ~0.06 pp at")
    print(f"            B={reps} (~0.19 pp at the B=4000 default), so read them to 1 decimal.")
    print("  test:     exact two-sided sign test on the per-problem direction of change,")
    print("            Holm-Bonferroni adjusted across all 8 comparisons (family-wise alpha=0.05).")
    print("            The interval speaks to the MEAN shift, the sign test to the direction;")
    print("            they are different claims and both are reported.")

    rows, pvals = [], []
    for model, label, plus_file, minus_file in FORMAT_CONTRASTS:
        plus, minus = load_counts(d / plus_file), load_counts(d / minus_file)
        for t in TEMPS:
            diff = (plus[t].values - minus[t].values) / N * 100.0
            mean, lo, hi = paired_bootstrap(diff, reps=reps, seed=seed)
            pos, neg, p = _exact_sign_test(diff)
            rows.append([model, label, t, mean, lo, hi, pos, neg, len(diff) - pos - neg, p])
            pvals.append(p)

    adjusted = _holm(pvals)
    print(f'\n{"model":>8} {"contrast":>14} {"T":>4} | {"delta pp":>9} {"95% CI":>18} '
          f'| {"up":>4} {"down":>5} {"tied":>5} | {"sign p":>10} {"Holm p":>10}  sig')
    for row, adj in zip(rows, adjusted):
        model, label, t, mean, lo, hi, pos, neg, tie, p = row
        star = "*" if adj < 0.05 else " "
        print(f"{model:>8} {label:>14} {t:>4.1f} | {mean:>+9.2f} [{lo:>+7.2f},{hi:>+7.2f}] "
              f"| {pos:>4} {neg:>5} {tie:>5} | {p:>10.2e} {adj:>10.2e}   {star}")
    n_sig = sum(a < 0.05 for a in adjusted)
    print(f"\n  {n_sig}/8 comparisons significant after Holm-Bonferroni at family-wise alpha=0.05.")
    return rows


def _prereg_table(d: Path, base_file, seed_files, title):
    print(f"\n{'=' * 96}\n{title}\n{'=' * 96}")
    base = load_counts(d / base_file)
    results = {}
    for name, f in seed_files.items():
        results[name] = repeated_prereg(base, load_counts(d / f), n=N, ks=KS, criterion_k=64)
    first = next(iter(results.values()))
    print("  base selected T:", dict(sorted(first["selected"]["base"].items())))
    for name, r in results.items():
        print(f"  {name} selected T:", dict(sorted(r["selected"]["rl"].items())))
    print(f'\n{"k":>5} | ' + " | ".join(f"{n:>24}" for n in results))
    rows = {n: {r[0]: r for r in summarize(r_, ks=KS)} for n, r_ in results.items()}
    for k in KS:
        cells = []
        for name in results:
            _, _, _, delta, lo, hi, sig = rows[name][k]
            cells.append(f'{delta:+6.2f}[{lo:+6.2f},{hi:+6.2f}]{"*" if sig else " "}')
        print(f"{k:>5} | " + " | ".join(cells))


def _coverage_and_power(label, mats, formats):
    print(f"\n{'-' * 96}\n{label}\n{'-' * 96}")
    n_prob = len(next(iter(mats.values())))
    cov = {}
    for model in ("base", "step150"):
        u = np.zeros(n_prob, bool)
        for f in formats:
            u |= (mats[(model, f)].values > 0).any(axis=1)
        cov[model] = u
        print(f"  {model:>8} coverage over all formats x temps: {u.sum():>4}/{n_prob} "
              f"({u.mean() * 100:.2f}%)")
    b_only, r_only, p = exact_mcnemar(cov["base"], cov["step150"])
    delta = (cov["step150"].mean() - cov["base"].mean()) * 100
    print(f"  base-only {b_only}, RL-only {r_only}, exact two-sided p = {p:.4f}, "
          f"delta {delta:+.2f} pp")

    # structural power on the temperature-pooled policy of the as-committed format arm
    fmt = formats[0]
    pb = mats[("base", fmt)].values.sum(axis=1)
    pr = mats[("step150", fmt)].values.sum(axis=1)
    pw = benchmark_power(pb, pr, n=N * len(TEMPS))
    print(f"  power ({fmt}, pooled n={N * len(TEMPS)}): at-risk {pw['at_risk']}/{pw['n_problems']} "
          f"({pw['at_risk_frac'] * 100:.0f}%), immovable {pw['immovable']} "
          f"({pw['immovable_frac'] * 100:.0f}%), lost {pw['lost']}, gained {pw['gained']}")
    # Structural power is the discordant TOTAL and the best p it could give, printed apart from the
    # observed split so the two are not read off each other (docs/results-audit.md D14).
    print(f"    {pw['n_discordant']} discordant total -> best attainable p "
          f"{pw['min_attainable_p']:.3g}, significance attainable: {pw['significance_attainable']}")
    sat = saturation_curve(pb, n=N * len(TEMPS))
    print(f"  base saturation: pass@k {[round(v * 100, 2) for v in sat['pass_at_k']]} at k={sat['ks']}")
    print(f"    per-doubling increments {[round(i * 100, 2) for i in sat['per_doubling_increment']]} pp"
          f" -> saturated: {sat['saturated']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, help="directory holding the synced surface parquets")
    ap.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS,
                    help=f"resamples for the section A2 paired bootstrap (default {BOOTSTRAP_REPS})")
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED,
                    help=f"RNG seed for the section A2 paired bootstrap (default {BOOTSTRAP_SEED})")
    a = ap.parse_args(argv)
    d = Path(a.dir)

    math_mats = _format_grid(d, MATH_FORMATS, "A. PROMPT-FORMAT GRID -- MATH-500",
                             ("abel", "bare", "boxed"))
    _format_deltas(d, reps=a.bootstrap_reps, seed=a.bootstrap_seed)
    imo_mats = _format_grid(d, IMO_FORMATS, "B. PROMPT-FORMAT GRID -- IMO-AnswerBench-400 (OOD)",
                            ("bare", "boxed"))
    _prereg_table(d, "surface_grid_base.parquet", MATH_SEEDS,
                  "C1. THREE-SEED PRE-REGISTERED REPLICATION -- MATH-500 (abel)")
    _prereg_table(d, "surface_imo_base_full.parquet", IMO_SEEDS,
                  "C2. THREE-SEED PRE-REGISTERED REPLICATION -- IMO-400 (bare)")
    print(f"\n{'=' * 96}\nD/E. COVERAGE ON THE FULLEST ENVELOPE, AND STRUCTURAL POWER\n{'=' * 96}")
    _coverage_and_power("MATH-500", math_mats, ("abel", "bare", "boxed"))
    _coverage_and_power("IMO-400", imo_mats, ("bare", "boxed"))


if __name__ == "__main__":
    main()
