"""Does what RL does in-distribution also happen out-of-distribution, and by how much?

Two effects are attributed to RL on the in-distribution benchmark (MATH-500):

- **sharpening** -- pass@1 rises far more than coverage does, i.e. the policy concentrates mass
  on solutions it could already reach;
- **temperature-hardening** -- the RL policy's success rate barely moves across the temperature
  grid while the base model's collapses (docs/STATUS.md: pooling across temperatures costs the
  base 42% of its mean success rate and the RL model only 4%).

The open claim this module audits is that the first effect *transfers* to an out-of-distribution
benchmark (IMO-AnswerBench-400) only weakly (~15%) while the second transfers strongly (~57-77%).
The claim was never written down with an estimand, so this module implements both defensible
readings of "transfers at X%" and reports them side by side:

- **magnitude transfer** -- the ratio of the OOD effect size to the ID effect size. Because the
  two benchmarks have base pass@1 rates a factor of ~7 apart (32% vs 4.3%), "effect size" has to
  commit to a scale, and the ratio is not scale-invariant: `transfer_pp` measures it in percentage
  points and `transfer_log` in log rate ratio. Both are reported precisely because they disagree.
- **incidence transfer** -- the fraction of problems on which the improvement is individually
  credible, from an exact conditional (Fisher/hypergeometric) test per problem with a Bonferroni
  correction. This is the reading that reproduces "~15%", and `incidence_under_transfer` exists to
  show why it must not be believed: on a benchmark where the base solves 4% of samples, the same
  multiplicative effect is far less often individually detectable, so incidence measures the
  benchmark's power as much as the model's transfer.

Everything is guarded against the failure modes this project has already been bitten by:

- the temperature AND the prompt format are selected per model on a CALIBRATION split and read off
  the disjoint eval split (`select_arm`), because both are free parameters that moved the headline
  by tens of points when fixed once for both arms;
- every within-benchmark comparison is paired on problem_id and recomputed from raw (n, c);
- the per-problem test is the exact conditional one, never the plug-in shared-p binomial, which has
  ~49% type-I error in the low-count fringe where OOD problems all live;
- nothing is read at k = n.

The transfer ratio itself is NOT paired -- the two benchmarks have disjoint problem sets -- so its
interval comes from the repeated-split distribution of the ratio, with the two benchmarks split
independently in each repetition.
"""
from __future__ import annotations

import collections
from math import lgamma

import numpy as np

from passk.analysis.surface import TEMPS, assert_paired, pass_at_k
from passk.eval.splits import split_ids


# --- pre-registered selection of the (prompt format, temperature) arm -----------------------

def select_arm(arms: dict, n: int, criterion_k: int, idx: np.ndarray) -> tuple:
    """The (format, temperature) maximizing mean pass@`criterion_k` over the problems in `idx`.

    `arms` maps a prompt-format name to that arm's problem_id x temperature count matrix. Format
    is selected jointly with temperature and on the same footing: docs/STATUS.md shows the base
    model gains +24 pp of pass@1 from the prompt string alone, so a protocol that lets each model
    choose its temperature but not its format is still an unfair comparison.

    `idx` must be CALIBRATION-split positions. Passing eval positions here reproduces the
    in-sample-selection bug that produced the retracted "exact tie at pass@256".
    """
    best, best_val = None, -np.inf
    for fmt, mat in sorted(arms.items()):
        for t in TEMPS:
            v = pass_at_k(mat[t].values[idx], n, criterion_k).mean()
            if v > best_val:
                best, best_val = (fmt, t), float(v)
    return best


def _ratio(num: float, den: float) -> float:
    """OOD-over-ID, NaN when the in-distribution effect is zero (the ratio says nothing then)."""
    return float(num / den) if den != 0 else float("nan")


def _rate(arms: dict, setting: tuple, n: int, idx: np.ndarray) -> float:
    """Mean per-problem success rate (= pass@1) of one arm at one temperature, on `idx`."""
    fmt, t = setting
    return float(arms[fmt][t].values[idx].mean() / n)


def temperature_sensitivity(arms: dict, setting: tuple, n: int, idx: np.ndarray,
                            mode: str = "pooled") -> float:
    """Fraction of its success rate a model loses by being run off its chosen temperature.

    `pooled`: `1 - mean_T p(T) / p(T*)`, the cost of running a uniform mixture over the whole grid.
    This is exactly the "pooling across temperatures is not neutral" statistic of docs/STATUS.md
    methodological finding 3 (42% for the base, 4% for the RL model), turned into a per-model
    number so the two models can be differenced.
    `endpoint`: `1 - p(T_max) / p(T*)`, the cost of the single hottest setting. Reported because
    the pooled version depends on which temperatures the grid happens to contain, and a claim that
    only holds for one grid is not a claim about the model.

    The reference `T*` is fixed by `setting`, which `select_arm` chose on the CALIBRATION split.
    Taking the reference as an in-sample max over the same rows would bias this upward, and by
    more for the noisier model.
    """
    fmt, _ = setting
    mat = arms[fmt]
    ref = _rate(arms, setting, n, idx)
    if ref <= 0:
        raise ValueError("reference temperature has zero success rate; sensitivity is undefined")
    if mode == "pooled":
        off = float(np.mean([mat[t].values[idx].mean() / n for t in TEMPS]))
    elif mode == "endpoint":
        off = float(mat[max(TEMPS)].values[idx].mean() / n)
    else:
        raise ValueError(f"unknown sensitivity mode {mode!r}")
    return 1.0 - off / ref


def benchmark_effects(base_arms: dict, rl_arms: dict, n: int, calib_idx, eval_idx,
                      criterion_k: int = 1, sens_mode: str = "pooled") -> dict:
    """Sharpening and temperature-hardening for ONE benchmark, selected on calib, read on eval.

    Returns the two effects on both scales the transfer ratio can be taken on:
      sharp_pp   RL minus base pass@1, in percentage points;
      sharp_log  log(p_rl / p_base), the scale-free multiplicative version;
      harden     base temperature-sensitivity minus RL temperature-sensitivity.

    `criterion_k = 1` because both effects are statements about pass@1 (reliability). Selecting on
    a coverage criterion instead is a legitimate sensitivity check, not the primary path: it
    answers a different question and, on the base model, picks a different temperature.
    """
    calib_idx, eval_idx = np.asarray(calib_idx), np.asarray(eval_idx)
    if set(calib_idx.tolist()) & set(eval_idx.tolist()):
        raise ValueError("calibration and eval indices overlap; selection would be circular")
    sb = select_arm(base_arms, n, criterion_k, calib_idx)
    sr = select_arm(rl_arms, n, criterion_k, calib_idx)
    pb, pr = _rate(base_arms, sb, n, eval_idx), _rate(rl_arms, sr, n, eval_idx)
    vb = temperature_sensitivity(base_arms, sb, n, eval_idx, mode=sens_mode)
    vr = temperature_sensitivity(rl_arms, sr, n, eval_idx, mode=sens_mode)
    return {
        "base_setting": sb, "rl_setting": sr,
        "base_p1": pb, "rl_p1": pr,
        "sharp_pp": (pr - pb) * 100.0,
        "sharp_log": float(np.log(pr / pb)) if pb > 0 and pr > 0 else float("nan"),
        "base_sens": vb, "rl_sens": vr, "harden": vb - vr,
    }


def repeated_transfer(id_base: dict, id_rl: dict, ood_base: dict, ood_rl: dict, n: int,
                      reps: int = 400, calib_frac: float = 0.2, criterion_k: int = 1,
                      sens_mode: str = "pooled") -> dict:
    """OOD-over-ID effect ratios, averaged over `reps` independent calibration/eval partitions.

    Each argument is a {format: count matrix} arm bundle; pass `{"abel": mat}` for a
    single-format protocol. The two benchmarks are partitioned independently -- they share no
    problems, so there is nothing to pair across them, and the ratio's spread over repetitions is
    the only honest interval available without assuming a parametric form.

    Returns per-repetition arrays for the ID effects, the OOD effects and the three transfer
    ratios (`tau_pp`, `tau_log`, `tau_harden`), plus how often each (format, temperature) was
    selected -- that distribution is the provenance for "the models want different settings".

    A transfer ratio is only meaningful when the in-distribution effect it divides by is clearly
    non-zero, so the ID effect and its interval are returned alongside every ratio; a repetition
    with a zero ID effect yields NaN rather than an exception.
    """
    id_ids = assert_paired(*id_base.values(), *id_rl.values())
    ood_ids = assert_paired(*ood_base.values(), *ood_rl.values())
    keys = ("sharp_pp", "sharp_log", "harden")
    out = {f"id_{k}": [] for k in keys} | {f"ood_{k}": [] for k in keys}
    out |= {"tau_pp": [], "tau_log": [], "tau_harden": []}
    sel = {"id_base": collections.Counter(), "id_rl": collections.Counter(),
           "ood_base": collections.Counter(), "ood_rl": collections.Counter()}

    for rep in range(reps):
        eff = {}
        for tag, ids, b, r in (("id", id_ids, id_base, id_rl),
                               ("ood", ood_ids, ood_base, ood_rl)):
            pos = {pid: i for i, pid in enumerate(ids)}
            calib, ev = split_ids(ids, calib_frac=calib_frac, seed=rep)
            e = benchmark_effects(b, r, n, [pos[x] for x in calib], [pos[x] for x in ev],
                                  criterion_k=criterion_k, sens_mode=sens_mode)
            eff[tag] = e
            sel[f"{tag}_base"][e["base_setting"]] += 1
            sel[f"{tag}_rl"][e["rl_setting"]] += 1
            for k in keys:
                out[f"{tag}_{k}"].append(e[k])
        for tau, key in (("tau_pp", "sharp_pp"), ("tau_log", "sharp_log"),
                         ("tau_harden", "harden")):
            out[tau].append(_ratio(eff["ood"][key], eff["id"][key]))
    return {"values": {k: np.array(v) for k, v in out.items()}, "selected": sel}


def summarize(result: dict, keys=("id_sharp_pp", "ood_sharp_pp", "tau_pp", "id_sharp_log",
                                  "ood_sharp_log", "tau_log", "id_harden", "ood_harden",
                                  "tau_harden")) -> list:
    """Rows of (name, mean, lo, hi, n_valid) over the repeated-split spread.

    NaN repetitions (an undefined ratio, see `_ratio`) are skipped, and `n_valid` reports how many
    survived: a silently shrinking denominator is how a bootstrap starts describing a different
    population than the one it claims to. When `n_valid` is much below `reps` the ID effect was
    near zero in many splits, the per-split ratios are unstable, and `tau_ratio_of_means` is the
    centre to quote instead.
    """
    rows = []
    for k in keys:
        v = result["values"][k]
        ok = ~np.isnan(v)
        lo, hi = np.nanpercentile(v, [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
        rows.append((k, float(np.nanmean(v)) if ok.any() else float("nan"),
                     float(lo), float(hi), int(ok.sum())))
    return rows


def tau_ratio_of_means(result: dict) -> dict:
    """The transfer ratios as a ratio of mean effects, rather than a mean of per-split ratios.

    Equal in the limit but not in finite samples, and far more robust when the denominator can be
    near zero: one split with a tiny ID effect can dominate a mean of ratios. Report this next to
    `summarize` whenever the two disagree materially.
    """
    v = result["values"]
    return {tau: _ratio(float(np.mean(v[f"ood_{eff}"])), float(np.mean(v[f"id_{eff}"])))
            for tau, eff in (("tau_pp", "sharp_pp"), ("tau_log", "sharp_log"),
                             ("tau_harden", "harden"))}


# --- the per-problem incidence reading, and why it is not a transfer measurement ------------

def _lchoose(a: int, b: int) -> float:
    if b < 0 or b > a:
        return -np.inf
    return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)


def fisher_exact_p(c_a: int, n_a: int, c_b: int, n_b: int) -> float:
    """Two-sided exact conditional p-value for two independent binomial counts.

    Conditioning on the total number of successes makes the null distribution hypergeometric with
    no nuisance parameter -- this is the test docs/STATUS.md methodological finding 1 requires.
    The plug-in alternative (estimate a shared p, draw two independent Binomials) has a measured
    type-I error of 49% at alpha=0.05 in exactly the low-count regime the OOD benchmark lives in.

    Two-sided by the standard convention: sum the probability of every table at least as extreme,
    i.e. every table whose probability does not exceed the observed one.

    Agrees with `scipy.stats.fisher_exact` to better than 2e-12 over 6,739 tables spanning
    exhaustive symmetric and asymmetric margins, the low-count fringe, unequal n, and the pooled
    n=1024 budget (independent audit, docs/results-audit.md C4). The residual is lgamma/exp
    accumulation and grows with n: it is ~1e-13 at n=256 and ~1e-12 at n=1024.
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError(f"n_a ({n_a}) and n_b ({n_b}) must be positive")
    if not 0 <= c_a <= n_a:
        raise ValueError(f"c_a ({c_a}) must lie in [0, n_a={n_a}]")
    if not 0 <= c_b <= n_b:
        raise ValueError(f"c_b ({c_b}) must lie in [0, n_b={n_b}]")
    t = c_a + c_b
    if t == 0 or t == n_a + n_b:
        return 1.0
    xs = np.arange(max(0, t - n_b), min(n_a, t) + 1)
    logp = np.array([_lchoose(n_a, int(x)) + _lchoose(n_b, t - int(x)) for x in xs])
    logp -= _lchoose(n_a + n_b, t)
    p = np.exp(logp)
    obs = p[xs == c_a][0]
    return float(min(1.0, p[p <= obs * (1 + 1e-9)].sum()))


def credible_incidence(base_c, rl_c, n_base: int, n_rl: int | None = None,
                       alpha: float = 0.05) -> dict:
    """Per-problem improvements that survive an exact conditional test with Bonferroni control.

    `base_c`, `rl_c` are paired per-problem counts at whatever budget the caller chose; pass a
    temperature-pooled sum only alongside a matched single-temperature version, since pooling is
    worth far more to the RL model than to the base (STATUS finding 3).

    "Incidence" answers "on how many problems is the improvement individually visible", which is
    NOT the same question as "how large is the improvement" -- see `incidence_under_transfer`.
    """
    base_c, rl_c = np.asarray(base_c, int), np.asarray(rl_c, int)
    if len(base_c) != len(rl_c):
        raise ValueError("base_c and rl_c must be paired and equal length")
    n_rl = n_base if n_rl is None else n_rl
    m = len(base_c)
    thr = alpha / m
    ps = np.array([fisher_exact_p(int(a), n_base, int(b), n_rl) for a, b in zip(base_c, rl_c)])
    improved = int(np.sum((ps < thr) & (rl_c / n_rl > base_c / n_base)))
    hurt = int(np.sum((ps < thr) & (rl_c / n_rl < base_c / n_base)))
    return {"n_problems": m, "improved": improved, "hurt": hurt,
            "improved_frac": improved / m, "hurt_frac": hurt / m, "threshold": thr}


def incidence_under_transfer(base_c, n: int, rate_ratio: float, reps: int = 100,
                             alpha: float = 0.05, seed: int = 0, max_clipped: float = 0.05) -> dict:
    """Incidence you would MEASURE if a known multiplicative effect transferred perfectly.

    Takes the observed base counts as the truth (p_i = c_i / n), multiplies every rate by
    `rate_ratio`, simulates both arms afresh at budget `n`, and re-runs `credible_incidence`.

    This is the control the incidence reading needs. If the incidence predicted under *full*
    transfer of the in-distribution effect is already close to the incidence observed OOD, then a
    low OOD incidence is evidence about the benchmark's detection power, not about the model.
    Note the simulation is generous to the incidence reading in one respect: problems with c_i = 0
    stay at p = 0 and can never light up, whereas in reality c = 0 does not mean p = 0.

    `p_i * rate_ratio` is clipped at 1, which silently truncates the multiplicative model on any
    problem the base already solves often. That is harmless on a hard OOD benchmark (1 of 400 here)
    and severe on an easy one -- pointed at MATH it clips 148 of 500 -- so more than `max_clipped`
    of problems clipping raises rather than quietly returning a number for a model that no longer
    holds. The returned `clipped_frac` records it either way.
    """
    base_c = np.asarray(base_c, int)
    p = np.clip(base_c / n * rate_ratio, 0.0, 1.0)
    q = base_c / n
    clipped = float(np.mean(base_c / n * rate_ratio > 1.0))
    if clipped > max_clipped:
        raise ValueError(
            f"{clipped:.1%} of problems clip at p=1 under rate_ratio={rate_ratio:.3f}; the "
            f"multiplicative transfer model is not meaningful on this benchmark (raise "
            f"max_clipped to override)")
    rng = np.random.default_rng(seed)
    fracs = []
    for _ in range(reps):
        b = rng.binomial(n, q)
        r = rng.binomial(n, p)
        fracs.append(credible_incidence(b, r, n, alpha=alpha)["improved_frac"])
    f = np.array(fracs)
    lo, hi = np.percentile(f, [2.5, 97.5])
    return {"rate_ratio": rate_ratio, "mean_improved_frac": float(f.mean()),
            "lo": float(lo), "hi": float(hi), "reps": reps, "clipped_frac": clipped}


def incidence_vs_full_transfer(id_base_c, id_rl_c, ood_base_c, ood_rl_c, n: int,
                               reps: int = 100, alpha: float = 0.05, seed: int = 0,
                               rate_ratio: float | None = None) -> dict:
    """Test statistic for "the in-distribution effect transfers COMPLETELY", not an estimate of it.

    `statistic` is the OOD incidence divided by the incidence the OOD benchmark would show if the
    ID rate ratio transferred perfectly, the latter obtained by simulation. It reads ~1 under full
    transfer and falls to 0 as transfer vanishes.

    **It is not a transfer fraction and must never be printed as a percentage.** An independent
    recovery test (docs/results-audit.md C1, reproducible here via `recovery_curve`) shows the
    map from true transfer to this statistic is severely convex: a true 1.00 reads 0.94, a true
    0.75 reads 0.51, and **a true 0.50 reads 0.10**. Read it as a test outcome -- near 1 is
    consistent with full transfer, near 0 is not -- and if a number is wanted, invert it through
    `recovery_curve` for the benchmark in hand and say so.

    Two things the name does not tell you, both verified by that audit:

    - **The ID incidence cancels algebraically.** `statistic = ood_incidence / simulated_ceiling`
      exactly; the ID benchmark enters only through the scalar `rate_ratio`. That is a feature --
      it makes the statistic immune to the two benchmarks' different Bonferroni thresholds -- but
      it means this is not a ratio of two transfer ratios, however much `raw` looks like one.
    - **`rate_ratio` defaults to a micro-average**, `mean(rl_c) / mean(base_c)`, which is dominated
      by problems the model solves often (1.589 on our data against 2.135 for the mean of
      per-problem ratios). Pass it explicitly to use another summary; the choice moves the ceiling
      and therefore the statistic.

    `lo`/`hi` propagate the simulation's own Monte-Carlo spread (inverted, since the ceiling is the
    denominator). They do NOT include the sampling uncertainty in the observed OOD incidence; take
    that from `wilson_ci` on its count.

    All four count vectors must be at the same per-problem budget `n`, from a matched protocol.
    """
    idn = credible_incidence(id_base_c, id_rl_c, n, alpha=alpha)
    oodn = credible_incidence(ood_base_c, ood_rl_c, n, alpha=alpha)
    if rate_ratio is None:
        rate_ratio = float(np.mean(id_rl_c) / np.mean(id_base_c))
    sim = incidence_under_transfer(ood_base_c, n, rate_ratio, reps=reps, alpha=alpha, seed=seed)
    obs = oodn["improved_frac"]
    return {"id_incidence": idn["improved_frac"], "ood_incidence": obs,
            "raw": _ratio(obs, idn["improved_frac"]), "id_rate_ratio": rate_ratio,
            "ood_incidence_at_full_transfer": sim["mean_improved_frac"],
            "statistic": _ratio(obs, sim["mean_improved_frac"]),
            "lo": _ratio(obs, sim["hi"]), "hi": _ratio(obs, sim["lo"])}


def recovery_curve(ood_base_c, n: int, rate_ratio: float, taus=(0.0, 0.25, 0.5, 0.75, 1.0),
                   reps: int = 8, alpha: float = 0.05, seed: int = 0) -> list:
    """What `incidence_vs_full_transfer` returns when the true transfer is known.

    Simulates the OOD benchmark at a transfer fraction `tau` -- i.e. at a rate ratio of
    `1 + tau * (rate_ratio - 1)`, so tau=1 is the full ID effect and tau=0 is no effect -- and runs
    the statistic on it. Returns [(tau, mean_statistic, min, max), ...].

    This is the calibration the statistic cannot be read without. Print it next to any value of the
    statistic, and use it to invert an observed value into a transfer fraction. The curve is a
    property of the benchmark's count distribution, so it must be recomputed per benchmark rather
    than reused from another table.
    """
    ood_base_c = np.asarray(ood_base_c, int)
    rng = np.random.default_rng(seed)
    q = ood_base_c / n
    rows = []
    for tau in taus:
        r = 1.0 + tau * (rate_ratio - 1.0)
        vals = []
        for _ in range(reps):
            b = rng.binomial(n, q)
            sim_rl = rng.binomial(n, np.clip(q * r, 0.0, 1.0))
            obs = credible_incidence(b, sim_rl, n, alpha=alpha)["improved_frac"]
            ceil = incidence_under_transfer(b, n, rate_ratio, reps=max(8, reps), alpha=alpha,
                                            seed=int(rng.integers(1 << 30)))["mean_improved_frac"]
            vals.append(_ratio(obs, ceil))
        v = np.array(vals, dtype=float)
        rows.append((float(tau), float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v))))
    return rows
