"""Is a pass@k budget better spent in one evaluation cell, or spread across several?

Every pass@k number in this project -- and in the literature it argues with -- draws all k samples
from ONE cell: one checkpoint, at one temperature, under one prompt format. The cell is treated as
something to *choose well* (`passk/eval/select_temp.py` picks it on a calibration split), never as
something to *divide*. This module asks the other question: at a FIXED total budget k, does
allocating `k_i` draws to cell `i` beat putting all k in the single best cell?

It is exactly computable from surfaces already on disk, with no new sampling. Each cell stores a
per-problem `(n_i, c_i)`; drawing `k_i` of the `n_i` recorded samples without replacement misses
every correct one with probability `C(n_i - c_i, k_i) / C(n_i, k_i)`, and the cells are
independently generated, so

    portfolio pass@k on a problem = 1 - prod_i C(n_i - c_i, k_i) / C(n_i, k_i).

At a single cell this is exactly `surface.pass_at_k`, and the product inherits its unbiasedness:
each factor is an unbiased estimate of that cell's miss probability, the factors are independent,
so the product is unbiased for the portfolio's miss probability. **Nothing here is simulated by
resampling** -- resampling would add Monte-Carlo noise to a quantity available in closed form.

There is a real effect to find. Writing `p_ij` for the success rate of cell `i` on problem `j`, the
portfolio's mean miss probability is `mean_j exp(sum_i k_i log(1 - p_ij))`, a CONVEX function of the
allocation. A convex function on the budget simplex is not minimized at a vertex in general, so a
mixture can beat every single cell -- and does exactly when problems disagree about which cell is
best. Spreading buys coverage of that disagreement and pays for it in draws per cell.

Two things make an honest answer harder than it looks, and both are enforced here rather than left
to the caller:

- **Matched budget.** A portfolio over more cells must not get more total samples.
  `check_allocation` refuses any allocation whose draws do not sum to k, and refuses k > n/2 --
  at k = n every cell degenerates to the coverage indicator `1{c > 0}` and "spreading wins"
  becomes a tautology about pooled coverage (docs/STATUS.md, `surface.pass_at_k`).
- **Out-of-sample selection.** The baseline to beat is NOT the best cell read off the data being
  reported. It is the best cell chosen on a disjoint CALIBRATION split, the protocol
  `passk/eval/splits.py` exists to enforce; in-sample cell selection is what produced this
  project's retracted results. `compare` reports the honest baseline and the in-sample (oracle)
  baseline side by side so the selection premium is visible, and allocation rules that need
  fitting are fitted on calibration too.

Intervals are paired per-problem bootstraps (`surface.paired_bootstrap`), which resample PROBLEMS
only. Generation-level variance in `c` is NOT resampled: the same recorded samples underlie the
portfolio and the baseline in every replicate. That is the right choice for a paired comparison of
allocations on one surface, and it means these intervals describe uncertainty about the problem
population, not about a rerun of the sampler.
"""
from __future__ import annotations

from math import lgamma

import numpy as np

from passk.analysis.surface import paired_bootstrap


def _lg(n: int) -> np.ndarray:
    """`lgamma(i + 1)` for i in [0, n], so every log-binomial below is a table lookup."""
    return np.array([lgamma(i + 1.0) for i in range(n + 1)])


def log_miss(c, n: int, k: int) -> np.ndarray:
    """`log C(n - c, k) - log C(n, k)`: log-probability that k draws from this cell all miss.

    `-inf` (certain success) wherever fewer than k samples are wrong, which is the branch
    `surface.pass_at_k` handles by returning 1. Computed in logs and summed across cells rather
    than multiplied, because a 12-cell product of near-one factors loses digits fast.
    """
    if not 0 <= k <= n:
        raise ValueError(f"k ({k}) must be in [0, n={n}]")
    c = np.asarray(c)
    if np.any((c < 0) | (c > n)):
        raise ValueError("c must lie in [0, n]")
    out = np.zeros(len(c), dtype=float)
    if k == 0:
        return out
    lg, m = _lg(n), (n - c).astype(int)
    out[:] = -np.inf
    room = m >= k
    if room.any():
        mm = m[room]
        out[room] = (lg[mm] - lg[mm - k]) - (lg[n] - lg[n - k])
    return out


def check_allocation(alloc: dict, n: int, k: int, cells: dict | None = None) -> None:
    """Refuse anything that is not a matched-budget, readable-at-k allocation.

    The three ways this comparison gets accidentally rigged, all fatal here:
    a portfolio that draws more than k in total; a cell asked for more draws than it recorded;
    and a budget above n/2, where pass@k stops being an estimate and becomes coverage.
    """
    if not 0 < k <= n // 2:
        raise ValueError(f"k ({k}) must be in (0, n/2 = {n // 2}]; k near n degenerates to coverage")
    if any(v < 0 for v in alloc.values()):
        raise ValueError("allocation draws must be non-negative")
    total = sum(alloc.values())
    if total != k:
        raise ValueError(f"allocation spends {total} draws, not the matched budget k={k}")
    if any(v > n for v in alloc.values()):
        raise ValueError(f"a cell is allocated more draws than its n={n} recorded samples")
    if cells is not None:
        unknown = set(alloc) - set(cells)
        if unknown:
            raise ValueError(f"allocation names cells that do not exist: {sorted(map(str, unknown))}")


def portfolio_pass_at_k(cells: dict, n: int, alloc: dict, idx=None) -> np.ndarray:
    """Per-problem pass@k of an allocation over cells, exact and paired on problem order.

    `cells` maps a cell name to that cell's per-problem count vector `c`, all vectors aligned on
    the same sorted problem_id ordering (see `cells_from_frame`). `idx` restricts to a split's
    positions. The total budget is `sum(alloc.values())` and is validated by the caller's
    `check_allocation`; this function is deliberately usable at any k so the greedy rule can walk
    up from 1.
    """
    if not cells:
        raise ValueError("no cells")
    size = len(next(iter(cells.values())))
    idx = np.arange(size) if idx is None else np.asarray(idx)
    s = np.zeros(len(idx), dtype=float)
    for name, k_i in alloc.items():
        if k_i:
            s = s + log_miss(np.asarray(cells[name])[idx], n, int(k_i))
    return -np.expm1(s)


def cell_rates(cells: dict, n: int, idx=None) -> dict:
    """Mean per-problem success rate (= pass@1) of each cell on `idx`. Used only for fitting."""
    idx = np.arange(len(next(iter(cells.values())))) if idx is None else np.asarray(idx)
    return {name: float(np.asarray(c)[idx].mean() / n) for name, c in cells.items()}


# --- allocation rules; each is fitted on CALIBRATION positions and never on eval ------------

def _largest_remainder(weights: dict, k: int) -> dict:
    """Apportion k integer draws in proportion to `weights`, remainder to the largest fractions.

    Deterministic: ties in the remainder break on the sorted cell name, so a rerun on the same
    surface returns the same allocation rather than a different one of equal calibration value.
    """
    names = sorted(weights, key=str)
    w = np.array([max(0.0, float(weights[x])) for x in names])
    if w.sum() <= 0:
        w = np.ones(len(names))
    exact = w / w.sum() * k
    base = np.floor(exact).astype(int)
    order = np.lexsort((np.arange(len(names)), -(exact - base)))
    for i in order[: k - int(base.sum())]:
        base[i] += 1
    return {names[i]: int(base[i]) for i in range(len(names)) if base[i]}


def alloc_uniform(cells: dict, n: int, idx, k: int) -> dict:
    """Equal draws to every cell, remainder spread one each. Uses no data at all.

    The rule to beat before any fitted one is taken seriously: it cannot overfit the calibration
    split, so a gain it produces is a property of the cells, not of the selection procedure.
    """
    return _largest_remainder({name: 1.0 for name in cells}, k)


def alloc_proportional(cells: dict, n: int, idx, k: int) -> dict:
    """Draws proportional to each cell's calibration-split solve rate.

    A cell that solves nothing on calibration still contributes nothing here, so unlike `uniform`
    this rule will not spend budget on an arm that is simply broken -- and unlike `greedy` it
    knows nothing about WHICH problems each cell solves, so it cannot chase complementarity. The
    gap between the two is the part of any gain that comes from disagreement between cells rather
    than from cell quality.
    """
    return _largest_remainder(cell_rates(cells, n, idx), k)


def alloc_greedy(cells: dict, n: int, idx, k: int) -> dict:
    """Add draws one at a time to whichever cell most improves calibration mean pass@(so far).

    Exact and cheap: the log-miss of a cell is a sum over draws, `sum_{j<k_i} log((n-c-j)/(n-j))`,
    so raising `k_i` by one adds a single term and the running per-problem log-miss can be updated
    in place -- no re-evaluation of the product from scratch.

    A heuristic, and knowingly so. The objective is convex in the allocation (see the module
    docstring), so a coordinate-wise walk has no optimality guarantee; it is included because the
    question is whether ANY spreading beats the best single cell, not which optimizer wins. Its
    prefix property -- the budget-k allocation contains the budget-(k-1) one -- is what makes it
    honest to fit once and read at several k, and note it is fitted at the SAME k it is read at
    only because the fit never touches an eval-split row.
    """
    idx = np.asarray(idx)
    cs = {name: np.asarray(c)[idx].astype(int) for name, c in cells.items()}
    alloc = {name: 0 for name in cs}
    s = np.zeros(len(idx), dtype=float)
    for _ in range(k):
        best, best_val, best_step = None, -np.inf, None
        for name in sorted(cs, key=str):
            k_i = alloc[name]
            if k_i >= n:
                continue
            left = (n - cs[name] - k_i).astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(left > 0, np.log(np.maximum(left, 1e-300) / (n - k_i)), -np.inf)
            val = float(np.mean(-np.expm1(s + step)))
            if val > best_val:
                best, best_val, best_step = name, val, step
        if best is None:
            raise ValueError(f"budget k={k} exceeds the total recorded samples across cells")
        alloc[best] += 1
        s = s + best_step
    return {name: v for name, v in alloc.items() if v}


RULES = {"uniform": alloc_uniform, "proportional": alloc_proportional, "greedy": alloc_greedy}


# --- the single-cell baselines --------------------------------------------------------------

def select_single_cell(cells: dict, n: int, idx, k: int) -> tuple:
    """The cell with the highest mean pass@k on `idx`, and that value.

    Called with CALIBRATION positions this is the honest baseline -- the best cell a practitioner
    could actually pick without seeing the eval split. Called with EVAL positions it is the
    in-sample oracle, which no protocol can achieve and which `compare` reports only so the
    selection premium (oracle minus honest) is visible next to any portfolio gain. A portfolio
    that beats the honest baseline by less than that premium has not beaten cell selection; it has
    beaten a noisy draw from it.
    """
    best, best_val = None, -np.inf
    for name in sorted(cells, key=str):
        v = float(portfolio_pass_at_k(cells, n, {name: k}, idx).mean())
        if v > best_val:
            best, best_val = name, v
    return best, best_val


def compare(cells: dict, n: int, k: int, calib_idx, eval_idx, rules: dict = RULES,
            reps: int = 4000, seed: int = 0) -> dict:
    """Every allocation rule against both single-cell baselines, at matched budget k.

    Rules are fitted on `calib_idx`; every number reported is computed on the disjoint
    `eval_idx`. Each rule gets a paired per-problem difference against the honest baseline and
    against the oracle, each with a percentile bootstrap over problems.

    The returned `caveat` travels with the numbers on purpose: the bootstrap resamples problems
    and NOT the generation of `c`, so it does not cover a rerun of the sampler.
    """
    calib_idx, eval_idx = np.asarray(calib_idx), np.asarray(eval_idx)
    if set(calib_idx.tolist()) & set(eval_idx.tolist()):
        raise ValueError("calibration and eval indices overlap; selection would be circular")
    honest, _ = select_single_cell(cells, n, calib_idx, k)
    oracle, _ = select_single_cell(cells, n, eval_idx, k)
    base_v = portfolio_pass_at_k(cells, n, {honest: k}, eval_idx)
    orac_v = portfolio_pass_at_k(cells, n, {oracle: k}, eval_idx)
    rows = []
    for rule_name in sorted(rules):
        alloc = rules[rule_name](cells, n, calib_idx, k)
        check_allocation(alloc, n, k, cells)
        v = portfolio_pass_at_k(cells, n, alloc, eval_idx)
        gh = paired_bootstrap(v - base_v, reps=reps, seed=seed)
        go = paired_bootstrap(v - orac_v, reps=reps, seed=seed)
        rows.append({"rule": rule_name, "alloc": alloc, "n_cells": len(alloc),
                     "eval_pass_at_k": float(v.mean()),
                     "gain_vs_honest": gh, "gain_vs_oracle": go})
    return {"k": k, "n": n, "n_cells_available": len(cells),
            "n_calib": int(len(calib_idx)), "n_eval": int(len(eval_idx)),
            "honest_cell": honest, "honest_pass_at_k": float(base_v.mean()),
            "oracle_cell": oracle, "oracle_pass_at_k": float(orac_v.mean()),
            "selection_premium": float((orac_v - base_v).mean()),
            "rows": rows,
            "caveat": ("paired bootstrap over problems only; generation variance in c is not "
                       "resampled")}


def repeated_compare(cells: dict, n: int, k: int, ids, reps: int = 20,
                     calib_frac: float = 0.2, rules: dict = RULES) -> dict:
    """`compare` over `reps` independent calibration/eval partitions, for selection stability.

    One split answers "did spreading win on this partition"; the spread over partitions answers
    "did it win because of the cells or because of which 100 problems chose the baseline". Both
    the honest baseline and the fitted rules are re-derived inside each repetition, so the
    variation includes the selection procedure's own variance -- which is the variance that
    matters and the one a single split hides.

    Returns per-repetition gain arrays (eval-split means, no inner bootstrap) plus how often each
    cell was chosen as the honest baseline.
    """
    from collections import Counter

    from passk.eval.splits import split_ids

    pos = {pid: i for i, pid in enumerate(ids)}
    out = {name: [] for name in rules} | {"selection_premium": []}
    chosen = Counter()
    for rep in range(reps):
        calib, ev = split_ids(ids, calib_frac=calib_frac, seed=rep)
        ci = [pos[x] for x in calib]
        ei = [pos[x] for x in ev]
        honest, _ = select_single_cell(cells, n, ci, k)
        oracle, _ = select_single_cell(cells, n, ei, k)
        chosen[honest] += 1
        base_v = portfolio_pass_at_k(cells, n, {honest: k}, ei)
        out["selection_premium"].append(
            float((portfolio_pass_at_k(cells, n, {oracle: k}, ei) - base_v).mean()))
        for name, rule in rules.items():
            alloc = rule(cells, n, ci, k)
            check_allocation(alloc, n, k, cells)
            out[name].append(
                float((portfolio_pass_at_k(cells, n, alloc, ei) - base_v).mean()))
    return {"gains": {name: np.array(v) for name, v in out.items()},
            "honest_cell_counts": chosen, "reps": reps, "k": k}


# --- is there anything to spread over? overlap structure, and its zero point -----------------

def cell_disagreement(cells: dict, n: int, k: int, idx=None, high: float = 0.9,
                      low: float = 0.1) -> dict:
    """How much the cells disagree about WHICH problems they solve, at k draws EACH.

    Not a budget-matched comparison and not meant to be: every cell gets the full k, so
    `union_mean` spends `k * len(cells)` draws in total. It is the ceiling -- no matched-budget
    portfolio at budget k can exceed the union at k per cell -- and `union_gain` is therefore the
    largest complementarity any allocation rule could possibly harvest. Read it as "is there
    anything here at all", then read `compare` for what a real budget can take.

    - `all_solve` / `none_solve`: fraction of problems every cell solves with probability >= `high`
      / no cell solves with probability > `low`. Neither can contribute to any portfolio.
    - `disputed`: fraction where some cell is above `high` AND some cell is below `low` -- the
      per-problem disagreement rate, the quantity that has to be non-trivial for spreading to work.
    - `mean_spread`: mean over problems of (max - min) pass@k across cells.
    - `union_gain`: union coverage minus the best single cell's mean.

    Every number here is a plug-in statistic of the observed counts and carries no interval;
    compare it to `same_policy_null`, because independent resamples of ONE policy also disagree.
    """
    if len(cells) < 2:
        raise ValueError("disagreement needs at least two cells")
    idx = np.arange(len(next(iter(cells.values())))) if idx is None else np.asarray(idx)
    per = np.array([portfolio_pass_at_k(cells, n, {name: k}, idx) for name in sorted(cells, key=str)])
    hi, lo = per.max(axis=0), per.min(axis=0)
    union = 1.0 - np.prod(1.0 - per, axis=0)
    best = float(per.mean(axis=1).max())
    return {"k_per_cell": k, "n_cells": len(cells), "n_problems": int(len(idx)),
            "all_solve": float(np.mean(lo >= high)), "none_solve": float(np.mean(hi <= low)),
            "disputed": float(np.mean((hi >= high) & (lo <= low))),
            "mean_spread": float(np.mean(hi - lo)),
            "best_cell_mean": best, "union_mean": float(union.mean()),
            "union_gain": float(union.mean()) - best}


def same_policy_null(c, n: int, m: int, statistic, reps: int = 200, seed: int = 0) -> np.ndarray:
    """`statistic` evaluated on m cells that are independent resamples of a SINGLE policy.

    This is the zero point every complementarity claim needs and that none of the obvious
    statistics have on their own. Two cells drawn from the same policy still solve visibly
    different problem sets at finite n, and the pipeline in this module makes that worse: the
    single-cell baseline is chosen by a max over cells, so it is biased downward by noise, and a
    fitted allocation is free to chase whichever cell happened to look good. Run end to end on
    resampled pseudo-cells, that machinery reports a POSITIVE gain out of nothing. Real cells must
    beat that number, not zero.

    `c` is one cell's observed per-problem counts, taken as the truth (p = c/n) and resampled at
    the same depth n, so the null has the same estimator noise as the observation. `statistic` is
    any callable from a `{name: counts}` dict to a float -- pass a closure over the same k, split
    positions and rule used on the real cells, or the comparison is not like for like.

    The plug-in p = c/n understates the null slightly at the low-count fringe (a problem with
    c = 0 is frozen at p = 0 and its pseudo-cells can never disagree), which makes this a
    conservative floor: the true same-policy gain is if anything a little larger than reported.
    """
    c = np.asarray(c, dtype=int)
    if np.any((c < 0) | (c > n)):
        raise ValueError("c must lie in [0, n]")
    if m < 2:
        raise ValueError("need at least two pseudo-cells")
    rng = np.random.default_rng(seed)
    p = c / n
    out = []
    for _ in range(reps):
        cells = {f"pseudo{i}": rng.binomial(n, p) for i in range(m)}
        out.append(float(statistic(cells)))
    return np.array(out)


# --- how much does the decoding cell matter to this policy? ---------------------------------

def cell_sensitivity(cells: dict, n: int, k: int, idx=None) -> dict:
    """How much it matters WHICH cell a policy is run in, split into its two parts.

    "Sensitivity to the decoding cell" is two different things that a single number silently
    mixes, so this returns both:

    - **level sensitivity** -- the cells differ in overall quality. `level_pp` is best minus worst
      cell mean pass@k in points; `level_ratio` is the factor by which the worst cell multiplies
      the failure rate of the best (`miss_worst / miss_best`, >= 1). This is the prompt-format
      effect and the temperature-collapse effect, measured per policy.
    - **mixing gain** -- the cells differ in WHICH problems they solve, beyond their levels.
      `mix_pp` and `mix_ratio` compare a uniform mixture at MATCHED budget k (k/m draws per cell,
      apportioned by `alloc_uniform`) against the best single cell spending all k. Uniform, not a
      fitted rule, precisely because a fitted rule would make this a statement about the optimizer.

    Two scales for each, because they disagree and the disagreement is the point. Points compress
    as a policy approaches its ceiling: at 95% coverage there is only 5 points of headroom, so a
    policy that has sharpened will show a small `mix_pp` whether or not its cells still differ.
    The ratio scale removes that particular ceiling but introduces the mirror-image distortion --
    a fixed number of points is a larger fraction of a smaller residual, so ratios read high for
    high-coverage policies. **Neither is level-free.** Read the pair, require them to agree in
    sign before believing a direction, and read both against `same_policy_null`, which is
    generated at the policy's own level and so removes the noise confound (though not the ceiling).

    `best_mean` and `worst_mean` are in-sample extremes over cells: they are descriptive
    dispersion, not a claim about what a chosen cell achieves, and they are biased outward by
    noise -- which is exactly the bias the null quantifies. Ratios are NaN when the best cell
    never fails, since a fractional reduction of zero failure is undefined.
    """
    if len(cells) < 2:
        raise ValueError("cell sensitivity needs at least two cells")
    if k < len(cells):
        raise ValueError(f"budget k={k} cannot be spread over {len(cells)} cells at matched depth")
    per = {name: float(portfolio_pass_at_k(cells, n, {name: k}, idx).mean())
           for name in sorted(cells, key=str)}
    best, worst = max(per.values()), min(per.values())
    mix = float(portfolio_pass_at_k(cells, n, alloc_uniform(cells, n, idx, k), idx).mean())
    m_best, m_worst, m_mix = 1.0 - best, 1.0 - worst, 1.0 - mix
    nan = float("nan")
    return {"k": k, "n_cells": len(cells),
            "best_mean": best, "worst_mean": worst, "mixed_mean": mix,
            "level_pp": (best - worst) * 100.0,
            "level_ratio": (m_worst / m_best) if m_best > 0 else nan,
            "mix_pp": (mix - best) * 100.0,
            "mix_ratio": (1.0 - m_mix / m_best) if m_best > 0 else nan}


def _median_cell(cells: dict, n: int, k: int, idx=None):
    """The cell of median mean pass@k -- a deterministic, unselected reference for the null.

    Not the best cell: seeding the null from an in-sample maximum would build the selection bias
    being measured into the control that is supposed to remove it.
    """
    ranked = sorted(cells, key=lambda name: (portfolio_pass_at_k(cells, n, {name: k}, idx).mean(),
                                             str(name)))
    return ranked[len(ranked) // 2]


def sensitivity_over_training(stages: dict, n: int, k: int, reps: int = 200, seed: int = 0,
                              keys=("level_pp", "level_ratio", "mix_pp", "mix_ratio")) -> list:
    """`cell_sensitivity` at every training stage, each against its OWN same-policy null.

    `stages` maps a checkpoint label to that checkpoint's `{cell: counts}` bundle; the labels are
    reported in the order given. Every stage must have the same cell count, or the curve is not a
    curve: the null grows with the number of cells (more cells, more chances for noise to look
    like structure), so a stage evaluated over more cells would show more apparent sensitivity for
    purely combinatorial reasons. That is the artifact this function exists to prevent.

    Each row carries the observed statistic, the null's mean and 95% band, and `excess`
    (observed - null mean). **Read the excess, never the raw observation**: the raw one falls with
    coverage on its own. All four nulls at a stage are computed from the same seeded pseudo-cells,
    so their excesses are mutually consistent.

    Returns rows of `{stage, k, n_cells, best_mean, ..., null: {key: (mean, lo, hi)}, excess: {}}`.
    """
    thin = [str(label) for label, cells in stages.items() if len(cells) < 2]
    if thin:
        raise ValueError(
            f"stages {thin} have a single cell, so there is no cell axis at those checkpoints and "
            f"cell sensitivity is undefined there. This is the shape of the trajectory bundle: it "
            f"evaluates `boxed` at the base and step 150 only, so the intermediate steps carry "
            f"`abel` alone and must be dropped from the curve rather than passed in.")
    sizes = {len(c) for c in stages.values()}
    if len(sizes) != 1:
        raise ValueError(f"stages have different cell counts {sorted(sizes)}; the null is not "
                         f"comparable across them")
    rows = []
    for label, cells in stages.items():
        obs = cell_sensitivity(cells, n, k)
        ref = cells[_median_cell(cells, n, k)]
        null, excess = {}, {}
        for key in keys:
            v = same_policy_null(ref, n, len(cells),
                                 lambda cs, key=key: cell_sensitivity(cs, n, k)[key],
                                 reps=reps, seed=seed)
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            null[key] = (float(np.nanmean(v)), float(lo), float(hi))
            excess[key] = obs[key] - float(np.nanmean(v))
        rows.append({"stage": label, **obs, "null": null, "excess": excess})
    return rows


# --- building cells from surfaces -----------------------------------------------------------

def cells_from_frame(df, by=("model", "temperature")) -> tuple:
    """Split one long surface frame into paired per-cell count vectors keyed by `by`.

    Works for any axis this project has: `("model", "temperature")` over a concatenation of
    format arms gives the format x temperature cells; the same call over a concatenated
    `surface_traj_*` bundle gives the checkpoint x temperature cells the moment those land, with
    no change here. Every cell must cover the same problem_id set -- an unpaired cell would make
    the per-problem product meaningless -- and every cell must share one `n`, since a matched
    budget across cells with different recorded depth is not the comparison this module claims to
    make.

    Returns (cells, ids, n) with `ids` the sorted problem_id order every vector is aligned to.
    """
    need = {"problem_id", "c", "n", *by}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"surface frame is missing columns {sorted(missing)}")
    ids = sorted(df["problem_id"].unique())
    cells, ns = {}, set()
    for key, sub in df.groupby(list(by), sort=True):
        key = tuple(key) if isinstance(key, tuple) else (key,)
        s = sub.set_index("problem_id")["c"]
        if len(s) != len(ids) or sorted(s.index) != ids:
            raise ValueError(f"cell {key} does not cover the same problems as the rest; "
                             f"comparisons would be unpaired")
        cells[key if len(key) > 1 else key[0]] = s.loc[ids].to_numpy(dtype=int)
        ns.update(int(x) for x in sub["n"].unique())
    if len(ns) != 1:
        raise ValueError(f"cells have different sample depths n={sorted(ns)}; a matched-budget "
                         f"comparison across them is not well defined")
    return cells, ids, ns.pop()
