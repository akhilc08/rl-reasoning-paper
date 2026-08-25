"""Null distributions for solved-set churn, and the operating characteristics of the wrong one.

When two models are compared on the same problems, the natural question is how many problems moved:
`lost` = solved by A and not B, `gained` = solved by B and not A. Testing those counts needs a null,
and the obvious plug-in null is badly wrong.

**The wrong null** (`shared_p_binomial_churn_test`, kept here only so its failure can be measured)
estimates a shared per-problem success rate `p_hat_i = (c_A[i] + c_B[i]) / (n_A + n_B)` and then
draws two independent Binomials at that rate. It estimates one nuisance parameter per problem from
two observations and then behaves as if the estimate were the truth -- a Neyman-Scott incidental-
parameter failure. Its size is not a fixed number: it is a functional of the observed total
histogram, and it ranges from correct to *certain* false rejection. On this project's own IMO-400
surfaces it declares two identical models different at p < 0.002 with probability 1.0.

**The right null** (`exact_conditional_churn_test`) conditions on the per-problem total
`t_i = c_A[i] + c_B[i]`. Under H0 (`p_A,i == p_B,i` for every i, with the common value unknown and
arbitrary) the problem's likelihood is `C(n_A,c_A) C(n_B,c_B) p_i^t (1-p_i)^(n_A+n_B-t)`, so `t_i` is
sufficient for `p_i` and the conditional law of `c_A` given `t_i` is Hypergeometric -- free of every
nuisance parameter. Conditioning therefore gives exact finite-sample validity for *any* configuration
of true success rates, which is precisely what the plug-in cannot deliver. With `n_A == n_B` it is
also the permutation test that relabels the 2n samples within each problem, so the same null arrives
by two independent routes.

Because each problem contributes independently to the churn counts, the conditional null is a
Poisson-binomial (or signed three-point) convolution and is computed **exactly** by dynamic
programming -- no Monte Carlo, no simulation error.

`plugin_size_forecast` turns the diagnosis into something a reader can apply to their own data
without simulating: it predicts the plug-in null's type-I error from the total histogram alone.

See `docs/stats-review.md` for the verification, the operating-characteristic curves, and which
published results are exposed.
"""
from __future__ import annotations

import math

import numpy as np

STATISTICS = ("total", "asymmetry", "lost")

# The plug-in null's error is driven almost entirely by problems with exactly one success across
# both arms: the data must show churn there, and the plug-in null shows it only ~48% of the time.
# Above this share of t == 1 problems, treat any plug-in churn p-value as uninterpretable.
T1_SHARE_DANGER = 0.02


def churn_counts(c_a, c_b) -> dict:
    """Solved-set churn between two paired count vectors.

    `lost` = solved by A only, `gained` = solved by B only, `total` = their sum, `asymmetry` =
    lost - gained. Only the indicators `c > 0` matter, which is why the whole comparison lives in
    the low-count fringe: a problem can only move if one arm is near zero.
    """
    c_a, c_b = np.asarray(c_a), np.asarray(c_b)
    if c_a.shape != c_b.shape:
        raise ValueError("c_a and c_b must be paired and equal length")
    lost = int(np.sum((c_a > 0) & (c_b == 0)))
    gained = int(np.sum((c_a == 0) & (c_b > 0)))
    return {"lost": lost, "gained": gained, "total": lost + gained,
            "asymmetry": lost - gained, "n_problems": int(c_a.size)}


def _all_in_one_arm(t: int, n_arm: int, n_total: int) -> float:
    """P(all t successes fall in one arm | t) = prod_{j<t} (n_arm - j) / (n_total - j).

    The hypergeometric point mass at the extreme, written as a product so it stays exact for small
    t and underflows cleanly to 0 for large t (which is the right answer: a problem with many
    successes cannot plausibly show churn).
    """
    if t <= 0 or t > n_arm:
        return 0.0
    out = 1.0
    for j in range(t):
        out *= (n_arm - j) / (n_total - j)
        if out < 1e-300:
            return 0.0
    return out


def conditional_flip_probs(totals, n_a: int, n_b: int):
    """Per-problem P(A-only) and P(B-only) under the exact conditional null.

    A-only ("lost") requires every one of the `t` successes to land in arm A, which has conditional
    probability `C(n_A, t) / C(n_A + n_B, t)`. B-only is the mirror image. Problems with `t == 0`
    can never churn and contribute nothing.

    Note the t == 1 case, which is the whole story: `q_lost = q_gained = n_A / (n_A + n_B) = 1/2`
    at equal budgets, so a single observed success across both arms churns with probability ONE
    under the correct null. The plug-in null puts only ~0.48 there. See `plugin_size_forecast`.
    """
    totals = np.asarray(totals, dtype=int)
    n_total = n_a + n_b
    uniq = np.unique(totals)
    lost_by_t = {int(t): _all_in_one_arm(int(t), n_a, n_total) for t in uniq}
    gain_by_t = {int(t): _all_in_one_arm(int(t), n_b, n_total) for t in uniq}
    q_lost = np.array([lost_by_t[int(t)] for t in totals])
    q_gained = np.array([gain_by_t[int(t)] for t in totals])
    return q_lost, q_gained


def _poisson_binomial(probs) -> np.ndarray:
    """Exact pmf of a sum of independent Bernoullis, indexed 0..len(probs)."""
    pmf = np.zeros(len(probs) + 1)
    pmf[0] = 1.0
    hi = 0
    for p in probs:
        if p <= 0.0:
            continue
        pmf[1:hi + 2] = pmf[1:hi + 2] * (1 - p) + pmf[0:hi + 1] * p
        pmf[0] *= (1 - p)
        hi += 1
    return pmf


def _signed_pmf(q_pos, q_neg):
    """Exact pmf of sum of independent three-point variables on {+1, 0, -1}.

    Returns (pmf, offset) where pmf[j] is P(S == j - offset).
    """
    m = len(q_pos)
    pmf = np.zeros(2 * m + 1)
    pmf[m] = 1.0
    lo, hi = m, m
    for a, b in zip(q_pos, q_neg):
        if a <= 0.0 and b <= 0.0:
            continue
        nxt = pmf[lo:hi + 1] * (1 - a - b)
        out = np.zeros(hi - lo + 3)
        out[1:-1] = nxt
        out[2:] += pmf[lo:hi + 1] * a
        out[:-2] += pmf[lo:hi + 1] * b
        lo, hi = lo - 1, hi + 1
        pmf[lo:hi + 1] = out
    return pmf, m


def _tail_p(pmf, offset: int, obs: int, alternative: str, mid_p: bool) -> float:
    """Tail probability from an exact pmf, with an optional mid-p correction.

    The two-sided convention is the doubled smaller tail, capped at 1 -- conservative and standard
    for a discrete statistic. `mid_p` halves the atom at the observed value, which removes most of
    the discreteness under-sizing at negligible cost in validity (measured: nominal 5% test runs at
    3.98% without it and 4.88% with it).
    """
    i = obs + offset
    if i < 0 or i >= len(pmf):
        at = 0.0
        upper = float(pmf.sum()) if i < 0 else 0.0
        lower = 0.0 if i < 0 else float(pmf.sum())
    else:
        at = float(pmf[i])
        upper = float(pmf[i:].sum())
        lower = float(pmf[:i + 1].sum())
    if mid_p:
        upper -= 0.5 * at
        lower -= 0.5 * at
    if alternative == "greater":
        return min(1.0, max(0.0, upper))
    if alternative == "less":
        return min(1.0, max(0.0, lower))
    if alternative == "two-sided":
        return min(1.0, 2.0 * max(0.0, min(upper, lower)))
    raise ValueError(f"unknown alternative {alternative!r}")


def _statistic_value(counts: dict, statistic: str) -> int:
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}, got {statistic!r}")
    return counts[statistic]


def _null_pmf(q_lost, q_gained, statistic: str):
    """Exact null pmf of the churn statistic, given per-problem A-only/B-only probabilities.

    Both nulls in this module factor into independent per-problem three-point laws, so this one
    convolution serves both -- the ONLY thing that differs between the correct test and the broken
    one is which pair of per-problem probabilities goes in. Returns (pmf, offset, mean, variance).
    """
    if statistic == "asymmetry":
        pmf, offset = _signed_pmf(q_lost, q_gained)
        mean = float(np.sum(q_lost - q_gained))
        var = float(np.sum(q_lost + q_gained - (q_lost - q_gained) ** 2))
    else:
        probs = q_lost + q_gained if statistic == "total" else q_lost
        pmf, offset = _poisson_binomial(probs), 0
        mean = float(np.sum(probs))
        var = float(np.sum(probs * (1 - probs)))
    return pmf, offset, mean, var


def exact_conditional_churn_test(c_a, c_b, n_a: int, n_b: int | None = None,
                                 statistic: str = "total", alternative: str = "greater",
                                 mid_p: bool = False) -> dict:
    """The correct test: condition on each problem's total, split ~ Hypergeometric.

    `t_i = c_A[i] + c_B[i]` is sufficient for the unknown shared success rate under H0, so the
    conditional law of the churn counts carries no nuisance parameters and the test is exact for
    every configuration of true rates. Problems are independent, so the null pmf is an exact
    convolution -- computed by DP, not simulated.

    `statistic`: 'total' (lost + gained; use alternative='greater' to test for excess churn),
    'asymmetry' (lost - gained; use 'two-sided'), or 'lost'. Note that 'total' is nearly
    deterministic under this null when most churn sits at t == 1, so it has little power there --
    which is the correct verdict, not a deficiency. 'asymmetry' is where the information is.

    Returns {statistic, value, p, expected, sd, lost, gained, n_problems}.
    """
    n_b = n_a if n_b is None else n_b
    c_a, c_b = np.asarray(c_a), np.asarray(c_b)
    counts = churn_counts(c_a, c_b)
    obs = _statistic_value(counts, statistic)
    q_lost, q_gained = conditional_flip_probs(c_a + c_b, n_a, n_b)
    pmf, offset, mean, var = _null_pmf(q_lost, q_gained, statistic)
    return {"statistic": statistic, "value": obs,
            "p": _tail_p(pmf, offset, obs, alternative, mid_p),
            "expected": mean, "sd": math.sqrt(max(var, 0.0)),
            "lost": counts["lost"], "gained": counts["gained"],
            "n_problems": counts["n_problems"]}


def plugin_flip_probs(totals, n_a: int, n_b: int):
    """Per-problem P(A-only) and P(B-only) under the plug-in null.

    Under the plug-in each arm is an independent `Bin(n, p_hat_i)` with `p_hat_i = t_i/(n_A+n_B)`,
    so arm A is empty with probability `(1 - p_hat_i)**n_A` and the two arms are independent. That
    makes the plug-in null a product of independent per-problem three-point laws, exactly like the
    conditional null -- which is why both can be evaluated exactly, with no simulation.
    """
    p_hat = np.asarray(totals, dtype=float) / (n_a + n_b)
    zero_a = (1 - p_hat) ** n_a
    zero_b = (1 - p_hat) ** n_b
    return zero_b * (1 - zero_a), zero_a * (1 - zero_b)


def shared_p_binomial_churn_test(c_a, c_b, n_a: int, n_b: int | None = None,
                                 statistic: str = "total", alternative: str = "greater",
                                 B: int | None = None, seed: int = 0) -> dict:
    """The DEFECTIVE plug-in null. Do not use for inference -- it is here to be measured.

    Estimates `p_hat_i = (c_A[i] + c_B[i]) / (n_A + n_B)` and draws independent Binomials at that
    rate. `B=None` (the default) evaluates that null exactly by the same DP used for the correct
    test, so the two are compared with no Monte Carlo noise in between; pass an integer `B` to run
    the simulated version a practitioner would actually write, which uses the
    `(1 + #{sim >= obs}) / (1 + B)` convention. The two agree to MC error -- the defect below is
    not a p-value-convention artifact, and the convention is worth at most ~0.15 pp of size.

    Why it fails: a problem with `t == 1` must show churn, but the plug-in smears that single
    success into a rate `1/(n_A+n_B)` and re-draws, producing churn only ~48% of the time at
    n=256. Every such problem contributes a systematic deficit of ~0.52 expected churn to the null,
    so the observed statistic sits far in the null's upper tail even when the two models are
    identical. See `plugin_size_forecast` for the closed form.
    """
    n_b = n_a if n_b is None else n_b
    c_a, c_b = np.asarray(c_a), np.asarray(c_b)
    obs = _statistic_value(churn_counts(c_a, c_b), statistic)
    if B is not None:
        p_hat = (c_a + c_b) / (n_a + n_b)
        rng = np.random.default_rng(seed)
        sims = np.array([_statistic_value(
            churn_counts(rng.binomial(n_a, p_hat), rng.binomial(n_b, p_hat)), statistic)
            for _ in range(B)])
        tails = {"greater": (1 + np.sum(sims >= obs)) / (1 + B),
                 "less": (1 + np.sum(sims <= obs)) / (1 + B)}
        if alternative == "two-sided":
            p = min(1.0, 2 * min(tails["greater"], tails["less"]))
        elif alternative in tails:
            p = tails[alternative]
        else:
            raise ValueError(f"unknown alternative {alternative!r}")
        return {"statistic": statistic, "value": obs, "p": float(p),
                "expected": float(sims.mean()), "sd": float(sims.std(ddof=1)), "B": B}

    q_lost, q_gained = plugin_flip_probs(c_a + c_b, n_a, n_b)
    pmf, offset, mean, var = _null_pmf(q_lost, q_gained, statistic)
    return {"statistic": statistic, "value": obs,
            "p": _tail_p(pmf, offset, obs, alternative, mid_p=False),
            "expected": mean, "sd": math.sqrt(max(var, 0.0)), "B": None}


def plugin_size_forecast(c_a, c_b, n_a: int, n_b: int | None = None, alpha: float = 0.05) -> dict:
    """Predict the plug-in null's type-I error from the observed total histogram alone.

    This is the diagnostic to run on someone else's data (or your own) before trusting a plug-in
    churn p-value, and it needs no simulation. For total churn, each problem contributes
    Bernoulli(a) independently under both nulls; the plug-in's rate is
    `a_plug(t) = 2 q (1-q)` with `q = (1 - t/(n_A+n_B))**n_A`, while the truth is
    `a_cond(t) = q_lost + q_gained`. Summing the per-problem gap gives a mean shift `delta`, and
    the plug-in null's own sd gives `sigma`; the size under H0 is then approximately
    `1 - Phi(z_alpha - delta/sigma)`.

    The normal approximation overshoots simulated size by 5-10 pp in the mid range (the
    Poisson-binomial upper tail is right-skewed), so read `forecast_type_i` as an upper guide and
    `t1_share` as the honest one-number diagnostic: the deficit is ~0.52 per `t == 1` problem and
    essentially zero elsewhere.
    """
    n_b = n_a if n_b is None else n_b
    totals = np.asarray(c_a) + np.asarray(c_b)
    a_cond = np.add(*conditional_flip_probs(totals, n_a, n_b))
    a_plug = np.add(*plugin_flip_probs(totals, n_a, n_b))
    delta = float(np.sum(a_cond - a_plug))
    sigma = math.sqrt(float(np.sum(a_plug * (1 - a_plug))))
    from statistics import NormalDist
    nd = NormalDist()
    z = nd.inv_cdf(1 - alpha)
    n_t1 = int(np.sum(totals == 1))
    return {"n_t1": n_t1, "t1_share": n_t1 / max(len(totals), 1),
            "delta": delta, "sigma": sigma,
            "z_shift": delta / sigma if sigma > 0 else float("inf"),
            "forecast_type_i": 1.0 - nd.cdf(z - delta / sigma) if sigma > 0 else 1.0,
            "danger": (n_t1 / max(len(totals), 1)) > T1_SHARE_DANGER}


def simulate_type_i(p, n_a: int, n_b: int | None = None, reps: int = 2000, alpha: float = 0.05,
                    statistic: str = "total", alternative: str = "greater",
                    B: int | None = None, seed: int = 0, mid_p: bool = False) -> dict:
    """Measured size of both tests when the two models are TRULY IDENTICAL.

    `p`: the vector of per-problem true success rates shared by both arms. Each replicate draws
    `c_A ~ Bin(n_A, p)` and `c_B ~ Bin(n_B, p)` independently -- that is exactly what "no
    difference" means -- and both tests are applied. A correct test rejects at rate alpha.

    Both tests are evaluated exactly by default, so `reps` is the only Monte Carlo in the answer
    and the measured size has SE `sqrt(size(1-size)/reps)` -- report it. Pass an integer `B` to
    make the plug-in test simulated instead, which is slower and adds noise but is what the
    literature actually does.

    Returns measured size for both, plus the mean closed-form forecast so `plugin_size_forecast`
    can be checked against the truth on the same draws.
    """
    n_b = n_a if n_b is None else n_b
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    cond, plug, fore = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        c_a, c_b = rng.binomial(n_a, p), rng.binomial(n_b, p)
        cond[r] = exact_conditional_churn_test(c_a, c_b, n_a, n_b, statistic, alternative,
                                               mid_p=mid_p)["p"]
        plug[r] = shared_p_binomial_churn_test(c_a, c_b, n_a, n_b, statistic, alternative,
                                               B=B, seed=int(rng.integers(1 << 31)))["p"]
        fore[r] = plugin_size_forecast(c_a, c_b, n_a, n_b, alpha)["forecast_type_i"]
    size = float(np.mean(plug <= alpha))
    return {"alpha": alpha, "reps": reps, "n_problems": int(p.size),
            "conditional": float(np.mean(cond <= alpha)),
            "plugin": size, "plugin_se": math.sqrt(size * (1 - size) / reps),
            "forecast": float(np.mean(fore))}


def simulate_power(p_a, p_b, n_a: int, n_b: int | None = None, reps: int = 2000,
                   alpha: float = 0.05, statistic: str = "asymmetry",
                   alternative: str = "two-sided", seed: int = 0, mid_p: bool = True) -> dict:
    """Power of the exact conditional test against a real per-problem difference.

    `p_a`, `p_b`: the two arms' true per-problem rates. Only the conditional test is run -- the
    plug-in's power is not a meaningful quantity at its uncalibrated size, and once its threshold
    IS size-matched it is strictly the weaker test (see docs/stats-review.md).
    """
    n_b = n_a if n_b is None else n_b
    p_a, p_b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    if p_a.shape != p_b.shape:
        raise ValueError("p_a and p_b must be paired and equal length")
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        c_a, c_b = rng.binomial(n_a, p_a), rng.binomial(n_b, p_b)
        pv = exact_conditional_churn_test(c_a, c_b, n_a, n_b, statistic, alternative,
                                          mid_p=mid_p)["p"]
        hits += pv <= alpha
    return {"alpha": alpha, "reps": reps, "power": hits / reps}
