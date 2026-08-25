"""The answer-guessing artifact: how many scored-correct completions are lucky guesses, and
does anything in the paper depend on the answer?

This is the second of the two eval-artifact critiques ADR-0004 requires us to armor (the
temperature one is handled). The critique, from CoT-Pass@k (arXiv:2506.14245) and Cover@tau
(arXiv:2510.08325): at large k a base model reaches the correct *answer* through wrong
*reasoning*, so a strict final-answer scorer counts it as a success and the base's large-k
coverage is inflated. If true, base-beats-RL crossovers shrink or vanish.

The module has three instruments, deliberately ordered from the one that needs no judge at all
to the one that needs the most machinery, because ADR-0004's fallback rule says a judge that
cannot be validated must be dropped in favour of the simpler metrics.

1. **Does the conclusion even depend on it?** `cover_tau_table` re-reads the paper's coverage
   comparison under Cover@tau, where a problem counts as covered only at success rate >= tau, so
   a single lucky sample cannot buy coverage. `discordant_problems` exhibits the handful of
   completions the base's large-k edge actually rests on, and `thinned_delta` / `breakeven_phi`
   ask how large the base's false-positive rate would have to be to move a conclusion. A
   break-even far above any plausible guessing rate settles the critique without judging
   anything.

2. **A judge-free false-positive detector that is exact where it applies.** Qwen2.5-Math writes
   tool-integrated traces: a ```python block followed by an ```output block that the model
   *hallucinates* -- nothing executed it. Running that code and comparing its real output with
   the claimed one turns "is this reasoning valid" into an executable question for the ~half of
   traces that carry a program. A trace whose own program contradicts the answer it boxed, and
   which the strict scorer nevertheless marked correct, is a demonstrated verifier false
   positive, with no judge and no human in the loop. See `tir_audit`.

3. **A labelled sample.** `wilson_ci` puts an interval on a hand-labelled false-positive rate.
   Use `passk.eval.validate_judge.stratified_sample` to draw the sample; that module already
   owns the G2 validation path and is not duplicated here.

Nothing here executes code by default: `tir_audit` takes a `runner` callable, exactly as
`dump_traces.build_trace_records` takes a `sample_fn`, so the tests run on CPU with no
subprocesses. `subprocess_runner` is the real one and documents its own sandbox.
"""
from __future__ import annotations

import math
import os
import re
import resource
import subprocess
import sys
import tempfile

import numpy as np

from passk.analysis.surface import exact_mcnemar, pass_at_k
from passk.eval.cover_tau import is_covered

# A tau of 1/n is the degenerate case: it is just the coverage indicator 1{c > 0}, the exact
# regime the guessing critique attacks. Always report it next to the thresholded values so the
# reader can see which conclusions live there and which do not.
DEFAULT_TAUS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50)


# --- 1. does any conclusion depend on the low-count fringe? ---------------------------------

def cover_tau_table(base_c, rl_c, n: int, taus=DEFAULT_TAUS) -> list:
    """Paired base-vs-RL Cover@tau at each threshold, with the exact conditional test.

    Returns rows of (tau, base_cover, rl_cover, delta_pp, base_only, rl_only, p). The test is the
    exact sign test on discordant problems, not a bootstrap: at these thresholds the statistic is
    a coverage indicator and the discordant count is tiny.

    Read the tau = 1/n row (pass `taus=(1/n, ...)`) as the raw pass@n coverage the critique
    attacks, and the rest as increasingly guess-proof versions of the same comparison.
    """
    base_c, rl_c = np.asarray(base_c, int), np.asarray(rl_c, int)
    if len(base_c) != len(rl_c):
        raise ValueError("base_c and rl_c must be paired and equal length")
    rows = []
    for tau in taus:
        b = np.array([is_covered(n, int(c), tau) for c in base_c])
        r = np.array([is_covered(n, int(c), tau) for c in rl_c])
        b_only, r_only, p = exact_mcnemar(b, r)
        rows.append((tau, float(b.mean()), float(r.mean()),
                     float((r.mean() - b.mean()) * 100), b_only, r_only, p))
    return rows


def discordant_problems(base_c, rl_c, problem_ids, n: int) -> dict:
    """The problems solved by exactly one model at k = n, with the counts they rest on.

    A coverage difference at k = n is decided entirely by these problems, and each one is decided
    by however many completions `c` it has -- often one or two out of a thousand. Printing them is
    the cheapest honest way to show a reader how thin the evidence is, and it tells the guessing
    audit exactly which completions are worth re-generating and reading.
    """
    base_c, rl_c = np.asarray(base_c, int), np.asarray(rl_c, int)
    ids = list(problem_ids)
    if not (len(base_c) == len(rl_c) == len(ids)):
        raise ValueError("counts and problem_ids must be paired and equal length")
    base_only = [(ids[i], int(base_c[i])) for i in range(len(ids)) if base_c[i] > 0 and rl_c[i] == 0]
    rl_only = [(ids[i], int(rl_c[i])) for i in range(len(ids)) if base_c[i] == 0 and rl_c[i] > 0]
    return {
        "base_only": sorted(base_only, key=lambda t: t[1]),
        "rl_only": sorted(rl_only, key=lambda t: t[1]),
        "base_only_completions": int(sum(c for _, c in base_only)),
        "rl_only_completions": int(sum(c for _, c in rl_only)),
        "n": n,
    }


def thin_counts(c, phi: float, n: int, rng, fringe_tau: float = 1.0):
    """Drop each scored-correct completion with probability `phi` -- the false-positive model.

    `fringe_tau` restricts thinning to problems whose success rate c/n <= fringe_tau, which is the
    critique's actual claim: guessing lives where the model almost never succeeds, not uniformly.
    `fringe_tau = 1.0` thins everything and is the weaker, uniform version.
    """
    if not 0.0 <= phi <= 1.0:
        raise ValueError("phi must be in [0, 1]")
    c = np.asarray(c, int)
    eligible = (c / n) <= fringe_tau
    out = c.copy()
    out[eligible] = rng.binomial(c[eligible], 1.0 - phi)
    return out


def thinned_delta(base_c, rl_c, n: int, ks, phi_base: float = 0.0, phi_rl: float = 0.0,
                  fringe_tau: float = 1.0, reps: int = 40, seed: int = 0) -> dict:
    """RL-minus-base pass@k in pp after removing a `phi` fraction of each arm's successes.

    The guessing critique is the claim that `phi_base > phi_rl`. This function is how you find out
    what that would cost: if a conclusion is unchanged at phi_base = 0.5 it does not depend on the
    critique, and no judge is needed to defend it.

    Returns {k: (mean_delta_pp, lo, hi)} over `reps` thinning draws.
    """
    rng = np.random.default_rng(seed)
    base_c, rl_c = np.asarray(base_c, int), np.asarray(rl_c, int)
    draws = {k: [] for k in ks}
    for _ in range(reps):
        b = thin_counts(base_c, phi_base, n, rng, fringe_tau)
        r = thin_counts(rl_c, phi_rl, n, rng, fringe_tau)
        for k in ks:
            draws[k].append((pass_at_k(r, n, k).mean() - pass_at_k(b, n, k).mean()) * 100)
    out = {}
    for k, v in draws.items():
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = (float(v.mean()), float(lo), float(hi))
    return out


def breakeven_phi(base_c, rl_c, n: int, k: int, fringe_tau: float = 1.0, reps: int = 40,
                  seed: int = 0, grid=None) -> float | None:
    """Smallest base false-positive rate at which the RL-minus-base delta at `k` turns positive.

    Returns None if the delta is already positive at phi = 0 (nothing to break even on) or if it
    never turns positive on the grid. Quote it as "the conclusion survives unless the base guesses
    at more than X%", which is the form a reviewer can argue with.
    """
    grid = list(grid if grid is not None else np.arange(0.0, 1.0, 0.05))
    first = thinned_delta(base_c, rl_c, n, [k], 0.0, 0.0, fringe_tau, reps=reps, seed=seed)[k][0]
    if first > 0:
        return None
    for phi in grid:
        d = thinned_delta(base_c, rl_c, n, [k], phi, 0.0, fringe_tau, reps=reps, seed=seed)[k][0]
        if d > 0:
            return float(phi)
    return None


# --- 2. the executable false-positive detector ----------------------------------------------

PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)
OUT_BLOCK = re.compile(r"```output\n(.*?)```", re.S)
_NUM = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


def extract_tir(trace: str):
    """The (code, claimed_output) of a tool-integrated trace, or None if it is not one.

    Only single-block traces are returned. Multi-block traces interleave several execute-and-read
    turns, so their claimed outputs cannot be checked independently of each other, and treating
    them as if they could would manufacture mismatches.
    """
    code, out = PY_BLOCK.findall(trace), OUT_BLOCK.findall(trace)
    if len(code) != 1 or len(out) != 1:
        return None
    return code[0], out[0].strip()


def outputs_agree(claimed: str, actual: str, rel_tol: float = 1e-6) -> bool:
    """Whether a claimed program output matches the real one, ignoring cosmetic differences.

    Floating-point tails (`3.0000000000000004` vs `2.9999999999999996`) and set-iteration order
    are artifacts of how the number was printed, not disagreements about the mathematics, and
    counting them as mismatches would inflate the false-positive rate this module exists to
    measure. Numbers are compared as a multiset at `rel_tol`; if either side has no numbers, the
    comparison falls back to whitespace-normalized text.
    """
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    if norm(claimed) == norm(actual):
        return True
    a, b = _NUM.findall(claimed), _NUM.findall(actual)
    if not a or len(a) != len(b):
        return False
    xs, ys = sorted(float(x) for x in a), sorted(float(y) for y in b)
    return all(math.isclose(x, y, rel_tol=rel_tol, abs_tol=1e-9) for x, y in zip(xs, ys))


def subprocess_runner(python_exe: str = sys.executable, timeout: float = 8.0,
                      cpu_seconds: int = 5):
    """A runner that actually executes a trace's code. Returns (status, stdout).

    The code is model-generated, so it runs in a throwaway directory, under an isolated
    interpreter (`-I`), with a stripped environment, a CPU-time rlimit and a wall-clock timeout.
    That is proportionate to the threat -- these are a 1.5B math model's sympy/numpy snippets, and
    the observed failure mode is a runaway computation, not malice (the training reward had to
    solve the same problem; see the forkserver note in docs/STATUS.md). It is still arbitrary code
    execution: keep it off any machine holding credentials you care about.
    """
    def _limits():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 24, 1 << 24))

    def run(code: str):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace_code.py")
            with open(path, "w") as f:
                f.write(code)
            env = {"PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg", "HOME": d, "PYTHONHASHSEED": "0"}
            try:
                p = subprocess.run([python_exe, "-I", path], cwd=d, env=env, capture_output=True,
                                   text=True, timeout=timeout, preexec_fn=_limits)
            except subprocess.TimeoutExpired:
                return "timeout", ""
            except OSError as e:  # pragma: no cover - platform-dependent
                return "error", str(e)
            return ("ok" if p.returncode == 0 else "error"), p.stdout
    return run


VERDICTS = ("not_tir", "consistent", "unrunnable", "fabricated",
            "fabricated_program_agrees", "fabricated_answer_bearing",
            "fabricated_not_answer_bearing")

_SPLIT = re.compile(r"[\s,()\[\]{}]+")


def output_supports(actual: str, gold: str, is_correct_fn=None) -> bool:
    """Whether a program's real stdout contains the gold answer anywhere in it.

    Deliberately generous. A trace's program often prints a tuple or a debug line
    (`(120.0, 120, True)`) rather than the bare answer, and demanding that the whole stdout parse
    as the answer would score those as contradictions. Since this decides whether a trace counts
    as a verifier false positive -- a number we want to be a LOWER bound -- every ambiguous case
    must resolve in the model's favour: the whole output is tried first, then each token.

    Thread-safe as of the 2026-08-13 fix to `verify.py`, which disables math-verify's
    `signal.alarm` timeout off the main thread and raises `ScorerUnavailable` instead of returning
    a verdict when the scorer cannot run. Before that fix a threaded caller silently got False for
    every comparison and every trace was labelled a contradiction, which is how this audit lost a
    run. A caller passing its own `is_correct_fn` still owns that function's thread safety.
    """
    if is_correct_fn is None:
        from passk.eval.verify import is_correct as is_correct_fn
    actual = actual.strip()
    if not actual:
        return False
    boxed = lambda s: is_correct_fn(r"\boxed{" + s + "}", gold)
    if boxed(actual):
        return True
    seen = {t for t in _SPLIT.split(actual) if t}
    return any(boxed(t) for t in list(seen)[:32])


def prose_states_answer(trace: str, gold: str) -> bool:
    """Whether the trace has already stated the gold answer in prose BEFORE its first code block.

    This is what separates a contradiction that matters from one that does not. Qwen2.5-Math
    usually derives the answer in words and then writes a *confirmatory* script; when that script
    has a bug, its output contradicts the answer even though the derivation is sound, and counting
    it as a lucky guess would be wrong. When the prose defers to the program instead ("let's
    compute this with Python"), the program IS the derivation, and a contradiction there is the
    real thing.

    A substring test on the whitespace-stripped gold, not a parse: the prose states answers
    unboxed ("= 63.") and the strict scorer by design refuses to read those. It over-fires when
    the gold is a short string that appears incidentally, which is the conservative direction --
    it moves traces OUT of the false-positive bucket.
    """
    strip = lambda s: re.sub(r"\s+", "", str(s))
    prefix, g = strip(trace.split("```python")[0]), strip(gold)
    return g in prefix or g.replace("\\", "") in prefix.replace("\\", "")


def classify_tir(trace: str, runner, gold: str | None = None, is_correct_fn=None) -> str:
    """One trace's self-consistency verdict.

    not_tir        no single python/output pair to check;
    consistent     the program's real output matches the output the model claimed;
    fabricated     the program ran and printed something else -- the model invented the result
                   it then reasoned from;
    unrunnable     the program errored or timed out, so nothing can be concluded.

    Passing `gold` splits the fabricated bucket three ways, because inventing an output is not by
    itself a wrong answer and, worse, a program is often not where the answer comes from at all:

    fabricated_program_agrees       the real output still supports the gold answer -- the model
                                    mis-transcribed its own (correct) computation;
    fabricated_answer_bearing       the CLAIMED output supports the gold answer and the real one
                                    does not. The model asserted a program result that yields the
                                    accepted answer, and its program yields something else. On an
                                    answer-correct trace this is the demonstrated verifier false
                                    positive;
    fabricated_not_answer_bearing   neither the claimed nor the real output supports the gold
                                    answer, so the program was never the final step -- the answer
                                    comes from a prose step reading the program's intermediate
                                    values. The check says nothing about the answer here.

    That last gate is what stops the detector from firing on answer types a program does not print.
    `test/algebra/1349.json` asks which student is fastest; gold is `\\text{Evelyn}`, the program
    prints a list of speeds, and neither the claimed nor the real list contains the string
    `Evelyn`. Without the gate that trace is a false positive; with it, it is correctly excluded.
    Any arm whose correct answers skew toward labels, tuples or intervals would otherwise carry a
    higher artifact rate for reasons that have nothing to do with guessing.

    `is_correct_fn(pred, gold)` defaults to the project's strict scorer, applied to a program
    output wrapped in \\boxed{} so it is read the same way a final answer would be.
    """
    got = extract_tir(trace)
    if got is None:
        return "not_tir"
    code, claimed = got
    status, actual = runner(code)
    if status != "ok":
        return "unrunnable"
    if outputs_agree(claimed, actual):
        return "consistent"
    if gold is None:
        return "fabricated"
    if output_supports(actual, gold, is_correct_fn):
        return "fabricated_program_agrees"
    if not output_supports(claimed, gold, is_correct_fn):
        return "fabricated_not_answer_bearing"
    return "fabricated_answer_bearing"


def tir_audit(traces, runner, only_answer_correct: bool = True, use_gold: bool = False,
              is_correct_fn=None) -> dict:
    """Verdict counts over a traces DataFrame (the schema `dump_traces.py` writes).

    Restricted by default to answer-correct traces, because a false positive is by definition a
    completion the scorer accepted. `use_gold` turns on the finer classification above and
    requires a `gold` column.

    `fabricated_rate` is the share of checkable traces whose program did not print what they said
    it printed. On answer-correct traces `answer_bearing_rate` -- the share where the fabricated
    output was the one carrying the accepted answer -- is the LOWER bound on the verifier
    false-positive rate: lower because a self-consistent program can still encode wrong
    mathematics, because prose-only traces are not checkable at all, and because every ambiguous
    case is resolved in the model's favour.
    """
    df = traces[traces["answer_correct"]] if only_answer_correct else traces
    counts = dict.fromkeys(VERDICTS, 0)
    for _, row in df.iterrows():
        counts[classify_tir(row["trace"], runner,
                            gold=row["gold"] if use_gold else None,
                            is_correct_fn=is_correct_fn)] += 1
    fab = (counts["fabricated"] + counts["fabricated_program_agrees"]
           + counts["fabricated_answer_bearing"] + counts["fabricated_not_answer_bearing"])
    checkable = counts["consistent"] + fab
    return {**counts, "n_traces": int(len(df)), "checkable": checkable,
            "fabricated_rate": fab / checkable if checkable else float("nan"),
            "answer_bearing_rate": (counts["fabricated_answer_bearing"] / checkable
                                    if checkable and use_gold else float("nan"))}


# --- 3. the labelled sample ------------------------------------------------------------------

def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple:
    """Wilson score interval -- the right interval for a hand-labelled rate near 0 or 1.

    The normal approximation gives intervals that cross zero (or one) exactly where a
    false-positive rate is most interesting, which is why this is not `p +/- 1.96 * se`.
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes must lie in [0, total]")
    p = successes / total
    d = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / d
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return max(0.0, centre - half), min(1.0, centre + half)
