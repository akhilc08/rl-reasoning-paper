"""Custom verl training reward: symbolic, correctness-only, exploration-preserving.

REWRITTEN 2026-06-18 (design-audit Tier 0). Supersedes the Phase-0 tracer's stdlib
boxed-regex, which (a) mis-scored ~38% of MATH lv3-5 golds — fractions/tuples/radicals
its `\\boxed\\{([^{}]*)\\}` regex can't parse through nested braces — and (b) effectively
required a boxed answer to earn reward. Both are wrong for the real run:

  - **Symbolic grader.** We verify with math-verify (sympy/latex2sympy2 equivalence),
    so `\\boxed{\\frac{1}{2}}` == gold `0.5`, tuples/radicals compare correctly.
  - **Correctness-only, no format coupling.** +1 if mathematically correct, else 0 — no
    bonus/penalty for formatting. SimpleRL-Zoo (2503.18892 §3.1) shows a format-coupled
    reward SUPPRESSES exploration on base models and can itself induce collapse — the very
    confound this study must avoid. So we mirror their recipe: extract the answer
    FLEXIBLY (prefer the last \\boxed{}; if absent, fall back to lenient parsing of the
    whole completion so a correct-but-unboxed answer still earns signal — their
    "extract -> wrap-if-no-boxed -> verify" flow), then check equivalence.

DELIBERATELY NOT the same extraction as passk.eval.verify.is_correct: the EVAL parses
predictions STRICTLY (boxed-only) to keep prose-guesses from inflating pass@k coverage;
the TRAINING reward must be lenient to give the base model signal and not impose a format
requirement. Different instruments, different jobs (audit T0.1 / T2.1). The symbolic
equivalence backend (math-verify) is shared, so "correct" means the same thing.

ANTLR: math-verify -> latex2sympy2 -> antlr4-python3-runtime. The training image runs
hydra/verl (antlr 4.9), so install `math-verify[antlr4_9_3]` there for coexistence
(CONTEXT.md; train.yaml setup must add it). The offline test venv already has math-verify,
so the unit tests run on CPU at $0.

verl 0.8.0 calls: compute_score(data_source, solution_str, ground_truth, extra_info=...).
Returning a dict puts "score" -> reward and stashes "acc" in reward_extra_info.

OPEN (fidelity refinement, audit-tracked): SimpleRL's flexible extraction is Qwen's
`qwen_extract_answer`; our fallback approximates it with math-verify's lenient parse.
Validate our extraction agrees with theirs on a sample before the committed sweep.
"""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import TimeoutError as _FutureTimeout
from threading import Lock

from pebble import ProcessPool

from passk.train._grade_worker import _PARSE_MAX_CHARS, _last_boxed, grade  # noqa: F401  (_PARSE_MAX_CHARS/_last_boxed re-exported for tests)

# Per-sample wall cap for scoring. math-verify normally takes milliseconds; a call that runs
# this long is a pathological input (e.g. a power tower 2^2^2^...^2 sympy tries to materialize as
# a ~10^19000-digit int in C, which never returns). math-verify's own timeout is signal-based
# (main-thread only) and verl scores off the main thread, so it cannot fire; a thread cannot be
# killed in CPython either, so the earlier func_timeout returned after the cap but ABANDONED the
# runaway thread, leaking multi-GB exprs across steps until the 372GB host OOMed at step 5
# (seed-1 2026-06-25). The grade therefore runs in a child PROCESS that pebble SIGKILLs+replaces
# on timeout, reclaiming its memory.
#
# CONTEXT = forkserver, deliberately (verl makes the other two contexts fail, both verified the
# hard way): verl loads this reward off the main thread, so plain `fork` of a worker can deadlock
# on a lock held by another thread; and verl runs under `python -m`, so `spawn` re-imports the
# whole verl/torch __main__ in every worker. forkserver forks workers from a clean single-threaded
# server (no deadlock) that imports once (no per-worker re-import). The graded function is imported
# from passk.train._grade_worker so the worker can unpickle it by name regardless of how verl
# loaded this file.
_SCORE_TIMEOUT_S = 3
_POOL_WORKERS = 8
_MP_CONTEXT = "forkserver"

_pool: ProcessPool | None = None
_pool_lock = Lock()


def _get_pool() -> ProcessPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ProcessPool(max_workers=_POOL_WORKERS, context=mp.get_context(_MP_CONTEXT))
    return _pool


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    """+1.0 if the completion's answer is mathematically equivalent to gold, else 0.0.

    Prefer the last balanced ``\\boxed{}``; if there is none, parse the whole completion
    leniently (math-verify default config) so an unboxed-but-correct answer still scores —
    SimpleRL's exploration-preserving behavior. Fail-closed: any parse/verify error OR a
    >_SCORE_TIMEOUT_S pathological-input hang -> 0.0 (the reward must never crash or stall the
    rollout; one stuck sample otherwise hangs the whole step since verl waits for all rewards).
    """
    sol = solution_str or ""
    try:
        future = _get_pool().schedule(grade, args=(ground_truth, sol), timeout=_SCORE_TIMEOUT_S)
        correct = future.result()
    except (_FutureTimeout, Exception):  # noqa: BLE001 - timeout or any parse/verify error -> 0
        correct = False
    return {"score": 1.0 if correct else 0.0, "acc": float(correct)}


def _self_check() -> None:
    """Fail LOUD at load if grading is broken, instead of silently scoring every completion 0.0
    for hours (seed-1 job 3, 2026-06-25: a broken pool fail-closed to 0.0 and wasted 8 GPU-hours
    learning nothing). Runs one known-correct and one known-wrong grade end-to-end through the
    pool; a wrong result raises, so verl crashes in the first minute, not after the run."""
    if compute_score(solution_str=r"\boxed{2}", ground_truth="2")["score"] != 1.0:
        raise RuntimeError("verl_reward self-check FAILED: known-correct '2' did not score 1.0 — grading pool is broken")
    if compute_score(solution_str=r"\boxed{3}", ground_truth="2")["score"] != 0.0:
        raise RuntimeError("verl_reward self-check FAILED: known-wrong '3' vs '2' did not score 0.0")


_self_check()
