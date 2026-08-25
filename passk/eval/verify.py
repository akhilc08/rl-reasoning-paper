"""Answer-equivalence check via math-verify (HF).

gold is passed first to verify() (math-verify is documented as asymmetric —
gold then target/pred).

IMPORTANT (finding 2026-06-04): math-verify's *default* extraction includes
ExprExtractionConfig(try_extract_without_anchor=True), which pulls a bare number
out of arbitrary prose (e.g. it extracts "5" from "...probably 5ish"). For this
project that would manufacture the very answer-guessing artifact we must armor
against (ADR-0004 / CONTEXT): a garbage completion that happens to contain the
right digit would be scored correct, inflating base-model pass@k at large k.

So we parse the *prediction* STRICTLY — LaTeX/\\boxed{} only, no anchor-free
expression extraction. A completion must state a real boxed/LaTeX answer to count;
unboxed prose does not.

Finding (2026-06-04): the *gold* answer must be wrapped in \\boxed{} before parsing.
Raw MATH-500 golds are bare LaTeX (e.g. a polar tuple "\\left( 3, \\frac{\\pi}{2}
\\right)"); parsed raw, the extractor grabs a sub-number ("3") instead of the whole
answer. Across the full eval sets, raw-gold self-consistency (\\boxed{gold} vs gold)
was only 78.4% on MATH-500; \\boxed{}-wrapping gold lifts it to 100% (GSM8K/AIME were
100% either way). gold is trusted, so the boxed anchor just forces whole-answer extraction.

Finding (2026-08-13, reported by `transfer`): this module used to return a silent verdict when
it could not run at all. math-verify's timeout uses signal.alarm, which exists only on the main
thread, so off a worker thread `parse` raised and the bare `except` turned that into
is_correct=False / parse_failed=True for EVERY input — not an error, a confident uniform wrong
answer. Two changes: the timeout is disabled off the main thread, where it cannot work anyway,
so threaded callers get real answers; and an inability to run raises `ScorerUnavailable` rather
than masquerading as a verdict. Main-thread behaviour is unchanged.
"""
from __future__ import annotations
import threading

from math_verify import parse, verify, LatexExtractionConfig

# Prediction extraction: LaTeX/\boxed{} only, anchor required (no bare-number grab).
_PRED_EXTRACTION = [LatexExtractionConfig(try_extract_without_anchor=False)]


class ScorerUnavailable(RuntimeError):
    """The scorer could not RUN. Never conflated with a verdict about the completion.

    `is_correct -> False` and `parse_failed -> True` are answers about the text. This is raised
    instead when the scorer itself could not execute, because those two situations must not
    produce the same value: a scorer that says "wrong" when it means "I could not run" emits a
    confident, uniform, plausible-looking wrong answer rather than an error.
    """


def _off_main_thread() -> bool:
    return threading.current_thread() is not threading.main_thread()


def _timeout_kwargs(key: str) -> dict:
    """Disable math-verify's timeout off the main thread, where it cannot work anyway.

    FINDING (2026-08-13, reported by `transfer`): math-verify enforces its timeout with
    signal.alarm, which only exists on the main thread. Called from a worker thread `parse`
    raised ValueError, the old bare `except Exception` swallowed it, and EVERY input scored
    is_correct=False / parse_failed=True. No committed number was affected -- grid.py,
    run_eval.py and dump_traces.py all score serially, and the training reward runs each grade
    in its own process -- but it cost a full analysis run that looked like a real result
    (every trace a contradiction; a threaded re-score of traces would likewise have reported a
    100% parse-failure rate).

    On the main thread this returns {} and behaviour is byte-for-byte unchanged, so the timeout
    that guards against runaway sympy grading is still in force exactly where it can be. Off the
    main thread the caller owns runaway protection -- as the process-pool reward path already
    does (see pyproject on pebble: a thread timeout cannot kill a runaway grade).
    """
    return {key: None} if _off_main_thread() else {}


def _environment_failure(exc: Exception) -> bool:
    """True when the exception is about WHERE the scorer is running, not what it was given."""
    msg = str(exc).lower()
    return ("threaded environment" in msg or "signal" in msg or "main thread" in msg)


def is_correct(pred: str, gold: str) -> bool:
    """True iff pred's extracted (boxed/LaTeX) answer is mathematically
    equivalent to gold. Returns False on unparseable input (fail-closed), but
    RAISES ScorerUnavailable if the scorer could not run at all."""
    try:
        # Wrap trusted gold in \boxed{} so the LaTeX extractor takes the WHOLE
        # answer (raw MATH-500 LaTeX golds otherwise mis-parse to a sub-number).
        gold_parsed = parse(r"\boxed{" + gold + "}", **_timeout_kwargs("parsing_timeout"))
        pred_parsed = parse(pred, extraction_config=_PRED_EXTRACTION,
                            **_timeout_kwargs("parsing_timeout"))
        if not gold_parsed or not pred_parsed:
            return False
        return bool(verify(gold_parsed, pred_parsed, **_timeout_kwargs("timeout_seconds")))
    except Exception as exc:
        if _environment_failure(exc):
            raise ScorerUnavailable(f"the strict scorer could not run: {exc}") from exc
        return False


def parse_failed(pred: str) -> bool:
    """True if NO boxed/LaTeX answer can be extracted from pred under the strict eval config
    -- the model stated no parseable final answer, so the strict scorer cannot score it at all
    (distinct from scoring it *wrong*).

    Why this is a first-class diagnostic (audit T2.1): the strict scorer requires a real
    boxed/LaTeX answer. RL models are trained to emit \\boxed{}; base models (especially at
    high temperature) often do not. If the base parse-failure rate >> the RL rate, strict
    scoring suppresses base pass@k at exactly the large-k regime the crossover depends on --
    a formatting-vs-capability confound. Report parse_failure_rate by model x temperature so
    that confound is visible, not silently baked into the headline.

    Fail-closed to True on unreadable input, but RAISES ScorerUnavailable when the scorer could
    not run -- the fail-closed direction here is the dangerous one, since a scorer that cannot
    execute would otherwise report a 100% parse-failure rate, which reads as a finding.
    """
    try:
        return not parse(pred, extraction_config=_PRED_EXTRACTION,
                         **_timeout_kwargs("parsing_timeout"))
    except Exception as exc:
        if _environment_failure(exc):
            raise ScorerUnavailable(f"the strict scorer could not run: {exc}") from exc
        return True


def parse_failure_rate(preds) -> float:
    """Fraction of completions with no extractable answer (0.0 for empty input)."""
    preds = list(preds)
    return sum(parse_failed(p) for p in preds) / len(preds) if preds else 0.0
