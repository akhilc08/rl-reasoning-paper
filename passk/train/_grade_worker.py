"""Symbolic grading primitives for the training reward, in a NORMALLY IMPORTABLE module.

verl loads passk/train/verl_reward.py by FILE PATH (custom_reward_function.path), so a
function defined there has a module identity a separate process cannot re-import by name.
The reward runs each grade in a child process (to kill runaway math-verify computations and
reclaim their memory — seed-1 host-OOM 2026-06-25), and the child must import the graded
function by name. So `grade` lives HERE, imported as passk.train._grade_worker (sky_workdir is
on PYTHONPATH in the training image), not in the file-path-loaded wrapper.
"""
from __future__ import annotations

import logging

from math_verify import parse, verify

logging.getLogger("math_verify.utils").setLevel(logging.ERROR)
logging.getLogger("math_verify.parser").setLevel(logging.ERROR)
logging.getLogger("math_verify.grader").setLevel(logging.ERROR)

# Max chars handed to math-verify's parser. The answer is short and at the end of the
# completion; parsing the full multi-thousand-token completion (a base model emits lots of
# garbage at step 1) spikes parse cost. The boxed answer and any trailing expression fit here.
_PARSE_MAX_CHARS = 512


def _last_boxed(text: str) -> str | None:
    """Return the last ``\\boxed{...}`` substring with BALANCED braces, or None.

    Brace-counting (not regex) so nested LaTeX like ``\\boxed{\\frac{1}{2}}`` is captured
    whole — the exact case the old regex dropped, silently zeroing ~38% of correct answers.
    """
    idx = text.rfind(r"\boxed")
    if idx < 0:
        return None
    open_brace = text.find("{", idx)
    if open_brace < 0:
        return None
    depth = 0
    for j in range(open_brace, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[idx : j + 1]
    return None  # unterminated \boxed{ -> treat as no boxed answer


def grade(ground_truth, sol: str) -> bool:
    """Symbolic correctness check. parsing_timeout/timeout_seconds=None because math-verify's
    signal-based timeout fails off the main thread; the wall cap is enforced by the killable
    process pool that runs this (see verl_reward.compute_score)."""
    gold_parsed = parse(r"\boxed{" + str(ground_truth) + "}", parsing_timeout=None)
    boxed = _last_boxed(sol)
    pred_src = (boxed if boxed is not None else sol)[-_PARSE_MAX_CHARS:]
    pred_parsed = parse(pred_src, parsing_timeout=None)
    return bool(gold_parsed and pred_parsed and verify(gold_parsed, pred_parsed, timeout_seconds=None))
