"""Pinned, versioned CoT-correctness judge prompt (ADR-0004 revision #3).

The version string travels in every Verdict so a prompt edit is never silently merged
with results produced by an earlier prompt. CoT-Pass@k judges REASONING validity, not
just final-answer match -- a correct answer reached by lucky or hand-wavy reasoning is
NOT reasoning-correct (that is exactly the answer-guessing artifact we armor against).
"""
from __future__ import annotations

PROMPT_VERSION = "v1"

SYSTEM = (
    "You are a strict grader of mathematical reasoning. You are given a problem, the "
    "known correct final answer, and a candidate solution. Judge whether the candidate's "
    "REASONING is valid and actually derives the answer -- not whether the final answer "
    "merely matches. A correct answer reached by flawed, lucky, circular, or hand-wavy "
    "reasoning is NOT reasoning-correct. Be conservative: if the derivation does not "
    "actually establish the answer, mark it incorrect."
)


def render_user(problem: str, gold: str, trace: str) -> str:
    return (
        f"Problem:\n{problem}\n\n"
        f"Known correct final answer:\n{gold}\n\n"
        f"Candidate solution:\n{trace}\n\n"
        "Is the candidate's reasoning valid and sufficient to derive the answer?"
    )


# Answer-BLIND judge (audit T2.2). Revealing the gold answer anchors the judge into
# rationalizing any trace that happens to land on it as "valid reasoning" -- which is exactly
# backwards for CoT-Pass@k, whose job is to catch "answer-right, reasoning-wrong" (the guessing
# cell). The blind judge grades the derivation WITHOUT the answer key; answer-correctness is
# checked separately (is_correct). Run both conditions and report the gap: if the revealed judge
# is materially more lenient on the guessing cell, it was anchoring.
SYSTEM_BLIND = (
    "You are a strict grader of mathematical reasoning. You are given a problem and a candidate "
    "solution, but NOT the correct answer. Judge whether the candidate's reasoning is "
    "mathematically valid and rigorous and actually establishes its own final answer -- "
    "independent of whether that answer turns out to be right. Be conservative: if the "
    "derivation has a gap, an unjustified step, circularity, or hand-waving, mark it incorrect."
)


def render_user_blind(problem: str, trace: str) -> str:
    # deliberately omits the gold answer (see SYSTEM_BLIND).
    return (
        f"Problem:\n{problem}\n\n"
        f"Candidate solution:\n{trace}\n\n"
        "Is the candidate's reasoning valid and rigorous, and does it correctly establish its "
        "own final answer?"
    )
