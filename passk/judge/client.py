# passk/judge/client.py
"""Provider-agnostic CoT-correctness judge (ADR-0004: pinned judge, n=3 votes,
majority). The base class owns the voting; backends implement a single _vote().

Default/reference backend: Anthropic Claude (claude-opus-4-8) via the official SDK,
verdict returned as structured output. Alternative: a self-hosted temp=0 judge (built
at G2-run time). The exact judge is PINNED at G2-run time; Phase-1 tests use MockJudge.

temp=0 nuance (ADR-0004 says "temp~0"): Opus 4.8/4.7 removed `temperature` (it 400s),
so low variance comes from n=3 majority + a fixed `effort`, not a literal temperature=0.
The residual inter-vote variance is measured directly in the G2 sub-study.
"""
from __future__ import annotations

from dataclasses import dataclass

from passk.judge.prompt import (
    PROMPT_VERSION,
    SYSTEM,
    SYSTEM_BLIND,
    render_user,
    render_user_blind,
)


@dataclass
class Verdict:
    reasoning_correct: bool
    votes: list[bool]
    model: str
    prompt_version: str
    justification: str | None = None
    blind: bool = False  # True = judged WITHOUT seeing the gold answer (audit T2.2)


class Judge:
    """Base judge. Subclasses implement _vote(); judge() runs n votes + majority.

    `blind` selects the answer-blind condition: the judge grades the derivation without the
    gold answer (de-confounds judge anchoring). The committed G2 runs BOTH and reports the gap.
    """

    model = "base"
    blind = False

    def _vote(self, problem: str, gold: str, trace: str) -> tuple[bool, str | None]:
        raise NotImplementedError

    def judge(self, problem: str, gold: str, trace: str, votes: int = 3) -> Verdict:
        if votes < 1:
            raise ValueError("votes must be >= 1")
        results = [self._vote(problem, gold, trace) for _ in range(votes)]
        bools = [r[0] for r in results]
        majority = sum(bools) > len(bools) / 2
        justification = next((r[1] for r in results if r[1]), None)
        return Verdict(reasoning_correct=majority, votes=bools, model=self.model,
                       prompt_version=PROMPT_VERSION, justification=justification,
                       blind=self.blind)


class MockJudge(Judge):
    """Deterministic judge for tests: returns queued booleans in call order."""

    model = "mock"

    def __init__(self, verdicts: list[bool], blind: bool = False):
        self._queue = list(verdicts)
        self.blind = blind

    def _vote(self, problem, gold, trace):
        return (self._queue.pop(0), "mock")


class AnthropicJudge(Judge):
    """Claude judge via the official `anthropic` SDK. Lazy-imports anthropic on
    construction so the base env / offline tests never require it. Pin the exact model
    at G2-run time.
    """

    def __init__(self, model: str = "claude-opus-4-8", effort: str = "high", blind: bool = False):
        import anthropic  # lazy import: only needed for real runs
        self._client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.blind = blind

    def _vote(self, problem, gold, trace):
        import json
        # blind: never put the gold answer in the prompt (anchoring de-confound, T2.2).
        system = SYSTEM_BLIND if self.blind else SYSTEM
        user = render_user_blind(problem, trace) if self.blind else render_user(problem, gold, trace)
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system,
            # Adaptive thinking on for judgment quality (the spec's mechanism for
            # low-variance judging at fixed effort; the only valid on-mode on Opus 4.8,
            # where temperature/budget_tokens are removed). Compatible with structured output.
            thinking={"type": "adaptive"},
            output_config={
                "effort": self.effort,
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "reasoning_correct": {"type": "boolean"},
                            "justification": {"type": "string"},
                        },
                        "required": ["reasoning_correct", "justification"],
                        "additionalProperties": False,
                    },
                },
            },
            messages=[{"role": "user", "content": user}],
        )
        text = next(b.text for b in resp.content if b.type == "text")
        data = json.loads(text)
        return (bool(data["reasoning_correct"]), data.get("justification"))
