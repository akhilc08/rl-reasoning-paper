# tests/test_judge_client.py
import pytest
from passk.judge.client import Judge, MockJudge, Verdict, AnthropicJudge

def test_majority_true():
    j = MockJudge([True, True, False])
    v = j.judge("p", "g", "t", votes=3)
    assert v.reasoning_correct is True
    assert v.votes == [True, True, False]

def test_majority_false():
    j = MockJudge([True, False, False])
    assert j.judge("p", "g", "t", votes=3).reasoning_correct is False

def test_verdict_records_prompt_version_and_model():
    v = MockJudge([True]).judge("p", "g", "t", votes=1)
    assert v.model == "mock"
    assert v.prompt_version  # non-empty (pinned)

def test_votes_must_be_positive():
    with pytest.raises(ValueError):
        MockJudge([True]).judge("p", "g", "t", votes=0)

def test_anthropic_judge_class_importable_without_sdk():
    # AnthropicJudge is defined and lazy-imports anthropic only on construction,
    # so importing the module must not require the anthropic package.
    assert issubclass(AnthropicJudge, Judge)

def test_verdict_records_blind_condition():
    # the verdict must carry which condition produced it, so revealed vs blind results are
    # never silently merged (audit T2.2 — the committed G2 runs both and reports the gap).
    assert MockJudge([True], blind=True).judge("p", "g", "t", votes=1).blind is True
    assert MockJudge([True]).judge("p", "g", "t", votes=1).blind is False

def test_verdict_blind_defaults_false():
    assert Verdict(reasoning_correct=True, votes=[True], model="m", prompt_version="v1").blind is False
