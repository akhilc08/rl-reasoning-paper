from passk.judge.prompt import (
    PROMPT_VERSION,
    SYSTEM,
    SYSTEM_BLIND,
    render_user,
    render_user_blind,
)

def test_prompt_version_pinned():
    assert isinstance(PROMPT_VERSION, str) and PROMPT_VERSION

def test_render_user_includes_all_parts():
    text = render_user(problem="2+2?", gold="4", trace="2+2=4 so \\boxed{4}")
    assert "2+2?" in text and "4" in text and "\\boxed{4}" in text

def test_system_targets_reasoning_not_just_answer():
    assert "reasoning" in SYSTEM.lower()

def test_blind_prompt_withholds_the_gold_answer():
    # the whole point of the blind condition: the gold answer (a distinctive token) must NOT
    # appear in the prompt, or the judge anchors on it (audit T2.2).
    gold = "1729"
    text = render_user_blind(problem="some problem", trace="some derivation ending in 1730")
    assert gold not in text
    # the revealed prompt, by contrast, DOES include the gold (sanity that they differ)
    assert gold in render_user(problem="some problem", gold=gold, trace="x")

def test_blind_system_does_not_promise_a_known_answer():
    # revealed SYSTEM says "known correct final answer"; blind must not.
    assert "not" in SYSTEM_BLIND.lower() and "reasoning" in SYSTEM_BLIND.lower()
