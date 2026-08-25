"""Tests for the AWS vLLM grid-eval entrypoint (passk/eval/grid_cli.py).

The CLI itself is GPU-only (vllm), but its prompt-pairing helper is pure and load-bearing:
run_grid sends p["problem"] verbatim to the sampler, so if the templated prompt is not
placed there, the model is fed raw (un-chat-templated) text and every pass@k is wrong.
These tests guard that contract at $0, and confirm the module imports with no GPU stack.
"""
from passk.eval.grid_cli import build_grid_problems


def test_templated_prompt_becomes_the_problem_field():
    # run_grid does NOT re-wrap prompts; the chat-templated string must land in "problem"
    # or the sampler gets raw text and scoring is meaningless.
    problems = [{"id": "p1", "problem": "What is 2+2?", "answer": "4"}]
    templated = ["<|im_start|>user\nWhat is 2+2? ...<|im_start|>assistant\n"]
    gp = build_grid_problems(problems, templated)
    assert gp[0]["problem"] == templated[0]


def test_id_and_answer_preserved_for_scoring():
    # id (join key) and answer (gold for is_correct) must survive the pairing untouched.
    problems = [{"id": "p1", "problem": "q1", "answer": "4"},
                {"id": "p2", "problem": "q2", "answer": "7"}]
    templated = ["T1", "T2"]
    gp = build_grid_problems(problems, templated)
    assert [g["id"] for g in gp] == ["p1", "p2"]
    assert [g["answer"] for g in gp] == ["4", "7"]


def test_module_imports_without_gpu_stack():
    # The whole point of lazy-importing vllm inside main(): importing the module (and
    # reusing the helper) must not require a GPU box. If this errors, the lazy import broke.
    import importlib

    import passk.eval.grid_cli as m

    importlib.reload(m)
    assert hasattr(m, "main") and hasattr(m, "build_grid_problems")
