"""Dump per-completion solution TRACES (the text), not just (n, c) counts.

The pass@k eval (grid.py / run_eval.py) reduces each problem's n completions to a
correctness count and discards the text. G2 (CoT-judge validation, ADR-0004) needs the
actual solution text: it samples traces from a collapsed checkpoint, a human labels
reasoning-correctness on a subset, and the judge's labels are scored against them. This is
the missing producer for that pipeline.

The core (build_trace_records) takes a sample_fn so it is unit-testable on CPU with no vLLM
($0), mirroring grid.run_grid. The CLI wires a real vLLM sampler (lazy-imported, GPU-only).

    python -m passk.eval.dump_traces --model /checkpoints/qwen_c0_s1/global_step_150/actor/huggingface \
        --label c0_s1 --jsonl data/raw/math500.jsonl --limit 100 --n 8 --out /checkpoints/traces/c0_s1.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from passk.eval.verify import is_correct

# Same instruction as training/eval so the model emits \boxed{} for the strict scorer.
INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def build_trace_records(problems, sample_fn, label, n=8):
    """One record per completion, carrying the trace text and a strict-correctness flag.

    problems: list of {id, problem, answer}.
    sample_fn(prompts: list[str], n: int) -> list[list[str]]: per prompt, n completion strings
        (outer len == len(problems)). Same shape as grid.run_grid's sample_fn (sans setting).
    Returns records: {problem_id, model, problem, gold, sample_idx, trace, answer_correct,
    parse_failed}.

    answer_correct is the strict boxed scorer (is_correct) -- it lets the G2 labeler fish for
    lucky-guess negatives (answer right, reasoning wrong), the hardest case for the judge.

    parse_failed separates the two failures the score 0 conflates: "stated a wrong answer" vs
    "stated no answer the strict scorer can read at all". That distinction is what turns the
    prompt-format result in docs/STATUS.md from an inference into a measurement -- the base model
    gains +24 pp of pass@1 from a \\boxed{} instruction, and the claim is that this is the scorer
    failing to see correct reasoning rather than the reasoning improving. Only a parse-failure
    rate can tell those apart, so it is recorded per completion, never derived post hoc.
    """
    from passk.eval.verify import parse_failed

    prompts = [p["problem"] for p in problems]
    comps_per_problem = sample_fn(prompts, n)
    records = []
    for p, comps in zip(problems, comps_per_problem):
        for i, trace in enumerate(comps):
            records.append({
                "problem_id": p["id"],
                "model": label,
                "problem": p["problem"],
                "gold": p["answer"],
                "sample_idx": i,
                "trace": trace,
                "answer_correct": bool(is_correct(trace, p["answer"])),
                "parse_failed": bool(parse_failed(trace)),
            })
    return records


def _vllm_sample_fn(model, gpu_mem, max_model_len, max_tokens, temperature, top_p,
                    append_instruction=True):
    """Build a real vLLM sample_fn (GPU-only; lazy import so this module imports on CPU).

    append_instruction=False renders p["problem"] as-is, for JSONLs that already carry their own
    prompt wrapper (abel, or a pre-baked \\boxed{} instruction). Mirrors grid_cli's
    --no-instruction. Hardcoding the instruction here would append \\boxed{} to BOTH arms of a
    prompt-format comparison and silently erase the very effect being measured.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
              max_model_len=max_model_len, seed=0, trust_remote_code=True)
    tok = llm.get_tokenizer()

    def sample_fn(prompts, n):
        templated = []
        for content in prompts:
            full = f"{content} {INSTRUCTION}" if append_instruction else content
            if getattr(tok, "chat_template", None):
                templated.append(tok.apply_chat_template(
                    [{"role": "user", "content": full}], tokenize=False, add_generation_prompt=True))
            else:
                templated.append(full)
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=0)
        outs = llm.generate(templated, sp)
        return [[c.text for c in o.outputs] for o in outs]

    return sample_fn


def load_problems(jsonl: str, limit: int) -> list[dict]:
    rows = [json.loads(l) for l in Path(jsonl).read_text().splitlines() if l.strip()]
    return rows[:limit] if limit else rows


def run(model, jsonl, label, limit=100, n=8, out="outputs/traces.parquet",
        temperature=0.6, top_p=0.95, max_tokens=4096, max_model_len=4096, gpu_mem=0.85,
        append_instruction=True):
    problems = load_problems(jsonl, limit)
    sample_fn = _vllm_sample_fn(model, gpu_mem, max_model_len, max_tokens, temperature, top_p,
                                append_instruction=append_instruction)
    records = build_trace_records(problems, sample_fn, label, n=n)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(out, index=False)
    n_traces = len(records) or 1
    print("TRACES_DUMPED", json.dumps({
        "model": label, "problems": len(problems), "n": n,
        "traces": len(records), "answer_correct": sum(r["answer_correct"] for r in records),
        # the load-bearing number for the prompt-format result (see build_trace_records)
        "parse_failed": sum(r["parse_failed"] for r in records),
        "parse_failure_rate": round(sum(r["parse_failed"] for r in records) / n_traces, 4),
        "out": out,
    }))
    return out


def main():
    ap = argparse.ArgumentParser(description="Dump per-completion solution traces for G2 judge validation.")
    ap.add_argument("--model", required=True, help="HF id or local checkpoint dir")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--no-instruction", action="store_true",
                    help="render p['problem'] as-is; do NOT append the \\boxed{} instruction. "
                         "Required when the JSONL already carries its own prompt wrapper (abel, or "
                         "a pre-baked boxed instruction) -- appending to both arms of a "
                         "prompt-format comparison erases the effect being measured.")
    a = ap.parse_args()
    run(a.model, a.jsonl, a.label, a.limit, a.n, out=a.out,
        temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens,
        append_instruction=not a.no_instruction)


if __name__ == "__main__":
    main()
