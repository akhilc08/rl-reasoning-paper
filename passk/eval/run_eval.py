"""Sample n completions/problem with vLLM, score with math-verify, compute the
pass@k curve, and write a per-problem Parquet.

This is the tracer-bullet end-to-end eval (ADR-0012). At tracer scale it also yields
the first REAL numbers the open thresholds need: sampling throughput (tokens/s), mean
output tokens/sample, and base-vs-RL pass@1 / pass@k. Runs on the EVAL image
(vLLM + math_verify, NO hydra) so the strict math_verify scorer is available.

    python -m passk.eval.run_eval --model Qwen/Qwen2.5-Math-1.5B --label base \
        --jsonl data/raw/math500.jsonl --limit 20 --n 32 --out outputs/tracer/eval_base.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams

from passk.eval.estimator import pass_at_k_curve
from passk.eval.verify import is_correct

# Same instruction used in training data so the model emits \boxed{} for the strict scorer.
INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def load_problems(jsonl: str, limit: int) -> list[dict]:
    rows = [json.loads(l) for l in Path(jsonl).read_text().splitlines() if l.strip()]
    return rows[:limit]


def build_prompts(llm: LLM, problems: list[dict], append_instruction: bool = True) -> list[str]:
    tok = llm.get_tokenizer()
    out = []
    for p in problems:
        content = f"{p['problem']} {INSTRUCTION}" if append_instruction else p["problem"]
        if getattr(tok, "chat_template", None):
            out.append(tok.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
        else:
            out.append(content)
    return out


def run(model, jsonl, label, limit=20, n=32, ks=(1, 2, 4, 8, 16, 32),
        out="outputs/tracer/eval.parquet", temperature=0.8, top_p=0.95,
        max_tokens=1024, max_model_len=4096, gpu_mem=0.85):
    problems = load_problems(jsonl, limit)
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=gpu_mem,
              max_model_len=max_model_len, seed=0, trust_remote_code=True)
    prompts = build_prompts(llm, problems)
    sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=0)

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    elapsed = time.time() - t0

    ks = [k for k in ks if k <= n]
    records, total_out_tokens = [], 0
    for p, o in zip(problems, outs):
        comps = [c.text for c in o.outputs]
        total_out_tokens += sum(len(c.token_ids) for c in o.outputs)
        c_correct = sum(is_correct(t, p["answer"]) for t in comps)
        curve = pass_at_k_curve(n=n, c=c_correct, ks=ks)
        records.append({"problem_id": p["id"], "model": label, "n": n, "c": c_correct,
                        **{f"pass@{k}": v for k, v in curve.items()}})
    df = pd.DataFrame(records)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    summary = {
        "model": label,
        "problems": len(problems),
        "n": n,
        "elapsed_s": round(elapsed, 1),
        "total_output_tokens": total_out_tokens,
        "tokens_per_s": round(total_out_tokens / elapsed, 1),
        "mean_output_tokens_per_sample": round(total_out_tokens / (len(problems) * n), 1),
        "mean_pass@1": round(df["pass@1"].mean(), 4),
        f"mean_pass@{max(ks)}": round(df[f"pass@{max(ks)}"].mean(), 4),
        "out": out,
    }
    print("EVAL_SUMMARY", json.dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local checkpoint dir")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--label", required=True, help="base | tracer (for the model column)")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    run(a.model, a.jsonl, a.label, a.limit, a.n, out=a.out,
        temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens)


if __name__ == "__main__":
    main()
