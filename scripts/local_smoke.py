"""Local CPU wiring smoke for the Phase-1 measurement harness (NOT production).

Production sampling is vLLM on GPU (env/modal_eval.py::grid_evaluate). vLLM is CUDA-only,
so this exercises the SAME harness end-to-end -- passk.eval.grid.run_grid -> strict
math-verify scorer -> surface Parquet -- with a small HF-transformers CPU sampler, to
prove the wiring without GPU/Modal. Uses Qwen2.5-0.5B-Instruct (fits ~4GB) at throwaway
scale. The production-scale eval (real base model, n=256, full grid) runs on AWS.

    uv run python scripts/local_smoke.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# run_grid is infra-agnostic (no vLLM import); it drives the real strict scorer.
from passk.eval.grid import run_grid

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
SETTINGS = [
    {"temperature": 0.8, "top_p": 1.0, "min_p": 0.0},
    {"temperature": 1.0, "top_p": 1.0, "min_p": 0.0},
]


def load_problems(jsonl: str, limit: int) -> list[dict]:
    # Inlined (run_eval.load_problems can't be imported here: run_eval imports vLLM at
    # module top, which is not installed in the local CPU env).
    rows = [json.loads(l) for l in Path(jsonl).read_text().splitlines() if l.strip()]
    return rows[:limit]


def build_prompts(tok, problems: list[dict]) -> list[str]:
    out = []
    for p in problems:
        content = f"{p['problem']} {INSTRUCTION}"
        out.append(tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True))
    return out


def make_sample_fn(model, tok, max_new_tokens=256):
    def sample_fn(prompts, setting, n):
        out = []
        for pr in prompts:
            inputs = tok(pr, return_tensors="pt")
            kw = dict(do_sample=True, temperature=setting["temperature"],
                      top_p=setting["top_p"], num_return_sequences=n,
                      max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
            if setting.get("min_p", 0.0):
                kw["min_p"] = setting["min_p"]
            with torch.no_grad():
                gen = model.generate(**inputs, **kw)
            plen = inputs["input_ids"].shape[1]
            out.append([tok.decode(g[plen:], skip_special_tokens=True) for g in gen])
        return out
    return sample_fn


def main():
    set_seed(0)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)  # default float32 on CPU
    model.eval()
    load_s = time.time() - t0

    problems = load_problems("data/raw/math500.jsonl", limit=3)
    grid_problems = [{"id": p["id"], "problem": tp, "answer": p["answer"]}
                     for p, tp in zip(problems, build_prompts(tok, problems))]

    out = "outputs/phase1_smoke/surface_local.parquet"
    t1 = time.time()
    df = run_grid("local-0.5b", grid_problems, make_sample_fn(model, tok),
                  settings=SETTINGS, n=4, ks=(1, 2, 4), out=out)
    gen_s = time.time() - t1

    summary = {
        "model": MODEL, "device": "cpu", "dtype": "float32",
        "problems": len(problems), "n": 4, "settings": len(SETTINGS),
        "rows": len(df), "surface_columns": list(df.columns),
        "load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
        "mean_pass@1_by_temp": {
            float(k): round(float(v), 4)
            for k, v in df.groupby("temperature")["pass@1"].mean().items()},
        "out": out,
    }
    print("GRID_SMOKE_SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
