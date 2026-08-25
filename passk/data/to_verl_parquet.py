"""Convert our JSONL {id, problem, answer} eval sets into verl's training parquet.

verl's RLHFDataset expects these columns (verl 0.8.x):
  - data_source : str   selects verl's built-in reward scorer (e.g. "openai/gsm8k")
                        OR pairs with a custom_reward_function for a custom source.
  - prompt      : list[{role, content}]  chat-style; RLHFDataset applies the chat template.
  - ability     : str   ("math")
  - reward_model: {style: "rule", ground_truth: <bare answer>}
  - extra_info  : {split, index, id, answer, question}  rides into non_tensor_batch so the
                  signal hook can map verl's uid back to our problem_id.

TRACER note: we train on GSM8K (integer answers -> reliable built-in scoring; avoids
LaTeX-equivalence edge cases confounding a wiring test). Real middle-band curation is later.

LIVE-PROBE caveat: Qwen2.5-Math-1.5B BASE may lack a chat_template; if RLHFDataset's
apply_chat_template fails on Modal, re-run with --raw-prompt to emit a plain-string prompt.

    python -m passk.data.to_verl_parquet \
        --train-jsonl data/raw/gsm8k.jsonl   --n-train 64 --data-source openai/gsm8k \
        --val-jsonl   data/raw/math500.jsonl --n-val 32 \
        --out-train outputs/tracer/tracer_train.parquet \
        --out-val   outputs/tracer/tracer_val.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# Qwen2.5-Math convention: ask for step-by-step reasoning ending in \boxed{}.
INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def read_jsonl(path: str, n: int | None = None) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
        if n and len(rows) >= n:
            break
    return rows


def to_row(ex: dict, idx: int, data_source: str, split: str, raw_prompt: bool) -> dict:
    content = f"{ex['problem']} {INSTRUCTION}"
    prompt = content if raw_prompt else [{"role": "user", "content": content}]
    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(ex["answer"])},
        "extra_info": {
            "split": split,
            "index": idx,
            "id": ex["id"],
            "answer": str(ex["answer"]),
            "question": ex["problem"],
        },
    }


def convert(train_jsonl, n_train, val_jsonl, n_val, data_source, out_train, out_val, raw_prompt=False):
    tr = [to_row(e, i, data_source, "train", raw_prompt)
          for i, e in enumerate(read_jsonl(train_jsonl, n_train))]
    va = [to_row(e, i, data_source, "test", raw_prompt)
          for i, e in enumerate(read_jsonl(val_jsonl, n_val))]
    for out, rows in ((out_train, tr), (out_val, va)):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(out, index=False)
    return {"train": len(tr), "val": len(va), "out_train": out_train, "out_val": out_val}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--data-source", default="openai/gsm8k")
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-val", required=True)
    ap.add_argument("--raw-prompt", action="store_true",
                    help="emit prompt as a plain string (base models lacking a chat template)")
    a = ap.parse_args()
    print(convert(a.train_jsonl, a.n_train, a.val_jsonl, a.n_val,
                  a.data_source, a.out_train, a.out_val, a.raw_prompt))


if __name__ == "__main__":
    main()
