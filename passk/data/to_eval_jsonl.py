"""Convert a verl test parquet (the held-out split we trained against) into the eval JSONL
{id, problem, answer} that passk.eval.grid_cli consumes.

CRITICAL for a fair pass@k comparison: `problem` is the EXACT prompt content the model was
trained on (the parquet's prompt[0]["content"], i.e. SimpleRL's abel "Question:\n...\nAnswer:\n
Let's think step by step.\n"). The eval must render this with the chat template and NO extra
instruction (grid_cli --no-instruction), so the eval prompt is byte-identical to training. Using
grid_cli's default instruction instead would prompt the model in a format it never saw and
understate the RL model's pass@k — a prompt-vs-capability confound (design audit D3).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parquet_to_records(path: str) -> list[dict]:
    df = pd.read_parquet(path)
    records = []
    for _, row in df.iterrows():
        prompt = row["prompt"]
        content = prompt[0]["content"] if hasattr(prompt, "__getitem__") else prompt
        records.append({
            "id": str(row["unique_id"]),
            "problem": content,
            "answer": str(row["reward_model"]["ground_truth"]),
        })
    return records


def main(argv=None):
    ap = argparse.ArgumentParser(description="verl test parquet -> eval JSONL {id, problem, answer}")
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    records = parquet_to_records(a.parquet)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"rows": len(records), "out": a.out}))


if __name__ == "__main__":
    main()
