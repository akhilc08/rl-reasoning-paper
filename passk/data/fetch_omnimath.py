"""Fetch Omni-MATH and convert it to an eval JSONL of hard, unsaturated problems.

Why this benchmark exists: MATH-500 is SATURATED for this model. 88% of its problems are solved
abundantly by both the base and the RL model, only ~7% sit anywhere near the sampling detection
floor, and the entire large-k coverage difference rests on ~6 problems. No amount of extra sampling
fixes that -- the binding constraint is the number of problems that can move at all. Omni-MATH
difficulty bands 4-9 give ~2.9k problems in the at-risk regime (base pass@1 3-6%, coverage 28-50%),
roughly a 20x improvement in structural power. See `passk/analysis/power.py` and docs/STATUS.md.

Prompt format matters as much as difficulty (design audit D3, and the correction in STATUS.md):
`--prompt abel` reproduces the training format, `--prompt boxed` appends the explicit \\boxed{}
instruction, `--prompt bare` emits the raw problem. The base and RL models do NOT share a best
format, so build the arms you need and select per model on a calibration split.

    python -m passk.data.fetch_omnimath --out data/raw/omnimath_hard.jsonl \\
        --bands 4,5,6,7,8,9 --prompt abel --train-parquet data/processed/math_lv3to5_abel_train.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from passk.data.decontaminate import build_corpus_ngrams, containment, normalize

DATASET = "KbsdJames/Omni-MATH"
SPLIT = "test"
NGRAM = 13
CONTAINMENT_THRESHOLD = 0.5

ABEL = "Question:\n{problem}\nAnswer:\nLet's think step by step.\n"
BOXED_INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."

# Answers the strict boxed scorer cannot meaningfully grade: prose, multi-line, set-valued,
# or free-text conditions. Keeping only short closed-form answers is what makes math-verify's
# verdict trustworthy on this benchmark.
_PROSE = re.compile(r"\b(and|or|all|any|every|for|where|such that|proof|yes|no|infinitely)\b", re.I)
MAX_ANSWER_CHARS = 40


def is_clean_answer(answer: str) -> bool:
    """True iff the answer is a short, single-line, closed-form expression."""
    a = (answer or "").strip()
    if not a or len(a) > MAX_ANSWER_CHARS or "\n" in a:
        return False
    if a.startswith("\\text{"):
        return False
    return not _PROSE.search(a)


def render(problem: str, prompt: str) -> str:
    """Wrap a raw problem in the requested prompt format."""
    if prompt == "abel":
        return ABEL.format(problem=problem)
    if prompt == "boxed":
        return f"{problem}\n\n{BOXED_INSTRUCTION}"
    if prompt == "bare":
        return problem
    raise ValueError(f"unknown prompt format {prompt!r}; expected abel, boxed, or bare")


def build_records(rows, train_problems=None, bands=None, prompt="abel"):
    """Filter Omni-MATH rows to gradable, decontaminated, in-band problems and render prompts.

    rows: iterable of {problem, answer, difficulty, source}. Pure -- no network, no datasets
    import -- so the whole filter is unit-testable offline.

    Returns (records, stats) where records are {id, problem, answer} ready for grid_cli
    --no-instruction, and stats reports how many were dropped and why.
    """
    corpus = build_corpus_ngrams(train_problems, NGRAM) if train_problems else set()
    train_exact = {normalize(p["problem"]) for p in train_problems} if train_problems else set()

    records, dropped_answer, dropped_contam, dropped_band = [], 0, 0, 0
    for i, row in enumerate(rows):
        band = int(round(float(row["difficulty"])))
        if bands is not None and band not in bands:
            dropped_band += 1
            continue
        if not is_clean_answer(row["answer"]):
            dropped_answer += 1
            continue
        raw = row["problem"]
        if corpus and (normalize(raw) in train_exact
                       or containment(raw, corpus, NGRAM) >= CONTAINMENT_THRESHOLD):
            dropped_contam += 1
            continue
        records.append({"id": f"omni-d{band}-{i}", "problem": render(raw, prompt),
                        "answer": row["answer"].strip()})
    stats = {"kept": len(records), "dropped_answer": dropped_answer,
             "dropped_contaminated": dropped_contam, "dropped_out_of_band": dropped_band}
    return records, stats


def _load_rows():
    """Download the pinned split (GPU-free, but needs `datasets` and network)."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=SPLIT)
    return [{"problem": r["problem"], "answer": r["answer"], "difficulty": r["difficulty"],
             "source": r["source"]} for r in ds]


def _load_train(path):
    import pandas as pd

    df = pd.read_parquet(path)
    out = []
    for p in df["prompt"]:
        content = p[0]["content"] if hasattr(p, "__getitem__") else p
        out.append({"problem": content})
    return out


def fetch(out, revision_path, bands=None, prompt="abel", train_parquet=None, load_rows=_load_rows):
    """Write the eval JSONL and merge a provenance record into REVISIONS.json."""
    rows = load_rows()
    train = _load_train(train_parquet) if train_parquet else None
    records, stats = build_records(rows, train_problems=train, bands=bands, prompt=prompt)
    if not records:
        raise ValueError("no records survived filtering; check --bands and the answer filter")

    out, revision_path = Path(out), Path(revision_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r) + "\n" for r in records)
    out.write_text(content)

    revisions = json.loads(revision_path.read_text()) if revision_path.exists() else {}
    metadata = {"source": DATASET, "split": SPLIT, "n": len(records), "prompt": prompt,
                "bands": sorted(bands) if bands else "all",
                "decontaminated_against": str(train_parquet) if train_parquet else None,
                "sha256_16": hashlib.sha256(content.encode()).hexdigest()[:16], **stats}
    revisions[f"omnimath_{prompt}"] = metadata
    revision_path.parent.mkdir(parents=True, exist_ok=True)
    revision_path.write_text(json.dumps(revisions, indent=2) + "\n")
    return metadata


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fetch Omni-MATH as {id, problem, answer} JSONL.")
    ap.add_argument("--out", default="data/raw/omnimath_hard.jsonl")
    ap.add_argument("--revisions", default="data/raw/REVISIONS.json")
    ap.add_argument("--bands", default="4,5,6,7,8,9",
                    help="comma-separated difficulty bands to keep; empty = all")
    ap.add_argument("--prompt", default="abel", choices=("abel", "boxed", "bare"))
    ap.add_argument("--train-parquet", default=None,
                    help="verl train parquet to decontaminate against (strongly recommended)")
    a = ap.parse_args(argv)
    bands = {int(b) for b in a.bands.split(",") if b.strip()} or None
    print(json.dumps(fetch(a.out, a.revisions, bands=bands, prompt=a.prompt,
                           train_parquet=a.train_parquet)))


if __name__ == "__main__":
    main()
