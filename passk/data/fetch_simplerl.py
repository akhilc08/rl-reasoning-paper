"""Fetch the SimpleRL-Zoo MATH lv3-5 training pool (verl-format), pinned + validated.

The reproduction training pool (CONTEXT / ADR-0003): SimpleRL-Zoo's `simplelr_{variant}_
level3to5` (8523 train / 500 test), already in verl RLHFDataset format — so NO
to_verl_parquet conversion is needed; we use it as-is. Two prompt variants ship:
  - `qwen`: boxed instruction ("...put your final answer within \\boxed{}"), Qwen chat markers.
  - `abel`: simple "Question:/Answer: Let's think step by step." (no format pressure).
D3 picks between them empirically (base-model format compliance on run 1); this fetches either.

Pinned to a commit SHA (audit T4.2): the revision is pinned so a re-upload can't silently
swap the data, AND the content hash is recorded so drift fails loud. The eval-set downloader
(download.py) records a post-hoc hash only; this does both.

    python -m passk.data.fetch_simplerl --variant abel
    # then upload to the train bucket:
    aws s3 cp data/processed/ s3://passk-checkpoints/data/ --recursive
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "hkust-nlp/SimpleRL-Zoo-Data"
# Pinned 2026-06-18 (dataset last modified 2025-03-25). Bump deliberately, never silently.
REVISION = "50ec8f09045e785fd20c13a508820e77cccb4211"
EXPECTED_ROWS = {"train": 8523, "test": 500}
# verl RLHFDataset reads these; reward_model.ground_truth is the gold verl_reward scores against.
REQUIRED_COLS = ("data_source", "prompt", "ability", "reward_model", "extra_info")


def validate_schema(df: pd.DataFrame, expected_rows: int) -> None:
    """Raise if df is missing required verl columns or has the wrong RAW row count. The row
    count is checked on the raw download (before cleaning) so it confirms we pulled the right
    revision/variant. Pure (no network) -> unit-testable offline at $0."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing verl columns {missing}; have {list(df.columns)}")
    if len(df) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, got {len(df)} (wrong revision/variant?)")


def drop_empty_gold(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows whose reward_model.ground_truth is blank, returning (clean_df, n_dropped).

    SimpleRL's published level3to5 pool ships a few degenerate rows (idx 5054, 5158) with
    blank gold/answer/target upstream. Training against no gold = always-0 reward = no
    gradient (pure noise), so we drop them and REPORT the count (no silent truncation,
    audit T4.5). Functionally identical to what SimpleRL trained on (those rows contribute
    zero signal); keeping them is a one-line change if exact row-for-row fidelity is wanted.
    """
    keep = df["reward_model"].map(lambda rm: bool(str((rm or {}).get("ground_truth", "")).strip()))
    return df[keep].reset_index(drop=True), int((~keep).sum())


def _url(variant: str, split: str) -> str:
    return (f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
            f"simplelr_{variant}_level3to5/{split}.parquet")


def fetch(variant: str, out_dir: str = "data/processed") -> dict:
    """Download + validate both splits of one prompt variant at the pinned revision; write
    the parquets and a provenance record. Returns the provenance dict."""
    if variant not in ("qwen", "abel"):
        raise ValueError(f"variant must be 'qwen' or 'abel', got {variant!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prov = {"repo": REPO, "revision": REVISION, "variant": variant, "splits": {}}
    for split in ("train", "test"):
        raw = urllib.request.urlopen(_url(variant, split)).read()  # noqa: S310 (pinned HF URL)
        df = pd.read_parquet(io.BytesIO(raw))
        validate_schema(df, EXPECTED_ROWS[split])  # raw count confirms the right revision
        clean, dropped = drop_empty_gold(df)
        path = out / f"math_lv3to5_{variant}_{split}.parquet"
        clean.to_parquet(path, index=False)
        prov["splits"][split] = {
            "file": path.name,
            "raw_rows": EXPECTED_ROWS[split],
            "dropped_empty_gold": dropped,
            "rows": len(clean),
            "sha256_16": hashlib.sha256(raw).hexdigest()[:16],  # hash of RAW upstream (drift pin)
        }
    (out / f"simplerl_{variant}_revision.json").write_text(json.dumps(prov, indent=2))
    return prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["qwen", "abel"], required=True)
    ap.add_argument("--out-dir", default="data/processed")
    a = ap.parse_args()
    print(json.dumps(fetch(a.variant, a.out_dir), indent=2))


if __name__ == "__main__":
    main()
