#!/usr/bin/env python
"""Deterministically subsample a rendered eval JSONL, keeping every prompt-format arm aligned.

The trajectory eval (scripts/aws_trajectory_eval.sh) runs 46 checkpoints, so per-job cost is
what sets the wall clock. Omni-MATH bands 4-9 hold 2,924 problems; a stratified 800 keeps the
difficulty mix and cuts each job to a few hours. A trajectory needs many checkpoints, not deep
sampling per checkpoint.

Both format arms MUST keep the same problem ids or every base-vs-checkpoint comparison silently
stops being paired -- so the draw happens once, on ids, and is applied to every input file.

    python scripts/subsample_eval_set.py --n 800 \\
        --in data/raw/omnimath_hard_abel.jsonl --in data/raw/omnimath_hard_boxed.jsonl \\
        --suffix 800
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path


def band_of(problem_id: str) -> str:
    """Difficulty band from a fetch_omnimath id like 'omni-d7-1234'; '' if unbanded."""
    parts = problem_id.split("-")
    return parts[1] if len(parts) > 2 and parts[1].startswith("d") else ""


def choose_ids(ids: list[str], n: int, seed: int = 0) -> set[str]:
    """Proportional stratified draw over difficulty bands, deterministic in `seed`."""
    by_band: dict[str, list[str]] = collections.defaultdict(list)
    for pid in ids:
        by_band[band_of(pid)].append(pid)
    rng = random.Random(seed)
    keep: list[str] = []
    for band in sorted(by_band):
        pool = sorted(by_band[band])
        take = min(round(n * len(pool) / len(ids)), len(pool))
        keep += rng.sample(pool, take)
    return set(keep)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inputs", action="append", required=True,
                    help="rendered eval JSONL; repeat once per prompt-format arm")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="800", help="inserted before the format tag in the output name")
    a = ap.parse_args(argv)

    rows = {p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
            for p in a.inputs}
    id_lists = {p: [r["id"] for r in rs] for p, rs in rows.items()}
    first = next(iter(id_lists.values()))
    for p, ids in id_lists.items():
        if ids != first:
            raise SystemExit(f"{p} is not id-aligned with {a.inputs[0]}; comparisons would be unpaired")

    keep = choose_ids(first, a.n, seed=a.seed)
    for p, rs in rows.items():
        src = Path(p)
        # omnimath_hard_abel.jsonl -> omnimath_hard800_abel.jsonl
        stem = src.stem.replace("_hard_", f"_hard{a.suffix}_")
        out = src.with_name(f"{stem}{src.suffix}")
        content = "".join(json.dumps(r) + "\n" for r in rs if r["id"] in keep)
        out.write_text(content)
        print(json.dumps({"out": str(out), "n": content.count(chr(10)),
                          "sha256_16": hashlib.sha256(content.encode()).hexdigest()[:16]}))


if __name__ == "__main__":
    main()
