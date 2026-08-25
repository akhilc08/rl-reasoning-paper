"""Fetch the locked eval sets (ADR-0012): MATH500, GSM8K, AIME.

Writes JSONL to data/raw/<name>.jsonl with fields {id, problem, answer}, and
records provenance (source repo/config/split, row count, content hash) to
data/raw/REVISIONS.json so a downloaded eval set is reproducible/auditable.

Findings baked in (2026-06-04):
- GSM8K needs a config name ("main"); a bare load_dataset(split=...) errors.
- GSM8K's `answer` field is a full worked solution ending in "#### <final>";
  we keep only the final answer so gold is the actual target, not the rationale.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
from datasets import load_dataset

# name -> (repo, config, split, problem_col, answer_col, revision)
# revision = pinned HF commit SHA (audit T4.2): a community re-upload can't silently swap the
# eval data; the content hash in REVISIONS.json then verifies what was actually pulled. Bump
# deliberately. Pinned 2026-06-18.
SPECS = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem", "answer",
                "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "gsm8k":   ("openai/gsm8k", "main", "test", "question", "answer",
                "740312add88f781978c0658806c59bc2815b9866"),
    "aime":    ("Maxwell-Jia/AIME_2024", None, "train", "Problem", "Answer",
                "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792"),
}


def _clean_answer(name: str, raw: str) -> str:
    """Normalize the gold answer per dataset."""
    raw = str(raw)
    if name == "gsm8k" and "####" in raw:
        # GSM8K gold = rationale + "#### <final>"; keep the final answer only.
        return raw.split("####")[-1].strip()
    return raw.strip()


def download(out_dir: str = "data/raw") -> dict[str, int]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    revs: dict[str, dict] = {}
    for name, (repo, config, split, qcol, acol, revision) in SPECS.items():
        ds = (load_dataset(repo, config, split=split, revision=revision) if config
              else load_dataset(repo, split=split, revision=revision))
        rows = [
            {
                "id": f"{name}-{i}",
                "problem": str(r[qcol]),
                "answer": _clean_answer(name, r[acol]),
            }
            for i, r in enumerate(ds)
        ]
        path = out / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        counts[name] = len(rows)
        revs[name] = {
            "repo": repo,
            "config": config,
            "split": split,
            "revision": revision,
            "n": len(rows),
            "sha256_16": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        }
    (out / "REVISIONS.json").write_text(json.dumps(revs, indent=2))
    return counts


if __name__ == "__main__":
    print(download())
