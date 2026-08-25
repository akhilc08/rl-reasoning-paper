"""Fetch the pinned IMO-AnswerBench CSV and convert it to eval JSONL."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen


REVISION = "96fa6c4cc3a9bb7450ee7b6773b659d3a030dace"
SOURCE = "google-deepmind/superhuman/imobench/answerbench_v2.csv"
URL = f"https://raw.githubusercontent.com/google-deepmind/superhuman/{REVISION}/imobench/answerbench_v2.csv"
REQUIRED_COLUMNS = ("Problem ID", "Problem", "Short Answer")


def records_from_csv(csv_text: str) -> list[dict[str, str]]:
    rows = csv.DictReader(io.StringIO(csv_text))
    if not rows.fieldnames or any(column not in rows.fieldnames for column in REQUIRED_COLUMNS):
        raise ValueError(f"missing required columns: {REQUIRED_COLUMNS}")

    records = []
    for number, row in enumerate(rows, start=2):
        values = {column: (row[column] or "").strip() for column in REQUIRED_COLUMNS}
        for column, value in values.items():
            if not value:
                raise ValueError(f"row {number} has blank {column}")
        records.append({"id": values["Problem ID"], "problem": values["Problem"],
                        "answer": values["Short Answer"]})
    return records


def _download(url: str) -> bytes:
    with urlopen(url) as response:  # nosec B310 -- URL is a pinned module constant
        return response.read()


def fetch(out: str | Path, revision_path: str | Path, download=_download) -> dict[str, object]:
    """Write eval JSONL and merge its reproducibility record into REVISIONS.json."""
    records = records_from_csv(download(URL).decode("utf-8"))
    out = Path(out)
    revision_path = Path(revision_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(record) + "\n" for record in records)
    out.write_text(content)

    revisions = json.loads(revision_path.read_text()) if revision_path.exists() else {}
    metadata = {
        "source": SOURCE,
        "revision": REVISION,
        "n": len(records),
        "sha256_16": hashlib.sha256(content.encode()).hexdigest()[:16],
    }
    revisions["imo_answerbench"] = metadata
    revision_path.parent.mkdir(parents=True, exist_ok=True)
    revision_path.write_text(json.dumps(revisions, indent=2) + "\n")
    return metadata


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fetch IMO-AnswerBench as {id, problem, answer} JSONL.")
    ap.add_argument("--out", default="data/raw/imo_answerbench.jsonl")
    ap.add_argument("--revisions", default="data/raw/REVISIONS.json")
    args = ap.parse_args(argv)
    print(json.dumps(fetch(args.out, args.revisions)))


if __name__ == "__main__":
    main()
