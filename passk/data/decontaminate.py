"""Decontamination: detect eval problems that leaked into the training pool (audit T4.3).

Why this is not optional here: the training pool (SimpleRL `simplelr_*_level3to5`, MATH train
lv3-5) and the in-distribution eval (MATH-500) are drawn from the SAME MATH dataset. SimpleRL
*claims* to have removed MATH-500 from the pool — we VERIFY it rather than trust it, and we run
the same check for GSM8K/AIME. If base "coverage" at large k were partly memorized leaked
problems, the whole crossover interpretation shifts, so a reviewer will ask for this table.

Method (standard n-gram-overlap decontamination, cf. GPT-3/Llama): an eval problem is flagged
if its normalized text exactly matches a training problem, OR if a high fraction of its word
n-grams already appear anywhere in the training corpus (containment). Reports the hit rate per
eval set and the flagged ids, so contaminated items can be dropped or results shown with/without.

    python -m passk.data.decontaminate --eval data/raw/math500.jsonl \
        --train data/processed/math_lv3to5_qwen_train.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def normalize(text: str) -> str:
    """Lowercase + collapse all whitespace. Keeps LaTeX tokens ($ , \\frac, ...) intact so math
    problems still compare meaningfully; only formatting noise is removed."""
    return " ".join(str(text).lower().split())


def word_ngrams(text: str, n: int) -> set[str]:
    """Set of word n-grams of normalized `text`. If the text has fewer than n words, the whole
    text is returned as a single gram so short problems still compare (no empty n-gram set)."""
    words = normalize(text).split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def build_corpus_ngrams(problems: list[dict], n: int, key: str = "problem") -> set[str]:
    """Union of word n-grams over every training problem (the corpus to test eval items against)."""
    corpus: set[str] = set()
    for p in problems:
        corpus |= word_ngrams(p[key], n)
    return corpus


def containment(text: str, corpus_ngrams: set[str], n: int) -> float:
    """Fraction of `text`'s word n-grams that appear anywhere in the training corpus. 1.0 means
    every n-gram of the eval problem is present in training (near-certain leak); 0.0 means none."""
    grams = word_ngrams(text, n)
    if not grams:
        return 0.0
    return len(grams & corpus_ngrams) / len(grams)


def find_contaminated(eval_problems: list[dict], train_problems: list[dict],
                      n: int = 8, threshold: float = 0.8, key: str = "problem") -> list[dict]:
    """Flag eval problems that exactly match a training problem OR whose n-gram containment in
    the training corpus is >= threshold. Returns one record per flagged eval problem."""
    corpus = build_corpus_ngrams(train_problems, n, key)
    train_exact = {normalize(p[key]) for p in train_problems}
    flagged = []
    for ep in eval_problems:
        text = ep[key]
        exact = normalize(text) in train_exact
        cont = containment(text, corpus, n)
        if exact or cont >= threshold:
            flagged.append({"id": ep.get("id"), "exact": exact, "containment": round(cont, 3)})
    return flagged


def report(eval_problems: list[dict], train_problems: list[dict],
           n: int = 8, threshold: float = 0.8, key: str = "problem") -> dict:
    flagged = find_contaminated(eval_problems, train_problems, n, threshold, key)
    n_eval = len(eval_problems)
    return {
        "n_eval": n_eval,
        "n_train": len(train_problems),
        "n_flagged": len(flagged),
        "rate": (len(flagged) / n_eval) if n_eval else 0.0,
        "ngram_n": n,
        "threshold": threshold,
        "flagged": flagged,
    }


def _load_eval(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _load_train(path: str, key: str) -> list[dict]:
    import pandas as pd
    df = pd.read_parquet(path)
    # SimpleRL train parquet carries the raw text under 'question'; map it to `key`.
    col = key if key in df.columns else ("question" if "question" in df.columns else None)
    if col is None:
        raise ValueError(f"no '{key}' or 'question' column in {path}; have {list(df.columns)}")
    return [{key: q} for q in df[col].tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="eval JSONL with {id, problem, answer}")
    ap.add_argument("--train", required=True, help="training parquet (problem text in 'question')")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args()
    rep = report(_load_eval(a.eval), _load_train(a.train, "problem"), a.n, a.threshold)
    # don't dump every flagged record to stdout if huge; summary + first few
    summary = {k: v for k, v in rep.items() if k != "flagged"}
    print("DECONTAM_SUMMARY", json.dumps(summary))
    if rep["flagged"]:
        print("first flagged:", json.dumps(rep["flagged"][:10], indent=2))


if __name__ == "__main__":
    main()
