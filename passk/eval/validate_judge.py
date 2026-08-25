# passk/eval/validate_judge.py
"""Judge-validation sub-study -- the Phase-1 checkpoint tooling for gate G2
(ADR-0004 revision #3 / ADR-0012). Stratified-sample traces across model x dataset x
correctness x k, emit them for hand-labeling, then score the judge's sensitivity /
specificity vs the hand labels plus inter-judge agreement. Gate: sens & spec >= 0.85;
else fall back to Cover@tau / raw pass@k (MPP-0, ADR-0007).

Phase 1 ships the tooling + fixture tests; the live stratified traces, the actual
hand-labeling, and the real G2 number are produced later against a collapsed checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

G2_THRESHOLD = 0.85


def stratified_sample(df: pd.DataFrame, strata_cols, n_per_stratum: int, seed: int = 0):
    """Sample up to n_per_stratum rows from each stratum (combination of strata_cols)."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, sub in df.groupby(list(strata_cols)):
        take = min(n_per_stratum, len(sub))
        idx = rng.choice(len(sub), size=take, replace=False)
        parts.append(sub.iloc[idx])
    return pd.concat(parts).reset_index(drop=True)


def emit_label_tasks(sample_df, path, fields=("problem_id", "problem", "gold", "trace")):
    """Write a JSONL of traces for a human to hand-label (add 'label': true/false)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for _, r in sample_df.iterrows():
            f.write(json.dumps({k: r[k] for k in fields}) + "\n")
    return path


def load_labels(path):
    """Read a hand-labels JSONL (each line has problem_id + label) into a DataFrame."""
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    return pd.DataFrame(json.loads(l) for l in lines)


def judge_metrics(labels, judge_calls):
    """labels: list[bool] (human gold). judge_calls: list[Verdict] (aligned).
    Returns sensitivity, specificity, vote_agreement, and n.

    `vote_agreement` is the mean fraction of each verdict's n=3 votes that agree with
    that verdict's majority -- i.e. ADR-0004's "inter-judge agreement (n=3 votes)"
    measured across the 3 independent judge passes (vote consistency), NOT agreement
    between two distinct judges. Named explicitly to avoid that ambiguity.
    """
    if len(labels) != len(judge_calls):
        raise ValueError("labels and judge_calls must align")
    tp = fp = tn = fn = 0
    agree = 0.0
    for human, v in zip(labels, judge_calls):
        pred = v.reasoning_correct
        if human and pred:
            tp += 1
        elif human and not pred:
            fn += 1
        elif (not human) and pred:
            fp += 1
        else:
            tn += 1
        agree += sum(b == pred for b in v.votes) / len(v.votes)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {"sensitivity": sens, "specificity": spec,
            "vote_agreement": agree / len(labels), "n": len(labels)}


def g2_verdict(metrics, threshold: float = G2_THRESHOLD) -> bool:
    """G2 passes iff sensitivity AND specificity >= threshold."""
    return bool(metrics["sensitivity"] >= threshold and metrics["specificity"] >= threshold)
