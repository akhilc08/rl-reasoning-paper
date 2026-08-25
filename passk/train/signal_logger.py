"""Canonical per-step / per-problem signal schema (ADR-0011 revision).
The durable Parquet substrate; all metrics are re-derived from these rows."""
from __future__ import annotations
import pandas as pd

REQUIRED_COLUMNS = [
    "step",            # training step
    "problem_id",      # links to eval/data id
    "seed",
    "condition",       # e.g. "tracer", later C0..C4
    "token_entropy",   # mean per-token policy entropy on rollouts
    "kl_from_base",    # KL(policy || base) for this step/problem
    "reward_mean",     # mean reward of rollouts
    "solve_rate",      # fraction of rollouts correct
]

def validate_records(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"signal records missing required columns: {missing}")

def write_parquet(df: pd.DataFrame, path: str) -> None:
    validate_records(df)
    df.to_parquet(path, index=False)
