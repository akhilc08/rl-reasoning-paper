"""Decoding-grid sweep: sample n completions/problem across a list of decoding settings
(axes: temperature, top_p, min_p), score strictly, and write the per-problem
per-setting pass@k SURFACE parquet. Generalizes run_eval.py to the temperature x top_p
x min_p grid the best-temperature selection (ADR-0004) and the ADR-0005 recoverability
test both consume.

The vLLM call is injected as `sample_fn` so the surface-building logic is fully
unit-testable offline. The real vLLM sampler is built on the GPU image (env/modal_eval).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from passk.eval.estimator import pass_at_k_curve
from passk.eval.verify import is_correct

# run_grid treats each p["problem"] as the FINAL prompt (already chat-templated by the
# caller, e.g. run_eval.build_prompts) -- it does not wrap prompts, so there is no
# INSTRUCTION constant here (that lives with the prompt builder). (n, c) is the canonical
# re-derivable substrate (ADR-0011); the pass@k columns are denormalized convenience.
SURFACE_COLUMNS = ["problem_id", "model", "temperature", "top_p", "min_p", "n", "c"]


def default_settings():
    """Phase-1 smoke default: temperature-only sweep, single top_p/min_p.
    The full top_p/min_p grid is supported by passing richer `settings` to run_grid.
    """
    return [{"temperature": t, "top_p": 1.0, "min_p": 0.0} for t in (0.6, 0.8, 1.0, 1.2)]


def run_grid(model_label, problems, sample_fn, settings=None, n=32,
             ks=(1, 2, 4, 8, 16, 32), out=None):
    """Sweep decoding settings and build the surface DataFrame.

    problems: list of {id, problem, answer}.
    sample_fn(prompts: list[str], setting: dict, n: int) -> list[list[str]]:
        returns, per prompt, a list of n completion strings (outer len == len(problems)).
    settings: list of {temperature, top_p, min_p}; defaults to default_settings().
    Writes parquet if `out` is given. Returns the surface DataFrame.
    """
    settings = settings or default_settings()
    ks = list(ks)
    prompts = [p["problem"] for p in problems]
    rows = []
    for setting in settings:
        comps_per_problem = sample_fn(prompts, setting, n)
        for p, comps in zip(problems, comps_per_problem):
            c = sum(is_correct(t, p["answer"]) for t in comps)
            curve = pass_at_k_curve(n=n, c=c, ks=[k for k in ks if k <= n])
            rows.append({
                "problem_id": p["id"], "model": model_label,
                "temperature": setting["temperature"], "top_p": setting["top_p"],
                "min_p": setting["min_p"], "n": n, "c": c,
                **{f"pass@{k}": v for k, v in curve.items()},
            })
    df = pd.DataFrame(rows)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
    return df
