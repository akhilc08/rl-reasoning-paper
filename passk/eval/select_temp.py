# passk/eval/select_temp.py
"""Pre-registered best decoding-setting selection (ADR-0004 revision #1).

The criterion is fixed BEFORE experiments: per model, choose the decoding setting that
MAXIMIZES a COVERAGE criterion on the CALIBRATION split. This module refuses to look at any
eval-split row -- selecting on the same data used for claims is the circularity the ADR
forbids. In the Phase-1 smoke the grid is temperature-only, so the chosen "setting" is
effectively the best temperature; the function generalizes to the full top_p/min_p grid.

Coverage, NOT pass@1 (audit T2.3, 2026-06-18): the paper's claim is about pass@k *coverage*,
so each model's temperature is picked to maximize its coverage (a large-k pass@k), giving each
model its best shot at coverage. Selecting the *reliability*-optimal temp (pass@1) to support a
coverage claim would systematically depress the base model's coverage edge -- handing the
temperature-artifact critic exactly the rebuttal the calibration design exists to kill.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

SETTING_COLS = ["temperature", "top_p", "min_p"]


def _coverage_criterion(df: pd.DataFrame) -> str:
    """The default selection column: the LARGEST-k `pass@<k>` present (coverage). Raises if
    none exists. For an n=256 surface, prefer passing an explicit mid-large k (e.g. pass@64)
    -- pass@256 is the noisiest point of the estimator (audit I1)."""
    cols = [c for c in df.columns if re.fullmatch(r"pass@\d+", c)]
    if not cols:
        raise ValueError("no pass@k column to select coverage on")
    return max(cols, key=lambda c: int(c.split("@")[1]))


def select_best_setting(calib_df: pd.DataFrame, criterion: str | None = None) -> dict:
    """calib_df: surface rows with problem_id, model, temperature, top_p, min_p, pass@<k>
    columns (and ideally a 'split' column == 'calibration'). `criterion` is the pass@k column
    to MAXIMIZE; default = the largest-k column present (coverage), NOT pass@1. Pre-register
    the exact criterion and pass it explicitly for the committed run. Returns
    {model: {setting...}} with native-float values (JSON-clean for write_selection).
    """
    if "split" in calib_df.columns:
        non_calib = set(calib_df["split"].dropna().unique()) - {"calibration"}
        if non_calib:
            raise ValueError(
                f"select_best_setting must only see the calibration split; "
                f"got split values {non_calib} (circularity guard)"
            )
    crit = criterion or _coverage_criterion(calib_df)
    if crit not in calib_df.columns:
        raise ValueError(f"criterion column {crit!r} not in surface")
    means = (calib_df.groupby(["model", *SETTING_COLS])[crit]
             .mean().reset_index())
    out = {}
    for model, sub in means.groupby("model"):
        best = sub.loc[sub[crit].idxmax()]
        out[model] = {c: float(best[c]) for c in SETTING_COLS}
    return out


def write_selection(best: dict, out_path: str, surface_path: str | None = None) -> str:
    """Persist the FROZEN {model: setting} selection + a provenance hash to JSON, with a
    pointer to the full surface Parquet so reviewers can confirm 'best' was not
    cherry-picked (ADR-0004 rev #1; mirrors splits.write_splits). Returns out_path.
    """
    payload = {"selection": best, "surface": surface_path}
    blob = json.dumps(payload, sort_keys=True).encode()
    payload["sha256"] = hashlib.sha256(blob).hexdigest()[:16]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=2))
    return out_path
