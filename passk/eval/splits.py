# passk/eval/splits.py
"""Calibration vs locked-eval split (ADR-0004 revision #1).

Decoding settings (the per-model best temperature) are chosen on the CALIBRATION split;
all reported claims are made on the LOCKED EVAL split. The two are disjoint, so "best
temperature" can never be picked using the same data it is later judged on -- this is
the anti-circularity guarantee. Deterministic + seeded + hashed for provenance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def split_ids(ids, calib_frac: float = 0.2, seed: int = 0):
    """Deterministically partition ids into (calibration, eval), disjoint.

    Returns (calibration_ids, eval_ids), each a sorted list.
    """
    if not 0.0 < calib_frac < 1.0:
        raise ValueError("calib_frac must be in (0, 1)")
    ids = sorted(set(ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_calib = max(1, round(len(ids) * calib_frac))
    calib_idx = set(int(i) for i in perm[:n_calib])
    calibration = sorted(ids[i] for i in calib_idx)
    eval_ids = sorted(ids[i] for i in range(len(ids)) if i not in calib_idx)
    return calibration, eval_ids


def tag_split(df, calibration_ids, eval_ids):
    """Return a copy of a surface DataFrame with a 'split' column by problem_id
    membership. Rows in neither set get split=None (and should be excluded downstream).
    """
    cal, ev = set(calibration_ids), set(eval_ids)

    def which(pid):
        if pid in cal:
            return "calibration"
        if pid in ev:
            return "eval"
        return None

    import pandas as pd
    out = df.copy()
    out["split"] = pd.Series(
        [which(pid) for pid in out["problem_id"]], index=out.index, dtype=object
    )
    return out


def write_splits(name, calibration_ids, eval_ids, out_dir="data/splits"):
    """Persist the split + a provenance hash to data/splits/<name>.json. Returns path."""
    payload = {"name": name, "calibration": list(calibration_ids), "eval": list(eval_ids)}
    blob = json.dumps(payload, sort_keys=True).encode()
    payload["sha256"] = hashlib.sha256(blob).hexdigest()[:16]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2))
    return str(path)
