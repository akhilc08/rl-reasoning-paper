"""Release artifact: the sampling surfaces, their manifest, and the paper-table reproduction.

The paper's contribution under a Datasets & Benchmarks framing is the measured grid of
per-problem `(n, c)` surfaces, not the prose. This package is the machinery that makes that
grid usable by a stranger:

    manifest.py  what exists, what it is, and its checksum
    loader.py    read a surface, with the format/benchmark metadata the parquet itself lacks
    tables.py    recompute every numbered table in paper/ from raw (n, c)
    report.py    render a recomputation next to the published values and diff them

The CLI is `scripts/reproduce.py`. Nothing here talks to S3 or the network; point it at a
local directory of surface parquets.
"""
from passk.release.loader import (
    SurfaceNotFound,
    load_counts_for,
    load_surface,
    missing_surfaces,
    resolve_dir,
)
from passk.release.manifest import SURFACES, Surface, released, verify_checksums

__all__ = [
    "SURFACES",
    "Surface",
    "SurfaceNotFound",
    "load_counts_for",
    "load_surface",
    "missing_surfaces",
    "released",
    "resolve_dir",
    "verify_checksums",
]
