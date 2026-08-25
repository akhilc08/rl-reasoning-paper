"""Reading released surfaces, with the metadata the parquet files do not carry.

`passk.analysis.surface` is the low-level reader and stays that way: it takes a path. This
module is the *release* reader. It takes a surface NAME, looks the name up in the manifest,
attaches `benchmark` / `prompt_format` / `role` / `seed` / `step` as real columns, and
validates the file against what the manifest says it should be. Downstream code therefore
never parses a filename to learn which prompt format it is looking at.

Schema of a surface parquet (identical across all released files):

    problem_id   string   benchmark-local identifier, e.g. `test/algebra/1234.json`
    model        string   free-text run label; NOT a reliable format or arm key
    temperature  double   sampling temperature
    top_p        double   1.0 throughout the release
    min_p        double   0.0 throughout the release
    n            int64    completions drawn for this (problem, temperature)
    c            int64    completions the strict scorer marked correct, 0 <= c <= n
    pass@1 ...   double   denormalized unbiased estimates; derivable from (n, c)

`(problem_id, temperature) -> (n, c)` is the whole artifact. The `pass@k` columns are a
convenience and are verified to agree with a recomputation from `(n, c)` to 5e-13.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from passk.analysis.surface import counts_by_temperature
from passk.release.manifest import SURFACES, Surface

#: Columns every released surface carries, in order.
CORE_COLUMNS = ("problem_id", "model", "temperature", "top_p", "min_p", "n", "c")

#: Columns the loader adds from the manifest.
ANNOTATION_COLUMNS = ("benchmark", "arm", "role", "seed", "step", "prompt_format")


class SurfaceNotFound(FileNotFoundError):
    """A manifest surface is absent from the local directory."""


def resolve_dir(directory: str | Path | None) -> Path:
    """Directory holding the surface parquets, from an argument or `$PASSK_SURFACE_DIR`."""
    if directory is not None:
        return Path(directory).expanduser()
    import os

    env = os.environ.get("PASSK_SURFACE_DIR")
    if not env:
        raise ValueError(
            "no surface directory given; pass --dir or set PASSK_SURFACE_DIR "
            "(see docs/artifact/release-spec.md for where to obtain the surfaces)"
        )
    return Path(env).expanduser()


def missing_surfaces(directory: str | Path, names=None) -> list[str]:
    """Manifest surfaces that are not present on disk."""
    directory = Path(directory)
    names = list(names) if names is not None else list(SURFACES)
    return [n for n in names if not (directory / SURFACES[n].filename).exists()]


def load_surface(name: str, directory: str | Path | None = None, *,
                 annotate: bool = True, validate: bool = True) -> pd.DataFrame:
    """Read one released surface by manifest name.

    With `annotate`, the manifest's `benchmark` / `arm` / `role` / `seed` / `step` /
    `prompt_format` are added as columns -- this is the only way to recover the prompt format
    for nine of the surfaces. With `validate`, the file's shape is checked against the
    manifest and a mismatch raises rather than propagating into a table.
    """
    if name not in SURFACES:
        raise KeyError(f"unknown surface {name!r}; known: {sorted(SURFACES)}")
    surf = SURFACES[name]
    path = Path(resolve_dir(directory)) / surf.filename
    if not path.exists():
        raise SurfaceNotFound(
            f"{surf.filename} not found in {path.parent}. "
            f"Its source is {surf.source_uri}; see docs/artifact/release-spec.md."
        )
    df = pd.read_parquet(path)
    if validate:
        _validate(df, surf)
    if annotate:
        df = df.assign(benchmark=surf.benchmark, arm=surf.arm, role=surf.role,
                       seed=surf.seed, step=surf.step, prompt_format=surf.prompt_format)
    return df


def _validate(df: pd.DataFrame, surf: Surface) -> None:
    missing = [c for c in CORE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{surf.name}: missing core columns {missing}")
    if len(df) != surf.rows:
        raise ValueError(f"{surf.name}: manifest says {surf.rows} rows, file has {len(df)}")
    got_n = sorted(df["n"].unique())
    if got_n != [surf.n]:
        raise ValueError(f"{surf.name}: manifest says n={surf.n}, file has n in {got_n}")
    got_t = tuple(sorted(round(float(t), 6) for t in df["temperature"].unique()))
    if got_t != surf.temperatures:
        raise ValueError(
            f"{surf.name}: manifest says temperatures {surf.temperatures}, file has {got_t}")
    if df["problem_id"].nunique() != surf.n_problems:
        raise ValueError(f"{surf.name}: manifest says {surf.n_problems} problems, "
                         f"file has {df['problem_id'].nunique()}")
    bad = df[(df["c"] < 0) | (df["c"] > df["n"])]
    if len(bad):
        raise ValueError(f"{surf.name}: {len(bad)} rows violate 0 <= c <= n")


def load_counts_for(name: str, directory: str | Path | None = None, temps=None) -> pd.DataFrame:
    """`problem_id x temperature` matrix of raw counts `c` for a manifest surface.

    Rows are sorted by `problem_id`, which is what makes two surfaces of the same benchmark
    row-aligned and every downstream comparison paired.
    """
    surf = SURFACES[name]
    df = load_surface(name, directory, annotate=False)
    return counts_by_temperature(df, temps=temps if temps is not None else surf.temperatures)
