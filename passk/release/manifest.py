"""The canonical inventory of released sampling surfaces.

Every fact a consumer needs about a surface that the parquet does not carry itself lives here.
Two of those facts are load-bearing and are *not* recoverable from the file contents:

  * **prompt_format** -- nine of the twenty-one surfaces encode it only in the filename
    (`surface_grid_*` are `abel`, `surface_imo_*_full` are `bare`, despite `_full` sitting in
    the same filename slot as `_boxed`). The `model` column is an unreliable proxy: it says
    `base_boxed` in one file and a bare `grid_base` in another for a different format.
  * **benchmark** -- inferable from the `problem_id` namespace, but only by convention.

`docs/artifact/release-spec.md` specifies a normalized v1 layout that promotes both to real
columns. Until that layout is written, this manifest is the only machine-readable source, and
the loader in `loader.py` attaches these fields on read so downstream code never has to parse
a filename.

Checksums are of the files as they exist in `s3://<bucket>/eval/` as of 2026-08-13. They are
recorded so a consumer can prove the artifact they downloaded is the artifact the paper used;
`verify_checksums` is the check.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

#: Sampling temperatures in the standard four-point decoding grid.
GRID_TEMPS = (0.6, 0.8, 1.0, 1.2)

#: Bucket the surfaces were produced in. Not a public location -- see the release spec.
SOURCE_PREFIX = "s3://passk-checkpoints/eval/"


@dataclass(frozen=True)
class Surface:
    """One measured `(problem_id, temperature) -> (n, c)` surface.

    `status` is `"release"` for surfaces that belong in the public artifact and `"exclude"`
    for development leftovers that are present in the bucket but should not ship. `notes`
    carries the reason in the latter case.
    """

    name: str
    benchmark: str  # math500 | imo400 | omnimath_smoke
    role: str  # base | rl
    seed: int | None  # training seed, None for the base model
    step: int | None  # training step, None for the base model
    prompt_format: str  # abel | bare | boxed | mixed
    n: int
    temperatures: tuple[float, ...]
    n_problems: int
    rows: int
    sha256_16: str
    n_bytes: int
    status: str = "release"
    notes: str = ""

    @property
    def filename(self) -> str:
        return f"{self.name}.parquet"

    @property
    def source_uri(self) -> str:
        return SOURCE_PREFIX + self.filename

    @property
    def arm(self) -> str:
        """Short label for the model arm, e.g. `base` or `s1_step150`."""
        if self.role == "base":
            return "base"
        return f"s{self.seed}_step{self.step}"


def _s(*args, **kwargs) -> tuple[str, Surface]:
    surf = Surface(*args, **kwargs)
    return surf.name, surf


# ---------------------------------------------------------------------------------------
# MATH-500. All thirteen MATH surfaces share one identical 500-problem id set, in identical
# row order, so every MATH comparison in the paper is paired without reindexing.
# ---------------------------------------------------------------------------------------
_MATH = [
    _s("surface_grid_base", "math500", "base", None, None, "abel", 256, GRID_TEMPS,
       500, 2000, "eeb7cd8cc6b5a678", 42890),
    _s("surface_grid_s1_step30", "math500", "rl", 1, 30, "abel", 256, GRID_TEMPS,
       500, 2000, "c16b306c541378cc", 43999),
    _s("surface_grid_s1_step150", "math500", "rl", 1, 150, "abel", 256, GRID_TEMPS,
       500, 2000, "f9580ab72939b777", 42753),
    _s("surface_grid_s2_step150", "math500", "rl", 2, 150, "abel", 256, GRID_TEMPS,
       500, 2000, "e3d86b54bc2b85c1", 43153),
    _s("surface_grid_s3_step150", "math500", "rl", 3, 150, "abel", 256, GRID_TEMPS,
       500, 2000, "b6a4e68e9136bfb8", 43183),
    _s("surface_fmt_base_bare", "math500", "base", None, None, "bare", 256, GRID_TEMPS,
       500, 2000, "3a42346cac3a2d56", 44056),
    _s("surface_fmt_base_boxed", "math500", "base", None, None, "boxed", 256, GRID_TEMPS,
       500, 2000, "17ebf7d1ac6d264d", 44179),
    _s("surface_fmt_s1_step150_bare", "math500", "rl", 1, 150, "bare", 256, GRID_TEMPS,
       500, 2000, "1baceaedaba77f9e", 43199),
    _s("surface_fmt_s1_step150_boxed", "math500", "rl", 1, 150, "boxed", 256, GRID_TEMPS,
       500, 2000, "c6d394d4238a70e9", 43232),
]

# Early single-temperature looks at n=128. Same 500 problems; useful as an independent
# re-run of the same policy, which is what the "c=0 does not mean p=0" measurement uses.
_MATH_FAST = [
    _s("surface_fast_base", "math500", "base", None, None, "abel", 128, (1.0,),
       500, 500, "c8f400f704dcedf9", 19756,
       notes="single temperature; independent re-run of the base policy"),
    _s("surface_fast_s1_step10", "math500", "rl", 1, 10, "abel", 128, (1.0,),
       500, 500, "72c22b074cdb02a6", 20628),
    _s("surface_fast_s1_step20", "math500", "rl", 1, 20, "abel", 128, (1.0,),
       500, 500, "14dc48a384ac226a", 22045),
    _s("surface_fast_s1_step30", "math500", "rl", 1, 30, "abel", 128, (1.0,),
       500, 500, "e44f5a1e0386308a", 22187),
]

# ---------------------------------------------------------------------------------------
# IMO-AnswerBench, 400 problems. `_full` in these filenames means "the full n=256 x 4-temp
# grid", NOT a prompt format: the `_full` files are the BARE arm. This is the single most
# confusable name in the release.
# ---------------------------------------------------------------------------------------
_IMO = [
    _s("surface_imo_base_full", "imo400", "base", None, None, "bare", 256, GRID_TEMPS,
       400, 1600, "7cc9a2aaaa02356a", 28564, notes="`_full` means full grid, not a format"),
    _s("surface_imo_s1_step150_full", "imo400", "rl", 1, 150, "bare", 256, GRID_TEMPS,
       400, 1600, "9fba9ca841762053", 30742),
    _s("surface_imo_s2_step150_full", "imo400", "rl", 2, 150, "bare", 256, GRID_TEMPS,
       400, 1600, "b258ca5719f152eb", 30765),
    _s("surface_imo_s3_step150_full", "imo400", "rl", 3, 150, "bare", 256, GRID_TEMPS,
       400, 1600, "65f7b259f480adb6", 31037),
    _s("surface_imo_base_boxed", "imo400", "base", None, None, "boxed", 256, GRID_TEMPS,
       400, 1600, "25a0d4fe73199bae", 29412),
    _s("surface_imo_s1_step150_boxed", "imo400", "rl", 1, 150, "boxed", 256, GRID_TEMPS,
       400, 1600, "e683ce78a5288ce0", 31083),
]

# ---------------------------------------------------------------------------------------
# Difficulty smoke on Omni-MATH. This one is malformed relative to the rest of the release:
# it holds two prompt formats in one file and distinguishes them with a `::abel` / `::bare`
# suffix glued onto `problem_id`, so `n_problems` reads 800 when there are 400 problems and
# `assert_paired` cannot match it against anything. Excluded from the release until it is
# rewritten with a real `prompt_format` column.
# ---------------------------------------------------------------------------------------
_OMNI = [
    _s("surface_omni_smoke_base", "omnimath_smoke", "base", None, None, "mixed", 32, (1.0,),
       800, 800, "3982f36ddc0d9e0d", 17737, status="exclude",
       notes="prompt format encoded as a `::abel`/`::bare` suffix inside problem_id; "
             "400 real problems, not 800. Also spans difficulty bands d1-d2 that the "
             "committed fetch_omnimath.py (bands 4-9) can no longer regenerate."),
]

# ---------------------------------------------------------------------------------------
# Development leftover, referenced nowhere in the repo or its history.
# ---------------------------------------------------------------------------------------
_DEV = [
    _s("smoke_s10", "math500", "base", None, None, "abel", 16, GRID_TEMPS,
       12, 48, "10eb453e296dcb7a", 7902, status="exclude",
       notes="12-problem head() truncation of MATH-500 at n=16. The `s10` in the name reads "
             "as seed1/step10 but the counts match the BASE model, not a checkpoint."),
]

SURFACES: dict[str, Surface] = dict(_MATH + _MATH_FAST + _IMO + _OMNI + _DEV)

#: The 500 / 400 problem counts each benchmark's surfaces must agree on.
BENCHMARK_PROBLEMS = {"math500": 500, "imo400": 400, "omnimath_smoke": 400}


def released() -> dict[str, Surface]:
    """The surfaces that belong in the public artifact."""
    return {k: v for k, v in SURFACES.items() if v.status == "release"}


def by_benchmark(benchmark: str, status: str = "release") -> dict[str, Surface]:
    return {k: v for k, v in SURFACES.items()
            if v.benchmark == benchmark and (status is None or v.status == status)}


def sha256_16(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def verify_checksums(directory: str | Path, names=None) -> dict[str, str]:
    """Check local parquets against the manifest.

    Returns `{name: verdict}` where verdict is `"ok"`, `"missing"`, or
    `"mismatch: expected <a> got <b>"`. An empty dict means nothing was checked.
    """
    directory = Path(directory)
    names = list(names) if names is not None else list(SURFACES)
    out = {}
    for name in names:
        surf = SURFACES[name]
        path = directory / surf.filename
        if not path.exists():
            out[name] = "missing"
            continue
        got = sha256_16(path)
        out[name] = "ok" if got == surf.sha256_16 else f"mismatch: expected {surf.sha256_16} got {got}"
    return out
