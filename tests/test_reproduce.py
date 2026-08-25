"""Tests for the artifact reproduction path (`passk.release` + `scripts/reproduce.py`).

The point of this suite is that the MECHANISM is trustworthy: the loader refuses a surface
that does not match its manifest entry, the diff calls a disagreement a disagreement, and the
CLI exits non-zero when a table fails. It deliberately does not assert any paper number --
those live in `passk/release/tables.py` and are checked against the real surfaces, which are
not in git. The one test that touches real data is opt-in via `$PASSK_SURFACE_DIR`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from passk.release import loader, manifest
from passk.release.report import DEFAULT_TOL, diff_table, render, summary, to_json
from passk.release.tables import BUILDERS, REQUIRED_SURFACES, Row, Table

REPO = Path(__file__).resolve().parents[1]


def _fake_surface(surf: manifest.Surface) -> pd.DataFrame:
    """A syntactically valid surface matching everything the manifest asserts about `surf`."""
    rows = []
    for i in range(surf.n_problems):
        for t in surf.temperatures:
            rows.append({"problem_id": f"p{i:04d}", "model": surf.name, "temperature": t,
                         "top_p": 1.0, "min_p": 0.0, "n": surf.n, "c": i % (surf.n + 1)})
    return pd.DataFrame(rows)


@pytest.fixture
def fake_dir(tmp_path):
    """A directory holding stand-ins for two small manifest surfaces."""
    for name in ("surface_fast_base", "smoke_s10"):
        surf = manifest.SURFACES[name]
        _fake_surface(surf).to_parquet(tmp_path / surf.filename)
    return tmp_path


# --- manifest -------------------------------------------------------------------------

def test_manifest_covers_every_surface_the_builders_need():
    for name in REQUIRED_SURFACES:
        assert name in manifest.SURFACES, f"{name} is used by a table but not in the manifest"
        assert manifest.SURFACES[name].status == "release", (
            f"{name} is required to reproduce a paper table but is marked for exclusion")


def test_manifest_entries_are_internally_consistent():
    for name, surf in manifest.SURFACES.items():
        assert surf.name == name
        assert surf.rows == surf.n_problems * len(surf.temperatures), (
            f"{name}: rows should be n_problems x n_temperatures for a rectangular grid")
        assert surf.role in {"base", "rl"}
        assert (surf.seed is None) == (surf.role == "base")
        assert (surf.step is None) == (surf.role == "base")
        assert surf.prompt_format in {"abel", "bare", "boxed", "mixed"}
        assert len(surf.sha256_16) == 16
        assert surf.status in {"release", "exclude"}
        if surf.status == "exclude":
            assert surf.notes, f"{name} is excluded without a recorded reason"


def test_excluded_surfaces_are_the_two_known_defects():
    excluded = {n for n, s in manifest.SURFACES.items() if s.status == "exclude"}
    assert excluded == {"surface_omni_smoke_base", "smoke_s10"}


def test_paired_benchmarks_agree_on_problem_count():
    for bench, expected in (("math500", 500), ("imo400", 400)):
        counts = {s.n_problems for s in manifest.by_benchmark(bench).values()}
        assert counts == {expected}, f"{bench} surfaces disagree on problem count: {counts}"


def test_source_uri_is_derived_not_stored():
    surf = manifest.SURFACES["surface_grid_base"]
    assert surf.source_uri.endswith("/surface_grid_base.parquet")
    assert surf.source_uri.startswith(manifest.SOURCE_PREFIX)


def test_arm_label_distinguishes_seed_and_step():
    assert manifest.SURFACES["surface_grid_base"].arm == "base"
    assert manifest.SURFACES["surface_grid_s2_step150"].arm == "s2_step150"
    assert manifest.SURFACES["surface_grid_s1_step30"].arm == "s1_step30"


# --- loader ---------------------------------------------------------------------------

def test_load_surface_annotates_the_format_the_parquet_does_not_carry(fake_dir):
    df = loader.load_surface("surface_fast_base", fake_dir)
    assert set(loader.ANNOTATION_COLUMNS) <= set(df.columns)
    # the file's own `model` column says nothing about the format; the manifest does
    assert df["prompt_format"].unique().tolist() == ["abel"]
    assert df["benchmark"].unique().tolist() == ["math500"]


def test_load_surface_can_skip_annotation(fake_dir):
    df = loader.load_surface("surface_fast_base", fake_dir, annotate=False)
    assert "prompt_format" not in df.columns
    assert list(df.columns) == list(loader.CORE_COLUMNS)


def test_load_surface_rejects_an_unknown_name(fake_dir):
    with pytest.raises(KeyError):
        loader.load_surface("surface_does_not_exist", fake_dir)


def test_load_surface_reports_the_source_uri_when_the_file_is_absent(tmp_path):
    with pytest.raises(loader.SurfaceNotFound) as exc:
        loader.load_surface("surface_grid_base", tmp_path)
    assert "surface_grid_base.parquet" in str(exc.value)
    assert manifest.SOURCE_PREFIX in str(exc.value)


@pytest.mark.parametrize("mutate,expected", [
    (lambda df: df.iloc[:-1], "rows"),
    (lambda df: df.assign(n=999), "n="),
    (lambda df: df.assign(temperature=0.42), "temperatures"),
    (lambda df: df.assign(c=-1), "0 <= c <= n"),
    (lambda df: df.drop(columns=["c"]), "missing core columns"),
])
def test_validation_rejects_a_surface_that_contradicts_the_manifest(tmp_path, mutate, expected):
    surf = manifest.SURFACES["surface_fast_base"]
    mutate(_fake_surface(surf)).to_parquet(tmp_path / surf.filename)
    with pytest.raises(ValueError, match=expected):
        loader.load_surface("surface_fast_base", tmp_path)


def test_validation_rejects_a_short_problem_set(tmp_path):
    surf = manifest.SURFACES["surface_fast_base"]
    df = _fake_surface(surf)
    df.loc[df["problem_id"] == "p0000", "problem_id"] = "p0001"
    df.to_parquet(tmp_path / surf.filename)
    with pytest.raises(ValueError, match="problems"):
        loader.load_surface("surface_fast_base", tmp_path)


def test_load_counts_for_returns_a_sorted_paired_matrix(fake_dir):
    mat = loader.load_counts_for("smoke_s10", fake_dir)
    surf = manifest.SURFACES["smoke_s10"]
    assert mat.shape == (surf.n_problems, len(surf.temperatures))
    assert list(mat.index) == sorted(mat.index)
    assert tuple(mat.columns) == surf.temperatures


def test_missing_surfaces_lists_only_what_is_absent(fake_dir):
    missing = loader.missing_surfaces(fake_dir, ["surface_fast_base", "surface_grid_base"])
    assert missing == ["surface_grid_base"]


def test_resolve_dir_falls_back_to_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PASSK_SURFACE_DIR", str(tmp_path))
    assert loader.resolve_dir(None) == tmp_path
    monkeypatch.delenv("PASSK_SURFACE_DIR")
    with pytest.raises(ValueError, match="PASSK_SURFACE_DIR"):
        loader.resolve_dir(None)


# --- checksums ------------------------------------------------------------------------

def test_verify_checksums_distinguishes_missing_from_altered(fake_dir):
    verdicts = manifest.verify_checksums(fake_dir, ["surface_fast_base", "surface_grid_base"])
    # the fake stand-in has the right shape but not the released bytes
    assert verdicts["surface_fast_base"].startswith("mismatch: expected c8f400f704dcedf9")
    assert verdicts["surface_grid_base"] == "missing"


def test_sha256_16_is_stable_and_short(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    digest = manifest.sha256_16(p)
    assert len(digest) == 16
    assert digest == manifest.sha256_16(p)


# --- diff machinery -------------------------------------------------------------------

def _table(computed, published, columns=("a", "b")) -> Table:
    return Table("TX", "tab:x", "paper/sections/x.tex", "a test table", columns,
                 (Row("r1", computed, published),))


def test_matching_cells_reproduce():
    d = diff_table(_table((1.0, 2.0), (1.0, 2.0)))
    assert d.reproduced and d.checked == 2 and not d.mismatches


def test_a_cell_outside_tolerance_is_a_mismatch():
    d = diff_table(_table((1.0, 2.5), (1.0, 2.0)))
    assert not d.reproduced
    assert [c.column for c in d.mismatches] == ["r1 | b"]
    assert d.mismatches[0].delta == pytest.approx(0.5)


def test_default_tolerance_is_exactly_half_a_unit_in_the_printed_last_place():
    """The comment and the constant must agree; paper cells are printed to two decimals."""
    assert DEFAULT_TOL == 0.005


def test_a_value_within_half_an_ulp_matches_and_one_beyond_does_not():
    assert diff_table(_table((1.004,), (1.0,), columns=("a",))).reproduced
    assert not diff_table(_table((1.006,), (1.0,), columns=("a",))).reproduced


def test_an_exact_half_ulp_boundary_matches_deterministically():
    """-0.235 printed as -0.24 is a real T3 cell; it must not pass or fail on float luck."""
    assert diff_table(_table((-0.235,), (-0.24,), columns=("a",))).reproduced
    assert diff_table(_table((1.0 + DEFAULT_TOL,), (1.0,), columns=("a",))).reproduced


def test_float_slop_cannot_mask_a_real_disagreement():
    from passk.release.report import _FLOAT_SLOP

    assert _FLOAT_SLOP < DEFAULT_TOL / 1e6
    assert not diff_table(_table((1.0 + 2 * DEFAULT_TOL,), (1.0,), columns=("a",))).reproduced


def test_tolerance_is_honoured():
    assert not diff_table(_table((1.05,), (1.0,), columns=("a",))).reproduced
    assert diff_table(_table((1.05,), (1.0,), columns=("a",)), tol=0.1).reproduced


def test_summary_reports_no_claim_cells_separately_from_reproduced_ones():
    """A withdrawn cell must not be able to flatter the reproduction rate."""
    holed = diff_table(_table((1.0, 2.0), (1.0, None)))
    text = summary([holed])
    assert "1/1 tables reproduce" in text
    assert "no claim" in text
    assert "1 further cells carry no published value" in text


def test_summary_omits_the_no_claim_line_when_every_cell_is_checked():
    text = summary([diff_table(_table((1.0, 2.0), (1.0, 2.0)))])
    assert "no claim" not in text


def test_a_published_none_is_a_no_claim_not_a_pass():
    d = diff_table(_table((1.0, 2.0), (1.0, None)))
    assert d.checked == 1
    assert [c.verdict for c in d.cells] == ["match", "no-claim"]


def test_a_table_with_nothing_published_does_not_count_as_reproduced():
    d = diff_table(_table((1.0, 2.0), (None, None)))
    assert d.checked == 0 and not d.reproduced


def test_booleans_compare_exactly_not_numerically():
    assert diff_table(_table((True,), (True,), columns=("a",))).reproduced
    assert not diff_table(_table((True,), (False,), columns=("a",))).reproduced


def test_render_names_the_table_and_states_a_verdict():
    text = render(_table((1.0, 2.5), (1.0, 2.0)))
    assert "TX" in text and "tab:x" in text and "paper/sections/x.tex" in text
    assert "MISMATCH" in text
    assert "r1 | b" in text


def test_render_marks_a_clean_table_as_reproduced():
    assert "reproduced" in render(_table((1.0, 2.0), (1.0, 2.0)))


def test_summary_tallies_tables_not_cells():
    diffs = [diff_table(_table((1.0,), (1.0,), columns=("a",))),
             diff_table(_table((9.0,), (1.0,), columns=("a",)))]
    text = summary(diffs)
    assert "1/2 tables reproduce" in text


def test_to_json_round_trips_and_records_mismatches():
    diffs = [diff_table(_table((1.0, 2.5), (1.0, 2.0)))]
    payload = json.loads(json.dumps(to_json(diffs), default=str))
    assert payload["n_tables"] == 1 and payload["n_reproduced"] == 0
    assert payload["tables"][0]["mismatches"][0]["cell"] == "r1 | b"


# --- table registry -------------------------------------------------------------------

def test_every_builder_is_reachable_by_its_id():
    assert set(BUILDERS) == {f"T{i}" for i in range(1, 14)}


def test_required_surfaces_are_sorted_and_unique():
    assert list(REQUIRED_SURFACES) == sorted(set(REQUIRED_SURFACES))


def test_each_builder_is_a_distinct_function():
    names = [fn.__name__ for fn in BUILDERS.values()]
    assert len(set(names)) == len(names)


def _labels_in_complete_tables(text: str) -> set[str]:
    """`\\label{tab:…}` values that sit inside a COMPLETE table environment.

    Completeness is the point. This suite runs while the paper is being edited, and a file read
    mid-write can end with a half-written `\\label{tab:form` that is not a real table and would
    fail the guard spuriously. Requiring the label to be enclosed by a matched
    `\\begin{table}` … `\\end{table}` means a table counts once it has been fully written, and
    never before.
    """
    labels = set()
    for block in re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", text, re.S):
        labels.update(re.findall(r"\\label\{(tab:[^}]+)\}", block))
    return labels


def _stable_paper_labels(attempts: int = 5, pause: float = 0.15):
    """Every table label in paper/sections, read twice identically.

    Returns None if the tree would not hold still, which happens when a sibling is mid-edit.
    Deterministic in the sense that matters: it never reports a label that was not present in two
    consecutive complete reads, so it cannot invent a failure out of a partial write.
    """
    sections = sorted((REPO / "paper" / "sections").glob("*.tex"))
    assert sections, "paper/sections/*.tex not found"
    previous = None
    for _ in range(attempts):
        try:
            current = set()
            for path in sections:
                current |= _labels_in_complete_tables(path.read_text())
        except (OSError, UnicodeDecodeError):
            current = None
        if current is not None and current == previous:
            return current
        previous = current
        time.sleep(pause)
    return None


def test_every_paper_table_is_either_built_or_recorded_as_non_numeric():
    """Guards the completeness claim: no table in paper/sections/ is silently unaccounted for."""
    from passk.release.tables import NON_NUMERIC

    found = _stable_paper_labels()
    if found is None:
        pytest.skip("paper/sections is being edited concurrently; nothing stable to check")
    unaccounted = found - _built_labels() - set(NON_NUMERIC)
    assert not unaccounted, (
        f"paper tables with no entry in passk/release/tables.py: {sorted(unaccounted)}")


def test_label_scan_ignores_a_half_written_table():
    """The exact race that made this guard flaky: a truncated file must contribute nothing."""
    complete = "\\begin{table}\n\\label{tab:real}\n\\end{table}\n"
    truncated = complete + "\\begin{table}\n\\label{tab:half"
    assert _labels_in_complete_tables(complete) == {"tab:real"}
    assert _labels_in_complete_tables(truncated) == {"tab:real"}


def test_label_scan_handles_starred_table_environments():
    text = "\\begin{table*}\n\\label{tab:wide}\n\\end{table*}\n"
    assert _labels_in_complete_tables(text) == {"tab:wide"}


def _built_labels() -> set[str]:
    """Labels the builders claim, read without needing any surface data."""
    import re

    src = (REPO / "passk" / "release" / "tables.py").read_text()
    return set(re.findall(r'"(tab:[a-z0-9-]+)"', src))


# --- report_surfaces.py section A2 ------------------------------------------------------
# These two functions carry the paper's "all eight format deltas are significant" claim, which
# until 2026-08-13 had no committed code path at all. `report_surfaces.py` is not importable as a
# module (no package), so load it by path.

def _report_surfaces():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "report_surfaces", REPO / "scripts" / "report_surfaces.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sign_test_is_symmetric_and_exact_on_a_hand_case():
    rs = _report_surfaces()
    import numpy as np

    # 5 up, 0 down -> two-sided p = 2 * 0.5**5
    pos, neg, p = rs._exact_sign_test(np.array([1.0] * 5))
    assert (pos, neg) == (5, 0)
    assert p == pytest.approx(2 * 0.5 ** 5)
    # sign flip must give the identical p
    assert rs._exact_sign_test(np.array([-1.0] * 5))[2] == pytest.approx(p)


def test_sign_test_ignores_ties_and_handles_all_ties():
    rs = _report_surfaces()
    import numpy as np

    pos, neg, p = rs._exact_sign_test(np.array([1.0, 1.0, 1.0, 0.0, 0.0]))
    assert (pos, neg) == (3, 0)
    assert p == pytest.approx(0.25)
    assert rs._exact_sign_test(np.zeros(10)) == (0, 0, 1.0)


def test_sign_test_does_not_overflow_at_realistic_problem_counts():
    rs = _report_surfaces()
    import numpy as np

    # 404 up / 78 down is the real base boxed-abel T=0.6 split; 2**482 overflows a float
    pos, neg, p = rs._exact_sign_test(np.array([1.0] * 404 + [-1.0] * 78 + [0.0] * 18))
    assert (pos, neg) == (404, 78)
    assert 0.0 <= p < 1e-40


def test_sign_test_returns_one_for_a_perfectly_even_split():
    rs = _report_surfaces()
    import numpy as np

    assert rs._exact_sign_test(np.array([1.0] * 3 + [-1.0] * 3))[2] == pytest.approx(1.0)


def test_holm_matches_bonferroni_for_the_smallest_p_and_is_never_smaller():
    rs = _report_surfaces()
    ps = [0.001, 0.01, 0.03, 0.04]
    adj = rs._holm(ps)
    assert adj[0] == pytest.approx(4 * 0.001)
    assert all(a >= p for a, p in zip(adj, ps))


def test_holm_is_monotone_and_capped_at_one():
    rs = _report_surfaces()
    adj = rs._holm([0.02, 0.03, 0.04, 0.5])
    assert adj == sorted(adj)
    assert all(a <= 1.0 for a in adj)
    assert rs._holm([0.9, 0.95])[-1] == 1.0


def test_holm_preserves_input_order():
    rs = _report_surfaces()
    adj = rs._holm([0.04, 0.001])
    assert adj[1] < adj[0], "the smaller raw p must keep the smaller adjusted p, in place"


def test_format_contrasts_cover_the_eight_published_comparisons():
    rs = _report_surfaces()
    assert len(rs.FORMAT_CONTRASTS) * len(rs.TEMPS) == 8


def test_bootstrap_settings_agree_across_the_two_committed_paths():
    """tables.py and report_surfaces.py must not drift on B or seed."""
    from passk.release import tables

    rs = _report_surfaces()
    assert rs.BOOTSTRAP_REPS == tables.BOOTSTRAP_REPS
    assert rs.BOOTSTRAP_SEED == tables.BOOTSTRAP_SEED


# --- declared dependencies --------------------------------------------------------------
# matplotlib was imported by passk/analysis/figures.py and declared nowhere, so every figure in
# the paper was rendered by a package a fresh install would not have provided. It only worked
# because the machine happened to have it. This guard is the general form of that defect.

#: import name -> distribution name, where they differ.
_DIST_ALIASES = {"yaml": "pyyaml", "PIL": "pillow", "sklearn": "scikit-learn",
                 "dateutil": "python-dateutil", "cv2": "opencv-python"}


def _declared_distributions() -> set[str]:
    import tomllib

    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    specs = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        specs.extend(extra)
    return {re.split(r"[<>=!\[;~]", s)[0].strip().lower().replace("_", "-") for s in specs}


def _scan_imports_once():
    """One pass: top-level non-stdlib, non-local modules imported under passk/ and scripts/."""
    import ast

    found = {}
    files = list((REPO / "passk").rglob("*.py")) + list((REPO / "scripts").glob("*.py"))
    for path in files:
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, OSError, UnicodeDecodeError):
            continue  # mid-edit or unparseable; not this test's business
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module.split(".")[0]] if node.module and node.level == 0 else []
            else:
                continue
            for name in names:
                if name in sys.stdlib_module_names or name == "passk":
                    continue
                found.setdefault(name, set()).add(path.relative_to(REPO).as_posix())
    return found


def _third_party_imports(pause: float = 0.15):
    """Modules seen in two consecutive scans, so a concurrent edit cannot invent one.

    `ast` catches most truncations, because a half-written file usually will not parse. It does
    not catch all of them -- a file cut mid-token leaves `import mat`, which parses cleanly as a
    module named `mat`. Intersecting two passes removes those: a name only present in one scan
    was an artefact of a write in progress, not an import anyone wrote.
    """
    first = _scan_imports_once()
    time.sleep(pause)
    second = _scan_imports_once()
    return {mod: first[mod] | second[mod] for mod in first.keys() & second.keys()}


def test_every_third_party_import_is_a_declared_dependency():
    declared = _declared_distributions()
    undeclared = {
        mod: sorted(users)
        for mod, users in _third_party_imports().items()
        if _DIST_ALIASES.get(mod, mod).lower().replace("_", "-") not in declared
    }
    assert not undeclared, (
        "imported but not declared in pyproject.toml (a fresh install would not provide these): "
        + "; ".join(f"{m} <- {', '.join(u)}" for m, u in sorted(undeclared.items())))


def test_matplotlib_is_an_extra_not_a_base_dependency():
    """Figure rendering must not weigh down the base environment (cf. the hydra/antlr conflict)."""
    import tomllib

    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    base = " ".join(project["dependencies"])
    extras = project["optional-dependencies"]
    assert "matplotlib" not in base
    assert any("matplotlib" in s for s in extras.get("figures", []))


def test_declared_distributions_reads_base_and_every_extra():
    declared = _declared_distributions()
    assert "numpy" in declared, "base dependencies must be picked up"
    assert "matplotlib" in declared, "optional-dependency extras must be picked up too"
    assert "vllm" in declared and "skypilot" in declared


def test_the_declaration_check_would_catch_an_undeclared_module():
    """Guard the guard: with a module missing from the declared set, the check must fire."""
    declared = _declared_distributions() - {"numpy"}
    undeclared = [m for m in _third_party_imports(pause=0.0)
                  if _DIST_ALIASES.get(m, m).lower().replace("_", "-") not in declared]
    assert "numpy" in undeclared


def test_the_import_scan_finds_the_known_third_party_modules():
    """A scan that silently found nothing would pass the declaration test vacuously."""
    mods = set(_third_party_imports(pause=0.0))
    assert {"numpy", "pandas"} <= mods
    assert "os" not in mods and "json" not in mods, "stdlib must be excluded"
    assert "passk" not in mods, "the local package must be excluded"


# --- sensitivity sweep ------------------------------------------------------------------
# The sweep is only trustworthy if the paper's own protocols come out of it as special cases.
# Those anchors are checked against real surfaces in the opt-in section at the bottom; these
# tests cover the mechanism on synthetic arms.

def _arm(name, per_format, n=16, n_problems=8):
    """An Arm whose counts are fully specified: {format: {temperature: [c per problem]}}."""
    import pandas as pd

    from passk.release.sensitivity import Arm

    counts = {}
    for fmt, by_temp in per_format.items():
        counts[fmt] = pd.DataFrame(
            {t: cs for t, cs in by_temp.items()},
            index=[f"p{i:03d}" for i in range(n_problems)])
    return Arm(name, counts, n)


def _simple_pair(n=16, n_problems=8):
    lo = list(range(n_problems))
    hi = [min(n, c + 4) for c in lo]
    base = _arm("base", {"abel": {0.6: lo, 1.0: lo}, "boxed": {0.6: hi, 1.0: lo}}, n, n_problems)
    rl = _arm("rl", {"abel": {0.6: hi, 1.0: hi}, "boxed": {0.6: hi, 1.0: hi}}, n, n_problems)
    return base, rl


def test_enumerate_choices_skips_meaningless_combinations():
    from passk.release.sensitivity import enumerate_choices

    base, _ = _simple_pair()
    choices = enumerate_choices(base, ks=(1, 8), criteria=(1, 8), units=("pp",))
    # a non-selecting policy carries no criterion, so it must appear once per (menu, k)
    fixed = [c for c in choices if c.policy.startswith("fixed:T=")]
    assert all(c.criterion is None for c in fixed)
    # fixing the temperature but not the format is not a protocol anyone runs
    assert not [c for c in fixed if c.menu == "all-formats"]
    # a selecting policy is enumerated once per criterion
    sel = [c for c in choices if c.policy == "max-in-sample" and c.menu == "abel" and c.k == 1]
    assert sorted(c.criterion for c in sel) == [1, 8]


def test_choice_labels_are_unique_and_readable():
    from passk.release.sensitivity import enumerate_choices

    base, _ = _simple_pair()
    labels = [c.label() for c in enumerate_choices(base)]
    assert len(set(labels)) == len(labels)
    assert "abel/max-in-sample@64/k=8/pp" in labels


def test_sweep_is_deterministic():
    from passk.release.sensitivity import sweep

    base, rl = _simple_pair()
    a = sweep(base, rl, ks=(1, 8), criteria=(1,), reps=5).frame
    b = sweep(base, rl, ks=(1, 8), criteria=(1,), reps=5).frame
    pd.testing.assert_frame_equal(a, b)


def test_sweep_rejects_unpaired_arms():
    from passk.release.sensitivity import sweep

    base, rl = _simple_pair()
    shifted = _arm("rl", {f: {t: list(v) for t, v in d.items()}
                          for f, d in {"abel": {0.6: [1] * 7, 1.0: [1] * 7},
                                       "boxed": {0.6: [1] * 7, 1.0: [1] * 7}}.items()},
                   16, 7)
    with pytest.raises(ValueError, match="problem_id"):
        sweep(base, shifted, ks=(1,), criteria=(1,), reps=2)


def test_sweep_rejects_mismatched_formats_and_budgets():
    from passk.release.sensitivity import Arm, sweep

    base, rl = _simple_pair()
    with pytest.raises(ValueError, match="different formats"):
        sweep(base, Arm("rl", {"abel": rl.counts["abel"]}, rl.n), ks=(1,), criteria=(1,), reps=2)
    with pytest.raises(ValueError, match="sampling budgets"):
        sweep(base, Arm("rl", rl.counts, 32), ks=(1,), criteria=(1,), reps=2)


def test_fixed_policy_reproduces_a_hand_computed_pass_at_1():
    """pass@1 is c/n, so a fixed-temperature protocol is checkable by hand."""
    from passk.release.sensitivity import sweep

    base, rl = _simple_pair(n=16, n_problems=8)
    f = sweep(base, rl, ks=(1,), criteria=(1,), reps=2).frame.set_index("choice")["value"]
    lo = np.mean(range(8)) / 16
    hi = np.mean([min(16, c + 4) for c in range(8)]) / 16
    assert f["abel/fixed:T=0.6/k=1/pp"] == pytest.approx((hi - lo) * 100)
    assert f["abel/fixed:T=0.6/k=1/relative"] == pytest.approx((hi / lo - 1) * 100)


def test_pooling_uses_the_multiplied_budget():
    """A pooled menu of m cells has m*n samples, so pass@k must be read against that n."""
    from passk.analysis.surface import pass_at_k
    from passk.release.sensitivity import Choice, _arm_value

    base, _ = _simple_pair(n=16, n_problems=8)
    got = _arm_value(base, Choice("abel", "pooled", None, 8, "pp"), {})
    pooled = base.cell("abel", 0.6) + base.cell("abel", 1.0)
    assert got == pytest.approx(pass_at_k(pooled, 32, 8).mean())


def test_spread_flags_a_sign_flip_only_when_the_set_spans_zero():
    from passk.release.sensitivity import SweepResult

    frame = pd.DataFrame([
        {"menu": "a", "policy": "p", "criterion": None, "k": 1, "units": "pp",
         "base": 0, "rl": 0, "value": -1.0, "choice": "x"},
        {"menu": "b", "policy": "p", "criterion": None, "k": 1, "units": "pp",
         "base": 0, "rl": 0, "value": 2.0, "choice": "y"},
        {"menu": "a", "policy": "p", "criterion": None, "k": 8, "units": "pp",
         "base": 0, "rl": 0, "value": 1.0, "choice": "z"},
        {"menu": "b", "policy": "p", "criterion": None, "k": 8, "units": "pp",
         "base": 0, "rl": 0, "value": 3.0, "choice": "w"},
    ])
    sp = SweepResult(frame, "base", "rl").spread()
    assert bool(sp.loc[1, "sign_flips"]) is True
    assert bool(sp.loc[8, "sign_flips"]) is False
    assert sp.loc[1, "range"] == pytest.approx(3.0)
    assert sp.loc[1, "argmin"] == "x" and sp.loc[1, "argmax"] == "y"


def test_by_axis_holds_the_reporting_axes_fixed():
    """k is reported in any paper, so it must never be the varied axis."""
    from passk.release.sensitivity import sweep

    base, rl = _simple_pair()
    res = sweep(base, rl, ks=(1, 8), criteria=(1, 8), reps=3)
    assert "k" not in res.by_axis().index
    assert "units" not in res.by_axis().index
    assert set(res.by_axis().index) <= set(res.protocol_axes) | {"ALL (joint)"}


def test_sign_flips_reports_one_row_per_protocol_axis():
    from passk.release.sensitivity import sweep

    base, rl = _simple_pair()
    fl = sweep(base, rl, ks=(1, 8), criteria=(1, 8), reps=3).sign_flips()
    assert set(fl.index) == set(sweep(base, rl, ks=(1,), criteria=(1,), reps=2).protocol_axes)
    assert (fl["flip_rate"] <= 1.0).all() and (fl["flip_rate"] >= 0.0).all()


def test_relative_units_drop_a_zero_base_rather_than_emitting_inf():
    from passk.release.sensitivity import sweep

    zero = _arm("base", {"abel": {0.6: [0] * 8, 1.0: [0] * 8}}, 16, 8)
    rl = _arm("rl", {"abel": {0.6: [4] * 8, 1.0: [4] * 8}}, 16, 8)
    frame = sweep(zero, rl, ks=(1,), criteria=(1,), reps=2).frame
    assert not frame["value"].isin([np.inf, -np.inf]).any()
    assert not frame["value"].isna().any()
    assert (frame["units"] == "pp").all(), "relative rows with a zero base must be dropped"


def test_report_renders_every_section():
    from passk.release.sensitivity import sweep

    text = sweep(*_simple_pair(), ks=(1, 8), criteria=(1, 8), reps=3).report()
    for heading in ("MEASUREMENT SENSITIVITY", "Spread of the headline",
                    "How much each unreported choice", "both unit systems",
                    "Sign instability"):
        assert heading in text


# --- CLI ------------------------------------------------------------------------------

def _run(*args, **kwargs):
    return subprocess.run([sys.executable, str(REPO / "scripts" / "reproduce.py"), *args],
                          capture_output=True, text=True, cwd=REPO, **kwargs)


def test_cli_lists_tables_without_needing_data():
    r = _run("--list")
    assert r.returncode == 0
    assert "T1" in r.stdout and "T10" in r.stdout
    assert "tab:scope" in r.stdout, "non-numeric paper tables should still be listed"


def test_cli_exits_2_and_names_the_missing_files(tmp_path):
    r = _run("--dir", str(tmp_path))
    assert r.returncode == 2
    assert "surface_grid_base.parquet" in r.stderr
    assert "release-spec.md" in r.stderr


def test_cli_exits_2_without_a_directory(monkeypatch):
    env = dict(os.environ)
    env.pop("PASSK_SURFACE_DIR", None)
    r = _run(env=env)
    assert r.returncode == 2
    assert "PASSK_SURFACE_DIR" in r.stderr


def test_cli_rejects_an_unknown_table_id(tmp_path):
    r = _run("--dir", str(tmp_path), "--table", "T99")
    # the missing-surface check fires first; either way it must not silently succeed
    assert r.returncode != 0


# --- against the real artifact (opt-in) -------------------------------------------------

_REAL = os.environ.get("PASSK_SURFACE_DIR")


@pytest.mark.skipif(not _REAL, reason="set PASSK_SURFACE_DIR to a directory of released surfaces")
def test_real_surfaces_match_the_manifest_checksums():
    verdicts = manifest.verify_checksums(_REAL, REQUIRED_SURFACES)
    bad = {k: v for k, v in verdicts.items() if v != "ok"}
    assert not bad, f"released surfaces differ from the manifest: {bad}"


@pytest.mark.skipif(not _REAL, reason="set PASSK_SURFACE_DIR to a directory of released surfaces")
def test_sensitivity_sweep_reproduces_the_papers_own_protocols():
    """The sweep is only worth anything if the paper's protocols fall out of it as special cases.

    Each anchor is a published number that a particular point in the choice space must return.
    If one drifts, the sweep is measuring something other than what the paper measured and its
    spreads mean nothing.
    """
    from passk.release.sensitivity import arms_from_manifest, sweep

    base, rl = arms_from_manifest(_REAL)
    value = sweep(base, rl, reps=400).frame.set_index("choice")["value"]
    anchors = {
        "abel/max-in-sample@1/k=1/pp": 36.50,              # T2, fixed abel
        "all-formats/max-in-sample@1/k=1/pp": 12.29,       # T2, best format per arm
        "all-formats/max-in-sample@8/k=8/pp": 3.43,        # T2 at k=8
        "all-formats/max-in-sample@32/k=32/pp": 1.69,      # T2 at k=32
        "abel/max-in-sample@256/k=256/pp": 0.00,           # T4, naive max-over-T envelope
        "abel/fixed:T=0.6/k=256/pp": -1.20,                # T4, matched T=0.6
        "abel/calibrated:0.2@64/k=1/pp": 35.36,            # T3, seed1 pre-registered
        "abel/calibrated:0.2@64/k=64/pp": 0.94,            # T3, seed1 at k=64
        "abel/calibrated:0.2@64/k=256/pp": -0.15,          # T3, seed1 at k=n
    }
    off = {k: (value[k], want) for k, want in anchors.items() if abs(value[k] - want) > 0.02}
    assert not off, f"sweep no longer reproduces published protocols: {off}"


@pytest.mark.skipif(not _REAL, reason="set PASSK_SURFACE_DIR to a directory of released surfaces")
def test_real_surfaces_are_paired_within_each_benchmark():
    from passk.analysis.surface import assert_paired

    for bench in ("math500", "imo400"):
        names = [n for n in manifest.by_benchmark(bench) if n in REQUIRED_SURFACES]
        mats = [loader.load_counts_for(n, _REAL) for n in names]
        assert_paired(*mats)
