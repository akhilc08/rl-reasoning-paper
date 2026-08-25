"""Render a recomputed table next to the published one and diff it cell by cell.

The verdict vocabulary is deliberately small:

    match      recomputation agrees with the .tex within tolerance
    MISMATCH   both values exist and they disagree
    no-claim   the .tex prints nothing in that slot, so there is nothing to check

A table is `reproduced` when it has at least one checked cell and no mismatches.
"""
from __future__ import annotations

from dataclasses import dataclass

from passk.release.tables import Row, Table

#: Paper numbers are printed to two decimals, so the value behind a printed 24.21 lies in
#: [24.205, 24.215) and a faithful recomputation is within half a unit in the last place.
#: Anything larger is a real disagreement, not rounding.
#:
#: This only holds because builders hand over UNROUNDED values -- rounding both sides to 2 dp
#: first would put a legitimate boundary case a full unit apart and force a tolerance of 0.011,
#: which would then quietly accept a genuine 0.008 discrepancy. Cells the paper prints at coarser
#: precision (whole-number percentages in T7) are rounded in the builder to match what is printed,
#: and compare exactly.
#:
#: Known limit, stated rather than hidden: an ABSOLUTE tolerance is loose for cells the paper
#: prints in scientific notation (T8's p_min, T13's p values), where 0.005 is larger than the
#: quantity itself. Those cells are not currently doing any work a mis-scaled value could survive
#: -- a wrong p_min would be off by orders of magnitude, not by 0.004 -- but if a future table
#: turns on a small-magnitude number, this needs a relative mode.
DEFAULT_TOL = 0.005

#: Absorbs binary-representation error at an exact half-ULP boundary. Real case: T3's seed-2
#: k=256 delta is -0.235, which the paper correctly prints as -0.24, putting the difference at
#: exactly the tolerance. In float it lands at 0.00499999999999964 and passes by luck; the same
#: arithmetic ordered differently would give 0.00500000000000012 and fail. The slop makes the
#: boundary case deterministic rather than fortunate. It is nine orders of magnitude below the
#: tolerance, so it cannot mask a disagreement.
_FLOAT_SLOP = 1e-9


@dataclass(frozen=True)
class CellDiff:
    column: str
    computed: object
    published: object
    verdict: str  # match | MISMATCH | no-claim
    delta: float | None


@dataclass(frozen=True)
class TableDiff:
    table: Table
    cells: tuple[CellDiff, ...]

    @property
    def checked(self) -> int:
        return sum(c.verdict != "no-claim" for c in self.cells)

    @property
    def mismatches(self) -> tuple[CellDiff, ...]:
        return tuple(c for c in self.cells if c.verdict == "MISMATCH")

    @property
    def reproduced(self) -> bool:
        return self.checked > 0 and not self.mismatches


def _compare_cell(column: str, computed, published, tol: float) -> CellDiff:
    if published is None:
        return CellDiff(column, computed, published, "no-claim", None)
    if isinstance(computed, bool) or isinstance(published, bool):
        ok = bool(computed) == bool(published)
        return CellDiff(column, computed, published, "match" if ok else "MISMATCH", None)
    if isinstance(computed, (int, float)) and isinstance(published, (int, float)):
        delta = float(computed) - float(published)
        ok = abs(delta) <= tol + _FLOAT_SLOP
        return CellDiff(column, computed, published, "match" if ok else "MISMATCH", delta)
    ok = str(computed) == str(published)
    return CellDiff(column, computed, published, "match" if ok else "MISMATCH", None)


def diff_table(table: Table, tol: float = DEFAULT_TOL) -> TableDiff:
    cells = []
    for row in table.rows:
        for col, comp, pub in zip(table.columns, row.computed, row.published):
            cells.append(_compare_cell(f"{row.label} | {col}", comp, pub, tol))
    return TableDiff(table, tuple(cells))


def _fmt(v) -> str:
    """Signed, up to four decimals, trailing zeros trimmed but never below two.

    Two decimals is what the paper prints; the extra places matter for the p-value columns,
    where rounding to two would render 0.0106 and 0.0149 identically.
    """
    if v is None:
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != 0.0 and abs(v) < 0.001:
            return f"{v:+.1e}"  # p_min runs to 1e-12; fixed notation would render it as +0.00
        s = f"{v:+.4f}"
        while s.endswith("0") and len(s.split(".")[1]) > 2:
            s = s[:-1]
        return s
    return str(v)


def _row_lines(table: Table, row: Row, width: int, tol: float) -> list[str]:
    got = "  ".join(f"{_fmt(v):>12}" for v in row.computed)
    want = "  ".join(f"{_fmt(v):>12}" for v in row.published)
    marks = []
    for comp, pub in zip(row.computed, row.published):
        d = _compare_cell("", comp, pub, tol)
        marks.append({"match": ".", "MISMATCH": "X", "no-claim": "-"}[d.verdict])
    flag = "".join(f"{m:>14}" for m in marks)
    return [f"  {row.label:<{width}}  computed  {got}",
            f"  {'':<{width}}  paper     {want}",
            f"  {'':<{width}}            {flag}"]


def render(table: Table, tol: float = DEFAULT_TOL) -> str:
    """Human-readable block for one table: header, cells, verdict, caveats."""
    d = diff_table(table, tol)
    width = max([len(r.label) for r in table.rows] + [len(table.row_header)])
    head = f"{table.tid}  {table.label}   ({table.source})"
    out = ["=" * 100, head, table.title, "=" * 100,
           f"  {table.row_header:<{width}}            "
           + "  ".join(f"{c:>12}" for c in table.columns)]
    for row in table.rows:
        out += _row_lines(table, row, width, tol)
    out.append("")
    if d.mismatches:
        out.append(f"  VERDICT: MISMATCH -- {len(d.mismatches)} of {d.checked} checked cells "
                   f"differ by more than {tol}")
        for c in d.mismatches:
            out.append(f"    {c.column}: computed {_fmt(c.computed)}, "
                       f"paper {_fmt(c.published)}"
                       + (f", delta {c.delta:+.4f}" if c.delta is not None else ""))
    elif d.checked == 0:
        out.append("  VERDICT: NOTHING CHECKED -- the paper prints no values for this table")
    else:
        out.append(f"  VERDICT: reproduced -- {d.checked} cells match within {tol}")
    unchecked = len(d.cells) - d.checked
    if unchecked:
        out.append(f"  ({unchecked} cells carry no published value and were not checked)")
    for note in table.external_inputs:
        out.append(f"  EXTERNAL INPUT: {note}")
    for note in table.notes:
        out.append(f"  note: {note}")
    return "\n".join(out)


def summary(diffs) -> str:
    """One line per table plus a final tally.

    The no-claim count is reported alongside the reproduced count on purpose. A table whose
    values have been withdrawn from the draft scores as "reproduced" over the cells that remain,
    which is correct but flattering: T1 reads as reproduced only because five withdrawn cells are
    not checked. A reproduction rate computed over a table with a hole in it has to show the hole.
    """
    lines = ["", "=" * 100, "SUMMARY", "=" * 100]
    ok = no_claim_total = 0
    for d in diffs:
        no_claim = len(d.cells) - d.checked
        no_claim_total += no_claim
        if d.reproduced:
            ok += 1
            verdict = f"reproduced ({d.checked} cells)"
        elif d.checked == 0:
            verdict = "nothing checked"
        else:
            verdict = f"MISMATCH ({len(d.mismatches)}/{d.checked} cells)"
        suffix = f"   [{no_claim} no claim]" if no_claim else ""
        lines.append(f"  {d.table.tid:<4} {d.table.label:<26} {verdict}{suffix}")
    lines.append("")
    checked = sum(d.checked for d in diffs)
    lines.append(f"  {ok}/{len(diffs)} tables reproduce from the released surfaces "
                 f"({checked} cells checked, {checked - sum(len(d.mismatches) for d in diffs)} "
                 f"matching).")
    if no_claim_total:
        lines.append(f"  {no_claim_total} further cells carry no published value and were NOT "
                     f"checked -- a withdrawn or pending cell is not a reproduced one.")
    return "\n".join(lines)


def to_json(diffs) -> dict:
    """Machine-readable form of the same report."""
    return {
        "tables": [
            {
                "id": d.table.tid,
                "label": d.table.label,
                "source": d.table.source,
                "title": d.table.title,
                "reproduced": d.reproduced,
                "checked": d.checked,
                "columns": list(d.table.columns),
                "rows": [
                    {"label": r.label, "computed": list(r.computed),
                     "published": list(r.published)}
                    for r in d.table.rows
                ],
                "mismatches": [
                    {"cell": c.column, "computed": c.computed,
                     "published": c.published, "delta": c.delta}
                    for c in d.mismatches
                ],
                "external_inputs": list(d.table.external_inputs),
                "notes": list(d.table.notes),
            }
            for d in diffs
        ],
        "n_tables": len(diffs),
        "n_reproduced": sum(d.reproduced for d in diffs),
    }
