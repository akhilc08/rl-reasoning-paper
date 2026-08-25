#!/usr/bin/env python
"""Regenerate every numbered table in the paper from the released sampling surfaces.

Each table is recomputed from raw per-problem `(n, c)`, paired on `problem_id`, printed
alongside the values currently in the `.tex` source, and diffed cell by cell. The exit status
is 0 when every table reproduces and 1 when any cell disagrees, so this is usable as a check
in CI or as a pre-submission gate.

    python scripts/reproduce.py --dir /path/to/surfaces
    python scripts/reproduce.py --dir /path/to/surfaces --table T4 --table T7
    python scripts/reproduce.py --dir /path/to/surfaces --json repro.json
    python scripts/reproduce.py --list
    python scripts/reproduce.py --dir /path/to/surfaces --verify-checksums

The surfaces are the artifact described in `docs/artifact/release-spec.md`; the manifest of
what must be present is `passk/release/manifest.py`. This script never touches the network.

Relation to `scripts/report_surfaces.py`: that script regenerates the results tables in
`docs/STATUS.md` as free-form output. This one targets `paper/` specifically and asserts
against the published values rather than only printing them.
"""
from __future__ import annotations

import argparse
import json
import sys

from passk.release import loader, manifest
from passk.release.report import DEFAULT_TOL, diff_table, render, summary, to_json
from passk.release.tables import BUILDERS, NON_NUMERIC, REQUIRED_SURFACES, build


def _list_tables() -> str:
    lines = ["Numbered tables reproduced by this script:"]
    for tid, fn in BUILDERS.items():
        doc = (fn.__doc__ or "").strip().splitlines()
        lines.append(f"  {tid:<4} {doc[0] if doc else fn.__name__}")
    lines.append("")
    lines.append("Run with --dir to compute them and diff against the published values.")
    lines.append("")
    lines.append("Paper tables with nothing recomputable:")
    for label, (src, why) in NON_NUMERIC.items():
        lines.append(f"  {label:<14} ({src})")
        lines.append(f"                 {why}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None,
                    help="directory holding the surface parquets "
                         "(default: $PASSK_SURFACE_DIR)")
    ap.add_argument("--table", action="append", dest="tables", metavar="ID",
                    help="table id to reproduce, repeatable (default: all). See --list.")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOL,
                    help=f"absolute tolerance per cell (default {DEFAULT_TOL})")
    ap.add_argument("--json", metavar="PATH", help="also write the report as JSON")
    ap.add_argument("--list", action="store_true", help="list table ids and exit")
    ap.add_argument("--verify-checksums", action="store_true",
                    help="check local parquets against the manifest before reproducing")
    ap.add_argument("--sensitivity", action="store_true",
                    help="instead of reproducing tables, sweep the headline over every "
                         "defensible protocol and report the spread "
                         "(see passk/release/sensitivity.py)")
    a = ap.parse_args(argv)

    if a.list:
        print(_list_tables())
        return 0

    try:
        directory = loader.resolve_dir(a.dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    missing = loader.missing_surfaces(directory, REQUIRED_SURFACES)
    if missing:
        print(f"error: {len(missing)} required surface(s) not found in {directory}:",
              file=sys.stderr)
        for name in missing:
            print(f"  {manifest.SURFACES[name].filename}"
                  f"   <- {manifest.SURFACES[name].source_uri}", file=sys.stderr)
        print("\nSee docs/artifact/release-spec.md for how to obtain them.", file=sys.stderr)
        return 2

    if a.verify_checksums:
        print("checksum verification against passk/release/manifest.py")
        bad = 0
        for name, verdict in manifest.verify_checksums(directory, REQUIRED_SURFACES).items():
            if verdict != "ok":
                bad += 1
            print(f"  {name:<32} {verdict}")
        if bad:
            print(f"\nerror: {bad} surface(s) do not match the manifest; the numbers below "
                  f"would not be the paper's.", file=sys.stderr)
            return 2
        print()

    if a.sensitivity:
        from passk.release.sensitivity import arms_from_manifest, sweep

        base_arm, rl_arm = arms_from_manifest(directory)
        result = sweep(base_arm, rl_arm)
        print(result.report())
        if a.json:
            result.frame.to_csv(a.json, index=False)
            print(f"\n  wrote {a.json} ({len(result.frame)} protocols)")
        return 0

    tables = build(a.tables, directory)
    diffs = []
    for table in tables:
        print(render(table, a.tolerance))
        print()
        diffs.append(diff_table(table, a.tolerance))

    print(summary(diffs))

    if a.json:
        payload = to_json(diffs)
        payload["surface_dir"] = str(directory)
        payload["tolerance"] = a.tolerance
        with open(a.json, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"\n  wrote {a.json}")

    return 0 if all(d.reproduced for d in diffs) else 1


if __name__ == "__main__":
    sys.exit(main())
