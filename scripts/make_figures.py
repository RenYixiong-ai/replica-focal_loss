#!/usr/bin/env python3
"""Rebuild the figures of the manuscript from the archived reference data.

The figure functions live in :mod:`focal_replica.figures` and read only the
compact tables in ``data/reference``.  No training and no saddle-point solves
are performed here, so the full figure set is rebuilt in seconds.

Examples
--------
Rebuild everything::

    python scripts/make_figures.py

Rebuild only the main-text figures::

    python scripts/make_figures.py --only main

List the available figures::

    python scripts/make_figures.py --list
"""
from __future__ import annotations

import argparse
import sys
import time
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: Figure groups and the function suffixes inside the figure modules.
GROUPS = {
    "main": [
        "schematic",
        "macro_response",
        "performance_validation",
    ],
    "appendix": [
        "stability",
        "stability_phase",
        "scalar",
        "moments",
        "matched_controls",
        "finite_size",
    ],
}

MODULES = {"main": "focal_replica.figures.main",
           "appendix": "focal_replica.figures.appendix"}


def _run(group: str, names: list[str]) -> list[Path]:
    module = import_module(MODULES[group])
    written: list[Path] = []
    for name in names:
        func = getattr(module, f"make_{name}")
        t0 = time.time()
        paths = func()
        paths = [Path(p) for p in (paths if isinstance(paths, (list, tuple)) else [paths])]
        written.extend(paths)
        dt = time.time() - t0
        for path in paths:
            size = path.stat().st_size
            print(f"  [{dt:6.2f}s] {path.relative_to(ROOT)}  ({size/1024:.1f} kB)")
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("all", "main", "appendix"), default="all",
                        help="which figure group to rebuild (default: all)")
    parser.add_argument("--list", action="store_true", help="list the figure names and exit")
    args = parser.parse_args(argv)

    if args.list:
        for group, names in GROUPS.items():
            print(f"{group}:")
            for name in names:
                print(f"  fig_{name}" if group == "main" else f"  fig_app_{name}")
        return 0

    groups = list(GROUPS) if args.only == "all" else [args.only]
    print(f"Rebuilding figures into {ROOT / 'figures'} ...")
    written: list[Path] = []
    for group in groups:
        print(f"[{group}]")
        written.extend(_run(group, GROUPS[group]))

    print(f"\n{len(written)} files written into {ROOT / 'figures'}")
    bad = [p for p in written if p.stat().st_size < 2000 or p.suffix == ".pdf"
           and p.read_bytes()[:5] != b"%PDF-"]
    if bad:
        print("WARNING: suspicious outputs:", [str(p) for p in bad])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
