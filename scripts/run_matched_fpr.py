#!/usr/bin/env python3
"""Rerun the matched-FPR protocol (validation-selected low-FPR operating points).

For each configuration A, B, C and each seed the script trains the focal-loss
ERM model at ``gamma = 0`` and ``gamma = 2`` on the *same* dataset, selects a
test threshold on the validation negatives only, and evaluates the test
confusion counts at nominal false-positive rates ``0.005, 0.01, 0.02, 0.05,
0.1`` as well as at the raw ``0`` threshold.

.. note::
   This is a fresh protocol, not a bit-identical rerun of the archived
   matched-FPR experiment.  The archived run derived its random streams from
   SHA-256 role namespaces; here the main-protocol scheme is used
   (teacher/train/init streams ``100*seed + {11,22,44}``, validation stream
   ``100*seed + 33`` and a fresh test stream ``100*seed + 55``).  The protocol
   and the output columns match; the realised numbers differ by design from
   ``data/reference/matched_fpr/confusion_counts.csv``.

Usage::

    python scripts/run_matched_fpr.py                 # full protocol
    python scripts/run_matched_fpr.py --quick         # tiny CI smoke run
    python scripts/run_matched_fpr.py --seeds 1000-1002 --workers 2
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from focal_replica.experiment import (  # noqa: E402
    CASES,
    CONFUSION_COLUMNS,
    matched_fpr_dataset,
)


def parse_ranges(text: str, cast=int):
    """Parse ``"1000-1019"``, ``"0,2,5"`` or ``"0-2,5"`` into a list."""
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            values.extend(range(int(lo), int(hi) + 1))
        else:
            values.append(cast(part))
    return values


def _run_dataset(task):
    """Worker-process entry point: one ``(case, seed)`` dataset."""
    case_id, seed, d, gammas, target_fprs = task
    return matched_fpr_dataset(case_id, seed, d=d, gammas=gammas,
                               target_fprs=target_fprs)


def run_protocol(d, seeds, gammas, target_fprs, cases, workers):
    """Run the matched-FPR protocol, in parallel when ``workers > 1``."""
    tasks = [(case, int(seed), int(d), [float(g) for g in gammas],
              [float(t) for t in target_fprs])
             for case in cases for seed in seeds]
    t0 = time.perf_counter()
    if workers and workers > 1:
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with mp.get_context(method).Pool(processes=int(workers)) as pool:
            chunks = pool.map(_run_dataset, tasks, chunksize=1)
        rows = [row for chunk in chunks for row in chunk]
    else:
        rows = [row for task in tasks for row in _run_dataset(task)]
    elapsed = time.perf_counter() - t0
    frame = pd.DataFrame(rows, columns=CONFUSION_COLUMNS)
    frame = frame.sort_values(["case_id", "seed", "gamma", "target_fpr"],
                              na_position="first").reset_index(drop=True)
    return frame, elapsed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--d", type=int, default=1600)
    parser.add_argument("--seeds", default="1000-1019")
    parser.add_argument("--gammas", default="0,2")
    parser.add_argument("--target-fprs", default="0.005,0.01,0.02,0.05,0.1")
    parser.add_argument("--cases", default="A,B,C")
    parser.add_argument("--workers", type=int,
                        default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", default=str(ROOT / "data/generated/matched_fpr.csv"))
    parser.add_argument("--quick", action="store_true",
                        help="CI smoke run: d=400, one case, seed 1000, gamma 0,2")
    args = parser.parse_args(argv)

    if args.quick:
        d, seeds, cases = 400, [1000], ["A"]
        gammas = [0.0, 2.0]
        target_fprs = [0.02, 0.05]
        print(f"QUICK run: d={d}, seeds={seeds}, cases={cases}, "
              f"gammas={gammas}, target_fprs={target_fprs}")
    else:
        d = args.d
        seeds = parse_ranges(args.seeds)
        gammas = [float(g) for g in parse_ranges(args.gammas, float)]
        target_fprs = [float(t) for t in parse_ranges(args.target_fprs, float)]
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    for case in cases:
        if case not in CASES:
            parser.error(f"unknown case {case!r}; choose from {sorted(CASES)}")

    print(f"Grid: d={d}, seeds={seeds}, cases={cases}, gammas={gammas}, "
          f"target_fprs={target_fprs}, workers={args.workers}")
    frame, elapsed = run_protocol(d, seeds, gammas, target_fprs, cases,
                                  args.workers)
    print(f"Finished {len(frame)} rows in {elapsed:.1f}s")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    # Cheap structural sanity checks (the protocol is fresh, so no bitwise
    # comparison with the archive is meaningful).
    if (frame["n"] <= 0).any():
        raise RuntimeError("empty test set encountered")
    if frame["tpr"].isna().any() or frame["fpr"].isna().any():
        raise RuntimeError("missing class in a test set")
    raw = frame[frame["target_fpr"].isna()]
    print(f"Raw-threshold rows: {len(raw)} (threshold should be 0.0); "
          f"{'OK' if bool((raw['threshold'] == 0.0).all()) else 'FAIL'}")
    return frame


if __name__ == "__main__":
    main()
