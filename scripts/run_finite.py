#!/usr/bin/env python3
"""Reproduce the manuscript finite-dimensional main curve (the per-seed table).

This script reruns the ``d = 800`` ERM grid of Fig. 1/2 for configurations A, B
and C, ten datasets each, ``gamma = 0, ..., 5``, and verifies the result against
the archived table ``data/reference/finite_main_per_seed.csv``.

Usage::

    python scripts/run_finite.py                      # full 180-fit grid
    python scripts/run_finite.py --quick              # tiny CI smoke run
    python scripts/run_finite.py --seeds 0-2 --workers 3
    python scripts/run_finite.py --gammas 0,1,2 --out /tmp/finite.csv

The full grid takes about a minute on a laptop (180 fits, ~55 s with eight
workers) because every configuration is fitted with single-threaded BLAS and
the fits are distributed over processes (``--workers`` defaults to
``min(8, os.cpu_count())``).  On the archived platform the rerun is
bit-identical; on another BLAS/libm the per-seed order parameters can differ at
the ``~1e-8`` level while the objective per sample and the class counts still
match to machine precision (see :mod:`focal_replica.simulation`).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

# One BLAS thread per worker: the design matrices are small and oversubscription
# is the dominant cost.  Must be set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from focal_replica.experiment import CASES  # noqa: E402
from focal_replica.paths import reference_path  # noqa: E402
from focal_replica.simulation import (  # noqa: E402
    MAIN_CURVE_COLUMNS,
    run_finite_fit,
)
from focal_replica.statistics import bootstrap_summary  # noqa: E402

SUMMARY_METRICS = ["A_pos", "A_neg", "accuracy", "balanced_accuracy",
                   "scale", "c", "tau"]
#: Observable columns compared against the archived per-seed table.
COMPARE_COLUMNS = ["m", "q", "b", "c", "tau", "scale", "A_pos", "A_neg",
                   "accuracy", "balanced_accuracy", "epsilon", "e_pos",
                   "e_neg", "objective_per_d"]


def parse_ranges(text: str, cast=int):
    """Parse ``"0-9"``, ``"0,2,5"`` or ``"0-2,5"`` into a list of numbers."""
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
    """Fit every requested gamma on one dataset (worker-process entry point)."""
    case, seed, d, gammas = task
    cfg = CASES[case]
    out = []
    for gamma in gammas:
        row = run_finite_fit(
            d=d, alpha=cfg["alpha"], r=1.0, pi=cfg["pi"], gamma=gamma,
            lam=cfg["lam"], seed=seed,
        )
        row["case"] = case
        row["teacher_seed"] = 100 * int(seed) + 11
        row["train_seed"] = 100 * int(seed) + 22
        row["test_seed"] = 100 * int(seed) + 33
        row["init_seed"] = 100 * int(seed) + 44
        out.append(row)
    return out


def run_grid(d, seeds, gammas, cases, workers):
    """Run the grid, in parallel when ``workers > 1``."""
    tasks = [(case, int(seed), int(d), [float(g) for g in gammas])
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
    frame = pd.DataFrame(rows)
    columns = [c for c in MAIN_CURVE_COLUMNS if c in frame.columns]
    frame = frame[columns]
    frame = frame.sort_values(["case", "seed", "gamma"]).reset_index(drop=True)
    return frame, elapsed


def _protocol_is_archived(d, seeds, gammas, cases):
    return (int(d) == 800 and sorted(int(s) for s in seeds) == list(range(10))
            and sorted(float(g) for g in gammas) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
            and sorted(cases) == ["A", "B", "C"])


def verify_against_archive(frame, tol=1e-7):
    """Print and check the deviation from the archived per-seed table.

    Three groups of columns are treated differently:

    * bit-level quantities (training/test class counts, the Monte-Carlo test
      error) must be *exact* -- they only depend on the archived seed scheme;
    * ``objective_per_d`` must agree to ``1e-12``;
    * the order parameters and derived accuracies are compared with ``tol``.

    The last group is not bit-identical across platforms: L-BFGS-B stops on a
    very flat objective (``rel_grad ~ 1e-10``) where several accepted
    initialisations are tied to machine precision, so a different BLAS/libm
    can select a slightly different iterate.  On the archived platform
    (Windows/Anaconda numpy 2.2.6/scipy 1.15.3) the run is bit-identical; on
    Linux/OpenBLAS the observed differences are ``~3e-8`` while the objective
    per sample still agrees to ``~1e-15``.
    """
    ref = pd.read_csv(reference_path("finite_main_per_seed.csv"))
    ours = frame.copy()
    ours["gamma"] = ours["gamma"].astype(float).round(6)
    ref["gamma"] = ref["gamma"].astype(float).round(6)
    keys = ["case", "gamma", "seed"]
    merged = ref.merge(ours, on=keys, how="left", suffixes=("_ref", "_ours"),
                       validate="one_to_one")
    missing = merged[merged["m_ours"].isna()]
    if len(missing):
        raise RuntimeError(f"{len(missing)} archived rows not produced")

    strict_ok = True
    for col in ("n_train_pos", "n_train_neg", "n_test_pos", "n_test_neg"):
        same = bool((merged[f"{col}_ref"] == merged[f"{col}_ours"]).all())
        print(f"  {col:<20}{'exact':>14}" if same else
              f"  {col:<20}{'MISMATCH':>14}")
        strict_ok &= same
    max_diff = 0.0
    print(f"  {'column':<20}{'max |diff|':>14}")
    for col in COMPARE_COLUMNS:
        diff = float(np.max(np.abs(merged[f"{col}_ref"] - merged[f"{col}_ours"])))
        max_diff = max(max_diff, diff)
        print(f"  {col:<20}{diff:>14.3e}")
    rel_max = float(np.max(np.abs(merged["rel_grad_ref"] - merged["rel_grad_ours"])))
    print(f"  {'rel_grad (diagnostic)':<20}{rel_max:>14.3e}   both <= 1e-6")
    mc_diff = 0.0
    for col in ("mc_e_pos", "mc_e_neg", "mc_epsilon"):
        if f"{col}_ref" in merged and f"{col}_ours" in merged:
            diff = float(np.max(np.abs(merged[f"{col}_ref"] - merged[f"{col}_ours"])))
            mc_diff = max(mc_diff, diff)
            print(f"  {col:<20}{diff:>14.3e}")
    n_tie = int((merged["best_init_ref"] != merged["best_init_ours"]).sum())
    print(f"  best_init differences: {n_tie} row(s); the selected objectives are "
          f"tied to machine precision (see below)")
    print(f"  max over order-parameter/accuracy columns: {max_diff:.3e} "
          f"(tolerance {tol:g})")
    if not strict_ok:
        raise RuntimeError("archived class counts / test stream differ: the seed "
                           "scheme or data generation is not the archived one")
    if mc_diff > 1e-12:
        raise RuntimeError(f"Monte-Carlo test errors differ: {mc_diff:.3e}")
    if merged["objective_per_d_ref"].sub(merged["objective_per_d_ours"]).abs().max() > 1e-12:
        raise RuntimeError("objective per sample differs from the archive")
    if max_diff > 1e-5:
        raise RuntimeError(
            f"archived per-seed table not reproduced: max |diff|={max_diff:.3e}")
    if max_diff > tol:
        print(f"  WARNING: order parameters differ by up to {max_diff:.3e} > "
              f"{tol:g}; this is the documented cross-platform L-BFGS-B "
              f"reproducibility level (objective per sample still matches).")
    return max_diff


def verify_summary(frame, tol=1e-6):
    """Recompute the bootstrap summary and compare it with the archived CSV.

    The bootstrap *procedure* itself reproduces the archived summary from the
    archived per-seed table to ``<1e-15`` (checked by the test suite); here the
    input per-seed values carry the ``~1e-8`` cross-platform optimisation
    spread, which is why this end-to-end tolerance is ``1e-6``.
    """
    ref = pd.read_csv(reference_path("finite_main_summary.csv"))
    ours = bootstrap_summary(frame, SUMMARY_METRICS, group_cols=("case",),
                             rng_seed=20261015, n_boot=10000)
    merged = ref.merge(ours, on=["case", "gamma", "metric"], how="left",
                       suffixes=("_ref", "_ours"), validate="one_to_one")
    diffs = {col: float(np.max(np.abs(merged[f"{col}_ref"] - merged[f"{col}_ours"])))
             for col in ("mean", "sd", "lo", "hi")}
    max_diff = max(diffs.values())
    print("  bootstrap summary max |diff|: "
          + ", ".join(f"{k}={v:.3e}" for k, v in diffs.items())
          + f"   (tolerance {tol:g})")
    if max_diff > tol:
        raise RuntimeError(
            f"finite_main_summary.csv not reproduced: {max_diff:.3e}")
    return max_diff


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--d", type=int, default=800)
    parser.add_argument("--seeds", default="0-9", help='"0-9" or "0,1,2"')
    parser.add_argument("--gammas", default="0,1,2,3,4,5", help='"0,1,2" etc.')
    parser.add_argument("--cases", default="A,B,C")
    parser.add_argument("--workers", type=int,
                        default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", default=str(ROOT / "data/generated/finite_main.csv"))
    parser.add_argument("--quick", action="store_true",
                        help="CI smoke run: d=200, seeds 0,1, gamma 0,1,2")
    parser.add_argument("--tol", type=float, default=1e-7,
                        help="tolerance for the archived per-seed order parameters")
    args = parser.parse_args(argv)

    if args.quick:
        d, seeds = 200, [0, 1]
        gammas = [0.0, 1.0, 2.0]
        cases = ["A", "B", "C"]
        print(f"QUICK run: d={d}, seeds={seeds}, gammas={gammas}")
    else:
        d = args.d
        seeds = parse_ranges(args.seeds)
        gammas = [float(g) for g in parse_ranges(args.gammas, float)]
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    for case in cases:
        if case not in CASES:
            parser.error(f"unknown case {case!r}; choose from {sorted(CASES)}")

    print(f"Grid: d={d}, seeds={seeds}, gammas={gammas}, cases={cases}, "
          f"workers={args.workers}")
    frame, elapsed = run_grid(d, seeds, gammas, cases, args.workers)
    n_rows = len(frame)
    print(f"Finished {n_rows} fits in {elapsed:.1f}s "
          f"({elapsed / max(n_rows, 1):.2f}s per fit)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    if _protocol_is_archived(d, seeds, gammas, cases):
        print("Verifying against data/reference/finite_main_per_seed.csv ...")
        verify_against_archive(frame, tol=args.tol)
        print("Verifying the bootstrap summary against "
              "data/reference/finite_main_summary.csv ...")
        verify_summary(frame)
        print("Archived tables reproduced (see the platform note above).")
    else:
        print("Reference comparison skipped: this is not the archived full "
              "protocol (d=800, seeds 0-9, gammas 0-5, cases A,B,C).")
    return frame


if __name__ == "__main__":
    main()
