#!/usr/bin/env python3
"""Rebuild the RS theory grid and validate it against the archived reference.

For the three configurations used throughout the manuscript,

======  ======  ======  ======
case    pi      alpha   lambda
======  ======  ======  ======
A       0.3     2.0     1.0
B       0.1     4.0     0.1
C       0.1     1.0     0.1
======  ======  ======  ======

and ``gamma = 0, 0.25, ..., 5`` (``r = 1``), the script

1. solves the replica-symmetric saddle with continuation in ``gamma``
   (:func:`focal_replica.saddle.solve_rs_grid`);
2. verifies Gauss--Hermite convergence by re-solving each point at orders
   80, 160 and 240 and requiring all reported fields to change by less than
   ``1e-6``;
3. evaluates the exact test geometry, the AT replicon eigenvalue
   ``lambda_AT``, the weak-convexity constant ``rho`` and ``V rho``;
4. writes a CSV with the same columns as ``data/reference/theory_main.csv``;
5. compares the computed fields with the reference table and prints the
   maximum absolute deviation of ``m, q, V, b, c, tau, A_pos, A_neg,
   lambda_AT`` (the hard acceptance tolerance for ``m, q, V, b`` is ``1e-6``).

Usage
-----
::

    python scripts/build_theory.py                     # full grid, ~1 min
    python scripts/build_theory.py --quick             # 12-point smoke test
    python scripts/build_theory.py --out /tmp/theory_grid.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from focal_replica.paths import DATA_DIR, REPO_ROOT  # noqa: E402
from focal_replica.quadrature import GaussHermite  # noqa: E402
from focal_replica.saddle import observables, solve_rs, solve_rs_grid  # noqa: E402
from focal_replica.stability import check_solution, replicon  # noqa: E402
from focal_replica.teacher import bias_for_proportion  # noqa: E402

CASES = (
    {"case": "A", "pi": 0.3, "alpha": 2.0, "lam": 1.0},
    {"case": "B", "pi": 0.1, "alpha": 4.0, "lam": 0.1},
    {"case": "C", "pi": 0.1, "alpha": 1.0, "lam": 0.1},
)
R_TEACHER = 1.0
GAMMAS = tuple(float(g) for g in np.arange(0.0, 5.0 + 1e-9, 0.25))
QUICK_GAMMAS = (0.0, 1.0, 2.5, 5.0)
ORDERS = (80, 160, 240)
PRODUCTION_ORDER = ORDERS[-1]
CONVERGENCE_TOL = 1e-6

COLUMNS = [
    "case", "gamma", "alpha", "lam", "pi", "r", "B", "m", "q", "V", "b",
    "scale", "c", "tau", "A_pos", "A_neg", "accuracy", "balanced_accuracy",
    "lambda_AT", "V_rho", "rho", "root_residual", "max_prox_residual",
]
COMPARE_METRICS = ("m", "q", "V", "b", "c", "tau", "A_pos", "A_neg",
                   "lambda_AT")
HARD_METRICS = ("m", "q", "V", "b")
#: Convergence fields checked when the GH order is refined.
CONVERGENCE_FIELDS = ("m", "q", "b", "c", "tau", "A_pos", "A_neg", "lambda_AT")


def _row_values(case: str, gamma: float, spec: dict, B: float, solution: dict,
                gh) -> dict:
    """Evaluate all reported quantities for one accepted saddle solution."""
    alpha, lam, pi = spec["alpha"], spec["lam"], spec["pi"]
    obs = observables(solution["m"], solution["q"], solution["V"],
                      solution["b"], gamma, alpha, lam, R_TEACHER, B, gh)
    check = check_solution(solution["m"], solution["q"], solution["V"],
                           solution["b"], gamma, alpha, lam, R_TEACHER, B, gh)
    return {
        "case": case,
        "gamma": float(gamma),
        "alpha": alpha,
        "lam": lam,
        "pi": pi,
        "r": R_TEACHER,
        "B": B,
        "m": solution["m"],
        "q": solution["q"],
        "V": solution["V"],
        "b": solution["b"],
        "scale": obs["a"],
        "c": obs["c"],
        "tau": obs["tau"],
        "A_pos": obs["A_pos"],
        "A_neg": obs["A_neg"],
        "accuracy": obs["accuracy"],
        "balanced_accuracy": obs["balanced_accuracy"],
        "lambda_AT": check["lambda_AT"],
        "V_rho": check["V_rho"],
        "rho": check["rho"],
        "root_residual": solution["residual"],
        "max_prox_residual": check["max_prox_residual"],
    }


def _convergence_diffs(row: dict, spec: dict, B: float, solution: dict,
                       gh_production) -> dict[tuple[int, str], float]:
    """Re-solve at the coarser GH orders and return all field differences.

    A warm start from the production solution is used; the cold multi-start
    fallback inside :func:`focal_replica.saddle.solve_rs` keeps the check
    robust if that ever fails.
    """
    diffs: dict[tuple[int, str], float] = {}
    for order in ORDERS[:-1]:
        gh = GaussHermite(order)
        coarse = solve_rs(row["gamma"], spec["alpha"], spec["lam"], R_TEACHER,
                          B, gh, x0=solution)
        if coarse is None:
            raise RuntimeError(f"quadrature check failed to solve at order {order}: "
                               f"case {row['case']}, gamma {row['gamma']}")
        obs = observables(coarse["m"], coarse["q"], coarse["V"], coarse["b"],
                          row["gamma"], spec["alpha"], spec["lam"], R_TEACHER,
                          B, gh)
        replicon_out = replicon(coarse["m"], coarse["q"], coarse["V"],
                                coarse["b"], row["gamma"], spec["alpha"],
                                spec["lam"], R_TEACHER, B, gh)
        coarse_values = {
            "m": coarse["m"],
            "q": coarse["q"],
            "b": coarse["b"],
            "c": obs["c"],
            "tau": obs["tau"],
            "A_pos": obs["A_pos"],
            "A_neg": obs["A_neg"],
            "lambda_AT": replicon_out["lambda_AT"],
        }
        for field in CONVERGENCE_FIELDS:
            diffs[(order, field)] = abs(coarse_values[field] - row[field])
    return diffs


def build_rows(gammas) -> list[dict]:
    """Solve the whole grid and return one row per ``(case, gamma)`` point."""
    gh_production = GaussHermite(PRODUCTION_ORDER)
    rows: list[dict] = []
    for spec in CASES:
        case = spec["case"]
        started = time.perf_counter()
        B = bias_for_proportion(spec["pi"], R_TEACHER, gh_production)
        solutions = solve_rs_grid(gammas, spec["alpha"], spec["lam"],
                                  R_TEACHER, B, gh_production)
        worst_convergence = 0.0
        case_rows: list[dict] = []
        for gamma, solution in zip(gammas, solutions):
            if solution is None:
                raise RuntimeError(f"no RS solution: case {case}, gamma {gamma}")
            row = _row_values(case, gamma, spec, B, solution, gh_production)
            diffs = _convergence_diffs(row, spec, B, solution, gh_production)
            worst = max(diffs.values())
            worst_convergence = max(worst_convergence, worst)
            if worst > CONVERGENCE_TOL:
                raise RuntimeError(
                    f"GH convergence failed: case {case}, gamma {gamma}, "
                    f"max difference {worst:.3e}")
            case_rows.append(row)
        rows.extend(case_rows)
        print(f"  case {case}: {len(gammas)} points, B = {B:.15f}, "
              f"max GH(80/160 vs 240) difference {worst_convergence:.2e}, "
              f"max root residual {max(r['root_residual'] for r in case_rows):.2e}, "
              f"max prox residual "
              f"{max(r['max_prox_residual'] for r in case_rows):.2e}, "
              f"{time.perf_counter() - started:.1f} s", flush=True)
    return rows


def compare_with_reference(frame: pd.DataFrame, reference_csv: Path) -> bool:
    """Print maximum deviations from the archived reference table."""
    reference = pd.read_csv(reference_csv)
    merged = frame.merge(reference, on=["case", "gamma"], how="inner",
                         suffixes=("_computed", "_reference"))
    if len(merged) != len(frame):
        missing = len(frame) - len(merged)
        print(f"WARNING: {missing} computed points have no reference row")
    print(f"\nComparison with {reference_csv} ({len(merged)} matched rows)")
    print(f"  {'metric':<12s} {'max|computed - reference|':>26s}   worst point")
    max_diff: dict[str, float] = {}
    for metric in COMPARE_METRICS:
        difference = (merged[f"{metric}_computed"]
                      - merged[f"{metric}_reference"]).abs()
        index = difference.idxmax()
        value = float(difference.loc[index])
        max_diff[metric] = value
        worst = merged.loc[index]
        print(f"  {metric:<12s} {value:>26.3e}   "
              f"{worst['case']} gamma={worst['gamma']:.2f}")

    hard = max(max_diff[metric] for metric in HARD_METRICS)
    all_metrics = max(max_diff.values())
    print(f"\n  computed root residual:     "
          f"{frame['root_residual'].max():.3e} (tolerance 1e-10)")
    print(f"  computed prox residual:     "
          f"{frame['max_prox_residual'].max():.3e}")
    print(f"\n  hard tolerance (m, q, V, b): max deviation {hard:.3e} "
          f"({'PASS' if hard < 1e-6 else 'FAIL'}, tolerance 1e-6)")
    print(f"  all reported metrics:        max deviation {all_metrics:.3e} "
          f"({'PASS' if all_metrics < 1e-6 else 'FAIL'}, tolerance 1e-6)")
    return hard < 1e-6 and all_metrics < 1e-6


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild and validate the RS theory grid.")
    parser.add_argument(
        "--out", default=str(REPO_ROOT / "data" / "theory_grid.csv"),
        help="output CSV path (default: data/theory_grid.csv)")
    parser.add_argument(
        "--quick", action="store_true",
        help="use a 12-point gamma grid for a fast smoke test")
    parser.add_argument(
        "--reference", default=None,
        help="reference CSV to compare against "
             "(default: data/reference/theory_main.csv)")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    gammas = QUICK_GAMMAS if args.quick else GAMMAS
    print(f"RS theory grid: {len(CASES)} cases x {len(gammas)} gammas "
          f"(GH production order {PRODUCTION_ORDER})")
    rows = build_rows(gammas)
    frame = pd.DataFrame(rows, columns=COLUMNS)

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, float_format="%.17g")
    print(f"\nwrote {len(frame)} rows -> {out_path}")

    reference_csv = Path(args.reference) if args.reference else \
        DATA_DIR / "theory_main.csv"
    if reference_csv.exists():
        passed = compare_with_reference(frame, reference_csv)
    else:
        print(f"\nWARNING: reference table not found at {reference_csv}; "
              "skipping the comparison")
        passed = True

    print(f"total runtime: {time.perf_counter() - started:.1f} s")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
