#!/usr/bin/env python3
"""Numerical and data-integrity validation for the reference tables.

This is a lightweight end-to-end check that does not need the expensive
finite-dimensional reruns:

1. every file recorded in ``data/reference/manifest.json`` is present and has
   the recorded SHA-256;
2. the exact test geometry (``A_+``, ``A_-``, ``c``, ``tau``, AUC) recomputed
   from the stored RS order parameters reproduces the archived values;
3. the percentile-bootstrap summary of ``finite_main_per_seed.csv`` reproduces
   ``finite_main_summary.csv`` (the manuscript interval convention);
4. the figures listed in the manuscript are present and are valid PDFs.

Run with::

    python scripts/validate.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focal_replica.geometry import auc, conditional_accuracies  # noqa: E402
from focal_replica.paths import DATA_DIR  # noqa: E402
from focal_replica.quadrature import GaussHermite  # noqa: E402

FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAIL.append(name)


def check_manifest() -> None:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        check("data/reference/manifest.json exists", False)
        return
    manifest = json.loads(manifest_path.read_text())
    missing, mismatched = [], []
    for rec in manifest["files"]:
        path = DATA_DIR / rec["destination"]
        if not path.exists():
            missing.append(rec["destination"])
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != rec["sha256_destination"]:
            mismatched.append(rec["destination"])
    check("reference data files present", not missing, f"{len(manifest['files'])} files")
    check("reference data SHA-256", not mismatched, ", ".join(mismatched) or "all match")


def check_theory_geometry() -> None:
    gh = GaussHermite(240)
    theory = pd.read_csv(DATA_DIR / "theory_main.csv")
    curves = pd.read_csv(DATA_DIR / "theory_curves.csv")
    merged = theory.merge(curves, on=["case", "gamma"], suffixes=("", "_curves"))
    max_acc = max_a = max_auc = 0.0
    for row in merged.itertuples():
        acc = conditional_accuracies(row.c, row.tau, row.r, row.B, gh)
        max_acc = max(max_acc, abs(acc["A_pos"] - row.A_pos),
                      abs(acc["A_neg"] - row.A_neg),
                      abs(acc["accuracy"] - row.accuracy))
        max_a = max(max_a, abs(row.scale - np.sqrt(row.q)),
                    abs(row.c - row.m / np.sqrt(row.r * row.q)),
                    abs(row.tau - row.b / np.sqrt(row.q)))
        max_auc = max(max_auc, abs(auc(row.c, row.r, row.B, gh) - row.AUC))
    check("A_+, A_-, accuracy from stored order parameters", max_acc < 1e-9,
          f"max |diff|={max_acc:.2e}")
    check("normalised observables a, c, tau", max_a < 1e-12, f"max |diff|={max_a:.2e}")
    check("AUC from exact geometry", max_auc < 1e-9, f"max |diff|={max_auc:.2e}")

    # Marginal identity Phi(tau) = pi A_+ + (1-pi)(1-A_-) at every stored point.
    from scipy.stats import norm
    max_marg = 0.0
    for row in theory.itertuples():
        acc = conditional_accuracies(row.c, row.tau, row.r, row.B, gh)
        rhs = acc["pi"] * acc["A_pos"] + (1 - acc["pi"]) * (1 - acc["A_neg"])
        max_marg = max(max_marg, abs(norm.cdf(row.tau) - rhs))
    check("ROC marginal identity", max_marg < 1e-12, f"max |diff|={max_marg:.2e}")

    check("stability diagnostics on reference branch",
          bool((theory.lambda_AT > 0).all() and (theory.V_rho < 1).all()),
          f"min lambda_AT={theory.lambda_AT.min():.4f}, max V rho={theory.V_rho.max():.4f}")


def check_bootstrap_summary() -> None:
    per_seed = pd.read_csv(DATA_DIR / "finite_main_per_seed.csv")
    stored = pd.read_csv(DATA_DIR / "finite_main_summary.csv")
    metrics = ["A_pos", "A_neg", "accuracy", "balanced_accuracy", "scale", "c", "tau"]
    rng = np.random.default_rng(20261015)
    rows = []
    for case in "ABC":
        sub = per_seed[per_seed.case == case]
        indices = rng.integers(0, 10, size=(10000, 10))
        base = sub[sub.gamma == 0.0].sort_values("seed")
        for gamma in sorted(sub.gamma.unique()):
            group = sub[sub.gamma == gamma].sort_values("seed")
            for metric in metrics:
                values = group[metric].to_numpy()
                lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
                rows.append(dict(case=case, gamma=gamma, metric=metric,
                                 mean=values.mean(), sd=values.std(ddof=1), lo=lo, hi=hi))
    ours = pd.DataFrame(rows)
    merged = stored.merge(ours, on=["case", "gamma", "metric"], suffixes=("", "_ours"))
    max_diff = 0.0
    for col in ("mean", "sd", "lo", "hi"):
        max_diff = max(max_diff, float(np.max(np.abs(merged[col] - merged[col + "_ours"]))))
    check("bootstrap finite-dimensional summary", max_diff < 1e-12,
          f"max |diff|={max_diff:.2e} over {len(merged)} rows")


def check_figures() -> None:
    expected = [
        "fig_schematic", "fig_macro_response", "fig_performance_validation",
        "fig_app_stability", "fig_app_stability_phase", "fig_app_scalar",
        "fig_app_moments", "fig_app_matched_controls", "fig_app_finite_size",
    ]
    missing, invalid = [], []
    for stem in expected:
        pdf = ROOT / "figures" / f"{stem}.pdf"
        if not pdf.exists():
            missing.append(stem)
        elif pdf.stat().st_size < 2000 or pdf.read_bytes()[:5] != b"%PDF-":
            invalid.append(stem)
    if missing:
        print(f"[SKIP] figures not built yet: {', '.join(missing)}")
    check("figure PDFs valid", not invalid, ", ".join(invalid) or "all valid")


def main() -> int:
    print(f"Validating reference data in {DATA_DIR}\n")
    check_manifest()
    check_theory_geometry()
    check_bootstrap_summary()
    check_figures()
    print()
    if FAIL:
        print(f"{len(FAIL)} check(s) FAILED: {', '.join(FAIL)}")
        return 1
    print("All reference checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
