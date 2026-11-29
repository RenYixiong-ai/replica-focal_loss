"""Acceptance tests for the main-text figure builders (Figure 1--3).

Run from the repository root with ``PYTHONPATH=src``::

    MPLCONFIGDIR=/tmp/mpl python3 -m pytest tests/test_figures_main.py -q

The tests build the three figures once, check the PDF/PNG output files, and
verify the data pipelines: the finite-dimensional means lie inside their stored
pointwise intervals, the fixed-alignment and moment-derived curves used in
figures 2(a)/(c) are finite and agree with the archived derived tables, and the
ROC/working-point ingredients of figure 3(a) are consistent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from focal_replica.geometry import fixed_alignment_recall
from focal_replica.paths import reference_path
from focal_replica.figures import main as figmain

STEMS = (
    figmain.STEM_SCHEMATIC,
    figmain.STEM_MACRO_RESPONSE,
    figmain.STEM_PERFORMANCE_VALIDATION,
)


@pytest.fixture(scope="module")
def outputs() -> dict[str, list]:
    """Build every main-text figure once and return the written paths."""
    return figmain.make_all()


# ---------------------------------------------------------------------------
# output files
# ---------------------------------------------------------------------------
def test_make_all_returns_every_stem(outputs):
    assert set(outputs) == set(STEMS)
    for stem, paths in outputs.items():
        assert len(paths) == 2, stem
        assert [p.suffix for p in paths] == [".pdf", ".png"]
        for path in paths:
            assert path.exists(), path
            assert path.parent.name == "figures", path


def test_pdfs_are_valid_and_not_empty(outputs):
    for stem, paths in outputs.items():
        pdf = next(p for p in paths if p.suffix == ".pdf")
        raw = pdf.read_bytes()
        assert raw[:5] == b"%PDF-", stem
        assert len(raw) > 4096, f"{stem}: {len(raw)} bytes"
        assert pdf.stat().st_size == len(raw)


def test_png_previews_are_valid(outputs):
    for stem, paths in outputs.items():
        png = next(p for p in paths if p.suffix == ".png")
        raw = png.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", stem
        assert len(raw) > 1024, stem


# ---------------------------------------------------------------------------
# figure 2 data: theory curves, finite means, contractions
# ---------------------------------------------------------------------------
def test_theory_curves_shape_and_finiteness():
    theory = figmain.load_theory_curves()
    assert len(theory) == 63
    assert set(theory["case"]) == set(figmain.CASES)
    for column in ("c", "tau", "A_pos", "A_neg"):
        assert np.isfinite(theory[column].to_numpy()).all(), column
    # 21 gamma values per case, shared by the three configurations
    per_case = theory.groupby("case")["gamma"].nunique()
    assert (per_case == 21).all()
    gammas = theory[theory["case"] == "A"]["gamma"].to_numpy()
    assert np.isclose(np.diff(gammas), 0.25).all()


def test_finite_means_lie_inside_stored_intervals():
    piv = figmain.finite_pivot()
    assert len(piv) == 18  # 3 cases x gamma = 0,1,...,5
    assert set(piv["case"]) == set(figmain.CASES)
    assert (piv["gamma"].to_numpy() == np.tile([0, 1, 2, 3, 4, 5], 3)).all()
    for metric in ("c", "tau", "A_pos", "A_neg", "scale"):
        mean = piv[f"mean_{metric}"].to_numpy()
        lo = piv[f"lo_{metric}"].to_numpy()
        hi = piv[f"hi_{metric}"].to_numpy()
        assert np.isfinite(mean).all(), metric
        assert np.isfinite(lo).all() and np.isfinite(hi).all(), metric
        assert (lo <= mean + 1e-15).all(), metric
        assert (mean <= hi + 1e-15).all(), metric
        assert (lo <= hi).all(), metric


def test_tau_grid_maxima_are_interior():
    """The open circles of figure 2(b) sit at the maxima of the RS curves."""
    theory = figmain.load_theory_curves()
    for case in figmain.CASES:
        d = theory[theory["case"] == case].sort_values("gamma")
        i = int(np.argmax(d["tau"].to_numpy()))
        assert 0 < i < len(d) - 1, case
        assert d["tau"].to_numpy()[i] >= d["tau"].to_numpy()[i - 1]
        assert d["tau"].to_numpy()[i] >= d["tau"].to_numpy()[i + 1]


def test_contraction_ratios_start_at_one():
    contraction = figmain.load_contraction()
    first = contraction[np.isclose(contraction["gamma"], 0.0)]
    assert len(first) == 3
    assert np.allclose(first["a_ratio"].to_numpy(), 1.0)
    assert np.allclose(first["b_abs_ratio"].to_numpy(), 1.0)
    for column in ("a_ratio", "b_abs_ratio"):
        assert np.isfinite(contraction[column].to_numpy()).all(), column


# ---------------------------------------------------------------------------
# figure 2(c): fixed-alignment diagnostic
# ---------------------------------------------------------------------------
def test_fixed_alignment_curve_is_finite_and_consistent():
    fixed = figmain.fixed_alignment_curve()
    theory = figmain.load_theory_curves()
    stored = pd.read_csv(reference_path("appendix", "fixed_alignment_A.csv"))

    assert np.isfinite(fixed[["gamma", "c", "tau", "A_pos_full",
                              "A_pos_fixed", "diff_pp"]].to_numpy()).all()
    # c0 is the gamma=0 replica-symmetric alignment of case A
    a_curves = theory[theory["case"] == figmain.FOCUS_CASE].sort_values("gamma")
    assert fixed["c"].iloc[0] == a_curves["c"].iloc[0]
    assert np.all(fixed["c"] == fixed["c"].iloc[0])
    # the full-solution recall is exactly the theory_curves column
    assert np.allclose(fixed["A_pos_full"].to_numpy(),
                       a_curves["A_pos"].to_numpy(), atol=1e-12)
    # independent archive of the same diagnostic (computed with scipy quad)
    assert np.allclose(fixed["A_pos_fixed"].to_numpy(),
                       stored["A_pos_fixedc"].to_numpy(), atol=1e-10)
    assert np.allclose(fixed["gamma"].to_numpy(),
                       stored["gamma"].to_numpy(), atol=1e-12)
    # the appendix's diff_pp column is 100 * (A_pos_full - A_pos_fixed); it
    # vanishes at gamma = 0 and is a small (sub-0.1 pp) diagnostic elsewhere
    assert np.allclose(fixed["diff_pp"].to_numpy(),
                       stored["diff_pp"].to_numpy(), atol=1e-10)
    at_zero = fixed[np.isclose(fixed["gamma"], 0.0)]
    assert np.allclose(at_zero["diff_pp"].to_numpy(), 0.0, atol=1e-10)
    assert np.abs(fixed["diff_pp"].to_numpy()).max() < 0.1
    assert np.abs(fixed["diff_pp"].to_numpy()).max() > 0.01


def test_fixed_alignment_matches_geometry_helper_directly():
    fixed = figmain.fixed_alignment_curve()
    theory = figmain.load_theory_curves()
    theory_main = figmain.load_theory_main()
    c0 = float(theory[theory["case"] == figmain.FOCUS_CASE]["c"].iloc[0])
    ref = theory_main[(theory_main["case"] == figmain.FOCUS_CASE)
                      & np.isclose(theory_main["gamma"], 0.0)].iloc[0]
    direct = fixed_alignment_recall(c0, fixed["tau"].to_numpy(),
                                    r=figmain.TEACHER_R, B=float(ref["B"]))
    assert np.allclose(direct, fixed["A_pos_fixed"].to_numpy(), atol=1e-14)


# ---------------------------------------------------------------------------
# figure 2(a) inset data: alignment-force moment deficit
# ---------------------------------------------------------------------------
def test_alignment_delta_curves_are_finite_and_consistent():
    delta = figmain.alignment_delta_curves()
    assert len(delta) == 63
    assert np.isfinite(delta["delta_pct"].to_numpy()).all()
    assert np.isfinite(delta["delta_from_moments_pct"].to_numpy()).all()
    assert np.allclose(delta["delta_pct"].to_numpy(),
                       delta["delta_from_moments_pct"].to_numpy(), atol=1e-10)
    # the alignment force stays below its asymptotic value: delta_gamma < 0,
    # with a force deficit of at most a few tens of percent (inset range)
    assert (delta["delta_pct"].to_numpy() < 0).all()
    assert np.abs(delta["delta_pct"].to_numpy()).max() < 20.0


def test_optional_delta_inset_is_renderable():
    """The optional older-layout inset of figure 2(a) is drawable and finite."""
    import matplotlib.pyplot as plt

    moments = figmain.load_theory_moments()
    fig, ax = plt.subplots()
    try:
        figmain._draw_delta_inset(ax, moments)
        inset = ax.child_axes[0]
        lines = inset.get_lines()
        assert lines
        for line in lines:
            assert np.isfinite(line.get_xdata()).all()
            assert np.isfinite(line.get_ydata()).all()
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# figure 3: ROC construction and matched operating points
# ---------------------------------------------------------------------------
def test_roc_panel_ingredients_are_finite():
    roc = figmain.load_roc_per_seed()
    for gamma in figmain.ROC_GAMMAS:
        d = roc[(roc["case_id"] == figmain.FOCUS_CASE)
                & np.isclose(roc["gamma"], gamma)]
        assert d["seed"].nunique() == 20
        curves = []
        for _, grp in d.groupby("seed"):
            grp = grp.sort_values("fpr")
            curves.append(np.interp(
                figmain.FPR_GRID,
                np.maximum(grp["fpr"].to_numpy(), 1e-12),
                grp["tpr"].to_numpy(), left=0.0, right=1.0))
        curves = np.vstack(curves)
        assert curves.shape == (20, figmain.FPR_GRID.size)
        assert np.isfinite(curves).all()
        mean = curves.mean(axis=0)
        sd = curves.std(axis=0, ddof=1)
        assert np.isfinite(mean).all() and np.isfinite(sd).all()
        assert (sd >= 0).all()
        # the FL=CE curves are nearly identical in the ROC: the band is thin
        assert np.median(sd) < 0.05


def test_matched_working_points_are_near_the_target():
    conf = figmain.load_confusion_counts()
    for gamma in figmain.ROC_GAMMAS:
        default = figmain.confusion_rows(conf, figmain.FOCUS_CASE, gamma, None)
        matched = figmain.confusion_rows(conf, figmain.FOCUS_CASE, gamma,
                                     figmain.TARGET_FPR)
        assert len(default) == 20
        assert len(matched) == 20
        assert np.isfinite(default[["fpr", "tpr"]].to_numpy()).all()
        assert np.isfinite(matched[["fpr", "tpr"]].to_numpy()).all()
        mean_fpr = matched["fpr"].mean()
        assert abs(mean_fpr - figmain.TARGET_FPR) < 0.005
        # the default-threshold points are not matched (figure 3a contrast)
        assert not np.isclose(default["fpr"].mean(), mean_fpr, atol=2e-3)


def test_matched_difference_intervals_are_ordered():
    matched = figmain.load_matched_diff().set_index("case")
    assert set(matched.index) == set(figmain.CASES)
    for case in figmain.CASES:
        row = matched.loc[case]
        assert row["matched_lo"] <= row["matched_mean"] <= row["matched_hi"]
        assert row["default_lo"] <= row["default_mean"] <= row["default_hi"]
        assert row["n"] == 20
        # figure 3(b) plots the difference in percentage points
        assert np.isfinite(100.0 * row["matched_mean"])


# ---------------------------------------------------------------------------
# figure 1: schematic sample points
# ---------------------------------------------------------------------------
def test_schematic_points_are_finite_and_imbalanced():
    points = np.load(reference_path("schematic", "scatter_points.npz"))
    assert set(points.files) == {"neg", "pos"}
    neg, pos = points["neg"], points["pos"]
    for name, arr in (("neg", neg), ("pos", pos)):
        assert arr.ndim == 2 and arr.shape[1] == 2, name
        assert np.isfinite(arr).all(), name
        assert (np.abs(arr) <= 1.5).all(), name
    # the illustrative data set is class imbalanced (minority in blue)
    assert pos.shape[0] < neg.shape[0]
