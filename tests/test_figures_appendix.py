"""Tests for the appendix figure builders.

The six ``make_*`` functions are executed once (module-scoped fixture); the
remaining tests check the validity of the written PDF/PNG pairs and the
scientific sanity of every reference table that feeds a panel:

* the 63 RS points of A/B/C are locally stable (lambda_AT > 0, V*rho < 1);
* the phase atlas has the 987 pre-registered cells, two slices, and all
  AT/regularity values are finite exactly on the evaluable cells;
* the scalar-reference, force-moment, equal-norm and finite-size tables are
  complete and their bootstrap intervals bracket the means;
* the finite-size figure has the expected 2x3 panel grid: one intercept
  metric per bias at d=1600 (10 datasets) and 2x3x4x2 size cells
  (20 datasets each).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from focal_replica import paths
from focal_replica.figures import appendix

STEMS = (
    "fig_app_stability",
    "fig_app_stability_phase",
    "fig_app_scalar",
    "fig_app_moments",
    "fig_app_matched_controls",
    "fig_app_finite_size",
)
CASES = ("A", "B", "C")
MIN_PDF_BYTES = 4 * 1024


@pytest.fixture(scope="module")
def outputs():
    """Build all six appendix figures once and return ``{stem: [pdf, png]}``."""
    return appendix.make_all()


def test_public_api():
    for name in (
        "make_stability",
        "make_stability_phase",
        "make_scalar",
        "make_moments",
        "make_matched_controls",
        "make_finite_size",
        "make_all",
    ):
        assert callable(getattr(appendix, name))


def test_make_all_writes_valid_pdf_and_png(outputs):
    assert set(outputs) == set(STEMS)
    for stem in STEMS:
        pair = outputs[stem]
        assert len(pair) == 2
        pdf, png = pair
        assert pdf.name == f"{stem}.pdf"
        assert png.name == f"{stem}.png"
        assert pdf.parent == paths.FIGURES_DIR
        assert png.parent == paths.FIGURES_DIR
        assert pdf.is_file() and png.is_file()
        assert pdf.read_bytes()[:5] == b"%PDF-"
        assert pdf.stat().st_size > MIN_PDF_BYTES
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert png.stat().st_size > MIN_PDF_BYTES


def test_stability_curves():
    rs = pd.read_csv(paths.reference_path("theory_main.csv"))
    assert len(rs) == 63
    assert set(rs["case"]) == set(CASES)
    for case in CASES:
        g = rs[rs["case"] == case].sort_values("gamma")
        assert len(g) == 21
        np.testing.assert_allclose(g["gamma"].to_numpy(),
                                   np.arange(21) * 0.25)
    values = rs[["lambda_AT", "V_rho"]].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    # Local RS stability and the sufficient proximal-regularity condition.
    assert (rs["lambda_AT"] > 0.0).all()
    assert (rs["V_rho"] < 1.0).all()


def test_stability_phase_atlas():
    phase = pd.read_csv(paths.reference_path("appendix", "stability_phase.csv"))
    assert len(phase) == 987
    assert set(phase["slice"]) == {"alpha", "ridge"}
    assert set(phase["at_evaluable"]) <= {True, False}

    evaluable = phase[phase["at_evaluable"].astype(bool)]
    assert len(evaluable) == 701
    for column in ("lambda_AT_adaptive", "V_rho", "V", "m", "q", "b", "c",
                   "tau"):
        assert np.isfinite(evaluable[column].to_numpy(dtype=float)).all(), column
    assert (evaluable["lambda_AT_adaptive"] > 0.0).all()
    assert (evaluable["V_rho"] < 1.0).all()

    unverified = phase[~phase["at_evaluable"].astype(bool)]
    assert len(unverified) == 286
    assert unverified["lambda_AT_adaptive"].isna().all()
    assert unverified["V_rho"].isna().all()

    shapes = {"alpha": (24, 21), "ridge": (23, 21)}
    keys = {"alpha": "alpha", "ridge": "lam"}
    for kind, (n_levels, n_gammas) in shapes.items():
        group = phase[phase["slice"] == kind]
        levels = sorted(group[keys[kind]].unique())
        gammas = sorted(group["gamma"].unique())
        assert len(levels) == n_levels
        assert len(gammas) == n_gammas
        grid = group.pivot(index=keys[kind], columns="gamma",
                           values="lambda_AT_adaptive")
        assert grid.shape == (n_levels, n_gammas)
        # Finite AT values are exactly the cells on the verified branch.
        assert int(np.isfinite(grid.to_numpy(dtype=float)).sum()) == \
            int(group["at_evaluable"].sum())
    alpha_slice = phase[phase["slice"] == "alpha"]
    ridge_slice = phase[phase["slice"] == "ridge"]
    assert alpha_slice["lam"].nunique() == 1
    assert alpha_slice["lam"].iloc[0] == pytest.approx(0.1)
    assert ridge_slice["alpha"].nunique() == 1
    assert ridge_slice["alpha"].iloc[0] == pytest.approx(1.0)


def test_scalar_reference():
    scalar = pd.read_csv(paths.reference_path("appendix", "scalar_reference.csv"))
    moments = pd.read_csv(paths.reference_path("theory_moments.csv"))
    assert len(scalar) == 24
    assert set(scalar["case"]) == set(CASES)
    expected_gammas = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    for case in CASES:
        g = scalar[scalar["case"] == case].sort_values("gamma")
        assert len(g) == 8
        np.testing.assert_allclose(g["gamma"].to_numpy(), expected_gammas)
    for column in ("b_full", "b0_scalar", "k_ratio", "a_full", "a_ratio"):
        assert np.isfinite(scalar[column].to_numpy(dtype=float)).all(), column
    assert (scalar["k_ratio"] > 0.0).all()

    assert len(moments) == 63
    assert set(moments["case"]) == set(CASES)
    for column in ("M_ratio", "sqrtS_ratio", "delta", "S_M2", "Rinf"):
        assert np.isfinite(moments[column].to_numpy(dtype=float)).all(), column
    # Force-moment ratio correction used in panel (d).
    np.testing.assert_allclose(
        moments["delta"].to_numpy(dtype=float),
        moments["S_M2"].to_numpy(dtype=float)
        / moments["Rinf"].to_numpy(dtype=float) - 1.0,
        atol=1e-6)


def test_force_moments():
    moments = pd.read_csv(paths.reference_path("theory_moments.csv"))
    assert len(moments) == 63
    for case in CASES:
        g = moments[moments["case"] == case].sort_values("gamma")
        assert len(g) == 21
        np.testing.assert_allclose(g["gamma"].to_numpy(),
                                   np.arange(21) * 0.25)
    assert (moments["M_ratio"] > 0.0).all()
    assert (moments["sqrtS_ratio"] > 0.0).all()
    # Both normalised moments are equal to one at gamma = 0.
    baseline = moments[moments["gamma"] == 0.0]
    assert len(baseline) == 3
    np.testing.assert_allclose(baseline["M_ratio"], 1.0)
    np.testing.assert_allclose(baseline["sqrtS_ratio"], 1.0)


def test_matched_controls():
    norm = pd.read_csv(paths.reference_path("appendix",
                                           "matched_norm_statistics.csv"))
    tuning = pd.read_csv(paths.reference_path("appendix",
                                             "tuning_reanalysis.csv"))
    assert set(norm["case_id"]) == set(CASES)
    assert set(norm["quantity"]) == {"delta_tau", "recall_gain", "delta_c",
                                     "q_relative_error"}
    assert set(norm["gamma"]) == {1, 2, 3, 4, 5}
    assert ((norm["lo"] <= norm["mean"]) & (norm["mean"] <= norm["hi"])).all()
    for column in ("mean", "sd", "lo", "hi"):
        assert np.isfinite(norm[column].to_numpy(dtype=float)).all(), column

    assert set(tuning["case_id"]) == set(CASES)
    assert set(tuning["selection_metric"]) == {"balanced_error", "total_error"}
    balanced = tuning[tuning["selection_metric"] == "balanced_error"]
    assert len(balanced) == 15
    assert ((tuning["lo"] <= tuning["mean"])
            & (tuning["mean"] <= tuning["hi"])).all()


def test_finite_size_controls():
    stats = pd.read_csv(paths.reference_path(
        "appendix", "finite_size_core_statistics.csv"))
    assert len(stats) == 840
    assert set(stats["source"]) == {"balanced", "intercept", "size"}
    assert ((stats["lo"] <= stats["mean"]) & (stats["mean"] <= stats["hi"])).all()

    intercept = stats[stats["source"] == "intercept"]
    assert set(intercept["d"]) == {1600}
    assert set(intercept["pi"]) == {0.1}
    assert set(intercept["gamma"]) == {0.0, 2.0, 5.0}
    assert set(intercept["bias"]) == {"learn", "fix0"}
    assert set(intercept["n"]) == {10}
    for metric in ("A_pos", "accuracy"):
        for bias in ("learn", "fix0"):
            sub = intercept[(intercept["metric"] == metric)
                            & (intercept["bias"] == bias)]
            assert len(sub) == 3
            for column in ("mean", "lo", "hi"):
                assert np.isfinite(sub[column].to_numpy(dtype=float)).all()

    size = stats[stats["source"] == "size"]
    assert set(size["pi"]) == {0.1, 0.5}
    assert set(size["gamma"]) == {0.0, 2.0, 5.0}
    assert set(size["d"]) == {200, 400, 800, 1600}
    assert set(size["n"]) == {20}
    for metric in ("D_scale", "D_epsilon"):
        sub = size[size["metric"] == metric]
        assert len(sub) == 2 * 3 * 4
        for column in ("mean", "lo", "hi"):
            assert np.isfinite(sub[column].to_numpy(dtype=float)).all()

    # RS curves of panels (a),(d): 21 gamma points per control group.
    controls = pd.read_csv(paths.reference_path("theory_controls.csv"))
    assert len(controls) == 63
    assert set(controls["group"]) == {"balanced_learn", "minority_learn",
                                      "minority_fix0"}
    for group in ("minority_learn", "minority_fix0"):
        g = controls[controls["group"] == group].sort_values("gamma")
        assert len(g) == 21
        np.testing.assert_allclose(g["gamma"].to_numpy(),
                                   np.arange(21) * 0.25)
        for metric in ("A_pos", "accuracy"):
            assert np.isfinite(g[metric].to_numpy(dtype=float)).all()
    assert (controls["lambda_AT"] > 0.0).all()
    assert (controls["V_rho"] < 1.0).all()
