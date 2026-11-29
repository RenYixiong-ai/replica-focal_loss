"""Tests for the foundation layer: loss, quadrature, teacher and geometry.

These are the numerical primitives on which both the saddle solver and the
finite-dimensional experiments depend.  Everything is checked against finite
differences, independent quadrature routes or archived reference values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from focal_replica.geometry import (
    accuracy_from_order_parameters,
    alignment_derivatives,
    auc,
    auc_roc_integral,
    conditional_accuracies,
    marginal_identity,
)
from focal_replica.loss import (
    focal_d1,
    focal_d2,
    focal_dgamma_d1,
    focal_loss,
    force,
    h_max,
    prox,
    prox_deriv,
    prox_dgamma,
    weak_convexity_rho,
)
from focal_replica.paths import reference_path
from focal_replica.quadrature import GaussHermite
from focal_replica.teacher import bias_for_proportion, class_proportion, p_plus


@pytest.fixture(scope="module")
def gh():
    return GaussHermite(240)


def test_quadrature_normalised():
    for n in (40, 160):
        rule = GaussHermite(n)
        assert np.isclose(rule.w.sum(), 1.0, atol=1e-14)
        # E[x^2] = 1, E[x^4] = 3 for the standard normal
        assert np.isclose(np.sum(rule.w * rule.x**2), 1.0, atol=1e-12)
        assert np.isclose(np.sum(rule.w * rule.x**4), 3.0, atol=1e-11)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0, 5.0])
def test_loss_derivatives_finite_difference(gamma):
    u = np.linspace(-6.0, 6.0, 31)
    h = 1e-6
    d1_fd = (focal_loss(u + h, gamma) - focal_loss(u - h, gamma)) / (2 * h)
    d2_fd = (focal_d1(u + h, gamma) - focal_d1(u - h, gamma)) / (2 * h)
    assert np.allclose(focal_d1(u, gamma), d1_fd, atol=1e-8)
    assert np.allclose(focal_d2(u, gamma), d2_fd, atol=1e-8)
    # The positive force is minus the first derivative.
    assert np.allclose(force(u, gamma), -focal_d1(u, gamma))


def test_focusing_derivative_finite_difference():
    gamma = 2.0
    u = np.linspace(-5.0, 5.0, 21)
    h = 1e-6
    fd = (focal_d1(u, gamma + h) - focal_d1(u, gamma - h)) / (2 * h)
    assert np.allclose(focal_dgamma_d1(u, gamma), fd, atol=1e-9)


def test_force_bound():
    gamma = 3.0
    u = np.linspace(-80.0, 80.0, 20001)
    assert np.max(force(u, gamma)) <= h_max(gamma) + 1e-12
    assert np.all(force(u, gamma) > 0)


def test_prox_stationarity_and_derivative():
    gamma = 2.0
    V = 0.6
    omega = np.array([-4.0, -1.0, 0.0, 1.5, 3.0])
    u = prox(omega, V, gamma)
    residual = u - omega - V * force(u, gamma)
    assert np.max(np.abs(residual)) < 1e-12
    h = 1e-6
    d_fd = (prox(omega, V, gamma + h) - prox(omega, V, gamma - h)) / (2 * h)
    assert np.allclose(prox_dgamma(u, V, gamma), d_fd, atol=1e-8)
    # dP/domega follows from the implicit function theorem.
    assert np.allclose(prox_deriv(u, V, gamma), 1.0 / (1.0 + V * focal_d2(u, gamma)))


def test_weak_convexity_matches_dense_grid():
    gamma = 4.0
    rho = weak_convexity_rho(gamma)
    u = np.linspace(-80.0, 120.0, 400001)
    dense = max(0.0, -np.min(focal_d2(u, gamma)))
    assert rho == pytest.approx(dense, rel=1e-6, abs=1e-12)


def test_class_proportion_inversion(gh):
    for pi in (0.1, 0.3, 0.5, 0.7):
        B = bias_for_proportion(pi, 1.0, gh)
        assert class_proportion(B, 1.0, gh) == pytest.approx(pi, abs=1e-12)
    assert bias_for_proportion(0.5, 1.0, gh) == pytest.approx(0.0, abs=1e-12)


def test_conditional_accuracies_match_reference(gh):
    row = pd.read_csv(reference_path("theory_main.csv")).iloc[0]
    acc = conditional_accuracies(row.c, row.tau, row.r, row.B, gh)
    assert acc["A_pos"] == pytest.approx(row.A_pos, abs=1e-12)
    assert acc["A_neg"] == pytest.approx(row.A_neg, abs=1e-12)
    assert acc["accuracy"] == pytest.approx(row.accuracy, abs=1e-12)


def test_marginal_identity(gh):
    for c, tau in [(0.4, -1.2), (0.65, -1.7), (0.9, 0.3)]:
        ident = marginal_identity(c, tau, 1.0, -1.4, gh)
        assert abs(ident["difference"]) < 1e-12


def test_auc_two_independent_routes(gh):
    for c in (0.2, 0.5, 0.654, 0.8):
        direct = auc(c, 1.0, -1.4, gh)
        integrated = auc_roc_integral(c, 1.0, -1.4, gh, n_grid=4001, span=14.0)
        assert direct == pytest.approx(integrated, abs=3e-3)


def test_alignment_derivatives_finite_difference(gh):
    c, tau, r, B = 0.6, -1.3, 1.0, -1.4
    deriv = alignment_derivatives(c, tau, r, B, gh)
    h = 1e-6
    pos_c = conditional_accuracies(c + h, tau, r, B, gh)["A_pos"]
    neg_c = conditional_accuracies(c - h, tau, r, B, gh)["A_pos"]
    assert (pos_c - neg_c) / (2 * h) == pytest.approx(deriv["dApos_dc"], rel=1e-6)
    pos_t = conditional_accuracies(c, tau + h, r, B, gh)["A_pos"]
    neg_t = conditional_accuracies(c, tau - h, r, B, gh)["A_pos"]
    assert (pos_t - neg_t) / (2 * h) == pytest.approx(deriv["dApos_dtau"], rel=1e-6)
    # At fixed tau, improving the alignment raises both class-conditional rates.
    assert deriv["dApos_dc"] > 0 and deriv["dAneg_dc"] > 0


def test_accuracy_from_order_parameters(gh):
    out = accuracy_from_order_parameters(0.3377934785833656, 0.2669780879292235,
                                         -0.9185198526667938, 1.0,
                                         -1.384226261511804, gh)
    assert out["A_pos"] == pytest.approx(0.0924233328163309, abs=1e-12)
    assert out["c"] == pytest.approx(0.6537526340084916, abs=1e-12)
    assert out["tau"] == pytest.approx(-1.7776683421726025, abs=1e-12)
