"""Tests for the replica-symmetric saddle and local-stability layer.

Coverage
--------
* proximal and derivative identities of the scalar focal proximal map;
* the four closed saddle equations (:func:`focal_replica.saddle.rs_residual`)
  vanish at the archived reference solutions and are mathematically equivalent
  to the seven-variable system of the archived independent solver;
* the continuation solver reproduces every archived reference row;
* Gauss--Hermite convergence at orders 80/160/240;
* the exact test geometry (:func:`focal_replica.saddle.observables`), the
  output-force moments and the local stability diagnostics (AT replicon and
  ``V rho < 1``) at all 63 reference points.

The reference table ``data/reference/theory_main.csv`` is the archived RS grid
for configurations A, B and C on ``gamma = 0, 0.25, ..., 5``.  The tests are
skipped with an explanatory message if that table is missing from the data
directory (e.g. in a stripped-down checkout).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root

from focal_replica.loss import (
    focal_d1,
    focal_d2,
    force,
    prox,
    prox_deriv,
    weak_convexity_rho,
)
from focal_replica.paths import DATA_DIR
from focal_replica.quadrature import GaussHermite
from focal_replica.saddle import (
    node_fields,
    observables,
    output_moments,
    rs_residual,
    solve_rs,
    solve_rs_grid,
)
from focal_replica.stability import check_solution, regularity, replicon
from focal_replica.teacher import bias_for_proportion, class_proportion, teacher_channel

GAMMAS = tuple(float(g) for g in np.arange(0.0, 5.0 + 1e-9, 0.25))
CASES = {
    "A": {"pi": 0.3, "alpha": 2.0, "lam": 1.0},
    "B": {"pi": 0.1, "alpha": 4.0, "lam": 0.1},
    "C": {"pi": 0.1, "alpha": 1.0, "lam": 0.1},
}
R_TEACHER = 1.0
REFERENCE_CSV = DATA_DIR / "theory_main.csv"
MOMENTS_CSV = DATA_DIR / "theory_moments.csv"
FIELDS = ("m", "q", "V", "b")


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    """The archived RS reference grid, or a skip if it is unavailable."""
    if not REFERENCE_CSV.exists():
        pytest.skip(f"reference table not available: {REFERENCE_CSV}")
    return pd.read_csv(REFERENCE_CSV)


@pytest.fixture(scope="module")
def gh() -> GaussHermite:
    """Production quadrature rule used by the archived solutions."""
    return GaussHermite(240)


@pytest.fixture(scope="module")
def production(reference, gh) -> dict:
    """Continuation solutions at the production GH order, one grid per case."""
    grids = {}
    for case, spec in CASES.items():
        rows = reference[reference["case"] == case].sort_values("gamma")
        B = bias_for_proportion(spec["pi"], R_TEACHER, gh)
        grids[case] = (
            B,
            solve_rs_grid(tuple(rows["gamma"]), spec["alpha"], spec["lam"],
                          R_TEACHER, B, gh),
        )
    return grids


def _reference_row(reference: pd.DataFrame, case: str, gamma: float):
    rows = reference[(reference["case"] == case) & (reference["gamma"] == gamma)]
    assert len(rows) == 1
    return rows.iloc[0]


def _reported_values(solution: dict, gamma: float, spec: dict, B: float,
                     gh) -> dict:
    """Saddle, geometry and replicon values that enter the theory table."""
    geometry = observables(solution["m"], solution["q"], solution["V"],
                           solution["b"], gamma, spec["alpha"], spec["lam"],
                           R_TEACHER, B, gh)
    stability = replicon(solution["m"], solution["q"], solution["V"],
                         solution["b"], gamma, spec["alpha"], spec["lam"],
                         R_TEACHER, B, gh)
    return {
        "m": solution["m"],
        "q": solution["q"],
        "b": solution["b"],
        "c": geometry["c"],
        "tau": geometry["tau"],
        "A_pos": geometry["A_pos"],
        "A_neg": geometry["A_neg"],
        "lambda_AT": stability["lambda_AT"],
    }


def _seven_variable_residual(x7, gamma: float, alpha: float, lam: float,
                             r: float, B: float, gh) -> np.ndarray:
    """Independent transcription of the archived seven-variable RS system.

    This deliberately re-derives the node averages from the foundation
    primitives instead of calling :func:`focal_replica.saddle.node_fields`, so
    that the algebraic equivalence with the four closed equations can be
    checked as a separate code path.  The variables are
    ``(m, q, V, b, hm, hq, hV)`` with
    ``hm = alpha <f^* f_out>``, ``hq = alpha <f_out^2>``,
    ``hV = -alpha <d f_out / d omega>``.
    """
    m, q, V, b, hm, hq, hV = (float(v) for v in x7)
    if q <= 0.0 or V <= 0.0 or m * m > r * q * (1.0 + 1e-12):
        return np.full(7, 1.0e6)
    om = np.sqrt(q) * np.asarray(gh.x, dtype=float) + b
    channel = teacher_channel(m, q, r, B, gh)
    Zp, Zm, fp, fm = channel["Zp"], channel["Zm"], channel["fp"], channel["fm"]
    up = prox(om, V, gamma)
    um = prox(-om, V, gamma)
    gp = force(up, gamma)
    gm = -force(um, gamma)
    d2p = focal_d2(up, gamma)
    d2m = focal_d2(um, gamma)
    dgp = -d2p / (1.0 + V * d2p)
    dgm = -d2m / (1.0 + V * d2m)
    w = np.asarray(gh.w, dtype=float)
    Em = float(np.sum(w * (Zp * fp * gp + Zm * fm * gm)))
    Eq = float(np.sum(w * (Zp * gp * gp + Zm * gm * gm)))
    EV = float(-np.sum(w * (Zp * dgp + Zm * dgm)))
    Eb = float(np.sum(w * (Zp * gp + Zm * gm)))
    return np.array([
        m - r * V * hm,
        q - V * V * (hq + r * hm * hm),
        V - 1.0 / (lam + hV),
        hm - alpha * Em,
        hq - alpha * Eq,
        hV - alpha * EV,
        Eb,
    ])


def _solve_seven(gamma: float, alpha: float, lam: float, r: float, B: float,
                 gh, seed: int = 0, tries: int = 4):
    """Solve the seven-variable system from generic starts (test helper).

    The deterministic start uses the strong-regularisation estimate
    ``V ~ 1/lambda`` and moderate conjugate fields; random multiplicative
    jitter supplies the remaining multi-start diversity.
    """
    rng = np.random.default_rng(seed)
    base = np.array([0.5, 0.8, 1.0 / lam, 0.0, 0.3, 0.4, 0.2])
    starts = [base]
    for _ in range(int(tries)):
        starts.append(np.abs(base * (1.0 + 0.5 * rng.standard_normal(7))) + 1e-4)
    best = None
    for start in starts:
        try:
            with np.errstate(all="ignore"):
                result = root(
                    lambda x: _seven_variable_residual(x, gamma, alpha, lam, r,
                                                       B, gh),
                    start, method="hybr", options={"maxfev": 8000})
        except (ValueError, FloatingPointError):
            continue
        if not np.all(np.isfinite(result.x)):
            continue
        residual = float(np.max(np.abs(
            _seven_variable_residual(result.x, gamma, alpha, lam, r, B, gh))))
        if residual < 1e-9 and (best is None or residual < best[1]):
            best = (result.x.copy(), residual)
    return best


def test_prox_derivative_identities():
    """Stationarity and envelope identities of the scalar proximal map."""
    for gamma in (0.0, 1.0, 3.0):
        V = 0.5
        assert V * weak_convexity_rho(gamma) < 1.0
        omega = np.array([-4.0, -0.5, 0.0, 1.2, 3.0])
        u = prox(omega, V, gamma)
        # Stationarity: u - omega - V h(u) = 0.
        assert np.max(np.abs(u - omega - V * force(u, gamma))) < 1e-12
        # force = -ell' and dP/domega = 1 / (1 + V ell'').
        assert np.allclose(force(u, gamma), -focal_d1(u, gamma))
        derivative = prox_deriv(u, V, gamma)
        assert np.allclose(derivative, 1.0 / (1.0 + V * focal_d2(u, gamma)))
        # (P' - 1) = -V ell'' / (1 + V ell''), used in the AT replicon.
        assert np.allclose(derivative - 1.0,
                           -V * focal_d2(u, gamma) * derivative)
        # Finite-difference check of the proximal derivative.
        step = 1e-6
        finite_difference = (prox(omega + step, V, gamma)
                             - prox(omega - step, V, gamma)) / (2.0 * step)
        assert np.allclose(finite_difference, derivative, atol=1e-7)


def test_node_fields_envelope_identities(reference, gh):
    """Output responses equal the stationarity ratio and their derivatives agree."""
    for case in ("A", "C"):
        row = _reference_row(reference, case, 2.5)
        fields = node_fields(row.m, row.q, row.V, row.b, row.gamma, row.r,
                             row.B, gh)
        # f_out = (P_V - omega)/V = h(prox) and d f_out/d omega = (P'-1)/V.
        assert np.allclose(fields["gp"], (fields["up"] - fields["om"]) / row.V,
                           atol=1e-12)
        assert np.allclose(fields["gm"], (-fields["um"] - fields["om"]) / row.V,
                           atol=1e-12)
        assert np.allclose(
            fields["dgp"],
            (prox_deriv(fields["up"], row.V, row.gamma) - 1.0) / row.V,
            atol=1e-12)


def test_residual_vanishes_at_reference_ce_solutions(reference, gh):
    """The four closed equations are satisfied at the archived gamma=0 saddles."""
    ce = reference[reference["gamma"] == 0.0]
    assert len(ce) == 3
    for row in ce.itertuples():
        residual = rs_residual((row.m, row.q, row.V, row.b), 0.0, row.alpha,
                               row.lam, row.r, row.B, gh)
        assert residual.shape == (4,)
        assert np.max(np.abs(residual)) < 1e-8


@pytest.mark.parametrize("case", sorted(CASES))
def test_residual_vanishes_on_reference_grid(case, reference, gh):
    """The archived reference rows satisfy the four closed equations."""
    rows = reference[reference["case"] == case]
    assert len(rows) == len(GAMMAS)
    worst = max(float(np.max(np.abs(
        rs_residual((row.m, row.q, row.V, row.b), row.gamma, row.alpha,
                    row.lam, row.r, row.B, gh))))
        for row in rows.itertuples())
    assert worst < 1e-8


@pytest.mark.parametrize("case,gamma", [("A", 0.0), ("B", 0.0), ("C", 0.0),
                                        ("A", 2.5), ("B", 2.5), ("C", 2.5)])
def test_four_equation_system_equivalent_to_seven_variable(case, gamma,
                                                          reference, gh):
    """The closed 4-variable residual is algebraically the archived 7-variable one."""
    row = _reference_row(reference, case, gamma)
    fields = node_fields(row.m, row.q, row.V, row.b, row.gamma, row.r, row.B, gh)
    hm = row.alpha * fields["Em"]
    hq = row.alpha * fields["Eq"]
    hV = row.alpha * fields["EV"]
    x7 = np.array([row.m, row.q, row.V, row.b, hm, hq, hV])

    residual7 = _seven_variable_residual(x7, row.gamma, row.alpha, row.lam,
                                        row.r, row.B, gh)
    residual4 = rs_residual((row.m, row.q, row.V, row.b), row.gamma, row.alpha,
                            row.lam, row.r, row.B, gh)
    assert np.max(np.abs(residual7)) < 1e-8
    # Componentwise equivalence: the first two equations are identical and the
    # susceptibility equations differ only by the positive rescaling V(lam+hV).
    assert residual7[0] == pytest.approx(residual4[0], abs=1e-10)
    assert residual7[1] == pytest.approx(residual4[1], abs=1e-10)
    assert residual7[2] == pytest.approx(
        -row.V * residual4[2] / (row.lam + hV), abs=1e-8)


@pytest.mark.parametrize("case", sorted(CASES))
def test_seven_variable_solver_agrees_with_four_equation_solver(case, reference,
                                                                gh):
    """A cold solve of the archived 7-variable system reaches the same saddle."""
    row = _reference_row(reference, case, 0.0)
    solved = _solve_seven(row.gamma, row.alpha, row.lam, row.r, row.B, gh)
    assert solved is not None
    vector, residual = solved
    assert residual < 1e-9
    for index, field in enumerate(FIELDS):
        assert vector[index] == pytest.approx(getattr(row, field), abs=1e-6)


@pytest.mark.parametrize("case", sorted(CASES))
def test_solve_rs_reproduces_reference_grid(case, reference, gh, production):
    """Continuation solves the whole branch and reproduces the archived rows."""
    spec = CASES[case]
    rows = reference[reference["case"] == case].sort_values("gamma")
    B, solutions = production[case]
    assert B == pytest.approx(bias_for_proportion(spec["pi"], R_TEACHER, gh),
                              abs=1e-12)
    assert len(solutions) == len(GAMMAS)
    assert all(solution is not None for solution in solutions)
    for row, solution in zip(rows.itertuples(), solutions):
        assert solution["success"]
        assert solution["residual"] < 1e-10
        for field in FIELDS:
            assert solution[field] == pytest.approx(getattr(row, field), abs=1e-6)
        geometry = observables(solution["m"], solution["q"], solution["V"],
                               solution["b"], row.gamma, spec["alpha"],
                               spec["lam"], R_TEACHER, B, gh)
        assert geometry["c"] == pytest.approx(row.c, abs=1e-6)
        assert geometry["tau"] == pytest.approx(row.tau, abs=1e-6)


@pytest.mark.parametrize("case", sorted(CASES))
def test_quadrature_convergence_orders_80_160_240(case, reference, gh, production):
    """Every reported field is GH-order converged to < 1e-6 on the whole branch."""
    spec = CASES[case]
    rows = reference[reference["case"] == case].sort_values("gamma")
    B, production_solutions = production[case]
    coarse_rules = {order: GaussHermite(order) for order in (80, 160)}
    worst = 0.0
    for row, production_solution in zip(rows.itertuples(), production_solutions):
        assert production_solution is not None
        production_values = _reported_values(production_solution, row.gamma,
                                             spec, B, gh)
        for order, coarse_rule in coarse_rules.items():
            coarse = solve_rs(row.gamma, spec["alpha"], spec["lam"],
                              R_TEACHER, B, coarse_rule,
                              x0=production_solution)
            assert coarse is not None
            coarse_values = _reported_values(coarse, row.gamma, spec, B,
                                             coarse_rule)
            for field in production_values:
                difference = abs(production_values[field]
                                 - coarse_values[field])
                worst = max(worst, difference)
                assert difference < 1e-6, (
                    f"case {case}, gamma {row.gamma}, order {order}, "
                    f"field {field}: GH difference {difference:.3e}")
    assert worst < 1e-6


def test_local_stability_at_all_reference_points(reference, gh):
    """All archived points are locally RS stable and proximally regular."""
    assert len(reference) == 63
    worst_at = float("inf")
    worst_regularity = worst_residual = 0.0
    for row in reference.itertuples():
        check = check_solution(row.m, row.q, row.V, row.b, row.gamma,
                               row.alpha, row.lam, row.r, row.B, gh)
        assert check["lambda_AT"] > 0.0
        assert check["V_rho"] < 1.0
        assert check["stable"]
        assert check["lambda_AT"] == pytest.approx(row.lambda_AT, abs=1e-9)
        assert check["V_rho"] == pytest.approx(row.V_rho, abs=1e-9)
        worst_at = min(worst_at, check["lambda_AT"])
        worst_regularity = max(worst_regularity, check["V_rho"])
        worst_residual = max(worst_residual, check["residual"])
    # No reference point is close to either stability boundary.
    assert worst_at > 0.1
    assert worst_regularity < 0.99
    assert worst_residual < 1e-8


def test_observables_reproduce_reference_and_identities(reference, gh):
    """Exact test geometry from the stored order parameters matches the archive."""
    for row in reference.itertuples():
        obs = observables(row.m, row.q, row.V, row.b, row.gamma, row.alpha,
                          row.lam, row.r, row.B, gh)
        assert obs["c"] == pytest.approx(row.c, abs=1e-9)
        assert obs["tau"] == pytest.approx(row.tau, abs=1e-9)
        assert obs["a"] == pytest.approx(row.scale, abs=1e-9)
        assert obs["A_pos"] == pytest.approx(row.A_pos, abs=1e-9)
        assert obs["A_neg"] == pytest.approx(row.A_neg, abs=1e-9)
        assert obs["accuracy"] == pytest.approx(row.accuracy, abs=1e-9)
        assert obs["balanced_accuracy"] == pytest.approx(row.balanced_accuracy,
                                                         abs=1e-9)
        # Aggregation identities of the classification error rates.
        assert obs["accuracy"] == pytest.approx(
            obs["pi"] * obs["A_pos"] + (1.0 - obs["pi"]) * obs["A_neg"], abs=1e-12)
        assert obs["balanced_accuracy"] == pytest.approx(
            0.5 * (obs["A_pos"] + obs["A_neg"]), abs=1e-12)
        assert obs["epsilon"] == pytest.approx(1.0 - obs["accuracy"], abs=1e-12)
        assert obs["e_pos"] == pytest.approx(1.0 - obs["A_pos"], abs=1e-12)
        assert obs["e_neg"] == pytest.approx(1.0 - obs["A_neg"], abs=1e-12)
        assert class_proportion(row.B, row.r, gh) == pytest.approx(obs["pi"],
                                                                   abs=1e-12)


def test_output_moments_against_reference_table(reference, gh):
    """The output-force moments reproduce the archived moment table."""
    if not MOMENTS_CSV.exists():
        pytest.skip(f"moment table not available: {MOMENTS_CSV}")
    moments = pd.read_csv(MOMENTS_CSV)
    for case in ("A", "B", "C"):
        rows = reference[reference["case"] == case].sort_values("gamma")
        first = rows.iloc[0]
        baseline = output_moments(first.m, first.q, first.V, first.b, 0.0,
                                  first.alpha, first.r, first.B, gh)
        raw = output_moments(first.m, first.q, first.V, first.b, 0.0,
                             first.alpha, first.r, first.B, gh)
        # Without a CE reference the ratios are unity and the direct and
        # saddle-identity moment evaluations agree.
        assert raw["M_ratio"] == 1.0 and raw["sqrtS_ratio"] == 1.0
        assert raw["M_error"] < 1e-9 and raw["S_error"] < 1e-9
        for row in rows.itertuples():
            moment = output_moments(row.m, row.q, row.V, row.b, row.gamma,
                                    row.alpha, row.r, row.B, gh,
                                    reference_moments=(baseline["M"],
                                                       baseline["S"]))
            archived = moments[(moments["case"] == case)
                               & (moments["gamma"] == row.gamma)].iloc[0]
            assert moment["M_error"] < 1e-9
            assert moment["S_error"] < 1e-9
            assert moment["M_ratio"] == pytest.approx(archived.M_ratio,
                                                      abs=1e-9)
            assert moment["sqrtS_ratio"] == pytest.approx(archived.sqrtS_ratio,
                                                          abs=1e-9)
            assert moment["S_M2"] == pytest.approx(archived.S_M2, abs=1e-9)


def test_solver_is_deterministic(reference, gh):
    """Cold multi-start solves and grid continuation are reproducible."""
    row = _reference_row(reference, "B", 0.0)
    first = solve_rs(0.0, row.alpha, row.lam, row.r, row.B, gh, seed=0)
    second = solve_rs(0.0, row.alpha, row.lam, row.r, row.B, gh, seed=0)
    assert first is not None and second is not None
    for field in FIELDS:
        assert first[field] == second[field]
    B = bias_for_proportion(CASES["C"]["pi"], R_TEACHER, gh)
    short_grid = (0.0, 2.5, 5.0)
    grid_first = solve_rs_grid(short_grid, CASES["C"]["alpha"],
                               CASES["C"]["lam"], R_TEACHER, B, gh)
    grid_second = solve_rs_grid(short_grid, CASES["C"]["alpha"],
                                CASES["C"]["lam"], R_TEACHER, B, gh)
    for left, right in zip(grid_first, grid_second):
        assert left is not None and right is not None
        for field in FIELDS:
            assert left[field] == right[field]


def test_zero_bias_residual_component():
    """Without a learned intercept the last equation is simply b = 0."""
    gh = GaussHermite(160)
    x = (0.3, 0.5, 0.8, -0.4)
    residual = rs_residual(x, 1.0, 2.0, 1.0, 1.0, -1.4, gh, bias=False)
    assert residual[3] == pytest.approx(-0.4, abs=1e-15)
    check = regularity(*x, 1.0, gh)
    assert check["rho"] == pytest.approx(weak_convexity_rho(1.0), abs=1e-15)
    assert check["V_rho"] == pytest.approx(0.8 * weak_convexity_rho(1.0),
                                           abs=1e-15)
