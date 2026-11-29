"""Replica-symmetric saddle-point equations for the focal-loss teacher--student model.

Model and order parameters
--------------------------
The data model is the one of :mod:`focal_replica.teacher`::

    x ~ N(0, I_d),  t = w_*.x/sqrt(d) ~ N(0, r),  P(y=+1|t) = sigma(2t + B),
    z = w.x/sqrt(d) + b,  L = sum_i ell_gamma(y_i z_i) + lam ||w||^2 / 2,

with the replica-symmetric order parameters ``m = w.w_*/d``,
``q = ||w||^2/d``, the susceptibility ``V`` and the intercept ``b``.  The
test geometry is parametrised by ``c = m/sqrt(r q)`` and ``tau = b/sqrt(q)``
(equation ``eq:conditional_accuracies`` of the manuscript).

The four closed saddle equations
--------------------------------
For each outer Gauss--Hermite (GH) node ``xi_i`` with weight ``w_i`` let
``omega_i = sqrt(q) xi_i + b``.  The teacher channel gives, with
``V_* = r - m^2/q`` and ``H_i = 2(m/sqrt(q) xi_i + sqrt(V_*) zeta) + B``,

.. math::

    Z^*_{p,i} = E_\\zeta \\sigma(H_i), \\qquad
    Z^*_{m,i} = E_\\zeta \\sigma(-H_i), \\qquad
    f^*_{p,i} = \\frac{2 E_\\zeta \\sigma(H_i)\\sigma(-H_i)}{Z^*_{p,i}},
    \\qquad
    f^*_{m,i} = -\\frac{2 E_\\zeta \\sigma(-H_i)\\sigma(H_i)}{Z^*_{m,i}},

see equations ``eq:teacher_output`` and ``eq:teacher_response_explicit``.
The scalar proximal map (:func:`focal_replica.loss.prox`) produces the
adjusted margins ``u^+_i = P_V(omega_i)`` and ``u^-_i = P_V(-omega_i)``;
the student output responses and their field derivatives follow from the
envelope identities (equation ``eq:output_responses``)::

    f^+_i = h_gamma(u^+_i),                    f^-_i = -h_gamma(u^-_i),
    d^+_i = -ell_gamma''(u^+_i) / (1 + V ell_gamma''(u^+_i)),
    d^-_i = -ell_gamma''(u^-_i) / (1 + V ell_gamma''(u^-_i)),

where ``h_gamma = -ell_gamma'`` is the positive training force.  With the
node averages

.. math::

    E_m &= \\sum_i w_i (Z^*_{p,i} f^*_{p,i} f^+_i
                      + Z^*_{m,i} f^*_{m,i} f^-_i),\\\\
    E_q &= \\sum_i w_i (Z^*_{p,i} (f^+_i)^2 + Z^*_{m,i} (f^-_i)^2),\\\\
    E_V &= -\\sum_i w_i (Z^*_{p,i} d^+_i + Z^*_{m,i} d^-_i),\\\\
    E_b &= \\sum_i w_i (Z^*_{p,i} f^+_i + Z^*_{m,i} f^-_i),

the saddle equations (``eq:closed_rs``) are

.. math::

    F_m &= m - \\alpha r V E_m = 0,\\\\
    F_q &= q - V^2\\left(\\alpha E_q + r (\\alpha E_m)^2\\right) = 0,\\\\
    F_V &= 1/V - \\lambda - \\alpha E_V = 0,\\\\
    F_b &= E_b = 0 \\quad (\\text{or } b = 0 \\text{ without a bias}).

This is the closed four-variable form of the seven-variable system with the
conjugate fields ``\\hat m = m/(rV)``, ``\\hat q = q/V^2 - r\\hat m^2`` and
``\\hat V = 1/V - \\lambda`` used in the archived numerical reference; the two
forms are algebraically identical (see ``tests/test_theory.py``).

Numerical conventions
---------------------
The output responses are evaluated through the exact stationarity identities
rather than as ``(P_V - omega)/V``: the latter suffers cancellation when
``P_V - omega ~ V 2^{-gamma} gamma`` is small.  All node arrays are vectorised
and the same GH rule is used for the outer field, the teacher noise and the
teacher channel; orders 80/160/240 agree to better than ``1e-6`` on the
manuscript grid (checked by ``scripts/build_theory.py``).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import root

from .geometry import accuracy_from_order_parameters, auc
from .loss import focal_d2, force, prox
from .teacher import teacher_channel

__all__ = [
    "node_fields",
    "rs_residual",
    "solve_rs",
    "solve_rs_grid",
    "observables",
    "output_moments",
]

#: Residual value returned for infeasible trial points (``q <= 0``,
#: ``V <= 0`` or ``m^2 > r q``); a finite penalty keeps the root finder on the
#: feasible domain without raising inside the optimiser callback.
_INFEASIBLE = 1.0e3

#: Multiplicative tolerance on the feasibility cone ``m^2 <= r q``.
_CONE_SLACK = 1.0 + 1e-12


def _as_vector(x) -> np.ndarray:
    """Return ``(m, q, V, b)`` as a length-four float array.

    Accepts either a sequence or a solution dictionary as returned by
    :func:`solve_rs` (containing at least ``m, q, V, b``).
    """
    if isinstance(x, dict):
        return np.array([x["m"], x["q"], x["V"], x["b"]], dtype=float)
    vector = np.asarray(x, dtype=float).ravel()
    if vector.size != 4:
        raise ValueError(f"expected four saddle variables (m, q, V, b), got shape {np.shape(x)}")
    return vector


def _feasible(m: float, q: float, V: float, r: float) -> bool:
    """Return whether ``(m, q, V)`` lies on the physical RS cone."""
    if not (np.isfinite(m) and np.isfinite(q) and np.isfinite(V)):
        return False
    if q <= 0.0 or V <= 0.0:
        return False
    return m * m <= r * q * _CONE_SLACK


def node_fields(m: float, q: float, V: float, b: float, gamma: float,
                r: float, B: float, gh) -> dict:
    """Evaluate the node-resolved RS fields and output moments.

    Parameters
    ----------
    m, q, V, b : float
        RS order parameters; ``q`` and ``V`` must be positive.
    gamma : float
        Focusing parameter of the focal loss (:math:`\\gamma \\ge 0`).
    r, B : float
        Teacher variance and bias.
    gh : GaussHermite
        Gauss--Hermite rule for the outer field; the same rule is used for
        the teacher noise inside :func:`focal_replica.teacher.teacher_channel`.

    Returns
    -------
    dict
        Node arrays ``om``, ``up``, ``um`` (adjusted margins for ``y = +1``
        and ``y = -1``), the teacher-channel arrays ``Zp, Zm, fp, fm``, the
        output responses ``gp`` and ``gm``, their field derivatives ``dgp``
        and ``dgm``, the quadrature weights ``w`` and the four node averages
        ``Em, Eq, EV, Eb`` defined in the module docstring.
    """
    m = float(m)
    q = float(q)
    V = float(V)
    b = float(b)
    gamma = float(gamma)
    r = float(r)
    B = float(B)
    if q <= 0.0 or V <= 0.0:
        raise ValueError("q and V must be positive")

    sqrt_q = np.sqrt(q)
    w = np.asarray(gh.w, dtype=float)
    om = sqrt_q * np.asarray(gh.x, dtype=float) + b

    channel = teacher_channel(m, q, r, B, gh)
    Zp, Zm, fp, fm = channel["Zp"], channel["Zm"], channel["fp"], channel["fm"]

    up = prox(om, V, gamma)
    um = prox(-om, V, gamma)
    # Envelope identities: f_out = h(prox) and d f_out / d omega = -ell''/(1+V ell'').
    gp = force(up, gamma)
    gm = -force(um, gamma)
    d2p = focal_d2(up, gamma)
    d2m = focal_d2(um, gamma)
    dgp = -d2p / (1.0 + V * d2p)
    dgm = -d2m / (1.0 + V * d2m)

    Em = float(np.sum(w * (Zp * fp * gp + Zm * fm * gm)))
    Eq = float(np.sum(w * (Zp * gp * gp + Zm * gm * gm)))
    EV = float(-np.sum(w * (Zp * dgp + Zm * dgm)))
    Eb = float(np.sum(w * (Zp * gp + Zm * gm)))

    return {
        "om": om,
        "up": up,
        "um": um,
        "Zp": Zp,
        "Zm": Zm,
        "fp": fp,
        "fm": fm,
        "gp": gp,
        "gm": gm,
        "dgp": dgp,
        "dgm": dgm,
        "w": w,
        "Em": Em,
        "Eq": Eq,
        "EV": EV,
        "Eb": Eb,
    }


def rs_residual(x, gamma: float, alpha: float, lam: float, r: float, B: float,
                gh, bias: bool = True) -> np.ndarray:
    """Four-equation RS residual ``F(m, q, V, b)`` at ``x = (m, q, V, b)``.

    The equations are ``eq:closed_rs`` of the manuscript; see the module
    docstring for their explicit form.  Infeasible trial points return the
    constant penalty :data:`_INFEASIBLE` in every component so that the
    nonlinear solver can leave the unphysical region instead of raising.

    Parameters
    ----------
    x : sequence or dict
        ``(m, q, V, b)``; a :func:`solve_rs` result dictionary is also accepted.
    gamma, alpha, lam, r, B : float
        Focusing parameter, sample complexity, ridge parameter, teacher
        variance and teacher bias.
    gh : GaussHermite
        Quadrature rule.
    bias : bool
        If ``False`` the intercept is fixed to zero and the last equation is
        replaced by ``b = 0``.

    Returns
    -------
    numpy.ndarray
        Residual vector of shape ``(4,)``.
    """
    x = _as_vector(x)
    m, q, V, b = (float(v) for v in x)
    if not _is_finite_vector(x) or not _feasible(m, q, V, r):
        return np.full(4, _INFEASIBLE)

    fields = node_fields(m, q, V, b, gamma, r, B, gh)
    Em, Eq, EV, Eb = fields["Em"], fields["Eq"], fields["EV"], fields["Eb"]
    return np.array([
        m - alpha * r * V * Em,
        q - V * V * (alpha * Eq + r * (alpha * Em) ** 2),
        1.0 / V - lam - alpha * EV,
        Eb if bias else b,
    ])


def _is_finite_vector(x: np.ndarray) -> bool:
    """Return whether every component of ``x`` is finite."""
    return bool(np.all(np.isfinite(x)))


def _solve_once(residual, x0: np.ndarray, tol: float):
    """Run one damped-Newton (``hybr``) solve and accept it if the residual is small.

    Returns ``(x, max_abs_residual)`` or ``None``.  ``hybr`` reports success on
    small *steps*, so the residual is always re-checked explicitly against
    ``tol``.
    """
    try:
        with np.errstate(all="ignore"):
            result = root(residual, x0, method="hybr",
                          options={"maxfev": 4000, "xtol": min(1e-13, tol * 1e-3)})
    except (ValueError, FloatingPointError):
        return None
    if not _is_finite_vector(result.x):
        return None
    value = float(np.max(np.abs(residual(result.x))))
    if not np.isfinite(value) or value > tol:
        return None
    return result.x, value


def solve_rs(gamma: float, alpha: float, lam: float, r: float, B: float, gh,
             x0=None, bias: bool = True, tol: float = 1e-10, tries: int | None = None,
             seed: int = 0, continuation=None) -> dict | None:
    """Solve the four closed RS saddle equations for one ``(case, gamma)`` point.

    The solver first tries user-supplied starting points (``x0`` and/or
    ``continuation``), then a small set of physically motivated deterministic
    starts, and finally a seeded multi-start fallback over log-uniform
    ``(m, q, V)`` and a Gaussian intercept.  The first accepted start wins;
    multi-start candidates are accepted only if the explicitly checked
    residual is below ``tol``.

    Parameters
    ----------
    gamma, alpha, lam, r, B : float
        Model parameters (see :func:`rs_residual`).
    gh : GaussHermite
        Quadrature rule.
    x0 : sequence or dict, optional
        Explicit initial guess.
    bias : bool
        Whether the intercept is learned.
    tol : float
        Maximum absolute component of the residual at an accepted solution.
    tries : int, optional
        Number of random multi-start candidates.  Defaults to ``20`` when a
        warm start is supplied and ``40`` for a cold start.
    seed : int
        Seed of the multi-start generator; the solver is deterministic for a
        fixed seed.
    continuation : sequence or dict, optional
        Previous solution of the same branch (used as an additional warm start;
        ``solve_rs_grid`` passes it automatically).

    Returns
    -------
    dict or None
        ``{"m", "q", "V", "b", "residual", "success"}`` with scalar values, or
        ``None`` if no start produced an accepted solution.
    """

    def residual(values):
        return rs_residual(values, gamma, alpha, lam, r, B, gh, bias)

    warm_starts: list[np.ndarray] = []
    for warm in (x0, continuation):
        if warm is not None:
            warm_starts.append(_as_vector(warm))

    v0 = 1.0 / (lam + 1.0)
    b0 = B / (1.0 + gamma)
    deterministic = [
        # CE-like starting point (``V`` near the ridge value, modest overlap).
        np.array([0.5, 1.0, v0, b0]),
        # Moment closure starting point from a rough ``E_m ~ 0.2``, ``E_q ~ 0.5``.
        np.array([alpha * r * v0 * 0.2,
                  v0 * v0 * (alpha * 0.5 + r * (alpha * 0.2) ** 2),
                  v0, b0]),
    ]
    if gamma > 0.0:
        # Large-gamma scaling ``a = sqrt(q) ~ gamma 2^{-gamma}`` motivated by
        # the strongly focused regime (see the archive's reconditioned solver).
        a_scale = max(gamma, 1e-3) * 2.0 ** (-gamma)
        deterministic.append(np.array([0.5 * np.sqrt(r) * a_scale, a_scale * a_scale,
                                       v0, b0]))

    for start in warm_starts + deterministic:
        accepted = _solve_once(residual, start, tol)
        if accepted is not None:
            return _solution_dict(accepted[0], accepted[1])

    # Cold-start fallback: log-uniform exploration of the physical cone.
    if tries is None:
        tries = 20 if warm_starts else 40
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(int(tries)):
        a_guess = 10.0 ** rng.uniform(-1.3, 0.7)
        q_guess = a_guess * a_guess
        c_guess = rng.uniform(-0.9, 0.9)
        start = np.array([
            c_guess * np.sqrt(r) * a_guess,
            q_guess,
            10.0 ** rng.uniform(-1.3, 1.3),
            b0 + rng.normal(0.0, 2.0),
        ])
        accepted = _solve_once(residual, start, tol)
        if accepted is not None and (best is None or accepted[1] < best[1]):
            best = accepted
    if best is None:
        return None
    return _solution_dict(best[0], best[1])


def _solution_dict(x: np.ndarray, residual: float) -> dict:
    """Pack a four-variable solution into the public result dictionary."""
    m, q, V, b = (float(v) for v in x)
    return {"m": m, "q": q, "V": V, "b": b, "residual": float(residual),
            "success": True}


def solve_rs_grid(gammas, alpha: float, lam: float, r: float, B: float, gh,
                  bias: bool = True) -> list[dict | None]:
    """Solve the RS saddle on a ``gamma`` grid using continuation.

    The first grid point is solved from a cold multi-start; every subsequent
    point is warm-started from the previous solution, with a cold multi-start
    fallback if continuation fails.  ``None`` entries mark points at which no
    accepted solution was found; the last successful solution is kept for the
    next continuation step.

    Returns
    -------
    list of dict or None
        One entry per element of ``gammas``.
    """
    gammas = [float(g) for g in gammas]
    solutions: list[dict | None] = []
    previous = None
    for index, gamma in enumerate(gammas):
        seed = int(1000.0 * abs(gamma)) % (2 ** 31)
        solution = solve_rs(gamma, alpha, lam, r, B, gh, x0=previous,
                            bias=bias, seed=seed)
        if solution is None:
            solution = solve_rs(gamma, alpha, lam, r, B, gh, x0=None,
                                bias=bias, tries=60, seed=seed)
        solutions.append(solution)
        if solution is not None:
            previous = solution
    return solutions


def observables(m: float, q: float, V: float, b: float, gamma: float,
                alpha: float, lam: float, r: float, B: float, gh) -> dict:
    """Map RS order parameters to the exact test-geometry observables.

    Returns the scale ``a = sqrt(q)``, the alignment ``c = m/sqrt(r q)``, the
    normalised intercept ``tau = b/sqrt(q)``, the class-conditional rates
    ``A_pos``/``A_neg`` and their aggregates from
    :func:`focal_replica.geometry.conditional_accuracies`, the population AUC
    (equation ``eq:AUC_definition``), the class proportion ``pi`` and the
    error rates ``epsilon = 1 - accuracy``, ``e_pos = 1 - A_pos``,
    ``e_neg = 1 - A_neg``.
    """
    if q <= 0.0:
        raise ValueError("q must be positive")
    a = float(np.sqrt(q))
    c = float(m) / np.sqrt(float(r) * float(q))
    tau = float(b) / a
    geometry = accuracy_from_order_parameters(float(m), float(q), float(b),
                                              float(r), float(B), gh)
    accuracy = float(geometry["accuracy"])
    A_pos = float(geometry["A_pos"])
    A_neg = float(geometry["A_neg"])
    return {
        "a": a,
        "c": c,
        "tau": tau,
        "A_pos": A_pos,
        "A_neg": A_neg,
        "accuracy": accuracy,
        "balanced_accuracy": float(geometry["balanced"]),
        "auc": float(auc(c, float(r), float(B), gh)),
        "pi": float(geometry["pi"]),
        "epsilon": 1.0 - accuracy,
        "e_pos": 1.0 - A_pos,
        "e_neg": 1.0 - A_neg,
    }


def output_moments(m: float, q: float, V: float, b: float, gamma: float,
                   alpha: float, r: float, B: float, gh,
                   reference_moments: tuple[float, float] | None = None) -> dict:
    """Normalised output-force moments ``M = <f^* f_out>`` and ``S = <f_out^2>``.

    Two mathematically identical evaluations are returned:

    ``M``, ``S``
        Saddle identities following from the closed equations,
        ``M = m/(alpha r V)`` and ``S = (q - m^2/r)/(alpha V^2)``; these are the
        values used by the manuscript's moment figure.
    ``M_direct``, ``S_direct``
        Direct node averages of the output-force moments, used as an
        independent numerical check (``M_error``, ``S_error`` are their
        absolute differences from the identities).

    ``S_M2 = S / M^2`` is the inverse squared signal-to-noise ratio of the
    output force.  ``M_ratio`` and ``sqrtS_ratio`` normalise ``M`` and
    ``sqrt(S)`` by ``reference_moments = (M0, S0)`` when supplied; without a
    reference they are set to unity because the CE (``gamma = 0``) baseline is
    the caller's responsibility.
    """
    fields = node_fields(m, q, V, b, gamma, r, B, gh)
    M_direct = float(fields["Em"])
    S_direct = float(fields["Eq"])
    M = float(m) / (alpha * r * V)
    S = (float(q) - float(m) ** 2 / r) / (alpha * V * V)
    if reference_moments is None:
        M_ratio, sqrtS_ratio = 1.0, 1.0
    else:
        M0, S0 = (float(v) for v in reference_moments)
        M_ratio = M / M0
        sqrtS_ratio = float(np.sqrt(S / S0))
    return {
        "M": M,
        "S": S,
        "M_direct": M_direct,
        "S_direct": S_direct,
        "M_error": abs(M - M_direct),
        "S_error": abs(S - S_direct),
        "M_ratio": M_ratio,
        "sqrtS_ratio": sqrtS_ratio,
        "S_M2": S / (M * M) if M != 0.0 else float("inf"),
    }
