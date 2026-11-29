"""Focal loss, its derivatives, and the scalar proximal map.

The loss is written in terms of the *margin* ``u = y z`` where ``y`` is the
observed label and ``z`` the student score.  With ``sigma`` the logistic
sigmoid and ``p = sigma(u)``, ``s = sigma(-u) = 1 - p`` and
``L = log(1 + e^{-u}) = -log p = -log sigma(u)``,

.. math::

    \\ell_\\gamma(u) = -(1-p)^\\gamma \\log p = s^\\gamma L , \\qquad \\gamma \\ge 0.

This is equation (2.5) of the paper (``eq:focal_margin``).  The first and second
derivatives used by the saddle-point equations are

.. math::

    \\ell_\\gamma'(u) &= -s^\\gamma (s + \\gamma p L),\\\\
    \\ell_\\gamma''(u) &= p s^\\gamma
        \\left[s(1+2\\gamma) + \\gamma(\\gamma p - s)L\\right],

that is, equation (A.1) of appendix A, and the explicit focusing derivative is

.. math::

    \\partial_\\gamma \\ell_\\gamma'(u) = \\log(s)\\,\\ell_\\gamma'(u) - s^\\gamma p L.

The positive training force is ``h(u) = -ell'(u) > 0``.  For
``V * rho_gamma < 1`` the scalar proximal problem

.. math::

    u = \\omega + V h(u), \\qquad
    \\rho_\\gamma = \\max(0, -\\inf_u \\ell_\\gamma''(u))

has a unique solution; this identity is the stationarity condition
``eq:adjusted_margin`` of the paper with ``\\omega = y\\omega`` and ``u = yP_V``.
All functions in this module are vectorised over ``u``.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

__all__ = [
    "sigmoid",
    "focal_loss",
    "focal_d1",
    "focal_d2",
    "focal_dgamma_d1",
    "force",
    "force_dgamma",
    "h_max",
    "weak_convexity_rho",
    "prox",
    "prox_deriv",
    "prox_dgamma",
]

_E = np.e


def sigmoid(u):
    """Numerically stable logistic sigmoid ``1 / (1 + e^{-u})``."""
    return expit(np.asarray(u, dtype=float))


def focal_loss(u, gamma: float):
    """Focal loss ``ell_gamma(u) = sigma(-u)^gamma * (-log sigma(u))``."""
    u = np.asarray(u, dtype=float)
    s = expit(-u)                      # sigma(-u) = 1 - p_y
    L = np.logaddexp(0.0, -u)          # -log sigma(u)
    return np.power(s, float(gamma)) * L


def focal_d1(u, gamma: float):
    """First derivative ``ell_gamma'(u) = -sigma(-u)^gamma [sigma(-u) + gamma sigma(u) L]``."""
    u = np.asarray(u, dtype=float)
    p = expit(u)
    s = expit(-u)
    L = np.logaddexp(0.0, -u)
    return -np.power(s, float(gamma)) * (s + float(gamma) * p * L)


def focal_d2(u, gamma: float):
    """Second derivative ``ell_gamma''(u)`` (can be negative for ``gamma > 0``)."""
    u = np.asarray(u, dtype=float)
    p = expit(u)
    s = expit(-u)
    L = np.logaddexp(0.0, -u)
    g = float(gamma)
    return p * np.power(s, g) * (s * (1.0 + 2.0 * g) + g * (g * p - s) * L)


def focal_dgamma_d1(u, gamma: float):
    """Partial derivative ``d/dgamma ell_gamma'(u)`` at fixed margin ``u``.

    See appendix A, equation (A.2).  The explicit derivative is needed for the
    implicit-function response ``d theta / d gamma`` of the saddle point.
    """
    u = np.asarray(u, dtype=float)
    p = expit(u)
    s = expit(-u)
    L = np.logaddexp(0.0, -u)
    g = float(gamma)
    d1 = focal_d1(u, g)
    # log(s) * d1 -> 0 as s -> 0 with d1 -> 0; guard the 0 * (-inf) case.
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(s > 0.0, np.log(np.maximum(s, np.finfo(float).tiny)) * d1, 0.0)
    return term - np.power(s, g) * p * L


def force(u, gamma: float):
    """Positive training force ``h(u) = -ell_gamma'(u) > 0``."""
    return -focal_d1(u, gamma)


def force_dgamma(u, gamma: float):
    """Partial derivative ``d/dgamma h_gamma(u)``."""
    return -focal_dgamma_d1(u, gamma)


def h_max(gamma: float) -> float:
    """Upper bound ``0 < h_gamma(u) <= 1 + gamma/e`` used to bracket the prox root."""
    return 1.0 + float(gamma) / _E


_RHO_CACHE: dict[float, float] = {}


def weak_convexity_rho(gamma: float, n: int = 200_001, lo: float = -80.0,
                       hi: float = 120.0) -> float:
    """Return ``rho_gamma = max(0, -inf_u ell_gamma''(u))``.

    ``V * rho_gamma < 1`` is the sufficient condition (appendix A.2) for the
    scalar proximal objective to be strongly convex and its minimiser unique.
    The value is computed once per ``gamma`` and cached.
    """
    g = float(gamma)
    if g in _RHO_CACHE:
        return _RHO_CACHE[g]
    if g == 0.0:
        _RHO_CACHE[g] = 0.0
        return 0.0
    u = np.linspace(lo, hi, int(n))
    values = focal_d2(u, g)
    i = int(np.argmin(values))
    a, b = u[max(i - 2, 0)], u[min(i + 2, u.size - 1)]
    res = minimize_scalar(lambda x: float(focal_d2(x, g)), bounds=(a, b),
                          method="bounded", options={"xatol": 1e-13})
    rho = max(0.0, -float(res.fun))
    _RHO_CACHE[g] = rho
    return rho


def prox(omega, V: float, gamma: float, n_iter: int = 110):
    """Solve ``u = omega + V h_gamma(u)`` (the scalar proximal map).

    The root is bracketed by ``omega <= u <= omega + V (1 + gamma/e)`` because
    ``h`` is positive and bounded above by :func:`h_max`.  Plain bisection is
    used: it needs no convexity assumption and converges unconditionally on
    the bracket.  On the regular branch ``V * rho_gamma < 1`` the solution is
    the unique global minimiser; outside that branch the equation may have
    several roots and the caller must interpret the result carefully.
    """
    omega = np.asarray(omega, dtype=float)
    V = float(V)
    g = float(gamma)
    if V <= 0.0:
        raise ValueError("V must be positive")
    lo = omega.copy()
    hi = omega + V * h_max(g)
    for _ in range(int(n_iter)):
        mid = 0.5 * (lo + hi)
        residual = mid - omega - V * force(mid, g)
        lo = np.where(residual < 0.0, mid, lo)
        hi = np.where(residual < 0.0, hi, mid)
    return 0.5 * (lo + hi)


def prox_deriv(u, V: float, gamma: float):
    """Derivative of the proximal map: ``dP_V/domega = 1 / (1 + V ell''(u))``."""
    return 1.0 / (1.0 + float(V) * focal_d2(u, gamma))


def prox_dgamma(u, V: float, gamma: float):
    """Partial derivative ``d u / dgamma`` at fixed ``omega`` and ``V``.

    From appendix A.2,
    ``d u / d gamma = -V * (d/dgamma ell'_gamma(u)) / (1 + V ell''(u))``.
    """
    return -float(V) * focal_dgamma_d1(u, gamma) / (1.0 + float(V) * focal_d2(u, gamma))
