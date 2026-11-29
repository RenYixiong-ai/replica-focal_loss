"""Logistic teacher channel: class prevalence and conditional output moments.

Data model (section 2.1 of the paper)::

    x ~ N(0, I_d),   t = w_* . x / sqrt(d) ~ N(0, r),   ||w_*||^2 / d = r,
    P(y = +1 | t) = sigma(2t + B) =: p_+(t).

The class proportion is ``pi = E_sigma(2 sqrt(r) s + B)`` with
``s ~ N(0,1)`` (equation ``eq:class_fraction``); it is a strictly increasing
function of ``B``, so ``B`` can be recovered from ``pi`` by a scalar root
search.

In the replica-symmetric (RS) solution the student field is
``z = sqrt(q) xi + b``, the teacher field conditional on ``xi`` is
``t = (m/sqrt(q)) xi + sqrt(V_*) zeta`` with ``V_* = r - m^2/q``, and the
teacher output and response are (equations ``eq:teacher_output`` and
``eq:teacher_response_explicit``)

.. math::

    Z^*_{\\rm out}(y; \\omega_*, V_*)
        &= \\int D\\zeta\\, P_0(y \\mid \\omega_* + \\sqrt{V_*}\\zeta),\\\\
    f^*_{\\rm out}(y; \\omega_*, V_*)
        &= \\partial_{\\omega_*}\\!\\log Z^*_{\\rm out}
         = \\frac{2y\\int D\\zeta\\,\\sigma(yH)\\sigma(-yH)}
                        {\\int D\\zeta\\,\\sigma(yH)},
    \\qquad H = 2(\\omega_* + \\sqrt{V_*}\\zeta) + B.

The normalisation is ``Z^*_{\\rm out}(+1) = Z_p`` and
``Z^*_{\\rm out}(-1) = Z_m``.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from .quadrature import GaussHermite

__all__ = [
    "p_plus",
    "p_plus_derivative",
    "class_proportion",
    "bias_for_proportion",
    "teacher_noise_variance",
    "teacher_channel",
    "D_teacher",
]


def p_plus(s, r: float, B: float):
    """Conditional positive-label probability ``p_+(s) = sigma(2 sqrt(r) s + B)``."""
    return expit(2.0 * np.sqrt(float(r)) * np.asarray(s, dtype=float) + float(B))


def p_plus_derivative(s, r: float, B: float):
    """Derivative ``p_+'(s) = 2 sqrt(r) p_+(s) [1 - p_+(s)]``."""
    p = p_plus(s, r, B)
    return 2.0 * np.sqrt(float(r)) * p * (1.0 - p)


def class_proportion(B: float, r: float = 1.0, gh: GaussHermite | None = None) -> float:
    """Population positive-class proportion ``pi = E sigma(2 sqrt(r) s + B)``."""
    gh = gh or GaussHermite(160)
    return float(np.sum(gh.w * p_plus(gh.x, r, B)))


def bias_for_proportion(pi: float, r: float = 1.0, gh: GaussHermite | None = None,
                        lo: float = -40.0, hi: float = 60.0) -> float:
    """Invert the class-proportion integral to obtain the teacher bias ``B``."""
    pi = float(pi)
    if not 0.0 < pi < 1.0:
        raise ValueError("pi must lie in (0, 1)")
    gh = gh or GaussHermite(160)
    return float(brentq(lambda B: class_proportion(B, r, gh) - pi, lo, hi,
                        xtol=1e-15, rtol=1e-15, maxiter=300))


def teacher_noise_variance(m: float, q: float, r: float) -> float:
    """Conditional teacher variance ``V_* = r - m^2 / q`` (clipped at zero)."""
    if q <= 0.0:
        raise ValueError("q must be positive")
    return max(float(r) - float(m) ** 2 / float(q), 0.0)


def teacher_channel(m: float, q: float, r: float, B: float,
                    gh: GaussHermite | None = None) -> dict:
    """Conditional teacher output weights and their field derivatives.

    Returns a dictionary with

    ``Zp, Zm``
        ``Z^*_{out}(+1), Z^*_{out}(-1)``, shape ``(n_xi,)``.
    ``fp, fm``
        ``f^*_{out}(+1), f^*_{out}(-1)``, shape ``(n_xi,)``.
    ``Vstar``
        Conditional teacher variance ``r - m^2/q``.

    All expectations over the teacher noise ``zeta`` use the same Gauss--
    Hermite rule as the outer field; this is the convention of the manuscript
    numerics (quadrature orders 80/160/240 are compared for convergence).
    """
    gh = gh or GaussHermite(160)
    m = float(m)
    q = float(q)
    r = float(r)
    Vstar = teacher_noise_variance(m, q, r)
    omstar = (m / np.sqrt(q)) * gh.x[:, None] + np.sqrt(Vstar) * gh.x[None, :]
    H = 2.0 * omstar + float(B)
    sp = expit(H)
    sm = expit(-H)
    Zp = np.sum(gh.w[None, :] * sp, axis=1)
    Zm = np.sum(gh.w[None, :] * sm, axis=1)
    fp = 2.0 * np.sum(gh.w[None, :] * sp * (1.0 - sp), axis=1) / Zp
    fm = -2.0 * np.sum(gh.w[None, :] * sm * (1.0 - sm), axis=1) / Zm
    return {"Zp": Zp, "Zm": Zm, "fp": fp, "fm": fm, "Vstar": Vstar}


def D_teacher(r: float, B: float, gh: GaussHermite | None = None) -> float:
    """Teacher force scale ``D = E[T sigma(2T+B)]`` with ``T ~ N(0, r)``.

    Appears in the strong-regularisation reference value
    ``R_inf = pi(1-pi) r^2 / D^2`` used by the mechanism analysis.
    """
    gh = gh or GaussHermite(160)
    T = np.sqrt(float(r)) * gh.x
    return float(np.sum(gh.w * T * expit(2.0 * T + float(B))))
