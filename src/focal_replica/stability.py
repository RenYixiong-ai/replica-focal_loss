"""Local replica-symmetry stability diagnostics for the focal-loss saddle.

Two independent regularity checks are implemented.

AT replicon
-----------
The de Almeida--Thouless (AT) replicon tests the response of the saddle to
overlap fluctuations.  Following equation ``eq:at_explicit_focal`` and
appendix A.2 of the manuscript, the squared input response to the conjugate
field is ``(d f_w / d h)^2 = V^2`` and the squared output response is
``(d f_out / d omega)^2 = (1/(1 + V ell_gamma''(u)) - 1)^2 / V^2``; the two
``V`` factors cancel, leaving

.. math::

    C = \\alpha \\left\\langle
        \\left[\\frac{1}{1+V\\ell_\\gamma''(u_y)} - 1\\right]^2
        \\right\\rangle,
    \\qquad
    \\lambda_{\\rm AT} = 1 - C .

Positive ``lambda_AT`` indicates local stability against replica-symmetry
breaking.  Equivalently ``C = alpha <[V ell''/(1+V ell'')]^2>``.

Proximal regularity
-------------------
The scalar proximal step ``u = omega + V h_gamma(u)`` has a unique smooth
global minimiser whenever

.. math::

    V \\rho_\\gamma < 1, \\qquad
    \\rho_\\gamma = \\max\\{0, -\\inf_u \\ell_\\gamma''(u)\\},

see appendix A.2; ``rho`` is computed by
:func:`focal_replica.loss.weak_convexity_rho`.  The stationarity residual of
the numerical proximal solve is reported alongside the condition number.
"""
from __future__ import annotations

import numpy as np

from .loss import force, prox, prox_deriv, weak_convexity_rho
from .saddle import node_fields, rs_residual

__all__ = ["replicon", "regularity", "check_solution"]


def _max_prox_residual(om, up, um, V: float, gamma: float) -> float:
    """Largest scaled stationarity residual of the two proximal solves.

    The residual is ``|u - omega - V h_gamma(u)|`` normalised by
    ``1 + |u| + |omega|``; the same normalisation as the archived reference.
    """
    residual_up = up - om - V * force(up, gamma)
    residual_um = um + om - V * force(um, gamma)
    scale_up = 1.0 + np.abs(up) + np.abs(om)
    scale_um = 1.0 + np.abs(um) + np.abs(om)
    return float(max(np.max(np.abs(residual_up) / scale_up),
                     np.max(np.abs(residual_um) / scale_um)))


def replicon(m: float, q: float, V: float, b: float, gamma: float, alpha: float,
             lam: float, r: float, B: float, gh) -> dict:
    """AT replicon eigenvalue and the output response entering it.

    Returns
    -------
    dict
        ``lambda_AT`` (``1 - C``), ``C = alpha <[P_V'(u) - 1]^2>``, the mean
        signed output response ``Eout = <f_out>`` (the intercept-equation
        left-hand side), the maximal scaled proximal residual
        ``max_prox_residual`` and the node responses ``Pp``, ``Pm``
        (``P_V'`` at ``u^+`` and ``u^-``).
    """
    fields = node_fields(m, q, V, b, gamma, r, B, gh)
    w = fields["w"]
    Zp, Zm = fields["Zp"], fields["Zm"]
    Pp = prox_deriv(fields["up"], V, gamma)
    Pm = prox_deriv(fields["um"], V, gamma)

    C = float(alpha) * float(np.sum(w * (Zp * (Pp - 1.0) ** 2
                                        + Zm * (Pm - 1.0) ** 2)))
    return {
        "lambda_AT": 1.0 - C,
        "C": C,
        "Eout": fields["Eb"],
        "max_prox_residual": _max_prox_residual(fields["om"], fields["up"],
                                                fields["um"], V, gamma),
        "Pp": Pp,
        "Pm": Pm,
    }


def regularity(m: float, q: float, V: float, b: float, gamma: float, gh) -> dict:
    """Weak-convexity regularity of the scalar proximal problem.

    Returns
    -------
    dict
        ``rho`` (weak-convexity constant), ``V_rho = V rho`` (the branch is
        regular when this is below one) and the maximal scaled proximal
        stationarity residual ``prox_residual`` evaluated at the RS fields.
    """
    q = float(q)
    V = float(V)
    if q <= 0.0 or V <= 0.0:
        raise ValueError("q and V must be positive")
    rho = float(weak_convexity_rho(gamma))
    om = np.sqrt(q) * np.asarray(gh.x, dtype=float) + float(b)
    up = prox(om, V, gamma)
    um = prox(-om, V, gamma)
    return {
        "rho": rho,
        "V_rho": V * rho,
        "prox_residual": _max_prox_residual(om, up, um, V, gamma),
    }


def check_solution(m: float, q: float, V: float, b: float, gamma: float,
                   alpha: float, lam: float, r: float, B: float, gh,
                   bias: bool = True) -> dict:
    """Combine saddle residual, AT replicon and proximal regularity.

    A saddle point is reported as locally stable when the AT eigenvalue is
    positive, the proximal branch is regular (``V rho < 1``) and the four
    saddle equations are solved to ``1e-8`` in the maximum norm.

    Returns
    -------
    dict
        All fields of :func:`replicon` and :func:`regularity`, plus the saddle
        ``residual`` (``root_residual`` is an alias), the boolean ``stable``
        and its three individual flags ``at_positive``, ``prox_regular`` and
        ``root_converged``.
    """
    replicon_out = replicon(m, q, V, b, gamma, alpha, lam, r, B, gh)
    regularity_out = regularity(m, q, V, b, gamma, gh)
    residual = float(np.max(np.abs(
        rs_residual((m, q, V, b), gamma, alpha, lam, r, B, gh, bias=bias))))
    out = {**replicon_out, **regularity_out}
    out["residual"] = residual
    out["root_residual"] = residual
    out["at_positive"] = bool(out["lambda_AT"] > 0.0)
    out["prox_regular"] = bool(out["V_rho"] < 1.0)
    out["root_converged"] = bool(residual < 1e-8)
    out["stable"] = bool(out["at_positive"] and out["prox_regular"]
                         and out["root_converged"])
    return out
