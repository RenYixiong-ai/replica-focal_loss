"""Exact Gaussian test geometry: class-conditional accuracies, ROC and AUC.

For a student with ``z / sqrt(q) = c s + sqrt(1-c^2) xi + tau``, where
``s ~ N(0,1)`` is the standardised teacher field, the test score is
``U = c s + sqrt(1-c^2) xi`` and the positive prediction is ``U > -tau``.
The class-conditional rates are (equations ``eq:conditional_accuracies``)::

    A_+(c, tau) = (1/pi)     E_s [ p_+(s)     Phi(( c s + tau)/sqrt(1-c^2)) ],
    A_-(c, tau) = (1/(1-pi)) E_s [ (1-p_+(s)) Phi((-c s - tau)/sqrt(1-c^2)) ],

where ``A_+`` is the minority recall (true positive rate) and ``A_-`` the
specificity; the false positive rate is ``1 - A_-``.  Overall accuracy is
``pi A_+ + (1-pi) A_-`` and balanced accuracy is ``(A_+ + A_-)/2``.

The fixed-``tau`` derivatives are obtained with the Price identity
(``eq:alignment_price`` and ``eq:threshold_effect``)::

    dA_+/dc = phi(tau) chi / pi,      dA_-/dc = phi(tau) chi / (1-pi),
    dA_+/dtau = phi(tau) eta / pi,    dA_-/dtau = -phi(tau)(1-eta)/(1-pi),

with ``eta = E[p_+(s) | U = -tau]`` and ``chi = E[p_+'(s) | U = -tau]``.
Conditioning on ``U = -tau`` makes ``s`` Gaussian with mean ``-c tau`` and
variance ``1-c^2``; both expectations below are one-dimensional integrals.
The ROC follows from varying ``tau``; its AUC is
``AUC(c; r, B) = int A_+(c,tau) d[-A_-(c,tau)]`` (equation ``eq:AUC_definition``)
and does not depend on the score scale ``a`` or the operating point ``tau``.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

from .quadrature import GaussHermite
from .teacher import p_plus, p_plus_derivative, class_proportion

__all__ = [
    "conditional_accuracies",
    "roc_curve",
    "auc",
    "auc_roc_integral",
    "marginal_identity",
    "alignment_derivatives",
    "fixed_alignment_recall",
    "accuracy_from_order_parameters",
    "tau_at_threshold",
]


def _clip_c(c: float, eps: float = 1e-13) -> float:
    c = float(c)
    if abs(c) > 1.0 - eps:
        return np.sign(c) * (1.0 - eps)
    return c


def conditional_accuracies(c: float, tau: float, r: float, B: float,
                           gh: GaussHermite | None = None) -> dict:
    """Exact class-conditional test accuracies and their aggregates.

    Parameters
    ----------
    c : float
        Teacher alignment ``c = m / sqrt(r q)``; must satisfy ``|c| <= 1``.
    tau : float
        Normalised intercept ``b / sqrt(q)`` fixing the operating point.
    r, B : float
        Teacher variance and bias.
    gh : GaussHermite, optional
        Quadrature rule for the outer field.

    Returns
    -------
    dict
        ``A_pos`` (recall), ``A_neg`` (specificity), ``accuracy`` (overall),
        ``balanced`` (balanced accuracy), ``pi`` (class proportion),
        ``fpr = 1 - A_neg``.
    """
    gh = gh or GaussHermite(160)
    c = _clip_c(c)
    tau = float(tau)
    c2 = 1.0 - c * c
    s = gh.x
    p = p_plus(s, r, B)
    pi = class_proportion(B, r, gh)
    K = (c * s + tau) / np.sqrt(c2)
    A_pos = float(np.sum(gh.w * p * ndtr(K)) / pi)
    K_neg = (-c * s - tau) / np.sqrt(c2)
    A_neg = float(np.sum(gh.w * (1.0 - p) * ndtr(K_neg)) / (1.0 - pi))
    return {
        "A_pos": A_pos,
        "A_neg": A_neg,
        "accuracy": pi * A_pos + (1.0 - pi) * A_neg,
        "balanced": 0.5 * (A_pos + A_neg),
        "pi": pi,
        "fpr": 1.0 - A_neg,
    }


def roc_curve(c: float, r: float, B: float, taus=None,
              gh: GaussHermite | None = None) -> dict:
    """ROC curve parametrised by the normalised intercept ``tau``.

    Returns a dictionary with arrays ``tau``, ``tpr = A_+(c,tau)`` and
    ``fpr = 1 - A_-(c,tau)``.  By default ``tau`` spans ``[-12, 12]`` on a
    uniform grid, which resolves the low-FPR region.
    """
    gh = gh or GaussHermite(160)
    if taus is None:
        taus = np.linspace(-12.0, 12.0, 2001)
    taus = np.asarray(taus, dtype=float)
    acc = [conditional_accuracies(c, t, r, B, gh) for t in taus]
    return {
        "tau": taus,
        "tpr": np.array([a["A_pos"] for a in acc]),
        "fpr": np.array([1.0 - a["A_neg"] for a in acc]),
    }


def auc(c: float, r: float, B: float, gh: GaussHermite | None = None) -> float:
    """Area under the ROC curve from the exact Gaussian class-conditional geometry.

    ``AUC = E[Phi(c(s_i - s_j) / sqrt(2(1-c^2)))]`` over independent
    class-conditional teacher fields, evaluated with a two-dimensional
    Gauss--Hermite rule (equation ``eq:AUC_definition``).
    """
    gh = gh or GaussHermite(160)
    c = _clip_c(c, 1e-12)
    s = gh.x
    p = p_plus(s, r, B)
    pi = class_proportion(B, r, gh)
    denom = np.sqrt(2.0 * (1.0 - c * c))
    Wi = gh.w * p / pi
    Wj = gh.w * (1.0 - p) / (1.0 - pi)
    Sp, Sm = np.meshgrid(s, s, indexing="ij")
    Phi = ndtr(c * (Sp - Sm) / denom)
    return float(np.sum(Wi[:, None] * Wj[None, :] * Phi))


def auc_roc_integral(c: float, r: float, B: float, gh: GaussHermite | None = None,
                     n_grid: int = 4001, span: float = 14.0) -> float:
    """Independent AUC route: integrate ``A_+ d(-A_-)`` along the ROC."""
    gh = gh or GaussHermite(160)
    taus = np.linspace(-span, span, int(n_grid))
    acc = [conditional_accuracies(c, t, r, B, gh) for t in taus]
    A_pos = np.array([a["A_pos"] for a in acc])
    A_neg = np.array([a["A_neg"] for a in acc])
    return float(np.sum(A_pos[:-1] * (-np.diff(A_neg))))


def marginal_identity(c: float, tau: float, r: float, B: float,
                      gh: GaussHermite | None = None) -> dict:
    """Check the ROC marginal identity ``Phi(tau) = pi A_+ + (1-pi)(1-A_-)``.

    Returns the left-hand side, the right-hand side and their difference.
    """
    acc = conditional_accuracies(c, tau, r, B, gh)
    lhs = float(norm.cdf(tau))
    rhs = acc["pi"] * acc["A_pos"] + (1.0 - acc["pi"]) * (1.0 - acc["A_neg"])
    return {"lhs": lhs, "rhs": rhs, "difference": lhs - rhs}


def alignment_derivatives(c: float, tau: float, r: float, B: float,
                          gh: GaussHermite | None = None) -> dict:
    """Exact fixed-``tau`` derivatives of ``A_±`` with respect to ``c`` and ``tau``.

    Uses the conditional Gaussian representation ``s | U=-tau ~
    N(-c tau, 1-c^2)`` and the Price identities of section 3.2.  Returns
    ``dApos_dc``, ``dAneg_dc``, ``dApos_dtau``, ``dAneg_dtau``, ``eta``,
    ``chi`` and ``pi``.
    """
    gh = gh or GaussHermite(160)
    c = _clip_c(c)
    tau = float(tau)
    zeta = gh.x
    s = -c * tau + np.sqrt(1.0 - c * c) * zeta
    p = p_plus(s, r, B)
    eta = float(np.sum(gh.w * p))
    chi = float(np.sum(gh.w * p_plus_derivative(s, r, B)))
    pi = class_proportion(B, r, gh)
    phi_tau = float(norm.pdf(tau))
    return {
        "eta": eta,
        "chi": chi,
        "pi": pi,
        "dApos_dc": phi_tau * chi / pi,
        "dAneg_dc": phi_tau * chi / (1.0 - pi),
        "dApos_dtau": phi_tau * eta / pi,
        "dAneg_dtau": -phi_tau * (1.0 - eta) / (1.0 - pi),
    }


def fixed_alignment_recall(c0: float, tau, r: float, B: float,
                           gh: GaussHermite | None = None):
    """Diagnostic ``A_+(c0, tau)``: keep the CE alignment, vary the intercept."""
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    return np.array([conditional_accuracies(c0, t, r, B, gh)["A_pos"] for t in tau])


def accuracy_from_order_parameters(m: float, q: float, b: float, r: float,
                                   B: float, gh: GaussHermite | None = None) -> dict:
    """Map RS order parameters ``(m, q, b)`` to the test geometry ``(c, tau)``."""
    if q <= 0.0:
        raise ValueError("q must be positive")
    c = float(m) / np.sqrt(float(r) * float(q))
    tau = float(b) / np.sqrt(float(q))
    out = conditional_accuracies(c, tau, r, B, gh)
    out.update({"c": c, "tau": tau, "a": np.sqrt(float(q))})
    return out


def tau_at_threshold(b: float, h: float, q: float) -> float:
    """Normalised intercept for a raw score threshold ``h``: ``tau_h=(b-h)/sqrt q``."""
    return (float(b) - float(h)) / np.sqrt(float(q))
