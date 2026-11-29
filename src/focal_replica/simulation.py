"""Finite-dimensional teacher--student simulation and ERM training.

The model is the one of section 2.1 of the paper::

    w_* ~ N(0, I_d),      ||w_*||^2 / d = r,
    x ~ N(0, I_d),        t = w_* . x / sqrt(d) ~ N(0, r),
    P(y = +1 | t) = sigma(2 t + B),

and the student minimises the ridge-regularised focal loss (sum convention)::

    L(theta) = sum_i ell_gamma( y_i (w . x_i / sqrt(d) + b) ) + lam/2 ||w||^2.

Reproducibility contract
------------------------
The archived per-seed main-curve table ``data/reference/finite_main_per_seed.csv``
was generated with a fixed, explicit seed scheme (see ``completion.py`` of the
supplementary experiments):

===========  ==========================================
role          stream
===========  ==========================================
teacher       ``default_rng(100*seed + 11)``
train         ``default_rng(100*seed + 22)``
test          ``default_rng(100*seed + 33)``
initialisation ``default_rng(100*seed + 44)``
===========  ==========================================

:func:`run_finite_fit` reproduces these streams *exactly*.  The ERM protocol is
also the archived one: four initialisations ``[0, N(0, .005), N(0, .005),
N(0, .5)]``; scipy L-BFGS-B with ``maxiter=12000, ftol=1e-15, gtol=1e-9,
maxls=100``; a trust-ncg polish whenever the relative gradient exceeds
``2e-7``; acceptance at ``rel_grad = max|grad| / max(1, max|theta|) <= 1e-6``;
and the lowest accepted objective wins.

Reproducibility level
---------------------
On one platform a rerun is bit-identical: two full grids produce identical
``m, q, b, ...`` columns.  Data generation is bit-identical *across* platforms
(the PCG64 streams do not depend on the machine); the archived training/test
class counts and the archived Monte-Carlo test errors are reproduced exactly.
The finite-dimensional *optimiser* path, however, is platform sensitive:
L-BFGS-B stops on a very flat objective (``rel_grad ~ 1e-10``) where several
accepted initialisations are tied to machine precision, so a different
BLAS/libm (the archive ran on Windows/MKL, the clean repo on Linux/OpenBLAS)
can select a slightly different iterate.  The observed cross-platform spread
of the 180 archived rows is ``~3e-8`` on the order parameters, ``~2e-9`` on the
test accuracies, while the objective per sample agrees to ``~1e-15``.

The archived run evaluated the focal loss as
``exp(-gamma * logaddexp(0, u)) * logaddexp(0, -u)``.  The algebraically equal
``sigma(-u)**gamma * logaddexp(0, -u)`` of :mod:`focal_replica.loss` differs
from it by at most one ulp; on a weakly conditioned fit that is enough to flip
a line-search decision and move the final iterate by ``~1e-12``.  To stay on
the archived bit path, :func:`risk_grad` uses the archived expression for the
*loss value* while taking the exact derivatives from :mod:`focal_replica.loss`
(they are bit-identical to the archived ones).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .geometry import accuracy_from_order_parameters
from .loss import focal_d1, focal_d2, focal_loss
from .quadrature import GaussHermite
from .teacher import bias_for_proportion

__all__ = [
    "make_teacher",
    "generate_data",
    "risk_grad",
    "fit_erm",
    "order_parameters",
    "population_accuracy",
    "run_finite_fit",
    "main_curve_per_seed",
]

#: Training/test batch used by the archived Monte-Carlo test evaluation.
MC_TEST_BATCH = 2000


def make_teacher(rng, d: int, r: float = 1.0) -> np.ndarray:
    """Draw a teacher ``w_*`` with ``||w_*||^2 / d = r``.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random stream used for the draw.
    d : int
        Input dimension.
    r : float
        Requested teacher variance (``r = 1`` in the manuscript).
    """
    d = int(d)
    w = np.asarray(rng.normal(size=d), dtype=float)
    # Same scalar multiplication order as the archived ``make_data``.
    return w * (np.sqrt(float(r) * d) / np.linalg.norm(w))


def generate_data(rng, d: int, n: int, r: float, B: float,
                  mu: np.ndarray | None = None):
    """Generate a teacher--student dataset ``(X, y, mu)`` with ``y`` in ``{-1, +1}``.

    If ``mu`` is ``None`` the teacher is drawn from ``rng`` first (so a single
    stream drives both the teacher and the sample); otherwise the supplied
    teacher is used and ``rng`` only drives the sample.
    """
    d, n = int(d), int(n)
    if mu is None:
        mu = make_teacher(rng, d, r)
    X = rng.normal(size=(n, d))
    p = expit(2.0 * (X @ mu / np.sqrt(d)) + float(B))
    y = np.where(rng.random(n) < p, 1.0, -1.0)
    return X, y, mu


def risk_grad(theta, X, y, gamma: float, lam: float, d: int, bias: bool = True):
    """Ridge-regularised focal-loss objective and its exact gradient.

    The objective is the *sum* (not mean) of the focal losses plus ``lam/2
    ||w||^2``; the bias is not penalised.  Returns ``(loss, grad)``.
    """
    theta = np.asarray(theta, dtype=float)
    d = int(d)
    if bias:
        w = theta[:-1]
        b = float(theta[-1])
    else:
        w = theta
        b = 0.0
    u = np.asarray(y, dtype=float) * (X @ w / np.sqrt(d) + b)
    # Archived loss arithmetic (one-ulp faithful to the reference run).
    L = np.logaddexp(0.0, -u)
    loss = float(np.sum(np.exp(-float(gamma) * np.logaddexp(0.0, u)) * L)
                 + 0.5 * float(lam) * float(w @ w))
    gz = np.asarray(y, dtype=float) * focal_d1(u, gamma)
    gw = X.T @ gz / np.sqrt(d) + float(lam) * w
    if bias:
        grad = np.concatenate([gw, [float(np.sum(gz))]])
    else:
        grad = gw
    return loss, grad


def _hessp(theta, v, X, y, gamma, lam, d, bias):
    """Hessian-vector product used by the trust-ncg polish."""
    theta = np.asarray(theta, dtype=float)
    if bias:
        wv, bv = v[:-1], v[-1]
    else:
        wv, bv = v, 0.0
    w = theta[:-1] if bias else theta
    b = float(theta[-1]) if bias else 0.0
    u = np.asarray(y, dtype=float) * (X @ w / np.sqrt(d) + b)
    h = focal_d2(u, gamma) * (X @ wv / np.sqrt(d) + bv)
    out = X.T @ h / np.sqrt(d) + float(lam) * wv
    if bias:
        return np.concatenate([out, [float(np.sum(h))]])
    return out


def fit_erm(X, y, gamma: float, lam: float, d: int, seed: int,
            n_init: int = 4, maxiter: int = 12000, polish: bool = True) -> dict:
    """Fit the focal-loss ERM model with the manuscript protocol.

    Four initialisations are used by default: ``zeros``, two draws with
    standard deviation ``0.005`` and one with ``0.5`` (all including the
    bias), in that order, from ``numpy.random.default_rng(seed)``.

    Returns
    -------
    dict
        ``w`` (student weights), ``b`` (bias), ``objective``, ``grad_inf``,
        ``rel_grad``, ``accepted`` (selected candidate accepted),
        ``n_valid`` (number of accepted starts), ``n_init``, ``records``
        (per-initialisation diagnostics) and ``selected_init`` (index).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    d = int(d)
    if X.shape[1] != d or X.shape[0] != y.size:
        raise ValueError("inconsistent shapes for (X, y, d)")
    gamma, lam = float(gamma), float(lam)
    n_init = int(n_init)
    if n_init < 1:
        raise ValueError("n_init must be positive")

    rng = np.random.default_rng(int(seed))
    inits = [np.zeros(d + 1)]
    scales = (0.005, 0.005, 0.5)
    for i in range(1, n_init):
        inits.append(rng.normal(size=d + 1) * scales[(i - 1) % len(scales)])

    records: list[dict] = []
    parameters: list[np.ndarray] = []
    for i, theta0 in enumerate(inits):
        t0 = time.perf_counter()
        res = minimize(
            risk_grad, theta0, args=(X, y, gamma, lam, d, True), jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-9,
                     "maxls": 100},
        )
        grad_inf = float(np.max(np.abs(res.jac)))
        rel_grad = grad_inf / max(1.0, float(np.max(np.abs(res.x))))
        polish_used = False
        if polish and rel_grad > 2e-7:
            try:
                pol = minimize(
                    risk_grad, res.x, args=(X, y, gamma, lam, d, True),
                    jac=True, hessp=_hessp, method="trust-ncg",
                    options={"gtol": 5e-9, "maxiter": 400},
                )
                if np.max(np.abs(pol.jac)) < np.max(np.abs(res.jac)):
                    res = pol
                    polish_used = True
            except Exception:  # pragma: no cover - defensive
                polish_used = False
            grad_inf = float(np.max(np.abs(res.jac)))
            rel_grad = grad_inf / max(1.0, float(np.max(np.abs(res.x))))
        theta = np.asarray(res.x, dtype=float)
        objective = float(res.fun)
        accepted = bool(np.isfinite(objective) and np.all(np.isfinite(theta))
                        and rel_grad <= 1e-6)
        u = y * (X @ theta[:-1] / np.sqrt(d) + float(theta[-1]))
        records.append(dict(
            init=i,
            final_success=bool(res.success),
            termination=str(res.message),
            status=int(res.status),
            niter=int(res.nit),
            nfev=int(res.nfev),
            polish_used=bool(polish_used),
            fun=objective,
            objective_per_d=objective / d,
            focal_loss_per_sample=float(np.mean(focal_loss(u, gamma))),
            grad_inf=grad_inf,
            rel_grad=rel_grad,
            accepted=accepted,
            elapsed_sec=float(time.perf_counter() - t0),
        ))
        parameters.append(theta)

    valid = [i for i, rec in enumerate(records) if rec["accepted"]]
    if not valid:
        raise RuntimeError("No accepted finite-dimensional initialization")
    best = min(valid, key=lambda i: records[i]["fun"])
    theta = parameters[best]
    return {
        "w": theta[:-1].copy(),
        "b": float(theta[-1]),
        "objective": float(records[best]["fun"]),
        "grad_inf": float(records[best]["grad_inf"]),
        "rel_grad": float(records[best]["rel_grad"]),
        "accepted": True,
        "n_valid": len(valid),
        "n_init": len(records),
        "records": records,
        "selected_init": int(best),
    }


def order_parameters(w, b: float, mu, r: float = 1.0) -> dict:
    """Map a fitted student to the order parameters ``(m, q, a, c, tau, b)``."""
    w = np.asarray(w, dtype=float)
    d = w.size
    m = float(w @ np.asarray(mu, dtype=float) / d)
    q = float(w @ w / d)
    if q <= 0.0:
        raise ValueError("q must be positive")
    a = float(np.sqrt(q))
    c = float(m / np.sqrt(float(r) * q))
    tau = float(b) / a
    return {"m": m, "q": q, "a": a, "c": c, "tau": tau, "b": float(b)}


def population_accuracy(m: float, q: float, b: float, r: float, B: float,
                        gh: GaussHermite | None = None) -> dict:
    """Exact Gaussian test accuracy of a classifier with order parameters ``(m, q, b)``.

    Returns ``A_pos`` (minority recall), ``A_neg`` (specificity),
    ``accuracy`` and ``balanced``.
    """
    out = accuracy_from_order_parameters(m, q, b, r, B, gh)
    return {"A_pos": out["A_pos"], "A_neg": out["A_neg"],
            "accuracy": out["accuracy"], "balanced": out["balanced"]}


def _generate_train(seed: int, d: int, alpha: float, r: float, B: float,
                    mu: np.ndarray):
    """Archived main-protocol training stream ``(X, y)`` for one dataset."""
    rng = np.random.default_rng(100 * int(seed) + 22)
    n = int(round(float(alpha) * d))
    X = rng.normal(size=(n, d))
    p = expit(2.0 * (X @ mu / np.sqrt(d)) + float(B))
    y = np.where(rng.random(n) < p, 1.0, -1.0)
    return X, y, n


def _mc_test_errors(w, b, mu, d: int, B: float, seed: int, n_test: int):
    """Archived batched Monte-Carlo test error estimate for one student."""
    rng = np.random.default_rng(100 * int(seed) + 33)
    n_test = int(n_test)
    pos = neg = err_pos = err_neg = 0
    for start in range(0, n_test, MC_TEST_BATCH):
        b_size = min(MC_TEST_BATCH, n_test - start)
        Xt = rng.normal(size=(b_size, d))
        yt = rng.random(b_size) < expit(2.0 * (Xt @ mu / np.sqrt(d)) + float(B))
        pos += int(yt.sum())
        neg += int((~yt).sum())
        pred = Xt @ w / np.sqrt(d) + b > 0.0
        err_pos += int((~pred & yt).sum())
        err_neg += int((pred & ~yt).sum())
    return dict(
        n_test_pos=pos, n_test_neg=neg,
        mc_e_pos=(err_pos / pos) if pos else float("nan"),
        mc_e_neg=(err_neg / neg) if neg else float("nan"),
        mc_epsilon=((err_pos + err_neg) / n_test) if n_test else float("nan"),
    )


def run_finite_fit(d: int, alpha: float, r: float, pi: float, gamma: float,
                   lam: float, seed: int, gh: GaussHermite | None = None,
                   n_test: int = 100000) -> dict:
    """Run one finite-dimensional ERM dataset and evaluate it exactly.

    The data streams are bit-identical to the archived main-curve run (teacher
    ``100*seed+11``, training ``100*seed+22``, initialisation ``100*seed+44``).
    If ``n_test`` is positive, a batched Monte-Carlo test estimate on the
    archived test stream ``100*seed+33`` is returned as well.

    Returns
    -------
    dict
        Order parameters, exact test geometry, the selected fit's relative
        gradient and objective per sample, and timing information.
    """
    d = int(d)
    seed = int(seed)
    if gh is None:
        gh = GaussHermite(160)
    r, pi, gamma, lam = float(r), float(pi), float(gamma), float(lam)
    B = bias_for_proportion(pi, r, gh)
    mu = make_teacher(np.random.default_rng(100 * seed + 11), d, r)
    X, y, n = _generate_train(seed, d, alpha, r, B, mu)

    t0 = time.perf_counter()
    fit = fit_erm(X, y, gamma, lam, d, seed=100 * seed + 44)
    fit_time = float(time.perf_counter() - t0)

    w, b = fit["w"], fit["b"]
    params = order_parameters(w, b, mu, r)
    q = params["q"]
    acc = accuracy_from_order_parameters(params["m"], q, b, r, B, gh)
    pi_pop = acc["pi"]
    A_pos, A_neg = acc["A_pos"], acc["A_neg"]
    accuracy = pi_pop * A_pos + (1.0 - pi_pop) * A_neg
    row = {
        "m": params["m"], "q": q, "b": params["b"], "a": params["a"],
        "c": params["c"], "tau": params["tau"],
        "A_pos": A_pos, "A_neg": A_neg, "accuracy": accuracy,
        "balanced_accuracy": 0.5 * (A_pos + A_neg),
        "epsilon": pi_pop * (1.0 - A_pos) + (1.0 - pi_pop) * (1.0 - A_neg),
        "e_pos": 1.0 - A_pos, "e_neg": 1.0 - A_neg,
        "n_train_pos": int((y > 0).sum()), "n_train_neg": int((y < 0).sum()),
        "rel_grad": fit["rel_grad"], "objective_per_d": fit["objective"] / d,
        "fit_time": fit_time, "seed": seed, "d": d, "gamma": gamma,
        "B": B, "n": n, "pi": pi, "alpha": float(alpha), "lam": lam,
        "best_init": fit["selected_init"], "n_valid": fit["n_valid"],
        "scale": params["a"],
    }
    if n_test is not None and int(n_test) > 0:
        row.update(_mc_test_errors(w, b, mu, d, B, seed, int(n_test)))
    return row


#: Column order of the archived per-seed main-curve table (timings excluded).
MAIN_CURVE_COLUMNS = [
    "case", "pi", "alpha", "lam", "B", "d", "n", "seed", "teacher_seed",
    "train_seed", "test_seed", "init_seed", "gamma", "m", "q", "b", "c",
    "tau", "scale", "n_train_pos", "n_train_neg", "best_init", "rel_grad",
    "objective_per_d", "A_pos", "A_neg", "accuracy", "balanced_accuracy",
    "epsilon", "e_pos", "e_neg", "fit_time", "n_test_pos", "n_test_neg",
    "mc_e_pos", "mc_e_neg", "mc_epsilon",
]


def main_curve_per_seed(d: int = 800, seeds=range(10),
                        gammas=(0, 1, 2, 3, 4, 5),
                        cases=("A", "B", "C")) -> "object":
    """Per-seed finite-dimensional main curve as a :class:`pandas.DataFrame`.

    Columns follow ``data/reference/finite_main_per_seed.csv`` (the archived
    wall-clock column ``elapsed_sec`` is replaced by ``fit_time``, and the
    provenance columns ``origin_run``/``reused`` do not apply to a fresh run).
    """
    import pandas as pd

    from .experiment import CASES

    rows = []
    for case in cases:
        cfg = CASES[case]
        for seed in seeds:
            for gamma in gammas:
                out = run_finite_fit(
                    d=d, alpha=cfg["alpha"], r=1.0, pi=cfg["pi"],
                    gamma=gamma, lam=cfg["lam"], seed=seed,
                )
                row = dict(out)
                row["case"] = case
                row["teacher_seed"] = 100 * int(seed) + 11
                row["train_seed"] = 100 * int(seed) + 22
                row["test_seed"] = 100 * int(seed) + 33
                row["init_seed"] = 100 * int(seed) + 44
                rows.append(row)
    frame = pd.DataFrame(rows)
    columns = [c for c in MAIN_CURVE_COLUMNS if c in frame.columns]
    return frame[columns]
