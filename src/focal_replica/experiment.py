"""The manuscript's finite-dimensional experiment protocols.

Main curve
----------
:func:`main_curves` reruns the finite-dimensional ERM grid behind Fig. 1/2:
three configurations ``A``, ``B``, ``C``; ``d = 800``; ten datasets per
configuration and the integer focal parameters ``gamma = 0, ..., 5``.  The data
streams and the optimisation protocol are the archived ones, so the per-seed
table reproduces ``data/reference/finite_main_per_seed.csv`` (see
:mod:`focal_replica.simulation`).

Matched false-positive-rate protocol
------------------------------------
:func:`matched_fpr` is a *fresh protocol*, **not** a bit-identical rerun of the
archived matched-FPR experiment.  The archived experiment
(``innovation_experiments_20261016``) derived every random stream from SHA-256
role namespaces (``innovation-v1|namespace|seed|role``); this clean repository
keeps the simpler main-protocol scheme (``100*seed + offset``).  The protocol
itself is the same:

* one dataset (teacher, training, validation and test streams) per ``seed``,
  shared by ``gamma = 0`` and ``gamma = 2`` so the comparison is paired;
* ``n_val = max(n, 20000, ceil(1000/pi))`` and
  ``n_test = max(100000, ceil(5000/pi))``;
* the classification threshold is selected on the *validation* negatives only,
  as the ``k``-th largest negative score with ``k = floor(target_fpr * m)`` and
  conservative tie handling (:func:`focal_replica.statistics.select_threshold_negative`);
  the test sample never influences threshold selection;
* the test confusion counts and TPR/FPR are reported at each nominal target and
  for the raw ``0`` threshold (``target_fpr = NaN``).

Because the streams differ, the realised thresholds and counts differ from
``data/reference/matched_fpr/confusion_counts.csv``; the *columns* are the same.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

from .simulation import fit_erm, make_teacher
from .statistics import select_threshold_negative
from .teacher import bias_for_proportion

__all__ = ["CASES", "main_curves", "matched_fpr", "matched_fpr_dataset"]

#: The three configurations of the manuscript finite-dimensional experiment.
CASES = {
    "A": dict(pi=0.3, alpha=2.0, lam=1.0),
    "B": dict(pi=0.1, alpha=4.0, lam=0.1),
    "C": dict(pi=0.1, alpha=1.0, lam=0.1),
}

#: Test-batch size used by the archived matched-FPR streaming evaluation.
TEST_BATCH = 5000
#: Validation streaming batch (keeps the design matrix in cache).
VALIDATION_BATCH = 5000


def main_curves(d=800, seeds=range(10), gammas=(0, 1, 2, 3, 4, 5)):
    """Per-seed finite-dimensional main curve for configurations A, B and C."""
    from .simulation import main_curve_per_seed

    return main_curve_per_seed(d=d, seeds=seeds, gammas=gammas,
                               cases=tuple(CASES))


def _iter_batches(rng, d: int, n_total: int, mu: np.ndarray, B: float,
                  batch: int):
    """Yield label/model streams of a fixed size from one random stream."""
    remaining = int(n_total)
    batch = int(batch)
    while remaining > 0:
        size = min(batch, remaining)
        X = rng.normal(size=(size, d))
        p = expit(2.0 * (X @ mu / np.sqrt(d)) + float(B))
        y = np.where(rng.random(size) < p, 1.0, -1.0)
        yield X, y
        remaining -= size


def _confusion(z, y, threshold: float) -> dict:
    """Confusion counts of ``z >= threshold`` against ``y`` (``y`` in {-1, +1})."""
    y_pos = y > 0
    pred = z >= threshold
    n_pos = int(y_pos.sum())
    n_neg = int((~y_pos).sum())
    tp = int((pred & y_pos).sum())
    fp = int((pred & ~y_pos).sum())
    fn = n_pos - tp
    tn = n_neg - fp
    return {
        "n": int(z.size), "n_pos": n_pos, "n_neg": n_neg,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fpr": fp / n_neg, "tpr": tp / n_pos,
        "e_pos": fn / n_pos, "e_neg": fp / n_neg,
        "epsilon": (fp + fn) / int(z.size),
        "pi_empirical": n_pos / int(z.size),
        "zero_scores": int(np.sum(z == threshold)),
    }


def matched_fpr_dataset(case_id: str, seed: int, d: int = 1600,
                        gammas=(0, 2),
                        target_fprs=(0.005, 0.01, 0.02, 0.05, 0.1)):
    """Run the matched-FPR protocol for one ``(case, seed)`` dataset.

    Returns a list of row dictionaries with the same columns as
    ``data/reference/matched_fpr/confusion_counts.csv``.  This helper is public
    so the driver script can parallelise over datasets.
    """
    cfg = CASES[case_id]
    d = int(d)
    seed = int(seed)
    r = 1.0
    pi = float(cfg["pi"])
    B = bias_for_proportion(pi, r)

    # One dataset per seed, shared by every gamma (paired comparison).
    mu = make_teacher(np.random.default_rng(100 * seed + 11), d, r)
    train_rng = np.random.default_rng(100 * seed + 22)
    n = int(round(float(cfg["alpha"]) * d))
    X = train_rng.normal(size=(n, d))
    p = expit(2.0 * (X @ mu / np.sqrt(d)) + B)
    y = np.where(train_rng.random(n) < p, 1.0, -1.0)

    # Same initialisation stream for both gammas (paired optimisation).
    models = {float(g): fit_erm(X, y, float(g), cfg["lam"], d,
                                seed=100 * seed + 44)
              for g in gammas}

    n_val = int(max(n, 20000, math.ceil(1000.0 / pi)))
    n_test = int(max(100000, math.ceil(5000.0 / pi)))

    val_scores = {g: [] for g in models}
    val_y = []
    val_rng = np.random.default_rng(100 * seed + 33)
    for Xb, yb in _iter_batches(val_rng, d, n_val, mu, B, VALIDATION_BATCH):
        val_y.append(yb)
        for g, fit in models.items():
            val_scores[g].append(Xb @ fit["w"] / np.sqrt(d) + fit["b"])
    val_y = np.concatenate(val_y)
    neg_val = val_y < 0
    thresholds = {}
    for g, fit in models.items():
        scores = np.concatenate(val_scores[g])
        for target in target_fprs:
            thresholds[(g, float(target))] = select_threshold_negative(
                scores[neg_val], float(target))

    # A single streaming pass over the test role for all models and thresholds.
    keys = [(g, None) for g in models]
    keys += [(g, float(t)) for g in models for t in target_fprs]
    counters = {k: dict(tp=0, fp=0, fn=0, tn=0, n=0, n_pos=0, n_neg=0, zero=0)
                for k in keys}
    test_rng = np.random.default_rng(100 * seed + 55)
    for Xb, yb in _iter_batches(test_rng, d, n_test, mu, B, TEST_BATCH):
        y_pos = yb > 0
        for g, fit in models.items():
            z = Xb @ fit["w"] / np.sqrt(d) + fit["b"]
            for target in (None, *[float(t) for t in target_fprs]):
                thr = 0.0 if target is None else thresholds[(g, target)]
                pred = z >= thr
                c = counters[(g, target)]
                c["tp"] += int((pred & y_pos).sum())
                c["fp"] += int((pred & ~y_pos).sum())
                c["fn"] += int((~pred & y_pos).sum())
                c["tn"] += int((~pred & ~y_pos).sum())
                c["n"] += int(z.size)
                c["n_pos"] += int(y_pos.sum())
                c["n_neg"] += int((~y_pos).sum())
                c["zero"] += int(np.sum(z == thr))

    rows = []
    for g in models:
        for target in (None, *[float(t) for t in target_fprs]):
            c = counters[(g, target)]
            n_pos, n_neg = c["n_pos"], c["n_neg"]
            thr = 0.0 if target is None else thresholds[(g, target)]
            rows.append(dict(
                case_id=case_id, seed=seed, d=d, gamma=float(g),
                target_fpr=np.nan if target is None else float(target),
                n=c["n"], n_pos=n_pos, n_neg=n_neg,
                tp=c["tp"], fp=c["fp"], fn=c["fn"], tn=c["tn"],
                fpr=c["fp"] / n_neg, tpr=c["tp"] / n_pos,
                e_pos=c["fn"] / n_pos, e_neg=c["fp"] / n_neg,
                epsilon=(c["fp"] + c["fn"]) / c["n"],
                pi_empirical=n_pos / c["n"],
                zero_scores=c["zero"], threshold=float(thr),
            ))
    return rows


#: Column order of ``data/reference/matched_fpr/confusion_counts.csv``.
CONFUSION_COLUMNS = [
    "case_id", "seed", "d", "gamma", "target_fpr", "n", "n_pos", "n_neg",
    "tp", "fp", "fn", "tn", "fpr", "tpr", "e_pos", "e_neg", "epsilon",
    "pi_empirical", "zero_scores", "threshold",
]


def matched_fpr(d: int = 1600, seeds=range(1000, 1020), gamma=(0, 2),
                target_fprs=(0.005, 0.01, 0.02, 0.05, 0.1)):
    """Matched-FPR confusion counts, one row per ``(case, seed, gamma, target)``.

    This is a fresh protocol (see the module docstring): the data streams follow
    the main-protocol seed scheme rather than the archived SHA-256 namespaces,
    so the numbers are not bit-identical to
    ``data/reference/matched_fpr/confusion_counts.csv`` even though the columns
    are the same.
    """
    import pandas as pd

    rows = []
    for case_id in CASES:
        for seed in seeds:
            rows.extend(matched_fpr_dataset(
                case_id, seed, d=d, gammas=gamma, target_fprs=target_fprs))
    return pd.DataFrame(rows, columns=CONFUSION_COLUMNS)
