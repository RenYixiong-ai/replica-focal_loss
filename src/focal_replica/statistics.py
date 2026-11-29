"""Paired bootstrap, confidence intervals and threshold selection.

The independent unit of the finite-dimensional experiments is the *training
dataset* (one seed), never an optimisation initialisation, a test batch or a
hyper-parameter candidate.  All resampling below is therefore over datasets.

The manuscript interval convention for the finite main curve is the
percentile bootstrap of the mean: for each case one set of resample indices is
drawn and then reused for every ``gamma`` and every metric, so the intervals of
different points stay paired.  :func:`bootstrap_summary` implements exactly
that convention and reproduces ``data/reference/finite_main_summary.csv`` to
machine precision from ``data/reference/finite_main_per_seed.csv``.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import t as _t_dist

__all__ = [
    "percentile_mean_ci",
    "bootstrap_mean_ci",
    "bootstrap_summary",
    "paired_t_ci",
    "select_threshold_negative",
    "adjust_level",
]

#: Default bootstrap seed of the manuscript (``completion.py``/``analysis()``).
BOOTSTRAP_SEED = 20261015
#: Default number of bootstrap resamples.
BOOTSTRAP_REPS = 10000


def _as_float_1d(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite")
    return arr


def percentile_mean_ci(values, rng, n_boot: int = BOOTSTRAP_REPS):
    """Percentile 2.5/97.5 bootstrap interval of the sample mean.

    ``rng`` is a :class:`numpy.random.Generator`; the caller controls the
    random stream.  Returns ``(lo, hi)`` as plain floats.
    """
    arr = _as_float_1d(values)
    n_boot = int(n_boot)
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def bootstrap_mean_ci(values, rng_seed: int = BOOTSTRAP_SEED,
                      n_boot: int = BOOTSTRAP_REPS):
    """Convenience wrapper of :func:`percentile_mean_ci` taking a seed."""
    rng = np.random.default_rng(int(rng_seed))
    return percentile_mean_ci(values, rng, n_boot=n_boot)


def bootstrap_summary(per_seed_df, metrics, group_cols=("case",),
                      rng_seed: int = BOOTSTRAP_SEED,
                      n_boot: int = BOOTSTRAP_REPS,
                      gamma_col: str = "gamma", seed_col: str = "seed",
                      baseline_gamma: float = 0.0,
                      include_paired: bool = False):
    """Pointwise percentile-bootstrap summary of a per-seed table.

    For every group of ``group_cols`` (a ``case`` in the manuscript table) one
    set of ``(n_boot, n_seed)`` resample indices is drawn and *reused* for all
    ``gamma`` values and all metrics; this is the manuscript convention and it
    keeps the intervals of the curve paired across ``gamma``.

    Parameters
    ----------
    per_seed_df : pandas.DataFrame
        Long table with one row per ``(group, gamma, seed)``.
    metrics : sequence of str
        Metric columns to summarise (e.g. ``A_pos``, ``scale``, ``c``).
    group_cols : sequence of str
        Grouping columns; one bootstrap index set is drawn per group.
    rng_seed : int
        Seed of ``numpy.random.default_rng``.
    n_boot : int
        Number of bootstrap resamples (10000 in the manuscript).
    include_paired : bool
        If ``True``, append the paired differences against
        ``baseline_gamma`` and mark every row with a ``relation`` column
        (``"value"`` or ``"difference"``).  The default returns only the
        summary table, whose columns match the archived
        ``finite_main_summary.csv``.

    Returns
    -------
    pandas.DataFrame
        Columns ``[*group_cols, "gamma", "metric", "mean", "sd", "lo", "hi",
        "n"]`` (plus ``"relation"`` when ``include_paired`` is true).
    """
    import pandas as pd

    group_cols = list(group_cols)
    metrics = list(metrics)
    required = set(group_cols) | {gamma_col, seed_col, *metrics}
    missing = required - set(per_seed_df.columns)
    if missing:
        raise KeyError(f"missing columns in per_seed_df: {sorted(missing)}")
    rng = np.random.default_rng(int(rng_seed))
    n_boot = int(n_boot)

    summary_rows: list[dict] = []
    paired_rows: list[dict] = []
    grouped = per_seed_df.groupby(group_cols, sort=True)
    for key, sub in grouped:
        key = key if isinstance(key, tuple) else (key,)
        base = sub[sub[gamma_col] == baseline_gamma]
        if base.empty:
            raise ValueError(f"no baseline rows (gamma={baseline_gamma}) for {key}")
        n_seed = int(base[seed_col].nunique())
        if n_seed < 2:
            raise ValueError("bootstrap intervals need at least two datasets")
        indices = rng.integers(0, n_seed, size=(n_boot, n_seed))
        base = base.sort_values(seed_col)
        for gamma in sorted(sub[gamma_col].unique()):
            group = sub[sub[gamma_col] == gamma].sort_values(seed_col)
            if len(group) != n_seed:
                raise ValueError("unbalanced per-seed table across gamma")
            for metric in metrics:
                values = group[metric].to_numpy(dtype=float)
                reference = base[metric].to_numpy(dtype=float)
                lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
                rec = {col: val for col, val in zip(group_cols, key)}
                rec.update(gamma=gamma, metric=metric, mean=float(values.mean()),
                           sd=float(values.std(ddof=1)), lo=float(lo),
                           hi=float(hi), n=n_seed, relation="value")
                summary_rows.append(rec)
                if include_paired:
                    delta = values - reference
                    dlo, dhi = np.quantile(delta[indices].mean(axis=1),
                                           [0.025, 0.975])
                    prec = {col: val for col, val in zip(group_cols, key)}
                    prec.update(gamma=gamma, metric=metric,
                                mean=float(delta.mean()),
                                sd=float(delta.std(ddof=1)), lo=float(dlo),
                                hi=float(dhi), n=n_seed, relation="difference")
                    paired_rows.append(prec)

    columns = [*group_cols, "gamma", "metric", "mean", "sd", "lo", "hi", "n"]
    if not include_paired:
        return pd.DataFrame(summary_rows, columns=columns)
    return pd.DataFrame(summary_rows + paired_rows, columns=columns + ["relation"])


def paired_t_ci(x, y):
    """Paired Student-t 95% interval of the mean difference ``x - y``.

    Returns ``(mean, halfwidth)`` with ``halfwidth = t_{.975, n-1} sd / sqrt(n)``
    and ``sd`` the sample standard deviation (``ddof=1``) of the per-dataset
    differences.  This is the "default" interval used in
    ``data/reference/matched_fpr/default_matched_diff.csv``.
    """
    dx = np.asarray(x, dtype=float).ravel()
    dy = np.asarray(y, dtype=float).ravel()
    if dx.shape != dy.shape:
        raise ValueError("x and y must have the same shape")
    delta = dx - dy
    n = delta.size
    if n < 2:
        raise ValueError("paired_t_ci needs at least two pairs")
    mean = float(delta.mean())
    halfwidth = float(_t_dist.ppf(0.975, n - 1) * delta.std(ddof=1) / math.sqrt(n))
    return mean, halfwidth


def select_threshold_negative(scores_neg, target_fpr: float) -> float:
    """Validation threshold from the negative-class score order statistics.

    With ``m`` validation negatives sorted in decreasing order and
    ``k = floor(target_fpr * m)``, the threshold is the ``k``-th largest
    negative score.  If ties at the cutoff would admit more than ``k`` false
    positives, the threshold is moved one ulp above it (conservative tie
    handling).  ``k = 0`` uses one ulp above the largest negative score.
    """
    scores = np.asarray(scores_neg, dtype=float).ravel()
    if scores.size == 0:
        raise ValueError("no negative validation scores")
    if not np.all(np.isfinite(scores)):
        raise ValueError("validation scores must be finite")
    if not 0.0 <= float(target_fpr) <= 1.0:
        raise ValueError("target_fpr must lie in [0, 1]")
    neg = np.sort(scores)[::-1]
    m = neg.size
    k = int(math.floor(float(target_fpr) * m))
    if k <= 0:
        return float(np.nextafter(neg[0], np.inf))
    threshold = float(neg[k - 1])
    if int(np.sum(neg >= threshold)) > k:
        threshold = float(np.nextafter(threshold, np.inf))
    return threshold


def adjust_level(base: float = 0.05, K: int = 1) -> float:
    """Bonferroni-style adjusted confidence level ``1 - base / K``.

    The manuscript uses ``base = 0.05`` and ``K = 3`` (the three configurations
    A, B, C) for the matched-FPR recall intervals, giving level ``0.98333...``.
    """
    K = int(K)
    if K < 1:
        raise ValueError("K must be at least 1")
    if not 0.0 < float(base) < 1.0:
        raise ValueError("base must lie in (0, 1)")
    return 1.0 - float(base) / K
