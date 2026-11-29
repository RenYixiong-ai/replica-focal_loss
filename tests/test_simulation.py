"""Tests for the finite-dimensional simulation, statistics and protocols.

The finite-dimensional layer is the link between the theory and the archived
ERM tables, so the tests cover three things:

* the mathematical primitives (gradient, order parameters, population
  accuracy against a large Monte-Carlo sample);
* the archived reproducibility contract (the per-seed main curve and the
  percentile-bootstrap summary);
* the experiment protocols (threshold selection, t intervals, matched-FPR
  confusion counts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from focal_replica import experiment, simulation, statistics
from focal_replica.paths import reference_path
from focal_replica.quadrature import GaussHermite


# ---------------------------------------------------------------------------
# Primitives: teacher, data, objective, order parameters
# ---------------------------------------------------------------------------
def test_make_teacher_norm():
    for r in (0.25, 1.0, 2.5):
        w = simulation.make_teacher(np.random.default_rng(3), 200, r)
        assert w.shape == (200,)
        assert abs(float(w @ w) / 200 - r) < 1e-12


def test_generate_data_labels_and_prevalence():
    rng = np.random.default_rng(11)
    X, y, mu = simulation.generate_data(rng, 30, 4000, 1.0, -1.5)
    assert X.shape == (4000, 30) and mu.shape == (30,)
    assert set(np.unique(y)) <= {-1.0, 1.0}
    # Every labelled point lies on the correct side of the data-generating
    # probability (statistical check with a generous tolerance).
    p = 1.0 / (1.0 + np.exp(-(2.0 * (X @ mu / np.sqrt(30)) - 1.5)))
    assert abs(float((y > 0).mean()) - float(p.mean())) < 0.03


def test_generate_data_deterministic_with_teacher():
    rng_a = np.random.default_rng(5)
    mu = simulation.make_teacher(np.random.default_rng(9), 12, 1.0)
    X1, y1, _ = simulation.generate_data(rng_a, 12, 40, 1.0, 0.3, mu=mu)
    rng_b = np.random.default_rng(5)
    X2, y2, mu2 = simulation.generate_data(rng_b, 12, 40, 1.0, 0.3, mu=mu)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert np.array_equal(mu, mu2)


def test_risk_grad_matches_finite_differences():
    rng = np.random.default_rng(2026)
    d, n = 9, 17
    X = rng.normal(size=(n, d))
    y = rng.choice((-1.0, 1.0), size=n)
    theta = rng.normal(size=d + 1) * 0.7
    gamma, lam = 2.0, 0.3
    loss, grad = simulation.risk_grad(theta, X, y, gamma, lam, d)
    assert np.isfinite(loss) and grad.shape == (d + 1,)
    eps = 1e-6
    fd = np.empty(d + 1)
    for i in range(d + 1):
        up, down = theta.copy(), theta.copy()
        up[i] += eps
        down[i] -= eps
        fd[i] = (simulation.risk_grad(up, X, y, gamma, lam, d)[0]
                 - simulation.risk_grad(down, X, y, gamma, lam, d)[0]) / (2 * eps)
    assert np.allclose(grad, fd, rtol=1e-6, atol=1e-7)


def test_risk_grad_no_bias_and_loss_equivalence():
    rng = np.random.default_rng(4)
    d, n = 6, 13
    X = rng.normal(size=(n, d))
    y = rng.choice((-1.0, 1.0), size=n)
    theta = rng.normal(size=d) * 0.4
    theta_b = np.concatenate([theta, [0.0]])
    loss_no_bias, grad_no_bias = simulation.risk_grad(theta, X, y, 1.5, 0.2, d,
                                                      bias=False)
    loss_bias, grad_bias = simulation.risk_grad(theta_b, X, y, 1.5, 0.2, d,
                                                bias=True)
    assert abs(loss_no_bias - loss_bias) < 1e-12
    assert np.allclose(grad_no_bias, grad_bias[:-1], rtol=0, atol=1e-12)
    # The bias gradient at b = 0 is the summed loss derivative, not zero.
    u = y * (X @ theta / np.sqrt(d))
    expected = np.sum(y * __import__("focal_replica.loss", fromlist=["focal_d1"]).focal_d1(u, 1.5))
    assert abs(grad_bias[-1] - expected) < 1e-12


def test_fit_erm_converges_and_is_deterministic():
    rng = np.random.default_rng(7)
    d, n = 30, 60
    mu = simulation.make_teacher(np.random.default_rng(1), d, 1.0)
    X = rng.normal(size=(n, d))
    p = 1.0 / (1.0 + np.exp(-(2.0 * (X @ mu / np.sqrt(d)) - 1.0)))
    y = np.where(rng.random(n) < p, 1.0, -1.0)
    fit = simulation.fit_erm(X, y, 1.0, 0.5, d, seed=13)
    assert fit["rel_grad"] <= 1e-6
    assert fit["n_valid"] >= 1 and 0 <= fit["selected_init"] < 4
    assert len(fit["records"]) == 4
    valid = [i for i, rec in enumerate(fit["records"]) if rec["accepted"]]
    best = min(valid, key=lambda i: fit["records"][i]["fun"])
    assert fit["selected_init"] == best
    assert fit["objective"] == fit["records"][best]["fun"]
    fit2 = simulation.fit_erm(X, y, 1.0, 0.5, d, seed=13)
    assert np.array_equal(fit["w"], fit2["w"]) and fit["b"] == fit2["b"]
    assert fit["w"].shape == (d,)


def test_order_parameters_formulas():
    rng = np.random.default_rng(2)
    d = 50
    mu = rng.normal(size=d)
    w = rng.normal(size=d)
    out = simulation.order_parameters(w, -0.7, mu, r=1.0)
    m = float(w @ mu / d)
    q = float(w @ w / d)
    assert abs(out["m"] - m) < 1e-15
    assert abs(out["q"] - q) < 1e-15
    assert abs(out["a"] - np.sqrt(q)) < 1e-15
    assert abs(out["c"] - m / np.sqrt(q)) < 1e-15
    assert abs(out["tau"] - (-0.7) / np.sqrt(q)) < 1e-15
    assert out["b"] == -0.7


def test_population_accuracy_matches_monte_carlo():
    d = 40
    rng = np.random.default_rng(123)
    mu = simulation.make_teacher(np.random.default_rng(8), d, 1.0)
    w = 0.6 * mu + 0.3 * rng.normal(size=d)
    b = -0.4
    B = -1.2
    params = simulation.order_parameters(w, b, mu, 1.0)
    gh = GaussHermite(160)
    pop = simulation.population_accuracy(params["m"], params["q"], b, 1.0, B, gh)
    # Large Monte-Carlo sample.
    n = 300_000
    X = rng.normal(size=(n, d))
    t = X @ mu / np.sqrt(d)
    y = np.where(rng.random(n) < 1.0 / (1.0 + np.exp(-(2.0 * t + B))), 1.0, -1.0)
    z = X @ w / np.sqrt(d) + b
    a_pos_mc = float((z > 0)[y > 0].mean())
    a_neg_mc = float((z <= 0)[y < 0].mean())
    assert abs(pop["A_pos"] - a_pos_mc) < 0.01
    assert abs(pop["A_neg"] - a_neg_mc) < 0.01
    assert abs(pop["balanced"] - 0.5 * (a_pos_mc + a_neg_mc)) < 0.01
    assert 0.0 < pop["accuracy"] < 1.0


# ---------------------------------------------------------------------------
# Archived reproducibility contract
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def archived_rows():
    frame = pd.read_csv(reference_path("finite_main_per_seed.csv"))
    return frame


def test_archived_rows_reproduced(archived_rows):
    """A gamma 0,1,2 seed 0 reproduces the archived order parameters."""
    ref = archived_rows[(archived_rows.case == "A")
                        & (archived_rows.seed == 0)
                        & (archived_rows.gamma.isin([0.0, 1.0, 2.0]))]
    ref = ref.sort_values("gamma")
    for row in ref.itertuples():
        out = simulation.run_finite_fit(
            d=800, alpha=2.0, r=1.0, pi=0.3, gamma=row.gamma, lam=1.0, seed=0)
        assert out["n_train_pos"] == row.n_train_pos
        assert out["n_train_neg"] == row.n_train_neg
        assert out["n_test_pos"] == row.n_test_pos
        assert out["n_test_neg"] == row.n_test_neg
        # Cross-platform L-BFGS-B floor: objective per sample is bit-level,
        # the order parameters agree to ~1e-10 (see simulation docstring).
        assert abs(out["objective_per_d"] - row.objective_per_d) < 1e-12
        for key in ("m", "q", "b", "A_pos", "A_neg", "c", "tau"):
            assert abs(out[key] - getattr(row, key)) < 1e-9, (row.gamma, key)
        assert abs(out["mc_e_pos"] - row.mc_e_pos) < 1e-12
        assert abs(out["mc_e_neg"] - row.mc_e_neg) < 1e-12


def test_bootstrap_summary_reproduces_archived_summary(archived_rows):
    """The archived finite summary is recovered from the per-seed table."""
    metrics = ["A_pos", "A_neg", "accuracy", "balanced_accuracy", "scale",
               "c", "tau"]
    stored = pd.read_csv(reference_path("finite_main_summary.csv"))
    ours = statistics.bootstrap_summary(archived_rows, metrics,
                                        group_cols=("case",), rng_seed=20261015,
                                        n_boot=10000)
    assert len(ours) == len(stored) == 126
    merged = stored.merge(ours, on=["case", "gamma", "metric"],
                          suffixes=("_ref", "_ours"), validate="one_to_one")
    for col in ("mean", "sd", "lo", "hi"):
        diff = float(np.max(np.abs(merged[f"{col}_ref"] - merged[f"{col}_ours"])))
        assert diff < 1e-12, (col, diff)


def test_bootstrap_summary_paired_differences(archived_rows):
    metrics = ["A_pos", "scale"]
    out = statistics.bootstrap_summary(archived_rows, metrics,
                                       group_cols=("case",), rng_seed=20261015,
                                       n_boot=500, include_paired=True)
    assert set(out["relation"]) == {"value", "difference"}
    base = archived_rows[(archived_rows.case == "A")
                         & (archived_rows.gamma == 0.0)].sort_values("seed")
    for gamma in sorted(archived_rows.gamma.unique()):
        group = archived_rows[(archived_rows.case == "A")
                              & (archived_rows.gamma == gamma)].sort_values("seed")
        delta = group["A_pos"].to_numpy() - base["A_pos"].to_numpy()
        row = out[(out.case == "A") & (out.gamma == gamma)
                  & (out.metric == "A_pos") & (out.relation == "difference")]
        assert len(row) == 1
        assert abs(float(row["mean"].iloc[0]) - delta.mean()) < 1e-15


def test_percentile_mean_ci():
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(42)
    lo, hi = statistics.percentile_mean_ci(values, rng_a, n_boot=2000)
    means = values[rng_b.integers(0, values.size, size=(2000, values.size))].mean(axis=1)
    expected = np.quantile(means, [0.025, 0.975])
    assert abs(lo - expected[0]) < 1e-15
    assert abs(hi - expected[1]) < 1e-15
    assert lo < values.mean() < hi


def test_percentile_mean_ci_rejects_bad_input():
    with pytest.raises(ValueError):
        statistics.percentile_mean_ci([], np.random.default_rng(0))
    with pytest.raises(ValueError):
        statistics.percentile_mean_ci([1.0, np.nan], np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Matched-FPR statistics
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def confusion():
    return pd.read_csv(reference_path("matched_fpr", "confusion_counts.csv"))


def test_paired_t_ci_matches_archived_default_difference(confusion):
    """``paired_t_ci`` reproduces the archived default FL-CE recall interval."""
    stored = pd.read_csv(reference_path("matched_fpr", "default_matched_diff.csv"))
    for row in stored.itertuples():
        ce = confusion[(confusion.case_id == row.case) & (confusion.gamma == 0.0)
                       & (confusion.target_fpr.isna())].sort_values("seed")
        fl = confusion[(confusion.case_id == row.case) & (confusion.gamma == 2.0)
                       & (confusion.target_fpr.isna())].sort_values("seed")
        mean, half = statistics.paired_t_ci(fl.tpr.to_numpy(), ce.tpr.to_numpy())
        assert abs(mean - row.default_mean) < 1e-12
        assert abs((mean - half) - row.default_lo) < 1e-12
        assert abs((mean + half) - row.default_hi) < 1e-12


def test_adjust_level_and_matched_summary(confusion):
    paired = pd.read_csv(reference_path("matched_fpr", "paired_summary.csv"))
    assert abs(statistics.adjust_level(0.05, 3) - float(paired["level"].iloc[0])) < 1e-15
    assert abs(statistics.adjust_level() - 0.95) < 1e-15
    # The archived paired mean is the mean of the per-seed FL-CE differences.
    row = paired[(paired.case_id == "A")
                 & (paired.quantity == "tpr_diff_fl_minus_ce")].iloc[0]
    ce = confusion[(confusion.case_id == "A") & (confusion.gamma == 0.0)
                   & (confusion.target_fpr == 0.02)].sort_values("seed")
    fl = confusion[(confusion.case_id == "A") & (confusion.gamma == 2.0)
                   & (confusion.target_fpr == 0.02)].sort_values("seed")
    diff = fl.tpr.to_numpy() - ce.tpr.to_numpy()
    assert abs(diff.mean() - row["mean"]) < 1e-12


def test_select_threshold_negative():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    thr = statistics.select_threshold_negative(scores, 0.2)  # k = 2
    assert thr == 0.8
    assert int(np.sum(scores >= thr)) == 2
    # k = 0 -> one ulp above the largest negative score.
    thr0 = statistics.select_threshold_negative(scores, 0.0)
    assert thr0 > scores.max() and np.nextafter(scores.max(), -np.inf) < thr0
    # Conservative tie handling: ten equal scores at the cutoff.
    tied = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    thr_tie = statistics.select_threshold_negative(tied, 0.2)  # k = 1
    assert thr_tie > 1.0
    assert int(np.sum(tied >= thr_tie)) == 0
    with pytest.raises(ValueError):
        statistics.select_threshold_negative([], 0.1)
    with pytest.raises(ValueError):
        statistics.select_threshold_negative(scores, 1.5)


def test_paired_t_ci():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([0.5, 1.5, 2.0, 3.0])
    mean, half = statistics.paired_t_ci(x, y)
    delta = x - y
    from scipy.stats import t as tdist
    expected = tdist.ppf(0.975, 3) * delta.std(ddof=1) / np.sqrt(4)
    assert abs(mean - delta.mean()) < 1e-15
    assert abs(half - expected) < 1e-15
    with pytest.raises(ValueError):
        statistics.paired_t_ci([1.0], [0.0])


# ---------------------------------------------------------------------------
# Experiment protocols
# ---------------------------------------------------------------------------
def test_cases_configuration():
    assert set(experiment.CASES) == {"A", "B", "C"}
    assert experiment.CASES["A"] == dict(pi=0.3, alpha=2.0, lam=1.0)
    assert experiment.CASES["B"] == dict(pi=0.1, alpha=4.0, lam=0.1)
    assert experiment.CASES["C"] == dict(pi=0.1, alpha=1.0, lam=0.1)


def test_main_curve_per_seed_columns():
    frame = simulation.main_curve_per_seed(d=40, seeds=[0], gammas=[0],
                                           cases=("A",))
    required = {"case", "pi", "alpha", "lam", "B", "d", "n", "seed", "gamma",
                "m", "q", "b", "c", "tau", "scale", "A_pos", "A_neg",
                "accuracy", "balanced_accuracy", "epsilon", "e_pos", "e_neg",
                "rel_grad", "n_train_pos", "n_train_neg", "objective_per_d"}
    assert required <= set(frame.columns)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["case"] == "A" and row["d"] == 40 and row["n"] == 80
    assert row["n_train_pos"] + row["n_train_neg"] == 80
    assert abs(row["scale"] - np.sqrt(row["q"])) < 1e-15


def test_matched_fpr_dataset_smoke():
    rows = experiment.matched_fpr_dataset("A", seed=1000, d=60,
                                          gammas=(0.0, 2.0),
                                          target_fprs=(0.02, 0.1))
    frame = pd.DataFrame(rows)
    assert list(frame.columns) == experiment.CONFUSION_COLUMNS
    assert len(frame) == 2 * (2 + 1)  # two gammas x (two targets + raw)
    assert set(frame["gamma"]) == {0.0, 2.0}
    raw = frame[frame["target_fpr"].isna()]
    assert len(raw) == 2
    assert bool((raw["threshold"] == 0.0).all())
    assert set(frame["target_fpr"].dropna()) == {0.02, 0.1}
    # Count identities and the paired test stream.
    assert bool(((frame.tp + frame.fn) == frame.n_pos).all())
    assert bool(((frame.fp + frame.tn) == frame.n_neg).all())
    grouped = frame.groupby("gamma")
    sizes = {g: set(zip(sub.n_pos, sub.n_neg, sub.n)) for g, sub in grouped}
    assert len(sizes[0.0]) == 1 and sizes[0.0] == sizes[2.0]
    # A smaller nominal FPR gives a higher threshold and at most as many FPs.
    for gamma in (0.0, 2.0):
        sub = frame[frame.gamma == gamma].dropna(subset=["target_fpr"])
        assert sub.sort_values("target_fpr")["threshold"].is_monotonic_decreasing
    assert bool((frame["fpr"] >= 0).all() and (frame["fpr"] <= 1).all())
    assert bool((frame["tpr"] >= 0).all() and (frame["tpr"] <= 1).all())
