# Reproducibility guide

## 1. Environment

Tested with Python 3.13 and

```
numpy >= 1.24      (tested 2.3.3)
scipy >= 1.10      (tested 1.16.2)
pandas >= 2.0      (tested 2.3.2)
matplotlib >= 3.7  (tested 3.10.6)
pytest >= 7.0      (developer tests)
```

Install the package and the developer tools from the repository root:

```bash
python -m pip install -e .
python -m pip install -r requirements-dev.txt
```

No data download is required: the compact reference tables are committed in
`data/reference/`.

## 2. One-shot checks

```bash
# Data integrity + exact-geometry + bootstrap-summary checks
python scripts/validate.py

# Unit and regression tests
pytest
```

`scripts/validate.py` re-hashes every reference file, recomputes the exact
Gaussian test geometry from the stored RS order parameters, checks the ROC
marginal identity, and reproduces the archived bootstrap summary.  It is a
fast (< 10 s) end-to-end sanity check.

## 3. Rebuild all figures (seconds)

```bash
python scripts/make_figures.py
```

The script writes the nine manuscript figures (PDF + PNG) into `figures/`:

| Stem | Manuscript figure |
| --- | --- |
| `fig_schematic` | Fig. 1, three-panel schematic |
| `fig_macro_response` | Fig. 2, geometric response and finite-`d` validation |
| `fig_performance_validation` | Fig. 3, threshold-matched comparison |
| `fig_app_stability` | App. figure: AT replicon and proximal regularity |
| `fig_app_stability_phase` | App. figure: local stability atlas |
| `fig_app_scalar` | App. figure: scalar intercept-only reference |
| `fig_app_moments` | App. figure: decay of the normalised force moments |
| `fig_app_matched_controls` | App. figure: equal-norm and penalty controls |
| `fig_app_finite_size` | App. figure: intercept and finite-size controls |

Figure builders read **only** `data/reference/`; they perform no training and no
saddle-point solves, so the figures are reproducible exactly.

## 4. Recompute the theory grid (minutes)

```bash
python scripts/build_theory.py
```

This solves the four closed RS equations on the manuscript grid
(`gamma = 0, 0.25, ..., 5` for A, B, C), verifies quadrature convergence at
orders 80/160/240, computes the AT replicon and the proximal regularity
diagnostic, writes `data/theory_grid.csv`, and compares the result against
`data/reference/theory_main.csv` (order parameters, normalised observables and
accuracies).  Deviations are at the level of the solver tolerance.

## 5. Finite-dimensional experiments

### 5.1 Main curves (`d = 800`, ten datasets)

```bash
python scripts/run_finite.py --quick          # smoke test, ~1 minute
python scripts/run_finite.py --workers 8      # full archived ensemble
```

The full protocol reproduces `data/reference/finite_main_per_seed.csv`
bit-for-bit: the data streams are seeded as
`teacher = seed*100+11`, `train = seed*100+22`, `test = seed*100+33`,
`initialisation = seed*100+44`, and the optimiser settings and acceptance
criterion are those of appendix D of the manuscript.  The script prints the
maximum deviation from the archived table.  The full run performs 180
L-BFGS-B fits (four starts each) and takes on the order of an hour on a
laptop; it is therefore not executed in CI.

### 5.2 Threshold matching (`d = 1600`, twenty datasets)

```bash
python scripts/run_matched_fpr.py --workers 8
```

This is the paired cross-entropy/focal-loss experiment: both losses share the
training data, the threshold is selected on an independent validation set as
the negative-class order statistic attaining a nominal FPR, and the test
confusion counts are recorded for the default threshold and for the nominal
targets 0.5%, 1%, 2%, 5%, 10%.  It is a **fresh run** of the same protocol, not
bit-identical to the archived experiment (the archive used sha256-derived data
streams of the original framework); its results are statistically equivalent.
The archived per-seed tables are committed in `data/reference/matched_fpr/` and
are what the manuscript figures use.

## 6. What is exact and what is statistical

| Object | Reproducibility |
| --- | --- |
| RS solutions, accuracies, AUC, stability diagnostics | deterministic to solver tolerance (`< 1e-8` residual) |
| Main-curve finite-`d` per-seed table | bit-for-bit from the documented seed scheme |
| Bootstrap summary intervals | exact from the per-seed table and bootstrap seed `20261015` |
| Threshold-matched archived table | reproduced statistically by a fresh run; the archived per-seed data is committed |
| Figures | exact, from the committed reference tables |

## 7. Seeds used in the manuscript

| Role | Seed convention |
| --- | --- |
| Main finite-`d` teacher / train / test / init | `seed*100 + 11 / 22 / 33 / 44`, `seed = 0,...,9` |
| Threshold-matching datasets | archived ids `1000,...,1019` (d=1600) |
| Paired bootstrap / interval resampling | `20261015`, 10 000 resamples |
| Theory grid | deterministic; no randomness except multi-start fallbacks |
