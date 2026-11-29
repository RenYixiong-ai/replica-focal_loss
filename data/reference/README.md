# Reference data

This directory contains the compact, frozen numerical data behind the figures of
the manuscript.  It is deliberately small (about 3 MB): per-seed tables,
RS solutions and bootstrap summaries.  Raw model weights, training logs and
multi-gigabyte run archives are *not* stored here; the paths and SHA-256 hashes
of the original frozen artefacts are recorded in `manifest.json` and in
[`docs/DATA_PROVENANCE.md`](../../docs/DATA_PROVENANCE.md).

Every CSV below is read by the figure builders in
`src/focal_replica/figures/` or by `scripts/validate.py`.

## Theory (replica-symmetric saddle)

| File | Rows | Contents |
| --- | ---: | --- |
| `theory_main.csv` | 63 | RS solutions for the three main configurations A, B, C on `gamma = 0, 0.25, ..., 5`: order parameters `m, q, V, b`, normalised observables `scale=sqrt(q), c, tau`, exact geometry `A_pos, A_neg, accuracy, balanced_accuracy`, stability diagnostics `lambda_AT, V_rho, rho`, residuals. |
| `theory_controls.csv` | 63 | RS solutions for the balanced/intercept/size control groups (`balanced_learn`, `minority_learn`, `minority_fix0`), 21 focusing values each. |
| `theory_curves.csv` | 63 | RS curves with the exact AUC and its change relative to CE (`dAUC_pp`). |
| `theory_moments.csv` | 63 | Normalised force moments `M_gamma/M_0`, `sqrt(S_gamma/S_0)`, the strong-ridge deviation `delta`, `S/M^2`, `R_inf`, `c_inf`, `D`. |
| `contraction.csv` | 63 | Relative scale `a_gamma/a_0`, relative intercept `|b_gamma|/|b_0|`, `tau`, and the log differences used in the decomposition. |
| `decomposition_A.csv` | 21 | Endpoint decomposition of the recall response for configuration A into alignment and threshold channels. |

## Finite-dimensional experiments

| File | Rows | Contents |
| --- | ---: | --- |
| `finite_main_per_seed.csv` | 180 | Per-seed results of the `d = 800` main-curve ensemble: 3 configurations x 6 focusing values x 10 training datasets. Columns include the seed scheme, fitted `m, q, b, c, tau`, exact-geometry accuracies, gradient residual and training counts. |
| `finite_main_summary.csv` | 126 | Pointwise 95% percentile-bootstrap summary of the per-seed table (`mean, sd, lo, hi`), as plotted in Fig. 2. Reproduced exactly by `scripts/validate.py`. |
| `matched_fpr/confusion_counts.csv` | 720 | Per-seed test confusion counts for the `d = 1600` threshold-matching experiment: default threshold (`target_fpr` NaN) and nominal FPR targets 0.5%, 1%, 2%, 5%, 10%. |
| `matched_fpr/roc_per_seed.csv` | 19 920 | Per-seed test ROC curves in the low-FPR region for the same experiment. |
| `matched_fpr/paired_summary.csv` | 12 | Paired focal-minus-CE recall differences at the 2% nominal FPR with confidence intervals adjusted for K = 3 configurations. |
| `matched_fpr/default_matched_diff.csv` | 3 | Default-threshold versus matched-FPR recall differences for configurations A, B, C. |
| `matched_fpr/operating_points.csv` | 12 | Mean default/matched operating points (TPR, accuracy, FPR) used to mark the working points in Fig. 3(a). |

## Appendix figures

| File | Rows | Contents |
| --- | ---: | --- |
| `appendix/stability_phase.csv` | 987 | Local RS stability atlas on two parameter slices: `alpha in [0.3, 10]` at `lambda = 0.1` and `lambda in [0.03, 2]` at `alpha = 1`, for `gamma = 0, 0.5, ..., 10`. Includes AT values, regularity `V rho`, residuals and acceptance flags. |
| `appendix/scalar_reference.csv` | 24 | Scalar intercept-only reference comparison for A, B, C. |
| `appendix/matched_norm_statistics.csv` | 60 | Equal-norm control statistics: `delta_tau`, `recall_gain`, `delta_c` and norm-matching error. |
| `appendix/tuning_reanalysis.csv` | 30 | Validation-selected penalty contrasts for balanced and total error. |
| `appendix/finite_size_core_statistics.csv` | 840 | Intercept and size-control summaries. `source in {size, intercept, balanced}`; `metric` includes accuracies and RS deviations (`D_scale`, `D_epsilon`, ...). |
| `appendix/finite_size_geometry_summary.csv` | 60 | Balanced-geometry controls: scale ratio, `c`, paired risk, disagreement. |
| `appendix/fixed_alignment_A.csv` | 21 | Fixed-alignment diagnostic for configuration A: full recall, fixed-`c` recall, and their difference. |
| `schematic/scatter_points.npz` | - | Two-dimensional projection of negative/positive samples used to draw Fig. 1. |

## Conventions

- Loss is the *summed* empirical risk `sum_i ell_gamma(y_i z_i) + (lambda/2)||w||^2`;
  `q = ||w||^2/d`, `a = sqrt(q)`, `c = m/sqrt(r q)`, `tau = b/sqrt(q)`.
- `pi` is the population positive-class proportion, obtained by inverting
  `pi = E sigma(2 sqrt(r) s + B)`; `r = 1` throughout the paper.
- Percentile intervals use 10 000 resamples of complete training datasets and
  bootstrap seed `20261015` (see `docs/REPRODUCIBILITY.md`).
- The manifest records SHA-256 hashes of both the original frozen artefacts and
  the compact copies stored here.
