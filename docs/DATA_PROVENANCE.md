# Data provenance

All numerical results in `data/reference/` were extracted from frozen artefacts of the
research workspace and are stored here as compact, self-contained tables.  The
table below records the original file, its SHA-256 hash, the compact destination
and the destination hash.  The full machine-readable record is
`data/reference/manifest.json`.

`scripts/validate.py` re-checks every destination hash at run time.

| Destination | Rows | Original source | SHA-256 (source) |
| --- | ---: | --- | --- |
| `theory_main.csv` | 63 | `jphysa_submission/figure_build/figure_input_theory.json` | `fb0c972dda2925e3…` |
| `theory_controls.csv` | 63 | `supplementary_experiments/runs/20261016_000818_ARTICLE_6797c81465/raw/theory.json` | `1ed1e2c4213ce030…` |
| `theory_curves.csv` | 63 | `jphysa_submission/manuscript_v4/results_build/derived/fig4_theory_curves.csv` | `461b6afc668dcd38…` |
| `theory_moments.csv` | 63 | `jphysa_submission/manuscript_v4/results_build/derived/fig2_alignment_force.csv` | `3fdab3634b95b0ec…` |
| `contraction.csv` | 63 | `jphysa_submission/manuscript_v4/results_build/derived/fig3_contraction.csv` | `b0e500af25924d7e…` |
| `decomposition_A.csv` | 21 | `jphysa_submission/manuscript_v4/results_build/derived/fig3_decomposition_A.csv` | `7c5df4a37a6a07e7…` |
| `finite_main_per_seed.csv` | 180 | `supplementary_experiments/runs/20261015_200610_G34_fafed3c7ef/tables/finite.csv` | `3a7f4c164b347180…` |
| `finite_main_summary.csv` | 126 | `supplementary_experiments/runs/20261015_200610_G34_fafed3c7ef/tables/finite_summary.csv` | `0be8f260fc36cc63…` |
| `matched_fpr/paired_summary.csv` | 12 | `supplementary_experiments/innovation_experiments_20261016/runs/20261016_171329_N2_ee5bd9db99/tables/n2_primary_summary.csv` | `ec05b7b9b0b52fbe…` |
| `matched_fpr/confusion_counts.csv` | 720 | `supplementary_experiments/innovation_experiments_20261016/runs/20261016_171329_N2_ee5bd9db99/tables/test_confusion_counts.csv` | `a21b79365ea7963e…` |
| `matched_fpr/roc_per_seed.csv` | 19920 | `supplementary_experiments/innovation_experiments_20261016/runs/20261016_171329_N2_ee5bd9db99/tables/roc_per_seed.csv` | `27b583391cf1f63f…` |
| `matched_fpr/operating_points.csv` | 12 | `jphysa_submission/manuscript_v4/results_build/derived/fig5_operating_points.csv` | `740ecdd39cf1c368…` |
| `matched_fpr/default_matched_diff.csv` | 3 | `jphysa_submission/manuscript_v4/results_build/derived/fig3_default_matched_diff.csv` | `c6cc8590bcddb3d8…` |
| `appendix/stability_phase.csv` | 987 | `supplementary_experiments/runs/20261015_225610_PHASE_e1882661ee/tables/phase_points.csv` | `b0ab6b8b2c817dd4…` |
| `appendix/finite_size_core_statistics.csv` | 840 | `supplementary_experiments/runs/20261016_000818_ARTICLE_6797c81465/tables/core_statistics.csv` | `9557015716c3c166…` |
| `appendix/finite_size_geometry_summary.csv` | 60 | `supplementary_experiments/runs/20261016_000818_ARTICLE_6797c81465/tables/geometry_summary.csv` | `2f275e35ad37bf6b…` |
| `appendix/matched_norm_statistics.csv` | 60 | `jphysa_submission/manuscript_v4/appendix_build/derived/matched_norm_statistics.csv` | `a8e5a86c53b04f71…` |
| `appendix/tuning_reanalysis.csv` | 30 | `jphysa_submission/manuscript_v4/appendix_build/derived/tuning_reanalysis.csv` | `4c8e2e0c71f1400a…` |
| `appendix/scalar_reference.csv` | 24 | `jphysa_submission/manuscript_v4/results_build/derived/figS1_scalar_reference.csv` | `3861d0b54b543e75…` |
| `appendix/fixed_alignment_A.csv` | 21 | `jphysa_submission/manuscript_v4/results_build/derived/fig5_fixed_alignment_A.csv` | `57f09771e2b5843b…` |
| `schematic/scatter_points.npz` |  | `jphysa_submission/figure_build/shiyi/teacher_student_scatter_points.npz` | `430253763a9072b0…` |

## Notes

- **Theory tables.** `theory_main.csv` and `theory_curves.csv` were derived from the
  RS solutions in the frozen manuscript input `figure_build/figure_input_theory.json`
  (63 points, quadrature order 240); `theory_controls.csv` from the control-group RS
  solutions in the ARTICLE reanalysis run.  `theory_moments.csv`, `contraction.csv`
  and `decomposition_A.csv` are the manuscript-derived tables of the same solutions.
- **Finite-dimensional main curves.** `finite_main_per_seed.csv` is the archived
  `d = 800` ensemble (10 datasets x 6 focusing values x A/B/C).  The seed scheme is
  `teacher = seed*100+11`, `train = seed*100+22`, `test = seed*100+33`,
  `initialisation = seed*100+44`; `scripts/run_finite.py` reproduces this table
  bit-for-bit from the seed scheme and the documented optimiser settings.
- **Threshold matching.** `matched_fpr/*` comes from the archived `d = 1600`
  paired experiment (20 datasets per configuration, nominal FPR 2% primary target and
  the four supplementary targets).  `scripts/run_matched_fpr.py` re-runs the same
  protocol with a fresh random stream; it is statistically equivalent, not
  bit-identical to the archive, because the archived run used sha256-derived data
  streams of the original experiment framework.
- **Appendix tables.** `appendix/stability_phase.csv` is the 987-entry local-stability
  atlas; `appendix/finite_size_*` are the intercept/size-control summaries;
  `appendix/matched_norm_statistics.csv` and `appendix/tuning_reanalysis.csv` are the
  equal-norm and penalty-selection controls; `appendix/scalar_reference.csv` is the
  scalar intercept-only comparison; `appendix/fixed_alignment_A.csv` is the
  fixed-alignment diagnostic.
- **Schematic.** `schematic/scatter_points.npz` stores the fixed two-dimensional
  sample projection drawn in Fig. 1; it contains no fitted parameter.

The original research workspace also contains large run archives (model weights,
logs, multi-gigabyte artefacts) that are intentionally **not** part of this repository.
The compact tables above are sufficient to rebuild every figure and to validate
every numerical statement of the manuscript.
