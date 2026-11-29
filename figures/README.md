# Generated figures

The PDF and PNG files in this directory are produced by

```bash
python scripts/make_figures.py
```

from the frozen reference tables in `data/reference/`.  They are committed for
convenience so that the figure set of the manuscript can be inspected without
running any code.

| File stem | Manuscript figure |
| --- | --- |
| `fig_schematic` | Fig. 1 — three-panel data/decision-boundary schematic |
| `fig_macro_response` | Fig. 2 — alignment, normalised intercept, recall and scale response |
| `fig_performance_validation` | Fig. 3 — threshold-matched comparison |
| `fig_app_stability` | Appendix — AT replicon and proximal regularity |
| `fig_app_stability_phase` | Appendix — local stability atlas |
| `fig_app_scalar` | Appendix — scalar intercept-only reference |
| `fig_app_moments` | Appendix — normalised force moments |
| `fig_app_matched_controls` | Appendix — equal-norm and penalty controls |
| `fig_app_finite_size` | Appendix — intercept and finite-size controls |

Each figure is written as a vector PDF (for the manuscript) and a PNG preview.
