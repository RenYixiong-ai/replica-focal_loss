"""Appendix figures rebuilt from the compact reference data.

Each ``make_<name>()`` function reads only ``data/reference`` (through
:func:`focal_replica.paths.reference_path`), draws the corresponding appendix
figure of the manuscript and writes a vector PDF plus a PNG preview into
``figures/``.  No training and no RS solve happens here: the frozen reference
data contains every number that is plotted.

The layouts follow the original manuscript build scripts:

* ``fig_app_stability``, ``fig_app_scalar`` and ``fig_app_matched_controls``
  are the appendix figures of ``build_appendix_figures.py``;
* ``fig_app_moments`` follows ``make_app_moment_figure.py``;
* ``fig_app_stability_phase`` follows the ``plot_stability_phase.py`` atlas
  (the same pcolormesh/masking/hatching/colorbar logic, fed from
  ``appendix/stability_phase.csv`` instead of the JSON run archive);
* ``fig_app_finite_size`` reproduces the ``controls_finite_size`` panel of
  ``plot_article_controls_v3.py`` with the RS curves taken from
  ``theory_controls.csv``.

Typography is the compact journal style of the shared
:func:`focal_replica.plotting.apply_style`; the two atlas-style figures keep
the serif font family of their manuscript originals.  Colours and markers of
the representative configurations A/B/C come from
:data:`focal_replica.plotting.COLORS` / ``MARKERS``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from ..paths import reference_path
from ..plotting import COLORS, MARKERS, apply_style, save_figure

__all__ = [
    "make_stability",
    "make_stability_phase",
    "make_scalar",
    "make_moments",
    "make_matched_controls",
    "make_finite_size",
    "make_all",
]

CASES = ("A", "B", "C")
#: Line style used for the three representative configurations.
CASE_STYLES = {"A": "-", "B": "--", "C": ":"}

#: Colours of the intercept-control curves (learned bias / bias fixed to zero).
INTERCEPT_COLORS = {"learn": "#184e77", "fix0": "#b65117"}
#: Colours/markers of the gamma slices of the finite-size panels.
SIZE_COLORS = ("#184e77", "#c5681a", "#00796b")
SIZE_MARKERS = ("o", "s", "^")
SIZE_GAMMAS = (0.0, 2.0, 5.0)


def _load(*parts: str) -> pd.DataFrame:
    """Read a reference CSV from ``data/reference``."""
    return pd.read_csv(reference_path(*parts))


def _style_context(*, family: str = "DejaVu Sans", font_size: float = 9.0,
                   label_size: float = 9.0, title_size: float = 9.0,
                   legend_size: float = 8.0, line_width: float = 1.5,
                   axes_linewidth: float = 0.8, pad_inches: float = 0.1,
                   **extra):
    """Return an ``rc_context`` with the typography of one manuscript figure.

    ``apply_style`` fixes the shared journal conventions (vector fonts, tight
    bounding boxes); the original appendix scripts then use slightly larger
    point sizes than the main-text figures, which are restored here per family.
    The tight-bbox padding is restored to the Matplotlib default of 0.1 in
    because the manuscript appendix PDFs were cropped that way, which makes the
    regenerated page boxes coincide with the submitted figures.
    """
    overrides = {
        "font.family": family,
        "font.size": font_size,
        "axes.labelsize": label_size,
        "axes.titlesize": title_size,
        "legend.fontsize": legend_size,
        "lines.linewidth": line_width,
        "axes.linewidth": axes_linewidth,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "savefig.pad_inches": pad_inches,
    }
    overrides.update(extra)
    return plt.rc_context(overrides)


# ---------------------------------------------------------------------------
# (1) Local RS stability and proximal regularity along gamma
# ---------------------------------------------------------------------------
def make_stability() -> list[Path]:
    """Lambda_AT(gamma) and V*rho(gamma) for configurations A/B/C."""
    apply_style()
    rs = _load("theory_main.csv")
    with _style_context():
        fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
        for case in CASES:
            g = rs[rs["case"] == case].sort_values("gamma")
            for ax, column in zip(axs, ("lambda_AT", "V_rho")):
                ax.plot(g["gamma"], g[column], CASE_STYLES[case],
                        color=COLORS[case], label=case)
        for ax in axs:
            ax.set_xlabel(r"$\gamma$")
        axs[0].axhline(0.0, color="0.4", lw=0.8, ls=":")
        axs[0].set_ylim(-0.04, 1.04)
        axs[0].set_ylabel(r"$\lambda_{\mathrm{AT}}$")
        axs[0].set_title("(a) Local RS stability", loc="left")
        axs[0].legend(ncol=3, loc="lower left")
        axs[1].axhline(1.0, color="0.4", lw=0.8, ls=":")
        axs[1].set_ylim(-0.04, 1.04)
        axs[1].set_ylabel(r"$V\rho_\gamma$")
        axs[1].set_title("(b) Sufficient proximal regularity", loc="left")
        return save_figure(fig, "fig_app_stability")


# ---------------------------------------------------------------------------
# (2) Local RS stability atlas: two parameter slices
# ---------------------------------------------------------------------------
def _grid_edges(values, log: bool = False):
    """Cell edges for a (possibly log-spaced) coordinate grid."""
    x = np.log(values) if log else np.asarray(values, dtype=float)
    mid = 0.5 * (x[1:] + x[:-1])
    bounds = np.r_[x[0] - 0.5 * (x[1] - x[0]), mid,
                   x[-1] + 0.5 * (x[-1] - x[-2])]
    return np.exp(bounds) if log else bounds


def make_stability_phase() -> list[Path]:
    """2x2 stability atlas: AT value (top) and proximal regularity (bottom).

    The left column varies ``alpha = n/d`` at ``lambda = 0.1``; the right
    column varies ``lambda`` at ``alpha = 1``.  Grid cells that are not on the
    verified smooth-proximal branch (``at_evaluable == False``) are hatched.
    """
    apply_style()
    frame = _load("appendix", "stability_phase.csv")
    rows = frame.to_dict("records")
    for row in rows:
        row["at_evaluable"] = bool(row["at_evaluable"])

    valid_at = [r["lambda_AT_adaptive"] for r in rows if r["at_evaluable"]]
    if min(valid_at) >= 0.0:
        at_norm = Normalize(0.0, 1.0)
    else:
        at_norm = TwoSlopeNorm(vmin=min(-0.1, min(valid_at)),
                               vcenter=0.0, vmax=1.0)
    rho_norm = Normalize(0.0, 1.0)

    with _style_context(family="serif", label_size=10.0, title_size=10.0,
                        **{"hatch.linewidth": 0.4}):
        fig, axes = plt.subplots(2, 2, figsize=(6.2, 5.3), layout="constrained")
        images: dict[int, object] = {}
        for j, kind in enumerate(("alpha", "ridge")):
            group = [r for r in rows if r["slice"] == kind]
            key = "alpha" if kind == "alpha" else "lam"
            gammas = sorted({r["gamma"] for r in group})
            levels = sorted({r[key] for r in group})
            gx, gy = _grid_edges(gammas), _grid_edges(levels, log=True)
            by_key = {(r[key], r["gamma"]): r for r in group}
            missing = np.array([[not by_key[level, gamma]["at_evaluable"]
                                 for gamma in gammas] for level in levels])
            for i, metric in enumerate(("lambda_AT_adaptive", "V_rho")):
                ax = axes[i, j]
                z = np.array([
                    [by_key[level, gamma].get(metric, np.nan)
                     if not missing[yy, gg] else np.nan
                     for gg, gamma in enumerate(gammas)]
                    for yy, level in enumerate(levels)
                ])
                images[i] = ax.pcolormesh(
                    gx, gy, np.ma.masked_invalid(z),
                    cmap="viridis" if i == 0 else "magma",
                    norm=at_norm if i == 0 else rho_norm, rasterized=False)
                ax.pcolor(
                    gx, gy,
                    np.ma.masked_where(~missing,
                                       np.ones_like(missing, dtype=float)),
                    cmap=ListedColormap(["#ececec"]), hatch="////",
                    edgecolors="#a7a7a7", linewidth=0)
                if i == 0 and np.nanmin(z) < 0.0 < np.nanmax(z):
                    ax.contour(gammas, levels, np.ma.masked_invalid(z),
                               levels=[0], colors="red", linewidths=1)
                ax.set_yscale("log")
                ax.set_xlim(0, 10)
                ax.set_ylim(levels[0], levels[-1])
                ax.set_xticks([0, 2, 4, 6, 8, 10])
                if kind == "alpha":
                    ax.set_yticks([0.3, 1, 2, 4, 10],
                                  labels=["0.3", "1", "2", "4", "10"])
                    ax.set_ylabel(r"$\alpha=n/d$")
                else:
                    ax.set_yticks([0.03, 0.1, 0.3, 1, 2],
                                  labels=["0.03", "0.1", "0.3", "1", "2"])
                    ax.set_ylabel(r"$\lambda$")
                ax.set_xlabel(r"$\gamma$")
                title = r"$\lambda=0.1$" if kind == "alpha" else r"$\alpha=1$"
                ax.set_title(
                    f"({chr(97 + 2 * i + j)}) " + title
                    + (": AT value" if i == 0 else ": regularity"))
                # Representative accuracy-study configurations at gamma = 2.
                markers = ([(1.0, "C"), (4.0, "B")] if kind == "alpha"
                           else [(0.1, "C")])
                for value, label in markers:
                    ax.plot(2.0, value, marker="o", ms=4, mfc="white",
                            mec="#191919", mew=0.7)
                    ax.annotate(label, (2.0, value), xytext=(5, 4),
                                textcoords="offset points", fontsize=8,
                                color="white",
                                bbox=dict(facecolor="#202020", alpha=0.75,
                                          edgecolor="none", pad=1))
        fig.colorbar(images[0], ax=axes[0, :], label=r"$\lambda_{\rm AT}$",
                     shrink=0.94, pad=0.02)
        fig.colorbar(images[1], ax=axes[1, :], label=r"$V\rho_\gamma$",
                     shrink=0.94, pad=0.02)
        fig.suptitle(r"Local RS stability, $\pi=0.1$, $r=1$", fontsize=11)
        fig.legend(
            handles=[Patch(facecolor="#ececec", edgecolor="#a7a7a7",
                           hatch="////",
                           label="Unverified smooth-proximal branch")],
            loc="outside lower center", frameon=False)
        return save_figure(fig, "fig_app_stability_phase")


# ---------------------------------------------------------------------------
# (3) Scalar-reference comparison
# ---------------------------------------------------------------------------
def make_scalar() -> list[Path]:
    """Full RS versus scalar-reference intercept/scale/alignment corrections."""
    apply_style()
    scalar = _load("appendix", "scalar_reference.csv")
    alignment = _load("theory_moments.csv")
    with _style_context():
        fig, axs = plt.subplots(2, 2, figsize=(7.1, 5.0), layout="constrained")
        for case in CASES:
            g = scalar[scalar["case"] == case].sort_values("gamma")
            delta = alignment[alignment["case"] == case].sort_values("gamma")
            axs[0, 0].plot(g["gamma"], np.abs(g["b_full"]), CASE_STYLES[case],
                           color=COLORS[case], label=case)
            axs[0, 0].plot(g["gamma"], np.abs(g["b0_scalar"]), "o", ms=3,
                           mfc="white", color=COLORS[case])
            axs[0, 1].plot(g["gamma"], g["b_full"] - g["b0_scalar"],
                           CASE_STYLES[case], color=COLORS[case])
            axs[1, 0].plot(g["gamma"], g["a_ratio"] / g["k_ratio"],
                           CASE_STYLES[case], color=COLORS[case])
            axs[1, 1].plot(delta["gamma"], 100.0 * delta["delta"],
                           CASE_STYLES[case], color=COLORS[case])
        axs[0, 0].set_ylabel(r"$|b_\gamma|$ and $|b^{(0)}_\gamma|$")
        axs[0, 0].set_title("(a) Full RS (lines); scalar (circles)", loc="left")
        axs[0, 0].legend(ncol=3)
        axs[0, 1].set_ylabel(r"$b_\gamma-b^{(0)}_\gamma$")
        axs[0, 1].set_title("(b) Intercept correction", loc="left")
        axs[1, 0].set_ylabel(r"$(a_\gamma/a_0)/(k_\gamma/k_0)$")
        axs[1, 0].set_title("(c) Relative scale correction", loc="left")
        axs[1, 0].axhline(1.0, color="0.5", lw=0.8, ls=":")
        axs[1, 1].set_ylabel(r"$100\delta_\gamma$ (%)")
        axs[1, 1].set_title("(d) Force-moment ratio correction", loc="left")
        for ax in axs.flat:
            ax.set_xlabel(r"$\gamma$")
        return save_figure(fig, "fig_app_scalar")


# ---------------------------------------------------------------------------
# (4) Normalised force moments
# ---------------------------------------------------------------------------
def make_moments() -> list[Path]:
    """Decay of M_gamma/M_0 (solid) and sqrt(S_gamma/S_0) (dashed)."""
    apply_style()
    moments = _load("theory_moments.csv")
    with _style_context(line_width=1.4):
        fig, ax = plt.subplots(figsize=(3.7, 2.9), layout="constrained")
        for case in CASES:
            g = moments[moments["case"] == case].sort_values("gamma")
            ax.plot(g["gamma"], g["M_ratio"], color=COLORS[case], ls="-",
                    marker=MARKERS[case], markevery=4, ms=3.2, label=case)
            ax.plot(g["gamma"], g["sqrtS_ratio"], color=COLORS[case],
                    ls="--", lw=1.0)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 0.7, 1.0]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, 5)
        ax.set_xlabel(r"$\gamma$")
        ax.set_ylabel(r"$M_\gamma/M_0$ , $\sqrt{S_\gamma/S_0}$")
        ax.set_title("Normalised force moments", loc="left")
        handles = [Line2D([], [], color=COLORS[c], marker=MARKERS[c], ls="-",
                          ms=3.2, label=c) for c in CASES]
        handles += [Line2D([], [], color="0.3", ls="-", label=r"$M_\gamma/M_0$"),
                    Line2D([], [], color="0.3", ls="--",
                           label=r"$\sqrt{S_\gamma/S_0}$")]
        ax.legend(handles=handles, ncol=2, loc="lower left", frameon=True,
                  framealpha=0.9, handlelength=2.2, columnspacing=1.0)
        return save_figure(fig, "fig_app_moments")


# ---------------------------------------------------------------------------
# (5) Equal-norm and validation-tuning controls
# ---------------------------------------------------------------------------
def make_matched_controls() -> list[Path]:
    """Equal-norm controls (panels a-c) and tuned-penalty controls (panel d)."""
    apply_style()
    norm = _load("appendix", "matched_norm_statistics.csv")
    tuning = _load("appendix", "tuning_reanalysis.csv")

    def errorbar(ax, frame: pd.DataFrame, factor: float, case: str) -> None:
        g = frame.sort_values("gamma")
        offset = {"A": -0.07, "B": 0.0, "C": 0.07}[case]
        x = g["gamma"].to_numpy(dtype=float) + offset
        mean = factor * g["mean"].to_numpy(dtype=float)
        lo = factor * g["lo"].to_numpy(dtype=float)
        hi = factor * g["hi"].to_numpy(dtype=float)
        ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], color=COLORS[case],
                    fmt=MARKERS[case], ms=3, capsize=2, lw=1, label=case)

    with _style_context():
        fig, axs = plt.subplots(2, 2, figsize=(7.1, 5.0), layout="constrained")
        for case in CASES:
            for ax, quantity, factor in (
                (axs[0, 0], "delta_tau", 1.0),
                (axs[0, 1], "recall_gain", 100.0),
                (axs[1, 0], "delta_c", 1.0),
            ):
                rows = norm[(norm["case_id"] == case)
                            & (norm["quantity"] == quantity)]
                errorbar(ax, rows, factor, case)
            tuned = tuning[(tuning["case_id"] == case)
                           & (tuning["selection_metric"] == "balanced_error")]
            errorbar(axs[1, 1], tuned, 100.0, case)
        axs[0, 0].set_title("(a) Equal norm: threshold", loc="left")
        axs[0, 0].set_ylabel(r"$\tau_{\rm FL}-\tau_{\rm CE}$")
        axs[0, 1].set_title("(b) Equal norm: recall", loc="left")
        axs[0, 1].set_ylabel("Recall difference (pp)")
        axs[1, 0].set_title("(c) Equal norm: alignment", loc="left")
        axs[1, 0].set_ylabel(r"$c_{\rm FL}-c_{\rm CE}$")
        axs[1, 1].set_title("(d) Validation-selected penalties", loc="left")
        axs[1, 1].set_ylabel("Balanced-error difference (pp)")
        axs[1, 1].axhspan(-0.5, 0.5, color="0.93", zorder=0)
        axs[0, 0].legend(ncol=3)
        for ax in axs.flat:
            ax.axhline(0.0, color="0.5", lw=0.7, ls=":")
            ax.set_xlabel(r"$\gamma$")
            ax.set_xticks(range(1, 6))
        return save_figure(fig, "fig_app_matched_controls")


# ---------------------------------------------------------------------------
# (6) Intercept and finite-size controls
# ---------------------------------------------------------------------------
def make_finite_size() -> list[Path]:
    """Intercept control (a),(d) and finite-size deviations (b),(c),(e),(f).

    The RS curves of panels (a),(d) are the ``minority_learn`` and
    ``minority_fix0`` groups of ``theory_controls.csv``; the finite-``d``
    points are the ``source == 'intercept'`` bootstrap summaries at ``d=1600``
    (10 datasets each).  Panels (b),(c),(e),(f) show the ``source == 'size'``
    deviations from RS at ``d = 200, 400, 800, 1600`` for ``gamma = 0, 2, 5``
    and both prevalences, with pointwise bootstrap intervals (20 datasets).
    """
    apply_style()
    rs = _load("theory_controls.csv")
    stats = _load("appendix", "finite_size_core_statistics.csv")

    def errorbar(ax, x, rows: pd.DataFrame, color: str, marker: str,
                 label: str | None, factor: float = 1.0,
                 offset: float = 0.0) -> None:
        y = factor * rows["mean"].to_numpy(dtype=float)
        lo = factor * rows["lo"].to_numpy(dtype=float)
        hi = factor * rows["hi"].to_numpy(dtype=float)
        ax.errorbar(np.asarray(x, dtype=float) + offset, y,
                    yerr=np.vstack([y - lo, hi - y]), fmt=marker, ms=3.4,
                    capsize=2, color=color, lw=0.8, label=label, zorder=3)

    with _style_context(family="serif", label_size=10.0, title_size=10.0):
        fig, axes = plt.subplots(2, 3, figsize=(6.2, 5.0), layout="constrained")

        # Panels (a) and (d): RS intercept control at pi = 0.1.
        for i, metric in enumerate(("A_pos", "accuracy")):
            ax = axes[i, 0]
            for group, color, ls, marker, label in (
                ("minority_learn", INTERCEPT_COLORS["learn"], "-", "o",
                 r"Learned $b$"),
                ("minority_fix0", INTERCEPT_COLORS["fix0"], "--", "s",
                 r"$b=0$"),
            ):
                data = rs[rs["group"] == group].sort_values("gamma")
                ax.plot(data["gamma"], 100.0 * data[metric], color=color,
                        ls=ls, lw=1.2, label=label)
                bias = "learn" if group.endswith("learn") else "fix0"
                sub = stats[(stats["source"] == "intercept")
                            & (stats["bias"] == bias)
                            & (stats["metric"] == metric)].sort_values("gamma")
                if len(sub) != 3 or not (sub["n"] == 10).all():
                    raise ValueError(
                        "unexpected intercept statistics for "
                        f"bias={bias}, metric={metric}")
                errorbar(ax, sub["gamma"].to_numpy(), sub, color, marker,
                         None, factor=100.0)
            ax.set_xlabel(r"$\gamma$")
            ax.set_ylabel("Minority accuracy (%)" if i == 0
                          else "Overall accuracy (%)")
            ax.grid(alpha=0.14)
            ax.set_xlim(-0.15, 5.15)
            ax.set_xticks([0, 2, 4])
            ax.legend(frameon=False, fontsize=7)
            if i == 0:
                ax.set_title(r"(a) Intercept: $\pi=0.1$")
            else:
                ax.set_title("(d)", loc="left", fontweight="bold")

        # Panels (b),(e) and (c),(f): finite-size deviations from RS.
        colors = SIZE_COLORS
        markers = SIZE_MARKERS
        for j, pi in enumerate((0.5, 0.1), start=1):
            axes[0, j].set_title(rf"({chr(97 + j)}) Finite size: $\pi={pi}$")
            for i, metric in enumerate(("D_scale", "D_epsilon")):
                ax = axes[i, j]
                if metric == "D_epsilon":
                    ax.axhspan(-0.5, 0.5, color="#e3ebf0", zorder=0)
                for gamma, color, marker, offset in zip(
                        SIZE_GAMMAS, colors, markers, (0.95, 1.0, 1.05)):
                    sub = stats[(stats["source"] == "size")
                                & (stats["pi"] == pi)
                                & (stats["gamma"] == gamma)
                                & (stats["metric"] == metric)
                                ].sort_values("d")
                    if len(sub) != 4 or not (sub["n"] == 20).all():
                        raise ValueError(
                            "unexpected size statistics for "
                            f"pi={pi}, gamma={gamma}, metric={metric}")
                    errorbar(ax, sub["d"].to_numpy(), sub, color, marker,
                             rf"$\gamma={gamma:g}$",
                             factor=100.0 if i else 1.0, offset=offset)
                ax.axhline(0.0, color="0.4", ls=":", lw=0.8)
                ax.set_xscale("log", base=2)
                ax.set_xticks([200, 400, 800, 1600],
                              labels=["200", "400", "800", "1600"])
                ax.tick_params(axis="x", labelsize=7)
                ax.set_xlabel(r"$d$")
                ax.set_ylabel(r"$\sqrt{q}-\sqrt{q_{\rm RS}}$" if i == 0
                              else r"$\epsilon-\epsilon_{\rm RS}$ (pp)")
                ax.grid(alpha=0.14)
                if i == 0:
                    ax.legend(frameon=False, fontsize=7)
                else:
                    ax.set_title(f"({chr(97 + 3 + j)})", loc="left",
                                 fontweight="bold")

        fig.suptitle(r"Controls and RS validation: $\alpha=1$, $\lambda=0.1$",
                     fontsize=11)
        return save_figure(fig, "fig_app_finite_size")


def make_all() -> dict[str, list[Path]]:
    """Build all six appendix figures, keyed by the output file stem."""
    return {
        "fig_app_stability": make_stability(),
        "fig_app_stability_phase": make_stability_phase(),
        "fig_app_scalar": make_scalar(),
        "fig_app_moments": make_moments(),
        "fig_app_matched_controls": make_matched_controls(),
        "fig_app_finite_size": make_finite_size(),
    }
