"""Main-text figures of the manuscript.

Three builders reproduce the figures of the main text from the frozen
reference data in ``data/reference``; no training and no replica-symmetric
solves are performed here, and no numeric result is hard coded.

``make_schematic``
    Figure 1 (``fig_schematic``): three-panel teacher--student schematic
    (imbalanced data generation, decision-boundary rotation and translation).
``make_macro_response``
    Figure 2 (``fig_macro_response``): 2x2 macroscopic response panels
    (a) teacher alignment ``c(gamma)``, (b) normalised intercept ``tau(gamma)``
    with the grid maxima, (c) minority recall ``A_+(gamma)`` with the
    fixed-alignment diagnostic ``A_+(c_0, tau_gamma)``, (d) the relative
    scale and intercept contractions for case A.
``make_performance_validation``
    Figure 3 (``fig_performance_validation``): (a) mean test ROC of case A in
    the low-false-positive region for ``gamma = 0`` (CE) and ``gamma = 2`` (FL)
    with one-standard-deviation bands across datasets and the default and
    matched-2%-FPR working points, (b) threshold-matched FL-CE minority-recall
    differences with the multiplicity-adjusted intervals.

Each function reads only files below ``data/reference`` (resolved through
:func:`focal_replica.paths.reference_path`) and writes ``<stem>.pdf`` plus a
PNG preview into the repository ``figures/`` directory through
:func:`focal_replica.plotting.save_figure`.

Notes
-----
The submitted manuscript figure 2(a) uses the plain ``c(gamma)`` panel; the
older layout additionally carried a small inset with ``100 * delta_gamma``.
Set :data:`INCLUDE_DELTA_INSET` to ``True`` to restore that inset from
``theory_moments.csv``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from ..geometry import fixed_alignment_recall
from ..paths import reference_path
from ..plotting import (
    CASES,
    COLORS,
    MARKERS,
    apply_style,
    panel_label,
    save_figure,
)

__all__ = [
    "INCLUDE_DELTA_INSET",
    "STEM_SCHEMATIC",
    "STEM_MACRO_RESPONSE",
    "STEM_PERFORMANCE_VALIDATION",
    "load_theory_curves",
    "load_theory_main",
    "load_theory_moments",
    "load_finite_summary",
    "load_contraction",
    "load_roc_per_seed",
    "load_confusion_counts",
    "load_matched_diff",
    "finite_pivot",
    "fixed_alignment_curve",
    "alignment_delta_curves",
    "confusion_rows",
    "make_schematic",
    "make_macro_response",
    "make_performance_validation",
    "make_all",
]

STEM_SCHEMATIC = "fig_schematic"
STEM_MACRO_RESPONSE = "fig_macro_response"
STEM_PERFORMANCE_VALIDATION = "fig_performance_validation"

#: Restore the ``100 * delta_gamma`` inset of the older figure-2 layout.
INCLUDE_DELTA_INSET = False

#: Representative configuration used by the ROC panel and the contraction panel.
FOCUS_CASE = "A"
#: Teacher variance, fixed by the manuscript simulations (r = 1).
TEACHER_R = 1.0
#: Nominal false-positive rate of the threshold-matched comparison.
TARGET_FPR = 0.02
#: Gammas shown in the ROC panel.
ROC_GAMMAS = (0.0, 2.0)
#: Log-spaced false-positive grid of the ROC panel (~3e-4 ... 0.7).
FPR_GRID = np.logspace(-3.5, -0.15, 200)


# ---------------------------------------------------------------------------
# reference data
# ---------------------------------------------------------------------------
def load_theory_curves() -> pd.DataFrame:
    """Replica-symmetric curves on the gamma grid (``theory_curves.csv``)."""
    return pd.read_csv(reference_path("theory_curves.csv"))


def load_theory_main() -> pd.DataFrame:
    """Full replica-symmetric solutions (``theory_main.csv``; used for ``B``)."""
    return pd.read_csv(reference_path("theory_main.csv"))


def load_theory_moments() -> pd.DataFrame:
    """Normalised force moments (``theory_moments.csv``; Fig. 2(a) inset)."""
    return pd.read_csv(reference_path("theory_moments.csv"))


def load_finite_summary() -> pd.DataFrame:
    """d=800 finite-dimensional means with pointwise 95% intervals."""
    return pd.read_csv(reference_path("finite_main_summary.csv"))


def load_contraction() -> pd.DataFrame:
    """Relative scale and intercept contractions (``contraction.csv``)."""
    return pd.read_csv(reference_path("contraction.csv"))


def load_roc_per_seed() -> pd.DataFrame:
    """Per-seed test ROC curves (``matched_fpr/roc_per_seed.csv``)."""
    return pd.read_csv(reference_path("matched_fpr", "roc_per_seed.csv"))


def load_confusion_counts() -> pd.DataFrame:
    """Per-seed confusion counts (``matched_fpr/confusion_counts.csv``).

    Rows with ``target_fpr`` NaN are the default-threshold operating points.
    """
    return pd.read_csv(reference_path("matched_fpr", "confusion_counts.csv"))


def load_matched_diff() -> pd.DataFrame:
    """Paired FL-CE recall differences at the matched 2% FPR."""
    return pd.read_csv(reference_path("matched_fpr", "default_matched_diff.csv"))


def finite_pivot(finite: pd.DataFrame | None = None) -> pd.DataFrame:
    """Wide view of the finite-dimensional summary: one row per case/gamma."""
    if finite is None:
        finite = load_finite_summary()
    piv = finite.pivot_table(
        index=["case", "gamma"], columns="metric", values=["mean", "lo", "hi"]
    ).reset_index()
    piv.columns = ["_".join(str(x) for x in col if x) for col in piv.columns]
    return piv.sort_values(["case", "gamma"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# derived curves
# ---------------------------------------------------------------------------
def fixed_alignment_curve(
    theory: pd.DataFrame | None = None,
    theory_main: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fixed-alignment diagnostic ``A_+(c_0, tau_gamma)`` for case A.

    The alignment is frozen at its ``gamma = 0`` replica-symmetric value
    ``c_0`` while the intercept ``tau_gamma`` follows the full solution; the
    teacher variance is ``r = TEACHER_R`` and the teacher bias ``B`` is the
    archived value of case A.  Returns columns ``gamma, c, tau, A_pos_full,
    A_pos_fixed, diff_pp``.
    """
    if theory is None:
        theory = load_theory_curves()
    if theory_main is None:
        theory_main = load_theory_main()
    curves = theory[theory["case"] == FOCUS_CASE].sort_values("gamma")
    ref = theory_main[
        (theory_main["case"] == FOCUS_CASE) & np.isclose(theory_main["gamma"], 0.0)
    ]
    if ref.empty:
        raise ValueError("reference solution for case A at gamma=0 is missing")
    c0 = float(curves["c"].iloc[0])
    tau = curves["tau"].to_numpy(dtype=float)
    fixed = fixed_alignment_recall(c0, tau, r=TEACHER_R, B=float(ref["B"].iloc[0]))
    return pd.DataFrame(
        {
            "gamma": curves["gamma"].to_numpy(dtype=float),
            "c": c0,
            "tau": tau,
            "A_pos_full": curves["A_pos"].to_numpy(dtype=float),
            "A_pos_fixed": fixed,
            "diff_pp": 100.0 * (curves["A_pos"].to_numpy(dtype=float) - fixed),
        }
    )


def alignment_delta_curves(moments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-case ``100 * delta_gamma`` from the normalised force moments.

    ``delta_gamma = (S/M^2)/R_inf - 1`` measures the relative change of the
    alignment force with respect to its ``gamma = 0`` and asymptotic values
    (columns ``S_M2`` and ``Rinf`` of ``theory_moments.csv``).  The stored
    ``delta`` column is returned alongside so that tests can cross-check the
    two routes.
    """
    if moments is None:
        moments = load_theory_moments()
    out = moments[["case", "gamma", "delta", "S_M2", "Rinf"]].copy()
    out["delta_pct"] = 100.0 * moments["delta"].to_numpy(dtype=float)
    out["delta_from_moments_pct"] = 100.0 * (
        moments["S_M2"].to_numpy(dtype=float) / moments["Rinf"].to_numpy(dtype=float)
        - 1.0
    )
    return out.sort_values(["case", "gamma"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# small drawing helpers
# ---------------------------------------------------------------------------
def _errorbar_finite(ax, piv: pd.DataFrame, case: str, metric: str,
                     scale: float = 1.0) -> None:
    """d=800 finite mean with its stored pointwise 95% interval."""
    fi = piv[piv["case"] == case]
    y = scale * fi[f"mean_{metric}"]
    yerr = np.vstack(
        [
            scale * (fi[f"mean_{metric}"] - fi[f"lo_{metric}"]),
            scale * (fi[f"hi_{metric}"] - fi[f"mean_{metric}"]),
        ]
    )
    ax.errorbar(
        fi["gamma"], y, yerr=yerr, fmt=MARKERS[case], color=COLORS[case],
        ms=2.8, lw=0.6, capsize=1.4, capthick=0.5, zorder=3,
    )


def _draw_delta_inset(ax, moments: pd.DataFrame) -> None:
    """Inset with ``100 * delta_gamma`` (older figure-2a layout)."""
    inset = ax.inset_axes([0.52, 0.30, 0.44, 0.42])
    inset.patch.set_facecolor("white")
    inset.patch.set_alpha(0.94)
    inset.patch.set_edgecolor("0.5")
    inset.patch.set_linewidth(0.4)
    for case in CASES:
        d = moments[moments["case"] == case].sort_values("gamma")
        inset.plot(d["gamma"], 100.0 * d["delta"], color=COLORS[case], lw=0.9)
    inset.axhline(0.0, color="0.5", lw=0.4, ls=":")
    inset.set_xlim(0.0, 5.0)
    inset.set_ylim(-16.0, 1.0)
    inset.set_ylabel(r"$100\,\delta_\gamma$ (%)", fontsize=6.3)
    inset.tick_params(labelsize=5.8)
    inset.grid(alpha=0.25, lw=0.25)


# ---------------------------------------------------------------------------
# Figure 1: schematic
# ---------------------------------------------------------------------------
def make_schematic() -> list[Path]:
    """Figure 1: three-panel teacher--student schematic (``fig_schematic``)."""
    apply_style()
    points = np.load(reference_path("schematic", "scatter_points.npz"))
    neg, pos = points["neg"], points["pos"]

    navy = "#172b47"
    light = "#bdd0e5"
    neg_col = "#f47a55"
    pos_col = "#086ddb"
    red = "#cc2b26"

    with plt.rc_context({
        "font.family": "DejaVu Serif",
        "mathtext.fontset": "dejavuserif",
        "savefig.facecolor": "white",
        "savefig.pad_inches": 0.05,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), dpi=300)
        fig.subplots_adjust(left=0.018, right=0.985, bottom=0.045,
                            top=0.885, wspace=0.10)

        for ax in axes:
            ax.set_xlim(-1.34, 1.34)
            ax.set_ylim(-1.37, 1.39)
            ax.set_aspect("equal", adjustable="box")
            ax.axis("off")
            ax.set_facecolor("white")

            ax.add_patch(Circle((0, 0), 1, lw=0.6, edgecolor=light,
                                linestyle=(0, (3.3, 3.1)),
                                facecolor="none", zorder=0))
            ax.scatter(neg[:, 0], neg[:, 1], s=2.8, color=neg_col, alpha=0.54,
                       linewidths=0, zorder=1, rasterized=False)
            ax.scatter(pos[:, 0], pos[:, 1], s=3.6, color=pos_col, alpha=0.84,
                       linewidths=0, zorder=2, rasterized=False)

            ax.annotate("", xy=(1.26, 0), xytext=(-1.26, 0),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8,
                                        mutation_scale=8, color=navy), zorder=4)
            ax.annotate("", xy=(0, 1.31), xytext=(0, -1.28),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8,
                                        mutation_scale=8, color=navy), zorder=4)
            ax.text(1.27, -0.084, r"$x_1$", fontsize=11, color=navy,
                    va="top", ha="left", clip_on=False)
            ax.text(0.062, 1.31, r"$x_2$", fontsize=11, color=navy,
                    va="center", ha="left", clip_on=False)

        for ax, title in zip(axes, ["(a) Imbalanced data generation",
                                    "(b) Decision-boundary rotation",
                                    "(c) Decision-boundary translation"]):
            ax.set_title(title, loc="left", fontsize=7.8, pad=2.5,
                         color="#151515")

        # (a) teacher direction at 45 degrees; no decision boundary.
        axes[0].annotate("", xy=(0.79, 0.79), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="-|>", mutation_scale=11,
                                         lw=1.5, color=navy), zorder=5)
        axes[0].text(0.31, 1.17, r"teacher direction $\mathbf{w}_*$",
                     fontsize=8.0, color=navy, ha="left", va="center",
                     clip_on=False)

        # Geometric line segments, not fitted to the displayed samples.
        original = np.array([[-1.08, 1.08], [1.08, -1.08]])      # x2 = -x1
        rotated = np.array([[-0.47, 1.128], [0.47, -1.128]])     # x2 = -2.4 x1
        shifted = np.array([[-0.55, 1.11], [1.12, -0.56]])       # parallel shift

        # (b) rotation of the boundary about the origin.
        ax = axes[1]
        ax.plot(*original.T, "--", lw=1.1, color=navy, dashes=(4.5, 4),
                zorder=3.5, clip_on=True)
        ax.plot(*rotated.T, "-", lw=1.6, color="#151515", zorder=4, clip_on=True)
        theta_start = np.deg2rad(135)
        theta_end = np.pi - np.arctan(2.4)
        arc_radius = 1.02
        angles = np.linspace(theta_start, theta_end, 90)
        ax.plot(arc_radius * np.cos(angles), arc_radius * np.sin(angles),
                color=red, lw=1.6, zorder=6)
        ax.annotate(
            "",
            xy=(arc_radius * np.cos(theta_end), arc_radius * np.sin(theta_end)),
            xytext=(arc_radius * np.cos(theta_end + np.deg2rad(5)),
                    arc_radius * np.sin(theta_end + np.deg2rad(5))),
            arrowprops=dict(arrowstyle="-|>", mutation_scale=19, color=red,
                            lw=1.6), zorder=7)
        ax.text(0.34, 1.18, "rotation", fontsize=8.0, color=red,
                ha="left", va="center")
        ax.text(0.59, -1.23, "rotated boundary", fontsize=7.4,
                color=navy, va="top", ha="left")

        # (c) parallel translation of the boundary.
        ax = axes[2]
        ax.plot(*original.T, "--", lw=1.1, color=navy, dashes=(4.5, 4),
                zorder=3.5)
        ax.plot(*shifted.T, "-", lw=1.6, color="#151515", zorder=4)
        ax.annotate("", xy=(0.80, -0.24), xytext=(0.52, -0.52),
                    arrowprops=dict(arrowstyle="-|>", color=red, lw=1.6,
                                    mutation_scale=19), zorder=7)
        ax.text(0.37, 1.18, "translation", fontsize=8.0, color=red,
                va="center", ha="left")
        ax.text(0.58, -1.23, "shifted boundary", fontsize=7.4, color=navy,
                ha="left", va="top")

        return save_figure(fig, STEM_SCHEMATIC)


# ---------------------------------------------------------------------------
# Figure 2: macroscopic response
# ---------------------------------------------------------------------------
def make_macro_response() -> list[Path]:
    """Figure 2: 2x2 macroscopic response panels (``fig_macro_response``)."""
    apply_style()
    theory = load_theory_curves()
    piv = finite_pivot()
    contraction = load_contraction()
    fixed = fixed_alignment_curve(theory=theory)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8))
    ax = axes.ravel()

    # ---- (a) teacher alignment c(gamma): RS curves + d=800 means --------
    for case in CASES:
        d = theory[theory["case"] == case].sort_values("gamma")
        ax[0].plot(d["gamma"], d["c"], color=COLORS[case], lw=1.1, label=case)
        _errorbar_finite(ax[0], piv, case, "c")
    ax[0].set_ylabel(r"$c$")
    ax[0].legend(frameon=False, loc="best", handlelength=1.0)
    if INCLUDE_DELTA_INSET:
        _draw_delta_inset(ax[0], load_theory_moments())

    # ---- (b) intercept tau(gamma): RS curves + means + grid maxima ------
    for case in CASES:
        d = theory[theory["case"] == case].sort_values("gamma")
        ax[1].plot(d["gamma"], d["tau"], color=COLORS[case], lw=1.1, label=case)
        _errorbar_finite(ax[1], piv, case, "tau")
        i = int(np.argmax(d["tau"].to_numpy()))
        ax[1].plot(d["gamma"].iloc[i], d["tau"].iloc[i], ls="none", marker="o",
                   mfc="none", mec=COLORS[case], ms=4.6, mew=0.9, zorder=5)
    ax[1].set_ylabel(r"$\tau$")
    ax[1].legend(frameon=False, loc="lower left", handlelength=1.0)

    # ---- (c) minority recall A_+(gamma) with the fixed-alignment A ------
    for case in CASES:
        d = theory[theory["case"] == case].sort_values("gamma")
        ax[2].plot(d["gamma"], 100.0 * d["A_pos"], color=COLORS[case], lw=1.1,
                   label=case)
        _errorbar_finite(ax[2], piv, case, "A_pos", scale=100.0)
    ax[2].plot(fixed["gamma"], 100.0 * fixed["A_pos_fixed"], color="k", ls="--",
               dashes=(3.6, 2.2), lw=1.4, zorder=6, label=r"A, $c=c_0$")
    ax[2].set_ylabel(r"$A_+$ (%)")
    ax[2].legend(frameon=False, loc="lower left",
                 bbox_to_anchor=(0.015, 0.16), borderaxespad=0.0,
                 handlelength=1.4, ncol=1)

    # ---- (d) case A: a/a0 (solid) and |b|/|b0| (dashed) -----------------
    con = contraction[contraction["case"] == FOCUS_CASE].sort_values("gamma")
    ax[3].plot(con["gamma"], con["a_ratio"], color=COLORS[FOCUS_CASE], ls="-",
               lw=1.2, label=r"$a_\gamma/a_0$")
    ax[3].plot(con["gamma"], con["b_abs_ratio"], color=COLORS[FOCUS_CASE],
               ls="--", dashes=(3.2, 2.0), lw=1.2, label=r"$|b_\gamma|/|b_0|$")
    ax[3].set_ylabel("ratio")
    ax[3].legend(frameon=False, loc="lower left", handlelength=1.6)

    for a, lab in zip(ax, ["(a)", "(b)", "(c)", "(d)"]):
        a.set_xlabel(r"$\gamma$")
        a.set_xlim(0, 5)
        a.grid(alpha=0.25, lw=0.3)
        panel_label(a, lab)
    fig.tight_layout(h_pad=0.7, w_pad=0.7)
    return save_figure(fig, STEM_MACRO_RESPONSE)


# ---------------------------------------------------------------------------
# Figure 3: performance validation
# ---------------------------------------------------------------------------
def confusion_rows(conf: pd.DataFrame, case: str, gamma: float,
                   target: float | None) -> pd.DataFrame:
    """Per-seed confusion rows at one gamma; ``target=None`` = default threshold."""
    d = conf[(conf["case_id"] == case) & np.isclose(conf["gamma"], gamma)]
    if target is None:
        return d[d["target_fpr"].isna()]
    return d[np.isclose(d["target_fpr"], target)]


def make_performance_validation() -> list[Path]:
    """Figure 3: 1x2 threshold-matched validation (``fig_performance_validation``)."""
    apply_style()
    roc = load_roc_per_seed()
    conf = load_confusion_counts()
    matched = load_matched_diff().set_index("case")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    ax = axes.ravel()

    # ---- (a) mean test ROC of case A, gamma = 0 (CE) and gamma = 2 (FL) --
    for label, gamma, colour in [(r"CE ($\gamma=0$)", ROC_GAMMAS[0], "0.35"),
                                 (r"FL ($\gamma=2$)", ROC_GAMMAS[1], "#D55E00")]:
        d = roc[(roc["case_id"] == FOCUS_CASE) & np.isclose(roc["gamma"], gamma)]
        curves = []
        for _, grp in d.groupby("seed"):
            grp = grp.sort_values("fpr")
            curves.append(np.interp(FPR_GRID,
                                    np.maximum(grp["fpr"].to_numpy(), 1e-12),
                                    grp["tpr"].to_numpy(), left=0.0, right=1.0))
        curves = np.vstack(curves)
        mean = curves.mean(axis=0)
        sd = curves.std(axis=0, ddof=1)
        lw = 1.8 if gamma == ROC_GAMMAS[0] else 0.8
        # translucent one-sd band with thin opaque same-colour edges.
        ax[0].fill_between(FPR_GRID, mean - sd, mean + sd,
                           facecolor=to_rgba(colour, 0.15), edgecolor=colour,
                           lw=0.7, zorder=1)
        ax[0].plot(FPR_GRID, mean, color=colour, lw=lw, label=label, zorder=3)

        default = confusion_rows(conf, FOCUS_CASE, gamma, None)
        matched_pt = confusion_rows(conf, FOCUS_CASE, gamma, TARGET_FPR)
        ax[0].scatter(default["fpr"].mean(), default["tpr"].mean(), marker="o",
                      facecolors=colour, edgecolors="k", linewidths=0.5, s=16,
                      zorder=4)
        ax[0].scatter(matched_pt["fpr"].mean(), matched_pt["tpr"].mean(),
                      marker="s", facecolors="none", edgecolors=colour,
                      linewidths=1.0, s=24, zorder=5)
    ax[0].set_xscale("log")
    ax[0].set_xlim(6e-4, 0.7)
    ax[0].set_ylim(0.0, 0.6)
    ax[0].set_xlabel("false positive rate")
    ax[0].set_ylabel("true positive rate")
    handles = [
        Line2D([0], [0], color="0.35", lw=1.2, label=r"CE ($\gamma=0$)"),
        Line2D([0], [0], color="#D55E00", lw=1.2, label=r"FL ($\gamma=2$)"),
        Line2D([0], [0], ls="none", marker="o", mfc="0.45", mec="k", ms=4.0,
               label="default"),
        Line2D([0], [0], ls="none", marker="s", mfc="none", mec="0.45", ms=4.2,
               label=r"matched 2% FPR"),
        Patch(facecolor="0.75", edgecolor="0.45", lw=0.5, alpha=0.5,
              label=r"1 s.d. (datasets)"),
    ]
    ax[0].legend(handles=handles, frameon=False, loc="upper left",
                 fontsize=5.9, handlelength=1.4, labelspacing=0.35)

    # ---- (b) matched-FPR FL-CE recall difference with adjusted intervals -
    for i, case in enumerate(CASES):
        row = matched.loc[case]
        y = 100.0 * row["matched_mean"]
        yerr = np.array([100.0 * (row["matched_mean"] - row["matched_lo"]),
                         100.0 * (row["matched_hi"] - row["matched_mean"])])
        ax[1].bar(i, y, color=COLORS[case], width=0.5, alpha=0.85, zorder=2)
        ax[1].errorbar(i, y, yerr=yerr[:, None], color="k", lw=0.7,
                       capsize=2.6, zorder=3)
    ax[1].axhline(0.0, color="k", lw=0.5, zorder=1)
    ax[1].set_xticks(range(len(CASES)), CASES)
    ax[1].set_xlabel("case")
    ax[1].set_ylabel("FL - CE recall difference (pp)")
    ax[1].set_ylim(-0.55, 0.35)
    ax[1].grid(alpha=0.25, lw=0.3, axis="y", zorder=0)

    for a, lab in zip(ax, ["(a)", "(b)"]):
        a.grid(alpha=0.25, lw=0.3)
        panel_label(a, lab, x=-0.16)
    fig.tight_layout(h_pad=0.7, w_pad=1.0)
    return save_figure(fig, STEM_PERFORMANCE_VALIDATION)


# ---------------------------------------------------------------------------
# all main-text figures
# ---------------------------------------------------------------------------
def make_all() -> dict[str, list[Path]]:
    """Build all three main-text figures; keys are the output stems."""
    return {
        STEM_SCHEMATIC: make_schematic(),
        STEM_MACRO_RESPONSE: make_macro_response(),
        STEM_PERFORMANCE_VALIDATION: make_performance_validation(),
    }
