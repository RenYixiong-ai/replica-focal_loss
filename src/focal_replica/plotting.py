"""Shared plotting style and helpers for the manuscript figures.

The figure modules in :mod:`focal_replica.figures` use these helpers so that
all panels share colours, markers, fonts and output conventions (vector PDF +
PNG preview, written to ``figures/`` at the repository root).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .paths import REPO_ROOT, ensure_figures_dir

__all__ = [
    "COLORS", "MARKERS", "apply_style", "save_figure", "panel_label",
    "case_legend_handles", "figures_dir",
]

COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
MARKERS = {"A": "o", "B": "s", "C": "^"}
CASES = ("A", "B", "C")

# Keep Matplotlib's cache inside the repository (the user's HOME may be
# read-only in batch environments).
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib"))


def apply_style() -> None:
    """Apply the compact journal style used throughout the manuscript figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 7.6,
        "axes.labelsize": 7.9,
        "axes.titlesize": 7.9,
        "legend.fontsize": 6.4,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def figures_dir():
    """Return (and create) the repository figure output directory."""
    return ensure_figures_dir()


def save_figure(fig, stem: str, outdir=None) -> list:
    """Save ``fig`` as ``<stem>.pdf`` and ``<stem>.png`` and close it.

    Returns the list of written paths.
    """
    out = ensure_figures_dir() if outdir is None else outdir
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"{stem}.pdf"
    png = out / f"{stem}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=180)
    plt.close(fig)
    return [pdf, png]


def panel_label(ax, label: str, x: float = -0.18, y: float = 1.03) -> None:
    """Place a bold ``(a)``-style panel label above an axes."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=8.5, va="bottom")


def case_legend_handles(cases=CASES, lw: float = 1.1):
    """Return line handles for the three representative configurations."""
    return [Line2D([0], [0], color=COLORS[c], lw=lw, label=c) for c in cases]
