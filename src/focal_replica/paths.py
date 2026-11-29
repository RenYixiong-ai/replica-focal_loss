"""Filesystem locations used by the package and the scripts.

Everything is resolved relative to the repository root, so the code works from
any current working directory as long as the package is importable (installed
with ``pip install -e .`` or via ``PYTHONPATH=src``).
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "reference"
FIGURES_DIR = REPO_ROOT / "figures"


def reference_path(*parts: str) -> Path:
    """Return a path inside ``data/reference`` and check that it exists."""
    path = DATA_DIR.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"reference data file not found: {path}")
    return path


def ensure_figures_dir() -> Path:
    """Create (if needed) and return the output figure directory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR
