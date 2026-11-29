"""Figure builders for the manuscript.

Each submodule exposes ``make_<name>()`` functions that read the compact
reference data in ``data/reference`` and write PDF/PNG pairs into ``figures/``.
"""
from __future__ import annotations

__all__ = ["main", "appendix"]
