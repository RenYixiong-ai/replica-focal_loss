"""Gauss--Hermite quadrature for expectations under the standard normal law.

The code uses the *probabilists'* convention,

.. math::

    \\mathbb{E}_{x\\sim\\mathcal N(0,1)}[f(x)] \\simeq \\sum_i w_i f(x_i),

with :math:`\\sum_i w_i = 1`.  This is the quadrature used for every Gaussian
integral in the paper (the outer field :math:`\\xi`, the teacher noise
:math:`\\zeta` and the channel integral).

Notes
-----
``scipy.special.roots_hermitenorm(n)`` returns nodes/weights for the weight
function :math:`e^{-x^2/2}`; dividing the weights by :math:`\\sqrt{2\\pi}`
turns them into expectation weights.
"""
from __future__ import annotations

import numpy as np
from scipy.special import roots_hermitenorm

__all__ = ["GaussHermite", "gauss_hermite"]


def gauss_hermite(n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(nodes, weights)`` of an ``n``-point Gaussian expectation rule."""
    if n < 8:
        raise ValueError("quadrature order must be at least 8")
    x, w = roots_hermitenorm(int(n))
    w = w / np.sqrt(2.0 * np.pi)
    return x, w


class GaussHermite:
    """A reusable Gauss--Hermite rule for the standard normal measure.

    Attributes
    ----------
    n : int
        Number of nodes (the quadrature order).
    x : ndarray
        Nodes, shape ``(n,)``.
    w : ndarray
        Weights, shape ``(n,)``, normalised to sum to one.
    """

    def __init__(self, n: int = 160):
        self.n = int(n)
        self.x, self.w = gauss_hermite(self.n)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"GaussHermite(n={self.n})"
