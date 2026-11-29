"""Replica analysis and finite-dimensional experiments for the binary focal loss.

This package accompanies the manuscript

    *Focal loss in high-dimensional imbalanced classification: recall gains as
    an operating-point effect*

and implements, in a modular form, the replica-symmetric (RS) theory of the
ridge-regularised focal-loss teacher--student model, the exact Gaussian test
geometry, the local RS stability diagnostics, and the finite-dimensional ERM
experiments.

Module map
----------
``loss``
    Focal loss, derivatives, focusing derivatives, scalar proximal map.
``quadrature``
    Gauss--Hermite rules for the standard normal measure.
``teacher``
    Logistic teacher channel, class prevalence, conditional output moments.
``geometry``
    Exact class-conditional accuracies, ROC, AUC and alignment/threshold
    derivatives.
``saddle``
    The four closed RS saddle equations, a continuation solver and observables.
``stability``
    Local RS (AT replicon) and proximal-regularity diagnostics.
``simulation``
    Data generation, ERM training and population evaluation at finite ``d``.
``statistics``
    Paired bootstrap, intervals and threshold selection.
``experiment``
    The manuscript's finite-dimensional experiment protocols.
``plotting``
    Shared figure style and helpers.
``figures``
    Functions that rebuild each figure of the manuscript from reference data.
"""
from __future__ import annotations

__version__ = "1.0.0"

from . import geometry, loss, quadrature, teacher  # noqa: F401
