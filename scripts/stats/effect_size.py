"""
effect_size: Hedges' g and Cliff's delta effect size metrics.

Both functions take two array-like samples and return a scalar.
"""
from __future__ import annotations
import numpy as np


def hedges_g(a, b) -> float:
    """
    Compute Hedges' g — a bias-corrected standardized mean difference.

    Parameters
    ----------
    a, b : array-like of floats (two independent samples)

    Returns
    -------
    Hedges' g (positive when mean(a) > mean(b))
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")

    var1 = np.var(a, ddof=1)
    var2 = np.var(b, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0.0:
        return 0.0

    raw_d = (np.mean(a) - np.mean(b)) / pooled_std

    # Hedges' bias correction factor
    correction = ((n1 + n2 - 2) / (n1 + n2)) ** 0.5
    return float(raw_d * correction)


def cliffs_delta(a, b) -> float:
    """
    Compute Cliff's delta — a non-parametric effect size.

    Returns the proportion of (a_i > b_j) minus (a_i < b_j) pairs
    divided by the total number of pairs, in range [-1, 1].

    Parameters
    ----------
    a, b : array-like of floats (two independent samples)

    Returns
    -------
    Cliff's delta in [-1, 1]
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n_total = len(a) * len(b)
    if n_total == 0:
        return float("nan")

    # Vectorised comparison using broadcasting
    diff = a[:, None] - b[None, :]  # shape (n1, n2)
    n_greater = float(np.sum(diff > 0))
    n_less = float(np.sum(diff < 0))
    return (n_greater - n_less) / n_total
