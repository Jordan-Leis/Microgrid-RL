"""
compare: Pairwise statistical testing and Holm-Bonferroni correction.

pairwise_test  — Mann-Whitney U test for two independent samples
holm_bonferroni — step-down family-wise error rate correction
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def pairwise_test(a, b) -> dict:
    """
    Mann-Whitney U test for two independent samples.

    Parameters
    ----------
    a, b : array-like of floats

    Returns
    -------
    dict with keys "statistic" and "p_raw"
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if len(a) == 0 or len(b) == 0:
        return {"statistic": float("nan"), "p_raw": float("nan")}

    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"statistic": float(result.statistic), "p_raw": float(result.pvalue)}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """
    Holm step-down family-wise error rate correction.

    Sorts p-values ascending, multiplies each by (n - rank), then
    returns corrected p-values aligned to the original order.
    Corrected values are clamped to [0, 1] and enforced to be
    monotonically non-decreasing along the sorted order.

    Parameters
    ----------
    p_values : list of raw p-values (length n)

    Returns
    -------
    List of Holm-corrected p-values in the same order as the input.
    """
    n = len(p_values)
    if n == 0:
        return []

    # Track original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])

    corrected = [0.0] * n
    prev = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = p * (n - rank)
        adj = max(adj, prev)  # enforce monotonicity
        adj = min(adj, 1.0)   # clamp to [0, 1]
        corrected[orig_idx] = adj
        prev = adj

    return corrected
