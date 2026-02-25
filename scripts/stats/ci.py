"""
ci: Bootstrap and standard-error confidence interval utilities.

Both functions return (ci_lower, ci_upper) for the mean of the provided values.
"""
from __future__ import annotations
import numpy as np
from scipy import stats


def bootstrap_ci(
    values,
    confidence: float = 0.95,
    n_resamples: int = 9999,
    random_state: int = 42,
) -> tuple[float, float]:
    """
    Compute a percentile bootstrap CI for the mean of `values`.

    Parameters
    ----------
    values      : array-like of floats
    confidence  : coverage probability (default 0.95)
    n_resamples : number of bootstrap draws (default 9999)
    random_state: seed for reproducibility (default 42)

    Returns
    -------
    (ci_lower, ci_upper)
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    if len(arr) == 1:
        v = float(arr[0])
        return (v, v)

    result = stats.bootstrap(
        (arr,),
        statistic=np.mean,
        n_resamples=n_resamples,
        confidence_level=confidence,
        method="percentile",
        random_state=random_state,
    )
    return (float(result.confidence_interval.low), float(result.confidence_interval.high))


def se_ci(
    values,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """
    Compute a t-distribution standard-error CI for the mean of `values`.

    Parameters
    ----------
    values     : array-like of floats
    confidence : coverage probability (default 0.95)

    Returns
    -------
    (ci_lower, ci_upper)
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    if len(arr) == 1:
        v = float(arr[0])
        return (v, v)

    mean = float(np.mean(arr))
    sem = float(stats.sem(arr))
    alpha = 1.0 - confidence
    df = len(arr) - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    margin = t_crit * sem
    return (mean - margin, mean + margin)
