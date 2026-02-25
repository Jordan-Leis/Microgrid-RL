"""
check_numeric: Detects NaN/Inf values in canonical metric columns of the tidy dataset.

Returns a list of error strings. Empty list means all clear.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

METRIC_COLS = [
    "reward_mean",
    "reward_std",
    "unmet_kwh_mean",
    "unmet_kwh_std",
    "diesel_liters_mean",
    "diesel_liters_std",
    "battery_cycles_mean",
    "battery_cycles_std",
]


def check_numeric(df: pd.DataFrame) -> list[str]:
    """
    Check for NaN or Inf values in metric columns.

    Returns a list of error strings of the form
    "NaN/Inf in {col} for run_id={run_id}".
    Empty list means all checks passed.
    """
    errors: list[str] = []

    for col in METRIC_COLS:
        if col not in df.columns:
            continue
        mask = ~np.isfinite(df[col].astype(float))
        for run_id in df.loc[mask, "run_id"]:
            errors.append(f"NaN/Inf in {col} for run_id={run_id}")

    return errors
