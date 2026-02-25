"""
check_energy_balance: Performs sanity assertions on per-run energy metrics.

Checks:
  - unmet_kwh_mean >= 0 (cannot have negative unmet load)
  - battery_cycles_mean >= 0 (cannot have negative cycle count)

Returns a list of error strings. Empty list means all clear.
Tolerance parameter is accepted for API consistency but not used for range checks
(both checks are hard physical constraints, not tolerance-gated).
"""
from __future__ import annotations
import logging

import pandas as pd

logger = logging.getLogger(__name__)


def check_energy_balance(df: pd.DataFrame, tolerance: float = 0.05) -> list[str]:
    """
    Sanity-check energy metric signs per run.

    Returns a list of error strings of the form
    "Negative {metric} for run_id={run_id} (value={value:.4f})".
    Empty list means all checks passed.
    """
    logger.debug("Energy balance check using tolerance=%.4f", tolerance)
    errors: list[str] = []

    checks = [
        ("unmet_kwh_mean", "unmet_kwh_mean"),
        ("battery_cycles_mean", "battery_cycles_mean"),
    ]

    for col, label in checks:
        if col not in df.columns:
            continue
        mask = df[col].notna() & (df[col] < 0.0)
        for _, row in df[mask].iterrows():
            errors.append(
                f"Negative {label} for run_id={row['run_id']}"
                f" (value={row[col]:.4f})"
            )

    return errors
