"""
check_schema: Validates that all Constitution Principle III required columns
are present in the tidy dataset.

Returns a list of error strings. Empty list means all clear.
"""
from __future__ import annotations
import pandas as pd

# Full Principle III required column list (from data-model.md CanonicalRow)
REQUIRED_COLUMNS: list[str] = [
    "run_id",
    "algorithm",
    "policy_arch",
    "on_policy",
    "scenario",
    "climate",
    "region",
    "lat",
    "lon",
    "days",
    "seed",
    "checkpoint_step",
    "reward_mean",
    "reward_std",
    "unmet_kwh_mean",
    "unmet_kwh_std",
    "diesel_liters_mean",
    "diesel_liters_std",
    "battery_cycles_mean",
    "battery_cycles_std",
    "diesel_toggle_count_mean",
    "diesel_starts_count_mean",
    "env_version",
    "git_commit",
    "config_path",
    "config_hash",
    "timestamp_utc",
]


def check_schema(df: pd.DataFrame) -> list[str]:
    """
    Validate that all required Principle III columns are present in df.

    Returns a list of error strings of the form "Missing required column: {col}".
    Empty list means schema is valid.
    """
    errors: list[str] = []
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    return errors
