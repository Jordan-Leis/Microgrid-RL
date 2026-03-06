"""
check_energy_balance: Performs sanity assertions on per-run energy metrics.

Checks:
  - unmet_kwh_mean >= 0 (cannot have negative unmet load)
  - battery_cycles_mean >= 0 (cannot have negative cycle count)
  - optional rollout residual checks from raw/{run_id}/rollout.csv:
      abs(balance_residual) relative to flow magnitudes must stay within tolerance

Returns a list of error strings. Empty list means all clear.
"""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _check_rollout_residuals(raw_dir: Path, tolerance: float) -> list[str]:
    """
    Validate step-level balance residuals from rollout_steps.csv files.

    Error criterion:
      mean relative residual > tolerance OR max relative residual > 5*tolerance
    where relative residual is:
      abs(residual_kwh) / max(abs(supply_kwh), abs(sinks_kwh), 1e-6)
    """
    errors: list[str] = []
    csv_paths = sorted(raw_dir.glob("*/rollout.csv"))
    if not csv_paths:
        csv_paths = sorted(raw_dir.glob("*/rollout_steps.csv"))  # backward compatibility
    if not csv_paths:
        return errors

    for csv_path in csv_paths:
        run_id = csv_path.parent.name
        try:
            step_df = pd.read_csv(csv_path)
        except Exception as e:
            errors.append(f"Could not read rollout log for run_id={run_id}: {e}")
            continue

        required = {"e_solar", "e_batt", "e_diesel", "e_load", "curtail_kwh", "unmet_kwh"}
        missing = required - set(step_df.columns)
        if missing:
            errors.append(
                f"Missing rollout columns for run_id={run_id}: {sorted(missing)}"
            )
            continue

        if "balance_residual_kwh" in step_df.columns:
            residual = step_df["balance_residual_kwh"].astype(float).to_numpy()
        else:
            e_solar = step_df["e_solar"].astype(float).to_numpy()
            e_batt = step_df["e_batt"].astype(float).to_numpy()
            e_diesel = step_df["e_diesel"].astype(float).to_numpy()
            e_load = step_df["e_load"].astype(float).to_numpy()
            curtail = step_df["curtail_kwh"].astype(float).to_numpy()
            unmet = step_df["unmet_kwh"].astype(float).to_numpy()
            supply = e_solar + np.maximum(0.0, e_batt) + e_diesel
            sinks = e_load + np.maximum(0.0, -e_batt)
            residual = supply - sinks - curtail + unmet
            step_df["balance_residual_kwh"] = residual

        e_solar = step_df["e_solar"].astype(float).to_numpy()
        e_batt = step_df["e_batt"].astype(float).to_numpy()
        e_diesel = step_df["e_diesel"].astype(float).to_numpy()
        e_load = step_df["e_load"].astype(float).to_numpy()
        supply = e_solar + np.maximum(0.0, e_batt) + e_diesel
        sinks = e_load + np.maximum(0.0, -e_batt)
        denom = np.maximum(np.maximum(np.abs(supply), np.abs(sinks)), 1e-6)
        rel = np.abs(residual) / denom

        mean_rel = float(np.mean(rel))
        max_rel = float(np.max(rel))
        if mean_rel > tolerance or max_rel > 5.0 * tolerance:
            errors.append(
                f"Energy balance residual too high for run_id={run_id} "
                f"(mean_rel={mean_rel:.4f}, max_rel={max_rel:.4f}, tol={tolerance:.4f})"
            )

    return errors


def check_energy_balance(
    df: pd.DataFrame,
    tolerance: float = 0.05,
    raw_dir: Path | None = None,
    rollout_dir: Path | None = None,
) -> list[str]:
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

    residual_source = rollout_dir if rollout_dir is not None else raw_dir
    if residual_source is not None and residual_source.exists():
        errors.extend(_check_rollout_residuals(residual_source, tolerance))

    return errors
