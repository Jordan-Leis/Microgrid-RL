"""
run_all: Runs all validation checks against the canonical tidy dataset.

Exit codes:
  0  All hard checks pass (warnings may be present)
  1  Hard failure: NaN/Inf, schema violation, or energy-balance breach

Usage:
    python -m scripts.validate.run_all
    python -m scripts.validate.run_all --tidy results/tidy/master.parquet
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from scripts.validate.check_numeric import check_numeric
from scripts.validate.check_schema import check_schema
from scripts.validate.check_energy_balance import check_energy_balance
from scripts.validate.check_episode_consistency import check_episode_consistency

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run all validation checks against the canonical tidy dataset"
    )
    p.add_argument(
        "--tidy",
        default="results/tidy/master.parquet",
        help="Path to master.parquet (or master.csv)",
    )
    p.add_argument(
        "--energy-tolerance",
        type=float,
        default=0.05,
        help="Fractional energy-balance tolerance (default: 0.05)",
    )
    p.add_argument(
        "--variance-threshold",
        type=float,
        default=0.5,
        help="Relative std threshold for seed variance warning (default: 0.5)",
    )
    p.add_argument(
        "--raw-dir",
        default=None,
        help="Optional raw eval directory with {run_id}/rollout.csv logs",
    )
    p.add_argument(
        "--rollout-dir",
        default=None,
        help="Optional rollout logs directory with {run_id}/rollout.csv files",
    )
    args = p.parse_args()

    tidy_path = Path(args.tidy)
    if not tidy_path.exists():
        logger.error("Tidy dataset not found: %s", tidy_path)
        sys.exit(2)

    # Load tidy dataset
    if tidy_path.suffix == ".parquet":
        df = pd.read_parquet(tidy_path)
    else:
        df = pd.read_csv(tidy_path)

    logger.info("Loaded %d rows from %s", len(df), tidy_path)

    all_errors: list[str] = []

    # --- Hard check 1: Schema ---
    logger.info("Running schema check...")
    schema_errors = check_schema(df)
    if schema_errors:
        for e in schema_errors:
            logger.error("SCHEMA: %s", e)
        all_errors.extend(schema_errors)
    else:
        logger.info("Schema check: PASS")

    # --- Hard check 2: Numeric (NaN/Inf) ---
    logger.info("Running numeric check...")
    numeric_errors = check_numeric(df)
    if numeric_errors:
        for e in numeric_errors:
            logger.error("NUMERIC: %s", e)
        all_errors.extend(numeric_errors)
    else:
        logger.info("Numeric check: PASS")

    # --- Hard check 3: Energy balance ---
    logger.info("Running energy balance check (tolerance=%.4f)...", args.energy_tolerance)
    raw_dir = Path(args.raw_dir) if args.raw_dir else (tidy_path.parent.parent / "raw")
    rollout_dir = Path(args.rollout_dir) if args.rollout_dir else None
    energy_errors = check_energy_balance(
        df,
        tolerance=args.energy_tolerance,
        raw_dir=raw_dir if raw_dir.exists() else None,
        rollout_dir=rollout_dir if rollout_dir and rollout_dir.exists() else None,
    )
    if energy_errors:
        for e in energy_errors:
            logger.error("ENERGY: %s", e)
        all_errors.extend(energy_errors)
    else:
        logger.info("Energy balance check: PASS")

    # --- Warning: Episode consistency (soft check) ---
    if raw_dir.exists():
        logger.info("Running episode consistency check...")
        consistency_warnings = check_episode_consistency(raw_dir)
        for w in consistency_warnings:
            logger.warning("CONSISTENCY: %s", w)
        if not consistency_warnings:
            logger.info("Episode consistency check: PASS")
    else:
        logger.info("Skipping episode consistency check (raw dir not found: %s)", raw_dir)

    # --- Warning: Seed variance ---
    metric_cols = [
        "reward_mean", "unmet_kwh_mean", "diesel_liters_mean", "battery_cycles_mean"
    ]
    if "algorithm" in df.columns:
        for col in metric_cols:
            if col not in df.columns:
                continue
            for algo, grp in df.groupby("algorithm"):
                values = grp[col].dropna()
                if len(values) < 2:
                    continue
                mean_val = values.mean()
                std_val = values.std(ddof=1)
                if mean_val != 0 and (std_val / abs(mean_val)) > args.variance_threshold:
                    logger.warning(
                        "High seed variance for %s/%s: std/mean=%.3f > threshold=%.2f",
                        algo, col, std_val / abs(mean_val), args.variance_threshold,
                    )

    # --- Final result ---
    if all_errors:
        logger.error(
            "Validation FAILED with %d error(s). See above for run_ids.", len(all_errors)
        )
        sys.exit(1)

    logger.info("All validation checks passed.")


if __name__ == "__main__":
    main()
