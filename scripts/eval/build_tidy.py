"""
build_tidy: Aggregates raw eval logs into the canonical tidy dataset.
Reads results/raw/{run_id}/eval_episodes.csv + eval_meta.json, normalizes
field names, computes per-run mean/std, infers climate/region, and writes
results/tidy/master.parquet + master.csv.

Usage:
    python -m scripts.eval.build_tidy
    python -m scripts.eval.build_tidy --raw-dir results/raw --out-dir results/tidy --overwrite
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from scripts.eval.algo_registry import ALGO_REGISTRY, infer_climate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Canonical diesel field name normalisation (Constitution Principle II)
DIESEL_ALIASES = {
    "litres_used": "diesel_liters",
    "liters_used": "diesel_liters",
}

# Metrics for which we compute mean + std
EPISODE_METRICS = [
    "return",
    "unmet_kwh",
    "diesel_liters",
    "battery_cycles",
    "diesel_toggle_count",
    "diesel_starts_count",
]

# All Constitution Principle III required columns
REQUIRED_COLUMNS = [
    "run_id", "algorithm", "policy_arch", "on_policy",
    "scenario", "climate", "region", "lat", "lon", "days", "seed",
    "checkpoint_step",
    "reward_mean", "reward_std",
    "unmet_kwh_mean", "unmet_kwh_std",
    "diesel_liters_mean", "diesel_liters_std",
    "battery_cycles_mean", "battery_cycles_std",
    "diesel_toggle_count_mean", "diesel_starts_count_mean",
    "env_version", "git_commit", "config_path", "config_hash", "timestamp_utc",
]


def _agg_episodes(df: pd.DataFrame) -> dict:
    """Compute mean and std for each episode metric."""
    row = {}
    for metric in EPISODE_METRICS:
        if metric not in df.columns:
            row[f"{metric}_mean"] = None
            row[f"{metric}_std"] = None
            continue
        series = df[metric].dropna()
        if len(series) == 0:
            row[f"{metric}_mean"] = None
            row[f"{metric}_std"] = None
        else:
            row[f"{metric}_mean"] = float(series.mean())
            row[f"{metric}_std"] = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    return row


def build_tidy(raw_dir: Path, out_dir: Path, overwrite: bool = False) -> bool:
    """Aggregate all raw eval outputs into a canonical tidy dataset."""
    out_parquet = out_dir / "master.parquet"
    out_csv = out_dir / "master.csv"

    if out_parquet.exists() and not overwrite:
        logger.info("master.parquet already exists (use --overwrite to rebuild)")
        return True

    # Discover all run directories
    episode_csvs = sorted(raw_dir.glob("*/eval_episodes.csv"))
    if not episode_csvs:
        logger.error("No eval_episodes.csv files found under %s", raw_dir)
        return False

    rows = []
    for ep_csv in episode_csvs:
        run_dir = ep_csv.parent
        run_id = run_dir.name
        meta_path = run_dir / "eval_meta.json"

        if not meta_path.exists():
            logger.warning("Skipping %s — eval_meta.json missing", run_id)
            continue

        # Load meta
        try:
            meta = json.loads(meta_path.read_text())
        except Exception as e:
            logger.warning("Skipping %s — failed to parse eval_meta.json: %s", run_id, e)
            continue

        # Load episodes
        try:
            ep_df = pd.read_csv(ep_csv)
        except Exception as e:
            logger.warning("Skipping %s — failed to read eval_episodes.csv: %s", run_id, e)
            continue

        # Normalize diesel field names at ingest
        ep_df = ep_df.rename(columns=DIESEL_ALIASES)

        # Aggregate episodes
        agg = _agg_episodes(ep_df)

        # Map "return" → "reward" for tidy column naming
        agg["reward_mean"] = agg.pop("return_mean")
        agg["reward_std"] = agg.pop("return_std")

        # Algorithm registry labels
        algo = meta.get("algorithm", "")
        reg = ALGO_REGISTRY.get(algo, {"on_policy": None, "policy_arch": "FNN"})

        # Infer climate and region
        lat = float(meta.get("lat", 0.0))
        lon = float(meta.get("lon", 0.0))
        climate, region = infer_climate(lat, lon)

        row = {
            "run_id": run_id,
            "algorithm": algo,
            "policy_arch": reg["policy_arch"],
            "on_policy": reg["on_policy"],
            "scenario": meta.get("scenario", ""),
            "climate": climate,
            "region": region,
            "lat": lat,
            "lon": lon,
            "days": int(meta.get("days", 0)),
            "seed": int(meta.get("seed", 0)),
            "checkpoint_step": int(meta.get("checkpoint_step", 0)),
            "env_version": meta.get("env_version", "unknown"),
            "git_commit": meta.get("git_commit", "unknown"),
            "config_path": meta.get("config_path", ""),
            "config_hash": meta.get("config_hash", ""),
            "timestamp_utc": meta.get("timestamp_utc", ""),
        }
        row.update(agg)
        rows.append(row)

    if not rows:
        logger.error("No valid runs found — nothing to write")
        return False

    df = pd.DataFrame(rows)

    # Validate all Principle III columns present
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required Principle III columns: {missing}")

    # Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False)

    logger.info(
        "Tidy dataset written: %d runs → %s + %s",
        len(df), out_parquet, out_csv,
    )
    return True


def main() -> None:
    p = argparse.ArgumentParser(
        description="Aggregate raw eval logs into canonical tidy dataset"
    )
    p.add_argument("--raw-dir", default="results/raw", help="Directory with {run_id}/ eval outputs")
    p.add_argument("--out-dir", default="results/tidy", help="Output directory for tidy dataset")
    p.add_argument("--overwrite", action="store_true", default=False)
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    if not raw_dir.exists():
        logger.error("--raw-dir does not exist: %s", raw_dir)
        sys.exit(2)

    ok = build_tidy(raw_dir, out_dir, overwrite=args.overwrite)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
