"""
launch_study: Batch training launcher for the final 5-location multi-seed study.

Iterates all 300 runs (6 algos × 5 locations × 10 seeds), skips runs with
existing checkpoints, and writes a study_manifest.json recording the status
of every run.

Usage:
    python scripts/launch_study.py [--dry-run] [--total-timesteps N]
                                   [--days N] [--seeds 0,1,...,9]
                                   [--algorithms sac,ddpg,...]
                                   [--locations niamey,kumasi,...]
                                   [--jobs N]

Examples:
    # Full study (300 runs)
    python scripts/launch_study.py

    # Pilot with 1 seed and 1000 timesteps to verify setup
    python scripts/launch_study.py --seeds 0 --total-timesteps 1000

    # Resume interrupted study (skips completed runs)
    python scripts/launch_study.py

    # Parallel training (4 concurrent runs)
    python scripts/launch_study.py --jobs 4
"""
from __future__ import annotations
import argparse
import concurrent.futures
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Study configuration
# ---------------------------------------------------------------------------

# Use module invocation (python -m scripts.train_sac) so the import path
# works correctly regardless of cwd, matching how the pipeline is run.
ALGORITHMS: dict[str, str] = {
    "sac":  "scripts.train_sac",
    "ddpg": "scripts.train_ddpg",
    "rppo": "scripts.train_rppo",
    "tqc":  "scripts.train_tqc",
    "ppo":  "scripts.train_ppo",
    "a2c":  "scripts.train_a2c",
}

LOCATIONS: list[tuple[float, float, str]] = [
    (13.5116,  2.1254, "Niamey"),
    ( 6.7130, -1.3470, "Kumasi"),
    ( 0.3901,  9.4536, "Libreville"),
    ( 9.0300, 38.7400, "AddisAbaba"),
    (14.7167,-17.4677, "Dakar"),
]

LOCATION_KEYS = {name.lower(): (lat, lon) for lat, lon, name in LOCATIONS}

# Per-location equipment config overrides (Fix 6: uniform params replaced)
LOCATION_CONFIGS: dict[str, str] = {
    "niamey":     "configs/locations/niamey.yaml",
    "kumasi":     "configs/locations/kumasi.yaml",
    "libreville": "configs/locations/libreville.yaml",
    "addisababa": "configs/locations/addis_ababa.yaml",
    "dakar":      "configs/locations/dakar.yaml",
}

# Per-algorithm tuned hyperparameter configs (Fix 7: default SB3 HPs replaced)
ALGO_CONFIGS: dict[str, str] = {
    "sac":  "configs/algo_configs/sac.yaml",
    "ddpg": "configs/algo_configs/ddpg.yaml",
    "rppo": "configs/algo_configs/rppo.yaml",
    "tqc":  "configs/algo_configs/tqc.yaml",
    "ppo":  "configs/algo_configs/ppo.yaml",
    "a2c":  "configs/algo_configs/a2c.yaml",
}

DEFAULT_SEEDS = list(range(10))
DEFAULT_TOTAL_TIMESTEPS = 5_000_000
DEFAULT_DAYS = 365
TRAIN_START = "2019-01-01"
TRAIN_END   = "2023-12-31"


def _make_run_id(algo: str, lat: float, lon: float, days: int, seed: int) -> str:
    """Reproduce the same run_id logic as MetricsLogger.make_run_id."""
    scenario = f"lat{lat:.2f}_lon{lon:.2f}_{days}d"
    scenario = scenario.replace(".", "_").replace("-", "m")
    return f"{algo}_{scenario}_{seed}"


def _model_exists(run_id: str) -> bool:
    return (Path("outputs") / "models" / f"{run_id}.zip").exists()


def _run_training(
    algo: str,
    script: str,
    lat: float,
    lon: float,
    loc_name: str,
    days: int,
    seed: int,
    total_timesteps: int,
    dry_run: bool,
    location_cfg: str | None = None,
    cfg_algo: str | None = None,
    n_envs: int = 1,
) -> str:
    """Launch one training run. Returns 'skipped', 'ok', or 'failed'."""
    run_id = _make_run_id(algo, lat, lon, days, seed)

    if _model_exists(run_id):
        logger.info("SKIP  %s — checkpoint already exists", run_id)
        return "skipped"

    cmd = [
        sys.executable, "-m", script,
        "--lat", str(lat),
        "--lon", str(lon),
        "--days", str(days),
        "--seed", str(seed),
        "--total_timesteps", str(total_timesteps),
        "--start", TRAIN_START,
        "--end",   TRAIN_END,
    ]

    if location_cfg:
        cmd += ["--location_cfg", location_cfg]
    if cfg_algo:
        cmd += ["--cfg-algo", cfg_algo]
    if n_envs > 1:
        cmd += ["--n-envs", str(n_envs)]

    if dry_run:
        logger.info("DRY   %s  cmd: %s", run_id, " ".join(cmd))
        return "dry-run"

    logger.info("START %s", run_id)
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        logger.error("FAIL  %s  (exit code %d)", run_id, result.returncode)
        return "failed"

    logger.info("DONE  %s", run_id)
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch training launcher for the study")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print commands without executing")
    ap.add_argument("--total-timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS,
                    help=f"Training timesteps per run (default: {DEFAULT_TOTAL_TIMESTEPS:,})")
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS,
                    help=f"Episode length in days (default: {DEFAULT_DAYS})")
    ap.add_argument("--seeds", type=str, default=None,
                    help="Comma-separated seed list (default: 0–9)")
    ap.add_argument("--algorithms", type=str, default=None,
                    help="Comma-separated algorithm names (default: all 6)")
    ap.add_argument("--locations", type=str, default=None,
                    help="Comma-separated location names from: "
                         + ", ".join(name.lower() for _, _, name in LOCATIONS))
    ap.add_argument("--manifest", type=str, default="study_manifest.json",
                    help="Path to write/update the study manifest")
    ap.add_argument("--jobs", type=int, default=1,
                    help="Number of training runs to execute in parallel (default: 1 = sequential)")
    ap.add_argument("--n-envs", type=int, default=1,
                    help="Parallel envs per training run via SubprocVecEnv (default: 1). "
                         "Use 2-4 when --jobs is low to increase GPU utilization per run.")
    args = ap.parse_args()

    # Resolve filters
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else DEFAULT_SEEDS

    if args.algorithms:
        requested = [a.strip() for a in args.algorithms.split(",")]
        unknown = [a for a in requested if a not in ALGORITHMS]
        if unknown:
            logger.error("Unknown algorithm(s): %s. Valid: %s", unknown, list(ALGORITHMS))
            sys.exit(1)
        algos = {a: ALGORITHMS[a] for a in requested}
    else:
        algos = ALGORITHMS

    if args.locations:
        requested_locs = [l.strip().lower() for l in args.locations.split(",")]
        unknown_locs = [l for l in requested_locs if l not in LOCATION_KEYS]
        if unknown_locs:
            logger.error("Unknown location(s): %s. Valid: %s",
                         unknown_locs, list(LOCATION_KEYS))
            sys.exit(1)
        locations = [(LOCATION_KEYS[l][0], LOCATION_KEYS[l][1], l)
                     for l in requested_locs]
    else:
        # Use canonical names (lowercase) for config lookup
        locations = [(lat, lon, name.lower()) for lat, lon, name in LOCATIONS]

    total = len(algos) * len(locations) * len(seeds)
    logger.info("Study: %d algos × %d locations × %d seeds = %d runs",
                len(algos), len(locations), len(seeds), total)
    logger.info("Timesteps per run: %d  |  Episode days: %d",
                args.total_timesteps, args.days)
    if args.jobs > 1:
        logger.info("Parallel mode: %d concurrent jobs", args.jobs)
    if args.dry_run:
        logger.info("DRY-RUN mode — no training will be executed")

    # Build list of all run specs
    run_specs = [
        (algo, script, lat, lon, loc_name, args.days, seed, args.total_timesteps,
         args.dry_run, LOCATION_CONFIGS.get(loc_name), ALGO_CONFIGS.get(algo), args.n_envs)
        for algo, script in algos.items()
        for lat, lon, loc_name in locations
        for seed in seeds
    ]

    manifest: list[dict] = []
    n_ok = n_skip = n_fail = n_dry = 0

    def _process_result(status: str, algo: str, lat: float, lon: float,
                        loc_name: str, seed: int) -> None:
        nonlocal n_ok, n_skip, n_fail, n_dry
        run_id = _make_run_id(algo, lat, lon, args.days, seed)
        manifest.append({
            "run_id": run_id,
            "algorithm": algo,
            "location": loc_name,
            "lat": lat,
            "lon": lon,
            "seed": seed,
            "days": args.days,
            "total_timesteps": args.total_timesteps,
            "status": status,
        })
        if status == "ok":
            n_ok += 1
        elif status == "skipped":
            n_skip += 1
        elif status == "failed":
            n_fail += 1
        elif status == "dry-run":
            n_dry += 1

    if args.jobs <= 1:
        # Sequential execution
        for spec in run_specs:
            algo, script, lat, lon, loc_name, days, seed, ts, dry, loc_cfg, alg_cfg, n_env = spec
            status = _run_training(algo, script, lat, lon, loc_name, days, seed, ts, dry,
                                   loc_cfg, alg_cfg, n_env)
            _process_result(status, algo, lat, lon, loc_name, seed)
    else:
        # Parallel execution using ThreadPoolExecutor (subprocesses bypass GIL)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            future_to_spec = {
                ex.submit(_run_training, *spec): spec
                for spec in run_specs
            }
            for fut in concurrent.futures.as_completed(future_to_spec):
                spec = future_to_spec[fut]
                algo, script, lat, lon, loc_name, days, seed, ts, dry, loc_cfg, alg_cfg, n_env = spec
                try:
                    status = fut.result()
                except Exception as e:
                    logger.error("Exception for %s seed=%d: %s", algo, seed, e)
                    status = "failed"
                _process_result(status, algo, lat, lon, loc_name, seed)

    # Write manifest
    manifest_path = Path(args.manifest)
    manifest_out = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_runs": total,
        "completed": n_ok,
        "skipped": n_skip,
        "failed": n_fail,
        "dry_run": n_dry,
        "runs": manifest,
    }
    manifest_path.write_text(json.dumps(manifest_out, indent=2))
    logger.info("Manifest written to %s", manifest_path)
    logger.info("Summary: ok=%d  skipped=%d  failed=%d  dry-run=%d",
                n_ok, n_skip, n_fail, n_dry)

    if n_fail > 0:
        logger.error("%d run(s) failed. Check logs above.", n_fail)
        sys.exit(1)


if __name__ == "__main__":
    main()
