"""
run_eval: Evaluates trained model checkpoints deterministically.
Writes per-episode logs and run metadata to results/raw/{run_id}/.

Usage:
    python -m scripts.eval.run_eval --algorithms sac,ddpg,rppo,tqc --seeds 42 --eval-episodes 50
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import SAC, A2C, DDPG, PPO
from stable_baselines3.common.base_class import BaseAlgorithm

try:
    from sb3_contrib import RecurrentPPO, TQC
    SB3_CONTRIB_AVAILABLE = True
except ImportError:
    RecurrentPPO = None
    TQC = None
    SB3_CONTRIB_AVAILABLE = False

from scripts.train_common import build_env
from scripts.eval.algo_registry import ALGO_REGISTRY, parse_scenario
from scripts.eval.collect_runs import collect_runs

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Canonical diesel field name normalisation (Constitution Principle II)
DIESEL_ALIASES = {
    "litres_used": "diesel_liters",
    "liters_used": "diesel_liters",
}


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        logger.warning("Could not read git commit — recording 'unknown'")
        return "unknown"


def _hash_file(path: Path) -> str:
    sha = hashlib.sha256()
    sha.update(path.read_bytes())
    return sha.hexdigest()


def _load_model(algo: str, model_path: Path, env) -> tuple[BaseAlgorithm, bool]:
    """Load SB3 model and return (model, is_recurrent)."""
    if algo == "sac":
        return SAC.load(str(model_path), env=env), False
    elif algo == "a2c":
        return A2C.load(str(model_path), env=env), False
    elif algo == "ddpg":
        return DDPG.load(str(model_path), env=env), False
    elif algo == "ppo":
        return PPO.load(str(model_path), env=env), False
    elif algo == "rppo":
        if not SB3_CONTRIB_AVAILABLE:
            raise ImportError("sb3-contrib required for rppo")
        return RecurrentPPO.load(str(model_path), env=env), True
    elif algo == "tqc":
        if not SB3_CONTRIB_AVAILABLE:
            raise ImportError("sb3-contrib required for tqc")
        return TQC.load(str(model_path), env=env), False
    else:
        raise ValueError(f"Unsupported algorithm: {algo}")


def evaluate_run(
    run_id: str,
    models_root: Path,
    models_dir: Path,
    out_dir: Path,
    eval_episodes: int,
    deterministic: bool,
    overwrite: bool,
) -> bool:
    """Evaluate one run. Returns True on success, False on skip/failure."""
    run_out = out_dir / run_id
    if run_out.exists() and not overwrite:
        logger.info("Skipping %s — output already exists (use --overwrite to re-run)", run_id)
        return True

    # Parse run_id
    import re
    m = re.match(r"^([a-z0-9]+)_(.+)_(\d+)$", run_id)
    if not m:
        logger.error("Cannot parse run_id '%s'", run_id)
        return False
    algo, scenario, seed_str = m.groups()
    seed = int(seed_str)

    config_path = models_root / run_id / "config.yaml"
    summary_path = models_root / run_id / "summary.json"
    model_path = models_dir / f"{run_id}.zip"

    if not model_path.exists():
        logger.warning("Skipping %s — checkpoint missing at %s", run_id, model_path)
        return False
    if not config_path.exists():
        logger.warning("Skipping %s — config.yaml missing", run_id)
        return False

    # Parse scenario coords
    try:
        coords = parse_scenario(scenario)
    except ValueError:
        # Fall back to reading config.yaml
        import yaml
        cfg = yaml.safe_load(config_path.read_text())
        loc = cfg.get("location", {})
        coords = {
            "lat": loc.get("lat", 0.0),
            "lon": loc.get("lon", 0.0),
            "days": cfg.get("time", {}).get("episode_days", 30),
        }

    lat, lon, days = coords["lat"], coords["lon"], coords["days"]

    # Read checkpoint_step from summary.json
    checkpoint_step = 0
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
            checkpoint_step = summary.get("total_timesteps", 0)
        except Exception:
            pass

    # Config hash
    config_hash = _hash_file(config_path)
    git_commit = _get_git_commit()
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Build env and load model — use held-out 2024 data for evaluation
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        env = build_env(str(config_path), lat, lon, days,
                        start='2024-01-01', end='2024-12-31')
        model, is_recurrent = _load_model(algo, model_path, env)
    except Exception as e:
        logger.error("Failed to load model for %s: %s", run_id, e)
        return False

    # Registry labels
    reg = ALGO_REGISTRY.get(algo, {"on_policy": None, "policy_arch": "FNN"})

    # Compute evenly-spaced start offsets across the full eval dataset so each episode
    # covers a different season of the held-out year → reward_std becomes non-zero.
    _inner_env = env.unwrapped if hasattr(env, 'unwrapped') else env
    _n_rows = len(_inner_env.df)
    _ep_steps = getattr(_inner_env, '_episode_steps', _n_rows)
    _max_start = max(0, _n_rows - _ep_steps)
    if eval_episodes > 1:
        _offsets = [int(i * _max_start / (eval_episodes - 1)) for i in range(eval_episodes)]
    else:
        _offsets = [0]

    # Run episodes
    rows = []
    for ep in range(eval_episodes):
        obs, _info = env.reset(seed=seed + ep, options={'start_offset': _offsets[ep]})
        done = False
        state = None
        episode_start = True

        ep_return = 0.0
        ep_unmet = 0.0
        ep_litres = 0.0
        ep_battery_cycles = 0.0
        ep_len = 0

        # Diesel toggle tracking
        diesel_prev = False
        toggle_count = 0
        starts_count = 0

        while not done:
            if is_recurrent:
                action, state = model.predict(
                    obs, state=state, episode_start=episode_start,
                    deterministic=deterministic
                )
                episode_start = False
            else:
                action, _ = model.predict(obs, deterministic=deterministic)

            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)

            ep_return += float(reward)
            ep_len += 1

            # Normalize field names at ingest
            for alias, canonical in DIESEL_ALIASES.items():
                if alias in info and canonical not in info:
                    info[canonical] = info[alias]

            ep_unmet += info.get("unmet_kwh", 0.0)
            ep_litres += info.get("diesel_liters", info.get("litres_used", info.get("liters_used", 0.0)))

            # Battery cycles (accumulate throughput, compute EFC at episode end)
            ep_battery_cycles_step = info.get("e_batt", 0.0)
            if ep_battery_cycles_step > 0:
                ep_battery_cycles += ep_battery_cycles_step

            # Diesel toggle
            diesel_now = bool(info.get("diesel_on", False))
            if diesel_now != diesel_prev:
                toggle_count += 1
                if diesel_now:
                    starts_count += 1
            diesel_prev = diesel_now

        # Compute battery EFC if not provided directly
        battery_cycles_val = info.get("battery_cycles", None)
        if battery_cycles_val is None:
            # Fallback: use accumulated e_batt / (2 * capacity) if available
            battery_cycles_val = float(ep_battery_cycles)

        rows.append({
            "run_id": run_id,
            "episode": ep,
            "return": ep_return,
            "unmet_kwh": ep_unmet,
            "diesel_liters": ep_litres,
            "battery_cycles": float(battery_cycles_val),
            "episode_length": ep_len,
            "diesel_toggle_count": toggle_count if toggle_count > 0 else None,
            "diesel_starts_count": starts_count if starts_count > 0 else None,
        })

    env.close()

    # Write outputs
    run_out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(run_out / "eval_episodes.csv", index=False)

    meta = {
        "run_id": run_id,
        "algorithm": algo,
        "on_policy": reg["on_policy"],
        "policy_arch": reg["policy_arch"],
        "scenario": scenario,
        "lat": lat,
        "lon": lon,
        "days": days,
        "seed": seed,
        "eval_episodes": eval_episodes,
        "checkpoint_step": checkpoint_step,
        "config_path": str(config_path.resolve()),
        "config_hash": config_hash,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
        "model_path": str(model_path.resolve()),
        "env_version": "unknown",
    }
    (run_out / "eval_meta.json").write_text(json.dumps(meta, indent=2))

    logger.info("Evaluated %s — %d episodes written to %s", run_id, eval_episodes, run_out)
    return True


def main() -> None:
    p = argparse.ArgumentParser(
        description="Evaluate trained model checkpoints deterministically"
    )
    p.add_argument("--models-root", default="outputs/metrics", help="Root dir with {run_id}/ subdirs")
    p.add_argument("--algorithms", default=None, help="Comma-separated algorithm names")
    p.add_argument("--seeds", default=None, help="Comma-separated seed ints")
    p.add_argument("--eval-episodes", type=int, default=6)
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--out-dir", default="results/raw")
    p.add_argument("--run-manifest", default=None, help="JSON file listing run_ids to evaluate")
    p.add_argument("--overwrite", action="store_true", default=False)
    p.add_argument("--jobs", type=int, default=1,
                   help="Number of runs to evaluate in parallel (default: 1 = sequential)")
    args = p.parse_args()

    models_root = Path(args.models_root)
    out_dir = Path(args.out_dir)
    repo_root = Path(".").resolve()
    models_dir = repo_root / "outputs" / "models"

    # Parse filters
    algorithms = [a.strip() for a in args.algorithms.split(",")] if args.algorithms else None
    seeds = [int(s.strip()) for s in args.seeds.split(",")] if args.seeds else None

    # Determine run_ids
    if args.run_manifest:
        manifest = json.loads(Path(args.run_manifest).read_text())
        run_ids = manifest if isinstance(manifest, list) else manifest.get("run_ids", [])
    else:
        run_ids = collect_runs(models_root, algorithms=algorithms, seeds=seeds)

    if not run_ids:
        logger.error("No run_ids found. Check --models-root and checkpoint availability.")
        sys.exit(2)

    n_ok = n_skip = n_fail = 0
    eval_args = (models_root, models_dir, out_dir, args.eval_episodes, args.deterministic, args.overwrite)

    if args.jobs <= 1:
        for run_id in run_ids:
            ok = evaluate_run(run_id, *eval_args)
            if ok:
                n_ok += 1
            else:
                n_fail += 1
    else:
        logger.info("Parallel eval: %d jobs", args.jobs)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = {ex.submit(evaluate_run, rid, *eval_args): rid for rid in run_ids}
            for fut in concurrent.futures.as_completed(futures):
                rid = futures[fut]
                try:
                    ok = fut.result()
                    if ok:
                        n_ok += 1
                    else:
                        n_fail += 1
                except Exception as e:
                    logger.error("Exception evaluating %s: %s", rid, e)
                    n_fail += 1

    logger.info("Done. Evaluated=%d  Skipped=%d  Failed=%d", n_ok, n_skip, n_fail)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
