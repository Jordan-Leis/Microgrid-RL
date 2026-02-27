import argparse
import functools
import os
import yaml
from stable_baselines3 import A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from scripts.metrics_logger import MetricsLogger, make_run_id
from scripts.callbacks import StructuredMetricsCallback


def _make_single_env(cfg_path, lat, lon, days, start, end, seed, location_cfg, env_idx):
    """Module-level factory for SubprocVecEnv picklability. Each worker gets seed offset."""
    from scripts.train_common import build_env
    env = build_env(cfg_path, lat, lon, days, start=start, end=end,
                    seed=seed + env_idx, location_cfg_path=location_cfg)
    return Monitor(env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lat', type=float, required=True)
    ap.add_argument('--lon', type=float, required=True)
    ap.add_argument('--days', type=int, default=180)
    ap.add_argument('--cfg', type=str, default='configs/default.yaml')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--total_timesteps', type=int, default=500_000)
    ap.add_argument('--start', type=str, default='2019-01-01', help='Training data start date')
    ap.add_argument('--end', type=str, default='2023-12-31', help='Training data end date')
    ap.add_argument('--scenario', type=str, default=None, help='Scenario name (default: auto-generated)')
    ap.add_argument('--log_freq', type=int, default=1000, help='Log metrics every N timesteps')
    ap.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    ap.add_argument('--wandb-project', type=str, default='microgrid-rl', help='W&B project name')
    ap.add_argument('--wandb-entity', type=str, default=None, help='W&B entity (username/team)')
    ap.add_argument('--location_cfg', type=str, default=None, help='Location-specific config override YAML')
    ap.add_argument('--cfg-algo', type=str, default=None, help='Algorithm hyperparameter config YAML')
    ap.add_argument('--n-envs', type=int, default=1, help='Parallel envs: >1 uses SubprocVecEnv for faster GPU feeding')
    args = ap.parse_args()
    from scripts.train_common import load_effective_config, persist_effective_config

    # Load config for metrics
    cfg = load_effective_config(args.cfg, location_cfg_path=args.location_cfg)
    
    # Create scenario name if not provided
    scenario = args.scenario or f"lat{args.lat:.2f}_lon{args.lon:.2f}_{args.days}d"
    scenario = scenario.replace('.', '_').replace('-', 'm')  # sanitize filename
    
    # Create run ID and metrics logger
    run_id = make_run_id('a2c', scenario, args.seed)

    metrics_logger = MetricsLogger(
        run_id=run_id,
        algorithm='a2c',
        scenario=scenario,
        seed=args.seed,
        config_path=args.cfg
    )
    persist_effective_config(metrics_logger.run_dir, cfg)

    env_fns = [functools.partial(_make_single_env, args.cfg, args.lat, args.lon, args.days,
                                  args.start, args.end, args.seed, args.location_cfg, i)
               for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns, start_method='fork') if args.n_envs > 1 else DummyVecEnv(env_fns)
    hp = yaml.safe_load(open(args.cfg_algo)) if args.cfg_algo and os.path.exists(args.cfg_algo) else {}
    model = A2C('MlpPolicy', env, verbose=1, seed=args.seed, device='auto', **hp)
    
    # Create callback with environment parameters from config
    callback = StructuredMetricsCallback(
        metrics_logger=metrics_logger,
        log_freq=args.log_freq,
        diesel_cost_per_liter=cfg['diesel']['fuel_cost_per_liter'],
        co2_kg_per_liter=cfg['diesel']['co2_kg_per_liter'],
        step_hours=cfg['time']['step_hours'],
        battery_capacity_kwh=cfg['battery']['capacity_kwh'],
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_tags=['a2c', scenario],
        verbose=1
    )
    
    # Train with structured logging
    os.makedirs('outputs/models', exist_ok=True)
    model_path = f'outputs/models/{run_id}.zip'
    
    model.learn(total_timesteps=args.total_timesteps, callback=callback)
    model.save(model_path)
    
    # Save summary
    metrics_logger.save_summary({'model_path': model_path})
    
    print(f'Model saved to {model_path}')
    print(f'Metrics logged to {metrics_logger.run_dir}')

if __name__ == '__main__':
    main()
