"""
DDPG (Deep Deterministic Policy Gradient) training script for Microgrid RL.

DDPG is an off-policy actor-critic algorithm for continuous action spaces.
It uses a deterministic policy and adds exploration noise during training.
"""
import argparse, functools, os, yaml
from stable_baselines3 import DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
import numpy as np
from scripts.metrics_logger import MetricsLogger, make_run_id
from scripts.callbacks import StructuredMetricsCallback


def _make_single_env(cfg_path, lat, lon, days, start, end, seed, location_cfg, env_idx):
    """Module-level factory for SubprocVecEnv picklability. Each worker gets seed offset."""
    from scripts.train_common import build_env
    env = build_env(cfg_path, lat, lon, days, start=start, end=end,
                    seed=seed + env_idx, location_cfg_path=location_cfg)
    return Monitor(env)

def main():
    ap = argparse.ArgumentParser(description="Train DDPG agent for microgrid control")
    ap.add_argument('--lat', type=float, required=True, help='Latitude for solar data')
    ap.add_argument('--lon', type=float, required=True, help='Longitude for solar data')
    ap.add_argument('--days', type=int, default=180, help='Number of days to simulate')
    ap.add_argument('--cfg', type=str, default='configs/default.yaml', help='Path to config file')
    ap.add_argument('--seed', type=int, default=0, help='Random seed')
    ap.add_argument('--total_timesteps', type=int, default=200_000, help='Total training timesteps')
    ap.add_argument('--start', type=str, default='2019-01-01', help='Training data start date')
    ap.add_argument('--end', type=str, default='2023-12-31', help='Training data end date')
    ap.add_argument('--scenario', type=str, default=None, help='Scenario name (default: auto-generated)')
    ap.add_argument('--log_freq', type=int, default=1000, help='Log metrics every N timesteps')
    ap.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    ap.add_argument('--wandb-project', type=str, default='microgrid-rl', help='W&B project name')
    ap.add_argument('--wandb-entity', type=str, default=None, help='W&B entity (username/team)')
    # DDPG-specific arguments
    ap.add_argument('--noise_type', type=str, default='normal', choices=['normal', 'ou'],
                    help='Action noise type: normal (Gaussian) or ou (Ornstein-Uhlenbeck)')
    ap.add_argument('--noise_std', type=float, default=0.1, help='Action noise standard deviation')
    ap.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    ap.add_argument('--buffer_size', type=int, default=1_000_000, help='Replay buffer size')
    ap.add_argument('--batch_size', type=int, default=256, help='Batch size for training')
    ap.add_argument('--tau', type=float, default=0.005, help='Soft update coefficient for target networks')
    ap.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    ap.add_argument('--location_cfg', type=str, default=None, help='Location-specific config override YAML')
    ap.add_argument('--cfg-algo', type=str, default=None, help='Algorithm hyperparameter config YAML')
    ap.add_argument('--n-envs', type=int, default=1, help='Parallel envs: >1 uses SubprocVecEnv for faster GPU feeding')
    args = ap.parse_args()
    from scripts.train_common import load_effective_config, persist_effective_config

    # Load algo HP config — extract noise params, pass remainder as **hp to DDPG constructor
    hp: dict = {}
    if args.cfg_algo and os.path.exists(args.cfg_algo):
        hp = yaml.safe_load(open(args.cfg_algo)) or {}
        # Noise params must be resolved before model construction; apply to args and strip from hp
        if 'noise_type' in hp:
            args.noise_type = hp.pop('noise_type')
        if 'noise_std' in hp:
            args.noise_std = hp.pop('noise_std')
        # Other CLI-mapped params: keep in hp dict so **hp goes to DDPG constructor directly

    # Load config for metrics
    cfg = load_effective_config(args.cfg, location_cfg_path=args.location_cfg)
    
    # Create scenario name if not provided
    scenario = args.scenario or f"lat{args.lat:.2f}_lon{args.lon:.2f}_{args.days}d"
    scenario = scenario.replace('.', '_').replace('-', 'm')  # sanitize filename
    
    # Create run ID and metrics logger
    run_id = make_run_id('ddpg', scenario, args.seed)
    metrics_logger = MetricsLogger(
        run_id=run_id,
        algorithm='ddpg',
        scenario=scenario,
        seed=args.seed,
        config_path=args.cfg
    )
    persist_effective_config(metrics_logger.run_dir, cfg)

    env_fns = [functools.partial(_make_single_env, args.cfg, args.lat, args.lon, args.days,
                                  args.start, args.end, args.seed, args.location_cfg, i)
               for i in range(args.n_envs)]
    env = SubprocVecEnv(env_fns, start_method='fork') if args.n_envs > 1 else DummyVecEnv(env_fns)

    # Get action space dimensions for noise
    n_actions = env.action_space.shape[-1]
    
    # Create action noise (DDPG uses deterministic policy, noise is added for exploration)
    if args.noise_type == 'ou':
        # Ornstein-Uhlenbeck noise - temporally correlated, good for physical control
        action_noise = OrnsteinUhlenbeckActionNoise(
            mean=np.zeros(n_actions),
            sigma=args.noise_std * np.ones(n_actions)
        )
    else:
        # Normal (Gaussian) noise - simpler, often works well
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=args.noise_std * np.ones(n_actions)
        )
    
    # Build final DDPG kwargs: CLI args as defaults, YAML overrides (YAML wins on conflict)
    ddpg_kwargs: dict = {
        'learning_rate': args.learning_rate,
        'buffer_size':   args.buffer_size,
        'batch_size':    args.batch_size,
        'tau':           args.tau,
        'gamma':         args.gamma,
    }
    ddpg_kwargs.update(hp)  # YAML values take precedence

    model = DDPG(
        'MlpPolicy',
        env,
        action_noise=action_noise,
        verbose=1,
        seed=args.seed,
        device='auto',
        **ddpg_kwargs,
    )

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
        wandb_tags=['ddpg', scenario],
        verbose=1
    )
    
    # Train with structured logging
    os.makedirs('outputs/models', exist_ok=True)
    model_path = f'outputs/models/{run_id}.zip'
    
    print(f"Training DDPG agent with {args.noise_type} noise (std={args.noise_std})")
    print(f"Learning rate: {args.learning_rate}, Buffer size: {args.buffer_size}")
    print(f"Batch size: {args.batch_size}, Tau: {args.tau}, Gamma: {args.gamma}")
    
    model.learn(total_timesteps=args.total_timesteps, callback=callback)
    model.save(model_path)
    
    # Save summary
    metrics_logger.save_summary({
        'model_path': model_path,
        'noise_type': args.noise_type,
        'noise_std': args.noise_std,
        'learning_rate': args.learning_rate,
        'buffer_size': args.buffer_size,
        'batch_size': args.batch_size,
        'tau': args.tau,
        'gamma': args.gamma
    })
    
    print(f'Model saved to {model_path}')
    print(f'Metrics logged to {metrics_logger.run_dir}')

if __name__ == '__main__':
    main()
