# Microgrid-RL

Benchmarking reinforcement learning algorithms for autonomous energy management in off-grid solar + battery + diesel microgrids across sub-Saharan Africa. Using real climate data from NASA POWER, we train and evaluate six RL frameworks to find which policies best minimize diesel consumption and blackouts while maximizing renewable utilization under realistic African conditions.

---

## What This Project Does

Many rural communities in sub-Saharan Africa rely on isolated microgrids — small solar + battery + diesel hybrid power systems not connected to a national grid. Operating these systems well requires deciding every 30 minutes: how much to charge or discharge the battery, and whether (and how hard) to run the diesel generator. Bad decisions waste fuel, cause blackouts, or wear out batteries early.

This project replaces hand-crafted rule-based controllers with reinforcement learning agents trained on five years of real hourly irradiance and temperature data from NASA POWER. We run a **300-run comparative study** (6 algorithms × 5 locations × 10 random seeds) to determine which RL framework performs best across a range of African climates — from the arid Sahel to equatorial West Africa to the Ethiopian highlands.

---

## Study Locations

Five sites spanning the climatic diversity of sub-Saharan Africa:

| City | Country | Latitude | Longitude | Climate |
|------|---------|----------|-----------|---------|
| Niamey | Niger | 13.5116 | 2.1254 | Semi-arid Sahel |
| Kumasi | Ghana | 6.7130 | -1.3470 | Tropical rainforest |
| Libreville | Gabon | 0.3901 | 9.4536 | Equatorial humid |
| Addis Ababa | Ethiopia | 9.0300 | 38.7400 | Highland tropical |
| Dakar | Senegal | 14.7167 | -17.4677 | Sahel / Atlantic coast |

---

## Algorithms Compared

| Algorithm | Library | Notes |
|-----------|---------|-------|
| SAC | stable-baselines3 | Soft Actor-Critic (off-policy, entropy-regularized) |
| DDPG | stable-baselines3 | Deep Deterministic Policy Gradient (off-policy) |
| PPO | stable-baselines3 | Proximal Policy Optimization (on-policy) |
| A2C | stable-baselines3 | Advantage Actor-Critic (on-policy) |
| RPPO | sb3-contrib | Recurrent PPO with LSTM memory |
| TQC | sb3-contrib | Truncated Quantile Critics (distributional off-policy) |

---

## Study Specifications

### Data Source
- **Provider**: NASA POWER (Prediction of Worldwide Energy Resources)
- **Variables**: `ALLSKY_SFC_SW_DWN` (global horizontal irradiance), `T2M` (2m temperature)
- **Resolution**: Hourly from NASA, resampled to **30-minute intervals** via linear interpolation
- **Training window**: 2019-01-01 to 2023-12-31 (5-year window)
- **Evaluation window**: 2024-01-01 to 2024-12-31 (held-out year, zero data leakage)

### Simulation Parameters
- **Timestep**: 30 minutes (`step_hours: 0.5`)
- **Episode length**: 365 days = 17,520 steps per year
- **Training timesteps per run**: 5,000,000
- **Seeds**: 0–9 (10 seeds per algo/location pair)
- **Total runs**: 300 (6 algos × 5 locations × 10 seeds)

### Microgrid Hardware (default.yaml)

**Solar**
- Panel area: 50 m²
- Efficiency: 18%
- Temperature coefficient: -0.35% per °C
- Soiling derate: 5%

**Battery**
- Capacity: 80 kWh
- Max charge/discharge: 20 kW
- Round-trip efficiency: 92%
- SOC operating band: 15% – 95%
- Initial SOC: 50%

**Diesel Generator**
- Rated power: 30 kW
- Fuel efficiency: 3.5 kWh/liter
- Fuel cost: $1.50/liter
- CO₂ emission factor: 2.68 kg/liter
- Startup penalty: 0.5 liters per start
- Minimum on-time: 2 hours; minimum off-time: 1 hour
- Specific fuel consumption curve: 0.33 L/kWh at 30% load → 0.26 L/kWh at 100% load

**Load Profile**
- Base consumption: 1.6 kWh/hour
- Evening peak multiplier (18:00–22:00): 2.0×
- Weekend multiplier: 1.15×
- Noise: ±20% Gaussian

**Reward Shaping**
- Blackout penalty: $10/kWh unserved
- Diesel cost weight: 1.0
- Battery cycle wear weight: 0.05
- Curtailment weight: 0.2
- SOC in-band bonus: 0.02
- Generator start penalty: $5/start
- Generator operation penalty: $0.10/hour

---

## Features Implemented

### Core Environment
- **`envs/microgrid_env.py`** — Gymnasium-compatible `MicrogridEnv` with continuous 2D action space (battery dispatch + diesel throttle), 6-dimensional observation (SOC, fuel, GHI, temperature, hour, load), diesel startup penalties, minimum on/off time constraints, battery rainflow cycle counting, and auto-refuel logic.

### Training Scripts (all accept `--lat`, `--lon`, `--days`, `--seed`, `--start`, `--end`, `--total_timesteps`)
- `scripts/train_sac.py` — SAC
- `scripts/train_ddpg.py` — DDPG
- `scripts/train_ppo.py` — PPO
- `scripts/train_a2c.py` — A2C
- `scripts/train_rppo.py` — Recurrent PPO
- `scripts/train_tqc.py` — TQC

### Evaluation & Visualization Pipeline (Feature 001)
- **`scripts/eval/algo_registry.py`** — Algorithm registry, scenario parsing, climate inference
- **`scripts/eval/collect_runs.py`** — Discovers completed run IDs under `outputs/metrics/`
- **`scripts/eval/run_eval.py`** — Rolls out trained checkpoints on the held-out 2024 evaluation year, writes per-episode metrics to `results/raw/{run_id}/`
- **`scripts/eval/build_tidy.py`** — Aggregates all raw results into `results/tidy/master.parquet` (+ CSV)
- **`scripts/validate/run_all.py`** — Runs 4 data-quality validation checks; exits non-zero on hard failures
- **`scripts/stats/ci.py`** — Bootstrap and standard-error confidence interval utilities
- **`scripts/stats/export_tables.py`** — Exports per-metric statistics tables to `reports/tables/`
- **`scripts/plot/make_all.py`** — Generates all 10 figure types (see below)
- **`scripts/run_all.py`** — Full pipeline orchestrator: eval → tidy → validate → stats → figures

### Figures Generated
| Figure ID | Type | Description |
|-----------|------|-------------|
| `metric_comparison` | MVP | Bar chart comparing algorithms across all metrics |
| `learning_curves` | MVP | Training reward curves with smoothing |
| `seed_variability` | MVP | Variance across seeds per algo/location |
| `pareto` | MVP | Diesel cost vs. blackout Pareto frontier |
| `radar` | Extended | Multi-metric radar chart per algorithm |
| `scenario_sensitivity` | Extended | Performance across locations (skips gracefully with 1 location) |
| `cross_climate` | Extended | Cross-climate generalization heatmap |
| `structural_grouped` | Extended | Grouped bar chart by climate type |
| `time_series` | Extended | Episode time-series rollout (requires `--rollout-logs`) |
| `diesel_stability` | Extended | Diesel dispatch stability analysis (requires `--rollout-logs`) |

### Study Infrastructure
- **`scripts/launch_study.py`** — Batch training launcher; iterates all 300 runs, skips completed checkpoints, writes `study_manifest.json`
- **`scripts/prefetch_locations.py`** — Pre-warms the NASA POWER cache for all 5 study locations before training
- **`Makefile`** — Convenience targets: `all_figures`, `plots`, `validate`, `tidy`

---

## Project Setup

### Requirements
- Python 3.11.8
- Dependencies listed in `requirements.txt`

### First-Time Setup

```bash
# 1. Clone and create virtual environment
git clone <repo-url>
cd Microgrid-RL
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Pre-warm the NASA POWER data cache for all 5 study locations
#    (downloads ~5 years of hourly data per location — do this before training)
python scripts/prefetch_locations.py
```

### Run a Quick Pilot (1 seed, short training)

```bash
python scripts/launch_study.py --seeds 0 --total-timesteps 1000 --dry-run
# Remove --dry-run to actually train
python scripts/launch_study.py --seeds 0 --total-timesteps 1000
```

### Run the Full 300-Run Study

```bash
# Launch all 300 runs (6 algos × 5 locations × 10 seeds)
# Skips runs that already have saved checkpoints — safe to re-run after interruption
python scripts/launch_study.py
```

### Run Evaluation and Generate Figures

```bash
# Evaluate trained checkpoints + build tidy dataset + validate + stats + all figures
python -m scripts.run_all --algorithms sac,ddpg,rppo,tqc,ppo,a2c --seeds 0,1,2,3,4,5,6,7,8,9 --eval-episodes 50

# Or just regenerate figures from an existing tidy dataset
make all_figures
```

### Train a Single Location Manually

```bash
# Example: SAC at Niamey, Niger
python -m scripts.train_sac \
  --lat 13.5116 --lon 2.1254 \
  --days 365 --seed 0 \
  --total_timesteps 5000000 \
  --start 2019-01-01 --end 2023-12-31
```

---

## Output Structure

```
outputs/
  models/          # Saved model checkpoints ({algo}_{scenario}_{seed}.zip)
  metrics/         # Per-episode training metrics

results/
  raw/             # Per-run evaluation rollouts
  tidy/
    master.parquet # Aggregated tidy dataset (primary analysis input)
    master.csv

reports/
  figures/         # {figure_id}.png and .pdf
  tables/          # {metric}_stats.csv
  run_report.md    # Summary report from last pipeline run

study_manifest.json  # Status of all 300 training runs
```

---

## Contributors

- Yalda Nikookar
- Julian Bauer-Kong
- Cilo Zhou
- Taha Subzwari
- Siri Sujay
- Jennifer Yu
