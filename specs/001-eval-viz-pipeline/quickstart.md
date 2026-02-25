# Quickstart: Research-Grade Evaluation & Visualization Pipeline

**Branch**: `001-eval-viz-pipeline`
**Feature**: End-to-end evaluation, aggregation, and plotting for Microgrid-RL

---

## Prerequisites

Ensure you are on Python 3.11 with a virtual environment activated:

```bash
source .venv/bin/activate   # or: .venv\Scripts\activate on Windows
pip install -r requirements.txt   # installs scipy, pyarrow (new), and all existing deps
```

Trained model checkpoints and metrics must exist under `outputs/metrics/`:

```bash
ls outputs/metrics/
# Expected:
# ddpg_latm1_29_lon36_82_30d_42/
# rppo_latm1_29_lon36_82_30d_42/
# sac_latm1_29_lon36_82_30d_42/
# tqc_latm1_29_lon36_82_30d_42/
```

---

## Full pipeline (one command)

```bash
python -m scripts.run_all
# or equivalently:
make all_figures
```

Expected runtime: < 5 minutes for 4 algorithms × 1 seed × 50 eval episodes.

---

## Step-by-step (if you want to run stages individually)

### 1. Evaluate models

```bash
python -m scripts.eval.run_eval \
  --algorithms ddpg,rppo,sac,tqc \
  --seeds 42 \
  --eval-episodes 50 \
  --deterministic
```

Outputs:
```
results/raw/ddpg_latm1_29_lon36_82_30d_42/eval_episodes.csv
results/raw/ddpg_latm1_29_lon36_82_30d_42/eval_meta.json
results/raw/rppo_latm1_29_lon36_82_30d_42/...
results/raw/sac_latm1_29_lon36_82_30d_42/...
results/raw/tqc_latm1_29_lon36_82_30d_42/...
```

### 2. Build canonical tidy dataset

```bash
python -m scripts.eval.build_tidy
```

Output:
```
results/tidy/master.parquet
results/tidy/master.csv
```

### 3. Validate

```bash
python -m scripts.validate.run_all
# Exit 0 = clean. Exit 1 = validation failure with offending run_id logged.
```

### 4. Generate MVP figures

```bash
python -m scripts.plot.make_all \
  --tidy results/tidy/master.parquet \
  --figures metric_comparison,learning_curves,seed_variability,pareto
```

Outputs:
```
reports/figures/metric_comparison.png
reports/figures/metric_comparison.pdf
reports/figures/learning_curves.png
reports/figures/learning_curves.pdf
reports/figures/seed_variability.png
reports/figures/seed_variability.pdf
reports/figures/pareto.png
reports/figures/pareto.pdf
```

### 5. Generate all 10 figures (extended phase)

```bash
python -m scripts.plot.make_all --tidy results/tidy/master.parquet
```

### 6. Compute statistics tables

```bash
python -m scripts.stats.export_tables \
  --tidy results/tidy/master.parquet \
  --out-dir reports/tables
```

With pairwise significance (opt-in):

```bash
python -m scripts.run_all --significance
```

---

## Re-running is safe

Re-running the pipeline on identical inputs produces byte-identical tidy tables
and visually equivalent figures (same axis ranges, same plotted values).
Use `--overwrite` to explicitly overwrite existing outputs.

```bash
# Re-plot from existing tidy dataset without re-evaluating:
python -m scripts.run_all --skip-eval --skip-tidy
```

---

## Validation failure example

To confirm the validation system works:

```bash
# Inject a NaN into a copy of the tidy dataset:
python -c "
import pandas as pd
df = pd.read_csv('results/tidy/master.csv')
df.loc[0, 'reward_mean'] = float('nan')
df.to_csv('results/tidy/master_test_corrupt.csv', index=False)
"

python -m scripts.validate.run_all --tidy results/tidy/master_test_corrupt.csv
# Expected: exit 1, logs the offending run_id
```

---

## Expected final output tree

```
results/
├── raw/
│   └── {run_id}/
│       ├── eval_episodes.csv
│       └── eval_meta.json
└── tidy/
    ├── master.parquet
    └── master.csv

reports/
├── figures/
│   ├── metric_comparison.{png,pdf}
│   ├── radar.{png,pdf}                    (extended phase)
│   ├── learning_curves.{png,pdf}
│   ├── scenario_sensitivity.{png,pdf}     (extended phase)
│   ├── time_series.{png,pdf}              (extended phase)
│   ├── diesel_stability.{png,pdf}         (extended phase)
│   ├── structural_grouped.{png,pdf}       (extended phase)
│   ├── seed_variability.{png,pdf}
│   ├── pareto.{png,pdf}
│   └── cross_climate.{png,pdf}            (extended phase)
└── tables/
    ├── reward_stats.csv
    ├── unmet_kwh_stats.csv
    ├── diesel_liters_stats.csv
    └── battery_cycles_stats.csv
```

---

## Compute expectations

| Stage | Typical time |
|-------|-------------|
| Evaluate 4 algos × 1 seed × 50 episodes | ~2–3 min |
| Build tidy dataset | < 5 sec |
| Validation | < 5 sec |
| 4 MVP figures | < 30 sec |
| All 10 figures | < 2 min |
| Stats tables | < 10 sec |
| **Total** | **< 6 min** |
