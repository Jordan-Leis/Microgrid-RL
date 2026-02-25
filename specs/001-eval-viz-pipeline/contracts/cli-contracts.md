# CLI Contracts: 001-eval-viz-pipeline

**Date**: 2026-02-25
**Branch**: `001-eval-viz-pipeline`

All CLIs follow Python module invocation: `python -m <module>`.
Exit codes: `0` success, `1` validation/input failure, `2` missing input, `3` output error.

---

## python -m scripts.eval.run_eval

Evaluates trained model checkpoints deterministically and writes per-episode logs.

### Arguments

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--models-root` | PATH | `outputs/metrics` | Root dir containing `{run_id}/` subdirs |
| `--algorithms` | LIST | all found | Comma-separated: `a2c,sac,ddpg,ppo,rppo,tqc` |
| `--seeds` | LIST | all found | Comma-separated seed ints, e.g., `42,123` |
| `--eval-episodes` | INT | `50` | Number of episodes per run |
| `--deterministic` | FLAG | `True` | Use deterministic policy actions |
| `--out-dir` | PATH | `results/raw` | Output root for raw eval logs |
| `--run-manifest` | PATH | — | JSON file listing specific `run_id`s to evaluate |
| `--overwrite` | FLAG | `False` | Re-evaluate runs that already have output |

### Behavior

1. Discovers all run directories under `--models-root` matching `{algo}_{scenario}_{seed}`.
2. Filters to `--algorithms` and `--seeds` if specified.
3. For each run:
   - Loads `.zip` checkpoint from `outputs/models/{run_id}.zip`.
   - Loads `config.yaml` and builds MicrogridEnv via `train_common.build_env()`.
   - Runs `--eval-episodes` deterministic episodes, tracking per-step `diesel_on`.
   - Writes `results/raw/{run_id}/eval_episodes.csv` and `eval_meta.json`.
4. Logs summary: N runs evaluated, N skipped (missing checkpoint), N failed.

### Output files

```
results/raw/{run_id}/eval_episodes.csv
    Columns: run_id, episode, return, unmet_kwh, diesel_liters,
             battery_cycles, episode_length,
             diesel_toggle_count, diesel_starts_count

results/raw/{run_id}/eval_meta.json
    Fields: run_id, algorithm, on_policy, policy_arch, scenario,
            lat, lon, days, seed, eval_episodes, checkpoint_step,
            config_path, config_hash, git_commit, timestamp_utc,
            model_path, env_version
```

### Example

```bash
# Evaluate all 4 algorithms in current repo data:
python -m scripts.eval.run_eval \
  --algorithms ddpg,rppo,sac,tqc \
  --seeds 42 \
  --eval-episodes 50 \
  --deterministic

# Use run manifest:
python -m scripts.eval.run_eval \
  --run-manifest configs/eval_manifest.json \
  --eval-episodes 100
```

---

## python -m scripts.eval.build_tidy

Aggregates raw eval logs into the canonical tidy dataset.

### Arguments

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--raw-dir` | PATH | `results/raw` | Directory containing `{run_id}/` eval outputs |
| `--out-dir` | PATH | `results/tidy` | Output directory for tidy dataset |
| `--climate-map` | PATH | built-in | YAML mapping `(lat, lon)` → `(climate, region)` |
| `--overwrite` | FLAG | `False` | Overwrite existing master.parquet |

### Behavior

1. Discovers all `results/raw/{run_id}/eval_episodes.csv` and `eval_meta.json`.
2. Normalizes field names: `litres_used` and `liters_used` → `diesel_liters`.
3. Aggregates per run: computes `*_mean` and `*_std` over eval episodes.
4. Joins with `eval_meta.json` fields.
5. Infers `climate` and `region` from lat/lon via mapping table.
6. Validates all required Principle III columns are present.
7. Writes `master.parquet` + `master.csv`.

### Output files

```
results/tidy/master.parquet    canonical tidy dataset (primary)
results/tidy/master.csv        CSV export
```

### Example

```bash
python -m scripts.eval.build_tidy

python -m scripts.eval.build_tidy \
  --raw-dir results/raw \
  --out-dir results/tidy \
  --overwrite
```

---

## python -m scripts.validate.run_all

Runs all four validation checks against the tidy dataset.

### Arguments

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--tidy` | PATH | `results/tidy/master.parquet` | Tidy dataset to validate |
| `--energy-tolerance` | FLOAT | `0.05` | Fractional energy-balance tolerance |
| `--variance-threshold` | FLOAT | `0.5` | Relative std threshold for seed variance warning |

### Exit codes

| Code | Meaning |
|------|---------|
| `0` | All checks pass |
| `1` | Hard failure: NaN/Inf, schema violation, or energy-balance breach |

Warnings (high seed variance, episode length inconsistency) are logged but do not
cause non-zero exit.

### Example

```bash
python -m scripts.validate.run_all --tidy results/tidy/master.parquet
```

---

## python -m scripts.plot.make_all

Generates all requested figure types as PNG + PDF pairs.

### Arguments

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--tidy` | PATH | required | Path to `master.parquet` |
| `--out-dir` | PATH | `reports/figures` | Output directory |
| `--figures` | LIST | all | Comma-separated figure IDs |
| `--style` | PATH | `scripts/plot/style.mplstyle` | Matplotlib style file |
| `--overwrite` | FLAG | `False` | Overwrite existing figures |
| `--rollout-logs` | PATH | — | Directory of step-level rollout logs (for Figures 5, 6) |

### Figure IDs

| ID | Figure | MVP |
|----|--------|-----|
| `metric_comparison` | Figure 1: per-metric bar charts with CI | ✅ |
| `learning_curves` | Figure 3: episodic return vs timestep | ✅ |
| `seed_variability` | Figure 8: per-algorithm boxplots | ✅ |
| `pareto` | Figure 9: unmet_kwh vs diesel_liters frontier | ✅ |
| `radar` | Figure 2: normalized multi-metric radar | Extended |
| `scenario_sensitivity` | Figure 4: metric vs scenario | Extended |
| `time_series` | Figure 5: appendix state/flow plots | Extended |
| `diesel_stability` | Figure 6: diesel on/off step function | Extended |
| `structural_grouped` | Figure 7: on/off-policy + arch grouped | Extended |
| `cross_climate` | Figure 10: cross-climate generalization | Extended |

### Output

```
reports/figures/{figure_id}.png
reports/figures/{figure_id}.pdf
```

### Example

```bash
# MVP figures only:
python -m scripts.plot.make_all \
  --tidy results/tidy/master.parquet \
  --figures metric_comparison,learning_curves,seed_variability,pareto

# All figures:
python -m scripts.plot.make_all \
  --tidy results/tidy/master.parquet
```

---

## python -m scripts.run_all

Full pipeline orchestrator. Runs: eval → tidy → validate → stats → figures.

### Arguments

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--config` | PATH | `configs/pipeline.yaml` | Pipeline configuration YAML |
| `--skip-eval` | FLAG | `False` | Skip evaluation (use existing results/raw/) |
| `--skip-tidy` | FLAG | `False` | Skip tidy build (use existing master.parquet) |
| `--skip-validate` | FLAG | `False` | Skip validation (not recommended) |
| `--skip-stats` | FLAG | `False` | Skip stats table generation |
| `--skip-figures` | FLAG | `False` | Skip figure generation |
| `--significance` | FLAG | `False` | Enable pairwise significance + effect size |
| `--figures` | LIST | all | Which figures to generate (passed to make_all) |
| `--overwrite` | FLAG | `False` | Overwrite all existing outputs |

### Pipeline flow

```
1. Collect runs (scripts/eval/collect_runs.py)
2. Evaluate    (scripts/eval/run_eval.py)          — skipped with --skip-eval
3. Build tidy  (scripts/eval/build_tidy.py)        — skipped with --skip-tidy
4. Validate    (scripts/validate/run_all.py)       — skipped with --skip-validate
5. Stats       (scripts/stats/)                    — skipped with --skip-stats
6. Figures     (scripts/plot/make_all.py)          — skipped with --skip-figures
7. Write manifest + run report → reports/run_report.md
```

### Exit codes

| Code | Meaning |
|------|---------|
| `0` | All stages complete |
| `1` | Validation failure |
| `2` | Missing inputs |
| `3` | Figure generation error |

### Example

```bash
# Full pipeline:
python -m scripts.run_all

# Re-plot from existing tidy dataset:
python -m scripts.run_all --skip-eval --skip-tidy --skip-validate

# MVP figures only:
python -m scripts.run_all --figures metric_comparison,learning_curves,seed_variability,pareto
```

---

## Makefile targets

```makefile
all_figures:
    python -m scripts.run_all

plots:
    python -m scripts.plot.make_all --tidy results/tidy/master.parquet

validate:
    python -m scripts.validate.run_all

tidy:
    python -m scripts.eval.build_tidy
```

---

## configs/pipeline.yaml schema

```yaml
eval:
  models_root: outputs/metrics
  algorithms: [sac, ddpg, rppo, tqc]   # or "all"
  seeds: [42]                           # or "all"
  eval_episodes: 50
  deterministic: true
  out_dir: results/raw

tidy:
  raw_dir: results/raw
  out_dir: results/tidy

validate:
  energy_tolerance: 0.05
  variance_threshold: 0.5

stats:
  ci_method: bootstrap       # bootstrap | se
  n_resamples: 9999
  confidence: 0.95
  significance: false        # enable pairwise tests
  effect_size: hedges_g      # hedges_g | cliffs_delta

plot:
  out_dir: reports/figures
  style: scripts/plot/style.mplstyle
  figures: all               # or comma-separated list of IDs
  dpi: 200
```
