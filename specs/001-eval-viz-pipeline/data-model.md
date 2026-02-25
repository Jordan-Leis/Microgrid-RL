# Data Model: 001-eval-viz-pipeline

**Date**: 2026-02-25
**Branch**: `001-eval-viz-pipeline`

---

## Entity: EvalRun

Represents one deterministic evaluation pass of a trained model checkpoint.
One EvalRun has many EvalEpisodes.

Stored in: `results/raw/{run_id}/eval_meta.json`

| Field | Type | Source / Notes |
|-------|------|----------------|
| `run_id` | str | `{algorithm}_{scenario}_{seed}` — matches existing naming |
| `algorithm` | str | one of: `a2c`, `sac`, `ddpg`, `ppo`, `rppo`, `tqc` |
| `on_policy` | bool | from `ALGO_REGISTRY` |
| `policy_arch` | str | `FNN` or `RNN` — from `ALGO_REGISTRY` |
| `scenario` | str | e.g., `latm1_29_lon36_82_30d` |
| `lat` | float | parsed from scenario or `config.yaml` location section |
| `lon` | float | parsed from scenario or `config.yaml` location section |
| `days` | int | parsed from scenario (trailing `_30d` → 30) |
| `seed` | int | from `summary.json` or run_id suffix |
| `eval_episodes` | int | configured at eval time |
| `checkpoint_step` | int | `total_timesteps` from `summary.json` |
| `config_path` | str | absolute path to `outputs/metrics/{run_id}/config.yaml` |
| `config_hash` | str | SHA-256 of config.yaml contents |
| `git_commit` | str | `git rev-parse HEAD` at eval time; `"unknown"` if unavailable |
| `timestamp_utc` | str | ISO-8601 UTC, e.g., `"2026-02-25T14:30:00Z"` |
| `model_path` | str | absolute path to `outputs/models/{run_id}.zip` |
| `env_version` | str | `MicrogridEnv.__version__` if available; else config_hash prefix |

---

## Entity: EvalEpisode

One deterministic evaluation episode within an EvalRun.
All episodic aggregates are computed from EvalEpisode rows.

Stored in: `results/raw/{run_id}/eval_episodes.csv`

| Field | Type | Unit | Notes |
|-------|------|------|-------|
| `run_id` | str | — | FK → EvalRun |
| `episode` | int | — | 0-indexed episode number |
| `return` | float | dimensionless | Sum of reward over episode |
| `unmet_kwh` | float | kWh | Total unmet load energy |
| `diesel_liters` | float | L | Total diesel consumed (canonical spelling) |
| `battery_cycles` | float | EFC | `battery_throughput_kwh / (2 × battery_capacity_kwh)` |
| `episode_length` | int | steps | Number of simulation steps |
| `diesel_toggle_count` | int or null | — | Total on/off transitions |
| `diesel_starts_count` | int or null | — | off→on transitions only |

**Note on diesel toggle fields**: Null when step-level `diesel_on` is absent from
the env info dict. Null propagates to `diesel_toggle_count_mean` in the tidy dataset.

---

## Entity: CanonicalRow (Tidy Dataset)

One row per EvalRun, aggregated across that run's EvalEpisodes.
This is the single source of truth for all figures and statistics.

Stored in: `results/tidy/master.parquet` (primary) + `results/tidy/master.csv`

All Constitution Principle III required columns:

| Field | Type | Unit | Aggregation |
|-------|------|------|-------------|
| `run_id` | str | — | — |
| `algorithm` | str | — | — |
| `policy_arch` | str | — | — |
| `on_policy` | bool | — | — |
| `scenario` | str | — | — |
| `climate` | str | — | inferred; `"unknown"` if unresolvable |
| `region` | str | — | inferred; `"unknown"` if unresolvable |
| `lat` | float | ° | — |
| `lon` | float | ° | — |
| `days` | int | days | — |
| `seed` | int | — | — |
| `checkpoint_step` | int | steps | — |
| `reward_mean` | float | dimensionless | mean over eval episodes |
| `reward_std` | float | dimensionless | std over eval episodes |
| `unmet_kwh_mean` | float | kWh | mean over eval episodes |
| `unmet_kwh_std` | float | kWh | std over eval episodes |
| `diesel_liters_mean` | float | L | mean over eval episodes |
| `diesel_liters_std` | float | L | std over eval episodes |
| `battery_cycles_mean` | float | EFC | mean over eval episodes |
| `battery_cycles_std` | float | EFC | std over eval episodes |
| `diesel_toggle_count_mean` | float or null | — | mean over eval episodes |
| `diesel_starts_count_mean` | float or null | — | mean over eval episodes |
| `env_version` | str | — | — |
| `git_commit` | str | — | — |
| `config_path` | str | — | — |
| `config_hash` | str | — | — |
| `timestamp_utc` | str | — | — |

**Aggregation axis**: episode-level first → mean/std over `eval_episodes` episodes.
Cross-seed comparison is performed by `scripts/stats/` at analysis time, not at
tidy-build time. Seed-level rows are preserved (one row per seed per algorithm).

---

## Entity: StatsTable

One row per (algorithm, metric, optional comparison pair).
Output of `scripts/stats/ci.py` and `scripts/stats/compare.py`.

Stored in: `reports/tables/{metric}_stats.csv`

| Field | Type | Notes |
|-------|------|-------|
| `algorithm` | str | — |
| `metric` | str | e.g., `reward`, `unmet_kwh` |
| `mean` | float | mean of per-seed means |
| `std` | float | std of per-seed means |
| `ci_lower` | float | 95% bootstrap CI lower bound |
| `ci_upper` | float | 95% bootstrap CI upper bound |
| `n_seeds` | int | number of seeds included |
| `ci_method` | str | `"bootstrap"` or `"se"` |
| `effect_size` | float or null | Hedges' g (opt-in pairwise) |
| `effect_size_metric` | str or null | `"hedges_g"` or `"cliffs_delta"` |
| `p_raw` | float or null | raw pairwise p-value (opt-in) |
| `p_corrected` | float or null | Holm-Bonferroni corrected p-value (opt-in) |
| `comparison_algorithm` | str or null | second algorithm in pairwise comparison |

---

## ALGO_REGISTRY

Central source of truth for algorithm structural labels.
Lives in `scripts/eval/algo_registry.py`.

```python
ALGO_REGISTRY = {
    "a2c":  {"on_policy": True,  "policy_arch": "FNN"},
    "ppo":  {"on_policy": True,  "policy_arch": "FNN"},
    "rppo": {"on_policy": True,  "policy_arch": "RNN"},
    "sac":  {"on_policy": False, "policy_arch": "FNN"},
    "ddpg": {"on_policy": False, "policy_arch": "FNN"},
    "tqc":  {"on_policy": False, "policy_arch": "FNN"},
}
```

Adding a new algorithm requires updating ALGO_REGISTRY AND the Algorithm & Scenario
Registry in `specification/memory/constitution.md` (triggers MINOR version bump).

---

## Scenario Parsing

Scenario strings are encoded as `lat{lat:.2f}_lon{lon:.2f}_{days}d` with:
- `.` → `_`
- `-` (negative sign) → `m`

Example: `lat=-1.29, lon=36.82, days=30` → `latm1_29_lon36_82_30d`

Reverse parsing regex:
```python
import re
_SCENARIO_RE = re.compile(
    r"lat(m?)(\d+)_(\d+)_lon(m?)(\d+)_(\d+)_(\d+)d"
)
# lat sign: 'm' prefix → negative
# lon sign: 'm' prefix → negative
```

Alternatively, lat/lon/days are read from `config.yaml` `location` section when
the scenario string cannot be parsed (e.g., custom `--scenario` override).

---

## Climate Mapping

```python
def infer_climate(lat: float, lon: float) -> tuple[str, str]:
    """Returns (climate_zone, region) using static lat-band lookup."""
    known = {
        (-1.29, 36.82): ("Tropical", "East Africa"),
    }
    abs_lat = abs(lat)
    key = (round(lat, 2), round(lon, 2))
    if key in known:
        return known[key]
    # Latitude band fallback:
    if abs_lat <= 23.5:
        return ("Tropical", "unknown")
    if abs_lat <= 35.0:
        return ("Arid", "unknown")
    if abs_lat <= 60.0:
        return ("Temperate", "unknown")
    if abs_lat <= 66.5:
        return ("Continental", "unknown")
    return ("Polar", "unknown")
```
