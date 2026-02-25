# Research: 001-eval-viz-pipeline

**Date**: 2026-02-25
**Branch**: `001-eval-viz-pipeline`

---

## Decision: Canonical diesel field name

**Chosen**: `diesel_liters` (American spelling)
**Rationale**: `docs/logging_schema.md` and `outputs/metrics/*/metrics.csv` both use
`diesel_liters`. `docs/logging_schema.md` is authoritative per Constitution Principle IX.
**Alternatives considered**:
- `litres_used` — used in `scripts/evaluate.py` line 99 and `runs/*/episodes.csv`.
  British spelling; internal only.
- `liters_used` — used in `scripts/callbacks.py` line 207 and
  `scripts/metrics_logger.py` line 249 when reading the env info dict.
  American but different name.

**Resolution**: Tidy builder (`build_tidy.py`) normalizes both legacy spellings at
ingest time via a rename map before writing canonical output.

---

## Decision: Tidy storage format

**Chosen**: Parquet (primary) + CSV (export)
**Rationale**: Parquet preserves exact dtypes (`bool` for `on_policy`, `float64` for
metrics, `str` for categoricals) and loads 10–50× faster than CSV for downstream
plotting. CSV provides a human-readable backup and ensures compatibility with
non-Python tools.
**New dependency**: `pyarrow>=14` — add to `requirements.txt`.
**Alternatives considered**:
- CSV-only: no dtype preservation; risk of `on_policy` being read as string "True".
- HDF5/feather: heavier tooling; pyarrow already needed for parquet.

---

## Decision: Bootstrap CI implementation

**Chosen**: `scipy.stats.bootstrap` with `n_resamples=9999` (configurable)
**Rationale**: `scipy>=1.7` is already a transitive dependency via PyTorch/SB3.
`scipy.stats.bootstrap` supports vectorized resampling with a clean API.
No new dependency required.
**Alternatives considered**:
- `numpy` manual bootstrap: more lines of code, less tested.
- `statsmodels`: heavier install not justified for one function.

---

## Decision: Effect size metric

**Chosen**: Hedges' g as default; Cliff's delta as opt-in
**Rationale**: Hedges' g is the standard effect size for continuous RL metrics when
sample sizes are small (n_seeds = 1–5). Cliff's delta is appropriate when
distributional normality is doubtful (e.g., multi-modal reward distributions from
different random seeds) and available as an opt-in mode.
**Alternatives considered**:
- Cohen's d: biased for small samples; Hedges' g applies the bias correction factor.
- Glass's delta: assumes one group's std as denominator; not symmetric; rejected.

---

## Decision: Scenario → climate mapping

**Chosen**: Static latitude/longitude banded lookup (no external library)
**Implementation**:
```python
# Simplified Köppen macro-zone by latitude band:
# |lat| < 23.5  → Tropical
# |lat| < 35    → Arid (arid band approximation)
# |lat| < 60    → Temperate
# |lat| < 66.5  → Continental
# else          → Polar
```
Nairobi (-1.29°, 36.82°): |lat| < 23.5 → **Tropical**. Region = "East Africa".
Falls back to `"unknown"` + inference_source = `"unresolvable"` if lookup fails.
**Rationale**: Only one scenario currently. A lightweight static lookup covers all
planned scenarios without adding shapefile/geopandas dependencies.
**Alternatives considered**:
- `geopandas` + shapefile: correct for complex terrain but heavy; premature.
- `pycountry` + reverse geocoding: requires network; unreliable in offline runs.

---

## Decision: Diesel toggle/start counting

**Chosen**: Computed step-by-step during the deterministic eval rollout in `run_eval.py`
**Implementation**: Track `diesel_on` per step from the environment's info dict.
Infer `diesel_on = info.get("diesel_on", False)`. Toggle count = total state changes;
starts count = off→on transitions only.
**Rationale**: `scripts/evaluate.py` runs full episode rollouts with access to the
env info dict per step. This is the only surface where step-level diesel state is
observable without retraining.
**Fallback**: If `diesel_on` is absent from info dict, set `diesel_toggle_count = null`
and `diesel_starts_count = null` in the tidy dataset with a logged warning.
**Alternatives considered**:
- Post-hoc inference from `diesel_liters` per step in training metrics.csv:
  not reliable (liters per step depends on non-zero threshold, not binary on/off).

---

## Decision: Matplotlib style determinism

**Chosen**: Shared `scripts/plot/style.mplstyle` loaded at module import + fixed
algorithm color palette dict keyed by algorithm name.
**Style config**:
```
figure.dpi: 200
figure.figsize: 8, 5
font.size: 11
axes.spines.top: False
axes.spines.right: False
savefig.bbox: tight
savefig.dpi: 200
```
Algorithm color palette (fixed, alphabetically ordered):
```python
ALGO_COLORS = {
    "a2c":  "#4C72B0",
    "ddpg": "#DD8452",
    "ppo":  "#55A868",
    "rppo": "#C44E52",
    "sac":  "#8172B3",
    "tqc":  "#937860",
}
```
**Rationale**: Eliminates per-run style drift. Bit-equivalent PNGs given same data
require deterministic rendering, which mplstyle + fixed palette provides.
**Alternatives considered**:
- Seaborn `set_theme()`: introduces random state in some configurations; harder to pin.
- Inline `rcParams` per script: risk of scripts diverging over time.

---

## Decision: Top-level orchestration

**Chosen**: `python -m scripts.run_all` (pure Python) + `make all_figures` (Makefile alias)
**Rationale**: Python orchestrator is cross-platform and can be called programmatically.
Makefile is a thin developer convenience on Linux/macOS. No new tooling required.
**Alternatives considered**:
- `dvc pipeline`: adds DVC dependency; too heavy for this scope.
- `prefect`/`airflow`: distributed workflow overhead; not warranted.
- Shell script: not cross-platform; harder to maintain than Python.

---

## Decision: New requirements additions

**Add to `requirements.txt`**:
```
scipy>=1.11     # bootstrap CI, significance tests
pyarrow>=14     # parquet I/O
```
**Do NOT add**:
- `scikit-learn`: no ML inference in this pipeline.
- `seaborn`: matplotlib sufficient; avoids version conflicts.
- `geopandas`: climate mapping handled by static lookup.

---

## Field-Name Inconsistency Map

| Surface | Field | Note |
|---------|-------|------|
| `env` info dict | `liters_used` | American, set by MicrogridEnv |
| `scripts/callbacks.py:207` | `liters_used` | reads from env info dict |
| `scripts/metrics_logger.py:249` | `liters_used` | reads from env info dict |
| `scripts/metrics_logger.py:90` | `diesel_liters` | training CSV header |
| `outputs/metrics/*/metrics.csv` | `diesel_liters` | actual training CSV column |
| `docs/logging_schema.md` | `diesel_liters` | **authoritative** |
| `scripts/evaluate.py:99` | `litres_used` | British, eval episodes CSV |
| `runs/*/episodes.csv` | `litres_used` | British, eval output |
| **Canonical tidy field** | **`diesel_liters`** | **per logging_schema.md** |
