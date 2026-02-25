# Feature Specification: Research-Grade Evaluation & Visualization Pipeline

**Feature Branch**: `001-eval-viz-pipeline`
**Created**: 2026-02-25
**Status**: Draft
**Input**: User description: "Build an end-to-end evaluation/aggregation/plotting system to compare a2c, sac, ddpg, ppo, rppo, and tqc across scenario/climate settings with seed-level statistical rigor and publication-ready outputs."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Single-Command Reproducible Evaluation (Priority: P1)

A researcher has trained models for one or more algorithms across multiple seeds and
scenarios. They run a single top-level command that evaluates all requested algorithms
deterministically, assembles a validated canonical tidy dataset, and generates all
10 figure files — without retraining anything and without touching the saved models
after the evaluation pass.

**Why this priority**: This is the foundational MVP. Without a reproducible single-command
pipeline that produces validated outputs, no downstream statistical analysis or figure
generation is trustworthy. Every other story depends on the canonical dataset produced here.

**Independent Test**: Run the pipeline command on the existing outputs/metrics/ data.
Verify the pipeline exits 0, the tidy CSV exists at a stable path, all 10 PNG+PDF
figure pairs appear under reports/figures/, and re-running the identical command
produces bit-identical tidy tables and visually equivalent plots.

**Acceptance Scenarios**:

1. **Given** trained model outputs exist under `outputs/metrics/` for at least one
   algorithm and seed, **When** the researcher runs the pipeline command with a
   minimal config (one algorithm, one scenario, one seed), **Then** the pipeline
   exits 0, a canonical tidy CSV is written, and at least the per-metric comparison
   figure is produced as both PNG and PDF.

2. **Given** a canonical tidy CSV already exists from a previous run, **When** the
   researcher re-runs the pipeline with identical inputs, **Then** the resulting tidy
   CSV is byte-identical and the output figures are visually equivalent (same axes,
   same values).

3. **Given** one metrics.csv contains a NaN value in a metric column, **When** the
   pipeline validation step runs, **Then** the pipeline exits non-zero, logs the
   offending run_id, and does not produce any figures.

---

### User Story 2 - Statistical Comparison with Publication-Ready Figures (Priority: P2)

A researcher has results across multiple seeds (n_seeds > 1) for several algorithms
on a shared scenario. They need publication-quality figures with uncertainty bars
and machine-readable statistics tables that include confidence intervals, effect sizes,
and corrected p-values — all ready to drop into a paper or report.

**Why this priority**: Multiple-seed results with statistical backing are the primary
deliverable for any research paper. This extends the P1 MVP from single-run outputs
to rigorous multi-seed comparison.

**Independent Test**: Run the pipeline with two or more seeds per algorithm. Verify
that comparison bar charts contain error bars, that an exported stats CSV exists with
`ci_lower`, `ci_upper`, `n_seeds` columns, and that enabling pairwise tests adds
`effect_size` and `p_corrected` columns to the stats table.

**Acceptance Scenarios**:

1. **Given** results for at least 2 seeds per algorithm, **When** the researcher runs
   the pipeline with the default statistical mode, **Then** all per-metric comparison
   figures include 95% bootstrap CI error bars and the stats table contains
   `reward_mean`, `reward_ci_lower`, `reward_ci_upper`, `n_seeds` for each algorithm.

2. **Given** results for 3+ seeds per algorithm, **When** the researcher enables
   pairwise significance testing, **Then** the exported stats table includes
   `effect_size` and `p_corrected` (Holm-Bonferroni) columns for all pairwise comparisons.

3. **Given** only 1 seed per algorithm, **When** the pipeline runs, **Then** figures
   are produced without error bars and the stats table clearly records `n_seeds = 1`
   with a warning that CI cannot be computed.

---

### User Story 3 - Structural & Scenario Sensitivity Analysis (Priority: P3)

A researcher wants to understand how algorithm performance varies by structural category
(on-policy vs off-policy, FNN vs RNN architecture) and across different geographic
scenarios — all without re-evaluating models, purely from the canonical tidy dataset.

**Why this priority**: Structural and sensitivity breakdowns are valuable for a paper's
analysis section but are not required for the core evaluation to be usable. They extend
the P2 story with additional figure types.

**Independent Test**: With a canonical tidy dataset containing results from on-policy
(A2C, PPO, RPPO) and off-policy (SAC, DDPG, TQC) algorithms across two or more
scenarios, run only the structural/sensitivity plot scripts. Verify grouped figures
use `on_policy`/`policy_arch` labels consistently, and scenario sensitivity plots show
metric variation across scenarios.

**Acceptance Scenarios**:

1. **Given** a canonical tidy dataset with both on-policy and off-policy algorithms,
   **When** structural comparison figures are generated, **Then** grouped bar charts
   label each group as on-policy or off-policy, and architecture subgroups (FNN, RNN)
   are visually distinguished.

2. **Given** results for the same algorithm across two or more scenarios (different
   lat/lon/days), **When** scenario sensitivity figures are generated, **Then** plots
   show metric values per scenario with uncertainty bars and axis labels including units.

3. **Given** only a single scenario in the dataset, **When** scenario sensitivity
   figures are requested, **Then** the pipeline gracefully skips those figures and
   logs a warning that multi-scenario data is required.

---

### Edge Cases

- What happens when a model file is present but its corresponding metrics.csv is
  missing or truncated? The pipeline MUST log the run_id and skip it; other runs
  MUST NOT be affected.
- What happens when all seeds for an algorithm fail validation? The algorithm MUST be
  excluded from comparison figures and its absence noted in the stats table.
- What happens when `climate` or `region` cannot be inferred from the scenario name?
  The pipeline MUST use a sentinel value (e.g., `"unknown"`) and record inference
  source as `"unresolvable"` rather than silently omitting the column.
- What happens when the git repository is dirty or the commit cannot be read? The
  pipeline MUST record `"unknown"` for `git_commit` and log a warning; it MUST NOT fail.
- What happens when `n_seeds = 1` and pairwise significance testing is enabled?
  The pipeline MUST warn and skip significance tests rather than error.
- What happens when a figure script is run but the canonical tidy dataset does not
  exist? The pipeline MUST fail with a clear message pointing to the tidy aggregation
  step, not a cryptic file-not-found error.

## Requirements *(mandatory)*

### Functional Requirements

**Evaluation Sweep**

- **FR-001**: The pipeline MUST support configurable evaluation targets: list of
  algorithms, list of scenarios (each as lat/lon/days), list of seeds, eval episode
  count, and deterministic evaluation mode flag.
- **FR-002**: The pipeline MUST NOT retrain models during evaluation or plotting.
  Evaluation MUST load saved model checkpoints only.
- **FR-003**: The evaluation module MUST preserve backward compatibility with the
  existing `outputs/metrics/{run_id}/` directory schema (metrics.csv + summary.json).
- **FR-004**: The evaluation module MUST record `run_id`, `algorithm`, `policy_arch`,
  `on_policy`, `scenario`, `seed`, `lat`, `lon`, `days`, `total_timesteps`,
  `eval_episodes`, `config_path`, `config_hash`, `git_commit`, `timestamp_utc` for
  every evaluation run.

**Canonical Tidy Dataset**

- **FR-005**: The tidy aggregation module MUST produce one canonical tidy CSV
  containing all columns specified in Constitution Principle III, including
  `on_policy` (boolean), `policy_arch` (string), `diesel_toggle_count_mean`, and
  `diesel_starts_count_mean` (from rollout logs where available).
- **FR-006**: The tidy aggregation module MUST infer `climate` and `region` from
  scenario mapping rules when not directly available, and MUST record the inference
  source in a companion metadata field or log.
- **FR-007**: The tidy dataset MUST be written to a stable, documented output path.
  Overwriting MUST be explicit (opt-in flag or clear documented default).

**Validation**

- **FR-008**: The validation module MUST check for NaN/Inf in all metric columns and
  MUST exit non-zero if any are found, logging each offending run_id.
- **FR-009**: The validation module MUST check episode length consistency across seeds
  and checkpoints for the same scenario, logging warnings with run identifiers on
  inconsistency.
- **FR-010**: The validation module MUST perform metric schema validation: all required
  columns from Principle III MUST be present; missing columns MUST cause a non-zero exit.
- **FR-011**: The validation module MUST perform an energy-balance sanity check per
  scenario (tolerance threshold documented in config); violations MUST cause non-zero exit.
- **FR-012**: The validation module MUST emit a seed variance threshold warning (threshold
  configurable) for any metric where cross-seed std exceeds the threshold, logged with
  run identifiers.

**Statistical Layer**

- **FR-013**: The statistical module MUST compute 95% bootstrap CI over seeds as the
  default uncertainty estimate for all comparison outputs.
- **FR-014**: The statistical module MUST support standard error as an alternative
  uncertainty mode, selectable via config.
- **FR-015**: All comparison outputs MUST report `n_seeds` alongside mean and CI values.
- **FR-016**: Pairwise significance testing with Holm-Bonferroni multiple-comparison
  correction MUST be available as an opt-in mode; outputs MUST include `effect_size`
  and `p_corrected` columns.
- **FR-017**: Seed-level values MUST be retained in an exported per-seed table
  (not discarded after aggregation).

**Figures (10 targets)**

- **FR-018**: The pipeline MUST produce the following 10 figure types as PNG + PDF
  under `reports/figures/`:
  1. Per-metric comparison bar/box charts (reward, unmet_kwh, diesel_liters, battery_cycles)
  2. Multi-metric normalized radar chart
  3. Learning curves (episodic return vs training timestep, optionally AUC/sample-efficiency)
  4. Scenario/climate sensitivity plots
  5. Appendix time-series state/flow plots (from stored rollout logs only)
  6. Diesel on/off step-function stability plot
  7. Structural grouped comparisons (on/off-policy, architecture class)
  8. Seed variability boxplots / distributions
  9. Pareto frontier (unmet_kwh vs diesel_liters)
  10. Cross-climate generalization (when multi-scenario data is available)
- **FR-019**: Every figure MUST include axis labels with units and a clear legend.
- **FR-020**: Figure scripts MUST read only from the canonical tidy dataset (and stored
  rollout logs where explicitly specified for appendix figures). They MUST NOT parse
  raw trainer internals.

**Reproducibility**

- **FR-021**: One top-level command MUST execute the full pipeline: eval → tidy → validate →
  aggregate → plot, with a documented skip mechanism for each stage.
- **FR-022**: The pipeline MUST use deterministic plotting configuration (fixed style
  sheet, fixed algorithm color/order mapping, fixed random seed for any stochastic
  figure elements).
- **FR-023**: Output directory structure and filenames MUST be stable across re-runs
  given the same inputs.

**Separation of Concerns**

- **FR-024**: Training pipeline, evaluation pipeline, tidy aggregation, validation, and
  plotting MUST be implemented as separate modules with no direct cross-module calls
  that bypass the canonical tidy dataset boundary.

### Key Entities

- **Run**: The unit of raw data. Identified by `run_id = {algorithm}_{scenario}_{seed}`.
  Raw data lives at `outputs/metrics/{run_id}/metrics.csv` and `summary.json`.
  A Run may be from training logs or from a dedicated evaluation pass.

- **EvalEpisode**: One deterministic evaluation episode for a Run.
  Attributes: episode index, episodic return, unmet_kwh, diesel_liters, episode length.
  Source: dedicated evaluation pass using the saved model checkpoint.

- **CanonicalRow**: One row in the tidy dataset. Represents one Run aggregated across
  its eval episodes (means, stds, CI bounds). Contains all Principle III columns plus
  structural labels (`on_policy`, `policy_arch`) and provenance fields
  (`git_commit`, `config_hash`, `timestamp_utc`).

- **Figure**: One of the 10 figure types. Produced as a PNG+PDF pair under
  `reports/figures/`. Always generated from the canonical tidy dataset or stored
  rollout logs; never from live simulation or trainer internals.

- **StatsTable**: Machine-readable CSV summarizing statistical claims. Contains
  `n_seeds`, `ci_lower`, `ci_upper` for each algorithm+metric combination, and
  optionally `effect_size` + `p_corrected` for pairwise comparisons.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A researcher runs one command on existing model outputs and receives
  a complete canonical tidy dataset and all 10 figure pairs (PNG + PDF) without
  any manual intermediate steps.

- **SC-002**: Re-running the pipeline on identical inputs produces a byte-identical
  tidy CSV and visually equivalent figures (same axis ranges, same plotted values),
  confirming full reproducibility.

- **SC-003**: When a test run with a deliberately injected NaN value is processed,
  validation exits non-zero and the offending run_id appears in the log output,
  confirming the pipeline does not silently pass corrupt data.

- **SC-004**: When results for 3+ seeds per algorithm are available, at least one
  exported stats table includes `ci_lower`, `ci_upper`, `n_seeds`, and (with pairwise
  testing enabled) `effect_size` and `p_corrected` columns.

- **SC-005**: All 10 figure files are present as both PNG and PDF, every figure has
  labeled axes with units, and every comparison figure has a legend.

- **SC-006**: The pipeline completes without errors when applied to the existing
  `outputs/metrics/` data in the repository (sac, ddpg, rppo, tqc — seed 42, 30-day
  Nairobi scenario).

## Assumptions

- Model checkpoints (`.zip` files under `outputs/models/`) exist for each run that
  appears under `outputs/metrics/`. If a checkpoint is missing, the run is skipped.
- `docs/logging_schema.md` remains the authoritative source for metric units; the
  pipeline will not redefine units that schema already defines.
- `climate` and `region` are not currently stored in summary.json; they will be
  inferred from (lat, lon) via a documented mapping table added as part of this feature.
- The existing `runs/{algo}/seed_{seed}/episodes.csv` format (from plot_results.py)
  is considered legacy; the new pipeline produces its own eval output under a
  documented path and is not required to populate the legacy `runs/` directory.
- Diesel toggle/start counts require step-level action logs. If only episode-level
  summaries are available, these columns are set to `null` in the tidy dataset.
