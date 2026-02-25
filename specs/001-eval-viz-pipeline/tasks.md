---

description: "Task list for Research-Grade Evaluation & Visualization Pipeline"
---

# Tasks: Research-Grade Evaluation & Visualization Pipeline

**Input**: Design documents from `specs/001-eval-viz-pipeline/`
**Prerequisites**: plan.md ✅, spec.md ✅, data-model.md ✅, contracts/cli-contracts.md ✅, research.md ✅, quickstart.md ✅

**Tests**: Not requested in spec — no test tasks included.

**Organization**: Tasks grouped by user story to enable independent implementation and testing.

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: Can run in parallel (different files, no dependencies within phase)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Exact file paths are included in every task description

## Path Conventions

- **Single project**: `scripts/`, `configs/`, `results/`, `reports/` at repository root
- Paths follow the structure defined in `specs/001-eval-viz-pipeline/plan.md`

---

## Phase 1: Setup

**Purpose**: Create directory scaffolding and add new dependencies

- [x] T001 Create new module directories: `scripts/eval/`, `scripts/plot/`, `scripts/stats/`, `scripts/validate/`, `results/raw/`, `results/tidy/`, `reports/figures/`, `reports/tables/`
- [x] T002 Add `scipy>=1.11` and `pyarrow>=14` to `requirements.txt` (after existing entries; `rainflow` is already present)
- [x] T003 [P] Add `results/` and `reports/` to `.gitignore` (append two lines; do not remove existing entries)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared infrastructure required before any user story can be implemented

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [x] T004 Create `scripts/eval/__init__.py` as empty file to make `scripts.eval` a package
- [x] T005 [P] Create `scripts/plot/__init__.py` as empty file
- [x] T006 [P] Create `scripts/stats/__init__.py` as empty file
- [x] T007 [P] Create `scripts/validate/__init__.py` as empty file
- [x] T008 Create `scripts/eval/algo_registry.py` with: (a) `ALGO_REGISTRY` dict exactly as in `data-model.md`; (b) `parse_scenario(scenario_str) -> dict` using regex `r"lat(m?)(\d+)_(\d+)_lon(m?)(\d+)_(\d+)_(\d+)d"` returning `{lat, lon, days}`; (c) `infer_climate(lat, lon) -> tuple[str, str]` with known-coordinates dict + lat-band fallback exactly as in `data-model.md`
- [x] T009 [P] Create `scripts/plot/style.mplstyle` with fixed style: `figure.dpi: 200`, `figure.figsize: 8, 5`, `font.size: 11`, `axes.spines.top: False`, `axes.spines.right: False`, `savefig.bbox: tight`, `savefig.dpi: 200`; and define `ALGO_COLORS` dict in `scripts/plot/__init__.py` with fixed hex colors per algorithm: `a2c #4C72B0`, `ddpg #DD8452`, `ppo #55A868`, `rppo #C44E52`, `sac #8172B3`, `tqc #937860`
- [x] T010 Create `scripts/plot/_base.py` with `BaseFigure` class containing `save(fig, name, out_dir)` method: asserts `ax.get_xlabel()`, `ax.get_ylabel()`, `ax.get_legend() is not None`; calls `fig.savefig(out_dir / f"{name}.png")` and `fig.savefig(out_dir / f"{name}.pdf")`; calls `plt.close(fig)`; `out_dir.mkdir(parents=True, exist_ok=True)`
- [x] T011 Create `configs/pipeline.yaml` with full schema as defined in `contracts/cli-contracts.md`: `eval`, `tidy`, `validate`, `stats`, `plot` sections with all default values from the contracts

**Checkpoint**: Foundation ready — all module packages exist, ALGO_REGISTRY importable, BaseFigure functional, pipeline config present

---

## Phase 3: User Story 1 — Single-Command Reproducible Evaluation (Priority: P1) 🎯 MVP

**Goal**: A researcher runs `python -m scripts.run_all` on existing `outputs/metrics/` data and receives a validated canonical tidy dataset plus 4 core figures (PNG + PDF) without retraining.

**Independent Test**: `python -m scripts.run_all --algorithms sac,ddpg,rppo,tqc --seeds 42 --eval-episodes 10` exits 0; `results/tidy/master.parquet` exists; 4 PNG+PDF pairs appear in `reports/figures/`; re-running produces byte-identical tidy and visually equivalent plots.

### Implementation for User Story 1

- [x] T012 [P] [US1] Create `scripts/eval/collect_runs.py` with `collect_runs(models_root, algorithms=None, seeds=None) -> list[str]`: scans `models_root` for subdirectories matching `{algo}_{scenario}_{seed}` pattern; filters by `algorithms` list and `seeds` list if provided; returns list of `run_id` strings; skips entries missing `outputs/models/{run_id}.zip` with a logged warning
- [x] T013 [P] [US1] Create `scripts/eval/run_eval.py` with CLI `python -m scripts.eval.run_eval` and all flags from `contracts/cli-contracts.md`; reuse algo-loading `if/elif` block from `scripts/evaluate.py` lines 23–70; call `train_common.build_env(config_path, lat, lon, days)`; run `--eval-episodes` deterministic episodes tracking `diesel_on` per step (see plan.md toggle-tracking snippet); write `results/raw/{run_id}/eval_episodes.csv` (columns: `run_id, episode, return, unmet_kwh, diesel_liters, battery_cycles, episode_length, diesel_toggle_count, diesel_starts_count`) and `results/raw/{run_id}/eval_meta.json` (all EvalRun fields from `data-model.md`); log summary of N evaluated / N skipped / N failed
- [x] T014 [P] [US1] Create `scripts/eval/build_tidy.py` with CLI `python -m scripts.eval.build_tidy` and flags from `contracts/cli-contracts.md`; discover all `results/raw/{run_id}/eval_episodes.csv`; apply `DIESEL_ALIASES = {"litres_used": "diesel_liters", "liters_used": "diesel_liters"}` rename at ingest; aggregate per run: compute `*_mean` and `*_std` for `return, unmet_kwh, diesel_liters, battery_cycles, diesel_toggle_count, diesel_starts_count`; join `eval_meta.json` fields; call `algo_registry.infer_climate(lat, lon)` to populate `climate` and `region`; validate all Principle III columns present (raise ValueError if missing); write `results/tidy/master.parquet` via `pyarrow` and `results/tidy/master.csv`
- [x] T015 [P] [US1] Create `scripts/validate/check_numeric.py` with `check_numeric(df) -> list[str]`: iterates over `METRIC_COLS = [reward_mean, reward_std, unmet_kwh_mean, unmet_kwh_std, diesel_liters_mean, diesel_liters_std, battery_cycles_mean, battery_cycles_std]`; returns list of error strings `"NaN/Inf in {col} for run_id={run_id}"` for each offending row
- [x] T016 [P] [US1] Create `scripts/validate/check_schema.py` with `check_schema(df) -> list[str]`: compares `df.columns` against the full Principle III required column list from `data-model.md`; returns list of error strings `"Missing required column: {col}"` for each absent column
- [x] T017 [P] [US1] Create `scripts/validate/check_energy_balance.py` with `check_energy_balance(df, tolerance=0.05) -> list[str]`: reads `battery_cycles_mean` and `unmet_kwh_mean` per run; performs sanity assertion that `unmet_kwh_mean >= 0` and `battery_cycles_mean >= 0`; returns errors with `run_id` for any violation; logs tolerance value used
- [x] T018 [P] [US1] Create `scripts/validate/check_episode_consistency.py` with `check_episode_consistency(raw_dir) -> list[str]`: reads `episode_length` column from each `results/raw/{run_id}/eval_episodes.csv`; groups runs by `scenario`; checks that episode lengths are identical within each scenario group; returns warning strings (not errors) `"Episode length inconsistency for scenario {scenario}: {run_ids}"` for any group with mismatched lengths
- [x] T019 [US1] Create `scripts/validate/run_all.py` with CLI `python -m scripts.validate.run_all` and flags `--tidy`, `--energy-tolerance`, `--variance-threshold` from `contracts/cli-contracts.md`; calls `check_schema`, `check_numeric`, `check_energy_balance` in sequence; accumulates errors and calls `sys.exit(1)` with logged run_ids if any errors found; calls `check_episode_consistency` as warning-only; logs seed variance warning if cross-seed std / mean exceeds `--variance-threshold` for any metric (depends on T015, T016, T017, T018)
- [x] T020 [P] [US1] Create `scripts/stats/ci.py` with `bootstrap_ci(values, confidence=0.95, n_resamples=9999, random_state=42) -> tuple[float, float]` using `scipy.stats.bootstrap` with `method="percentile"`; and `se_ci(values, confidence=0.95) -> tuple[float, float]` using `scipy.stats.sem` and `scipy.stats.t.ppf`; both return `(ci_lower, ci_upper)`
- [x] T021 [P] [US1] Create `scripts/plot/metric_comparison.py` with `plot_metric_comparison(tidy_df, out_dir, style_path)`: loads `style_path`; for each metric in `[reward_mean, unmet_kwh_mean, diesel_liters_mean, battery_cycles_mean]`, produces a grouped bar chart per algorithm using `ALGO_COLORS`; axis labels include units (dimensionless, kWh, L, EFC); legend shows algorithm names; calls `BaseFigure().save(fig, "metric_comparison", out_dir)` to write `metric_comparison.png` + `metric_comparison.pdf`
- [x] T022 [P] [US1] Create `scripts/plot/learning_curves.py` with `plot_learning_curves(metrics_root, out_dir, style_path)`: reads `outputs/metrics/{run_id}/metrics.csv` for each run; extracts `timestep` and `mean_reward` columns; applies smoothing window (default 20, matching `plot_results.py` logic); plots one line per algorithm using `ALGO_COLORS`; x-axis label "Training timestep", y-axis label "Mean episodic return (dimensionless)"; legend; calls `BaseFigure().save(fig, "learning_curves", out_dir)`
- [x] T023 [P] [US1] Create `scripts/plot/seed_variability.py` with `plot_seed_variability(tidy_df, out_dir, style_path)`: for each metric in `[reward_mean, unmet_kwh_mean, diesel_liters_mean, battery_cycles_mean]`, produces a per-algorithm boxplot using per-seed `*_mean` values (one box per algorithm, showing spread across seeds); axis labels with units; legend; calls `BaseFigure().save(fig, "seed_variability", out_dir)`
- [x] T024 [P] [US1] Create `scripts/plot/pareto.py` with `plot_pareto(tidy_df, out_dir, style_path)`: scatter plot of `unmet_kwh_mean` (x-axis, label "Unmet load (kWh)") vs `diesel_liters_mean` (y-axis, label "Diesel consumption (L)"); one point per run_id colored by algorithm using `ALGO_COLORS`; legend; calls `BaseFigure().save(fig, "pareto", out_dir)`
- [x] T025 [US1] Create `scripts/plot/make_all.py` with CLI `python -m scripts.plot.make_all` and flags `--tidy`, `--out-dir`, `--figures`, `--style`, `--overwrite`, `--rollout-logs` from `contracts/cli-contracts.md`; loads `master.parquet` via `pyarrow`; loads `style_path` via `matplotlib.style.use()`; dispatches to figure modules by ID; raises `FileNotFoundError` with clear message pointing to `build_tidy` step if tidy file missing (depends on T021, T022, T023, T024)
- [x] T026 [US1] Create `scripts/run_all.py` with CLI `python -m scripts.run_all` and all flags from `contracts/cli-contracts.md`; executes pipeline stages in order: collect_runs → run_eval → build_tidy → validate → stats → figures; propagates exit codes (1=validation fail, 2=missing inputs, 3=figure error); supports `--skip-*` flags to bypass individual stages; logs stage entry/exit (depends on T013, T014, T019, T020, T025)
- [x] T027 [P] [US1] Create `Makefile` at repository root with targets: `all_figures` (`python -m scripts.run_all`), `plots` (`python -m scripts.plot.make_all --tidy results/tidy/master.parquet`), `validate` (`python -m scripts.validate.run_all`), `tidy` (`python -m scripts.eval.build_tidy`); use tab indentation

**Checkpoint**: User Story 1 independently functional — `python -m scripts.run_all` on existing `outputs/metrics/` data produces validated `results/tidy/master.parquet` and 4 figure pairs in `reports/figures/`

---

## Phase 4: User Story 2 — Statistical Comparison with Publication-Ready Figures (Priority: P2)

**Goal**: Researchers with multiple seeds see CI error bars on all comparison figures and receive machine-readable stats tables with `ci_lower`, `ci_upper`, `n_seeds`, and optionally `effect_size` and `p_corrected`.

**Independent Test**: With ≥2 seeds per algorithm in `master.parquet`, run `python -m scripts.run_all --significance`; verify `reports/tables/reward_stats.csv` contains `ci_lower`, `ci_upper`, `n_seeds`; with `--significance` flag, verify `effect_size` and `p_corrected` columns present; with n_seeds=1, verify warning is logged but pipeline does not error.

### Implementation for User Story 2

- [x] T028 [P] [US2] Create `scripts/stats/effect_size.py` with `hedges_g(a, b) -> float`: computes pooled standard deviation with bias correction factor `((n1+n2-2)/(n1+n2)) ** 0.5`; and `cliffs_delta(a, b) -> float`: computes proportion of (a_i > b_j) minus (a_i < b_j) pairs divided by total pairs
- [x] T029 [P] [US2] Create `scripts/stats/compare.py` with `pairwise_test(a, b) -> dict` using `scipy.stats.mannwhitneyu` (returns `{"statistic": ..., "p_raw": ...}`); and `holm_bonferroni(p_values: list[float]) -> list[float]` implementing the Holm step-down procedure: sort p-values ascending, multiply each by (n - rank), return corrected p-values aligned to original order
- [x] T030 [US2] Create `scripts/stats/export_tables.py` with CLI `python -m scripts.stats.export_tables --tidy PATH --out-dir PATH --significance --ci-method bootstrap --n-resamples 9999 --effect-size hedges_g`; reads tidy; for each metric in `[reward, unmet_kwh, diesel_liters, battery_cycles]`, groups by algorithm; computes mean, std, ci_lower, ci_upper, n_seeds via `ci.bootstrap_ci()` or `ci.se_ci()` depending on `--ci-method`; if `--significance`: runs all pairwise Mann-Whitney U tests, applies `holm_bonferroni()`, computes `hedges_g()` or `cliffs_delta()`; writes `reports/tables/{metric}_stats.csv` with all StatsTable columns from `data-model.md`; if n_seeds == 1, logs warning "CI cannot be computed with n_seeds=1" and sets ci_lower/ci_upper to NaN (depends on T020, T028, T029)
- [x] T031 [US2] Update `scripts/plot/metric_comparison.py` to add 95% CI error bars when n_seeds > 1: import `scripts.stats.ci.bootstrap_ci`; group tidy by `(algorithm, metric)`; compute per-seed means then call `bootstrap_ci` across seeds; add `ax.errorbar()` or `ax.bar(..., yerr=...)` calls; when n_seeds == 1 log warning "n_seeds=1: omitting CI bars" and skip error bars (depends on T020)
- [x] T032 [US2] Update `scripts/run_all.py` to integrate `export_tables.py` as pipeline stage 5: call `scripts.stats.export_tables` after validation, before figures; pass `--significance` flag through if provided; pass `--ci-method` and stats config from `configs/pipeline.yaml` (depends on T026, T030)

**Checkpoint**: User Stories 1 AND 2 independently functional — `reports/tables/` populated with CI metadata; comparison figures show error bars when multiple seeds available

---

## Phase 5: User Story 3 — Structural & Scenario Sensitivity Analysis (Priority: P3)

**Goal**: Researchers can generate structural grouped comparisons and scenario/climate sensitivity plots purely from the canonical tidy dataset, without re-evaluating models.

**Independent Test**: With a tidy dataset containing both on-policy and off-policy algorithms across ≥2 scenarios, run `python -m scripts.plot.make_all --tidy results/tidy/master.parquet --figures structural_grouped,scenario_sensitivity`; verify grouped figures use `on_policy`/`policy_arch` labels; verify single-scenario graceful skip with warning.

### Implementation for User Story 3

- [x] T033 [P] [US3] Create `scripts/plot/structural_grouped.py` with `plot_structural_grouped(tidy_df, out_dir, style_path)`: groups tidy by `on_policy` (True/False) and `policy_arch` (FNN/RNN); produces grouped bar chart for each metric with group labels "On-policy FNN", "On-policy RNN", "Off-policy FNN" etc.; axis labels with units; legend; calls `BaseFigure().save(fig, "structural_grouped", out_dir)`
- [x] T034 [P] [US3] Create `scripts/plot/scenario_sensitivity.py` with `plot_scenario_sensitivity(tidy_df, out_dir, style_path)`: checks `len(tidy_df["scenario"].unique()) >= 2`; if only 1 scenario logs warning "scenario_sensitivity requires ≥2 scenarios — skipping" and returns early without saving; otherwise plots `reward_mean` per scenario per algorithm with CI bars; x-axis "Scenario", y-axis "Mean episodic return (dimensionless)"; calls `BaseFigure().save(fig, "scenario_sensitivity", out_dir)`
- [x] T035 [P] [US3] Create `scripts/plot/cross_climate.py` with `plot_cross_climate(tidy_df, out_dir, style_path)`: checks `len(tidy_df["climate"].unique()) >= 2` (excluding "unknown"); if fewer than 2 known climates, logs warning and returns early; otherwise produces grouped comparison across climate zones; calls `BaseFigure().save(fig, "cross_climate", out_dir)`
- [x] T036 [P] [US3] Create `scripts/plot/radar.py` with `plot_radar(tidy_df, out_dir, style_path)`: computes per-algorithm min-max normalized scores for `reward_mean`, `unmet_kwh_mean` (inverted: lower=better), `diesel_liters_mean` (inverted), `battery_cycles_mean`; plots polar axes radar chart with one line per algorithm using `ALGO_COLORS`; axis labels per metric; legend; calls `fig.savefig(out_dir / "radar.png")` and `.pdf` directly (polar axis incompatible with `BaseFigure` assertion on single-axis legend); warns in code comment that polar plots bypass `BaseFigure.save()` assertion
- [x] T037 [P] [US3] Create `scripts/plot/time_series.py` with `plot_time_series(rollout_logs_dir, run_id, out_dir, style_path)`: reads step-level rollout log CSV from `rollout_logs_dir/{run_id}/rollout.csv` (columns: step, soc, e_solar, e_load, e_diesel, unmet_kwh); plots multi-panel time-series: SOC (y: "SOC (0–1)"), solar vs load (y: "Energy (kWh)"), diesel output (y: "Diesel output (kWh)"); x-axis "Simulation step"; calls `BaseFigure().save(fig, f"time_series_{run_id}", out_dir)`; gracefully logs "rollout log not found for run_id={run_id}" and skips if file missing
- [x] T038 [P] [US3] Create `scripts/plot/diesel_stability.py` with `plot_diesel_stability(rollout_logs_dir, run_ids, out_dir, style_path)`: reads step-level diesel on/off state from rollout logs; plots step-function (staircase) of diesel binary state per episode per algorithm; x-axis "Step", y-axis "Diesel on/off"; legend per algorithm using `ALGO_COLORS`; calls `BaseFigure().save(fig, "diesel_stability", out_dir)`; gracefully skips with warning if rollout logs missing
- [x] T039 [US3] Update `scripts/plot/make_all.py` to register the 6 new figure IDs: `radar`, `scenario_sensitivity`, `cross_climate`, `structural_grouped`, `time_series`, `diesel_stability`; route `time_series` and `diesel_stability` to read from `--rollout-logs` directory if provided, otherwise skip with warning; update `--figures all` to include all 10 IDs (depends on T033, T034, T035, T036, T037, T038)

**Checkpoint**: All User Stories independently functional — full 10-figure suite available

---

## Phase N: Polish & Cross-Cutting Concerns

**Purpose**: Finalize outputs, edge cases, and run validation against existing repo data

- [x] T040 [P] Add `results/` and `reports/figures/` and `reports/tables/` lines to `.gitignore`; preserve all existing entries
- [x] T041 Add `run_report.md` generation to `scripts/run_all.py` stage 7: write `reports/run_report.md` with timestamp_utc, git_commit, list of run_ids evaluated, validation result (pass/fail), figures generated, stats tables written
- [x] T042 [P] Run quickstart.md smoke test: execute `python -m scripts.run_all --algorithms sac,ddpg,rppo,tqc --seeds 42 --eval-episodes 10` on existing repo data; confirm exit 0, `results/tidy/master.parquet` written, 4 PNG+PDF pairs in `reports/figures/`
- [x] T043 [P] Validate reproducibility per SC-002: run `python -m scripts.plot.make_all --tidy results/tidy/master.parquet` twice; compare `md5sum reports/figures/*.png` between runs; confirm identical hashes

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories
- **User Story 1 (Phase 3)**: Depends on Foundational (Phase 2) completion
- **User Story 2 (Phase 4)**: Depends on US1 (Phase 3) completion
- **User Story 3 (Phase 5)**: Depends on Foundational (Phase 2) — can start after Phase 2, but figures integrate into `make_all.py` which is completed in US1
- **Polish (Phase N)**: Depends on all user story phases complete

### User Story Dependencies

- **US1 (P1)**: Depends only on Foundational. No dependency on US2 or US3.
- **US2 (P2)**: Depends on US1 (exports_tables.py calls ci.py from US1; metric_comparison.py updated in-place). Independently testable with multi-seed tidy data.
- **US3 (P3)**: Depends on Foundational. Can be developed independently of US2 but shares `make_all.py` with US1 (T039 updates T025). If US1 is complete, US3 plot modules can be developed in parallel with US2.

### Within Each User Story

- Models/registries before services (T008 → T013, T014)
- Atomic modules before aggregators (T015–T018 → T019; T021–T024 → T025)
- Individual components before orchestrator (T013, T014, T019, T020, T025 → T026)

### Parallel Opportunities

All tasks marked [P] within the same phase can run simultaneously. Key parallel opportunities:

- **Phase 2**: T004–T009 can all be launched together (7 tasks, all different files)
- **Phase 3 eval cluster**: T012, T013, T014 can all run in parallel (3 different files)
- **Phase 3 validate cluster**: T015, T016, T017, T018 can all run in parallel (4 different files)
- **Phase 3 figures cluster**: T021, T022, T023, T024 can all run in parallel (4 different files)
- **Phase 4**: T028, T029, T031 can run in parallel before T030
- **Phase 5**: T033–T038 can all run in parallel (6 different figure files)

---

## Parallel Examples

### Phase 3 — eval + tidy modules (launch together after Phase 2)

```bash
Task: "Create scripts/eval/collect_runs.py (T012)"
Task: "Create scripts/eval/run_eval.py (T013)"
Task: "Create scripts/eval/build_tidy.py (T014)"
```

### Phase 3 — validate modules (launch together)

```bash
Task: "Create scripts/validate/check_numeric.py (T015)"
Task: "Create scripts/validate/check_schema.py (T016)"
Task: "Create scripts/validate/check_energy_balance.py (T017)"
Task: "Create scripts/validate/check_episode_consistency.py (T018)"
```

### Phase 3 — MVP figures (launch together)

```bash
Task: "Create scripts/plot/metric_comparison.py (T021)"
Task: "Create scripts/plot/learning_curves.py (T022)"
Task: "Create scripts/plot/seed_variability.py (T023)"
Task: "Create scripts/plot/pareto.py (T024)"
```

### Phase 5 — extended figures (launch together after Phase 2)

```bash
Task: "Create scripts/plot/structural_grouped.py (T033)"
Task: "Create scripts/plot/scenario_sensitivity.py (T034)"
Task: "Create scripts/plot/cross_climate.py (T035)"
Task: "Create scripts/plot/radar.py (T036)"
Task: "Create scripts/plot/time_series.py (T037)"
Task: "Create scripts/plot/diesel_stability.py (T038)"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup (T001–T003)
2. Complete Phase 2: Foundational (T004–T011) — CRITICAL: blocks all stories
3. Complete Phase 3 eval cluster in parallel: T012, T013, T014
4. Complete Phase 3 validate cluster in parallel: T015–T018, then T019
5. Complete Phase 3 stats: T020
6. Complete Phase 3 figures cluster in parallel: T021–T024, then T025
7. Complete Phase 3 orchestration: T026, T027
8. **STOP and VALIDATE**: `python -m scripts.run_all --algorithms sac,ddpg,rppo,tqc --seeds 42 --eval-episodes 10`
9. Confirm SC-001, SC-002, SC-003, SC-006 pass

### Incremental Delivery

1. MVP (Phase 1–3) → validate SC-001 through SC-003, SC-006
2. Add US2 (Phase 4) → validate SC-004 (CI columns in stats tables)
3. Add US3 (Phase 5) → validate SC-005 (all 10 figure pairs)
4. Polish (Phase N) → final smoke test + reproducibility confirmation

### Parallel Team Strategy

With multiple developers after Foundational complete:

- **Developer A**: Phase 3 eval modules (T012–T014)
- **Developer B**: Phase 3 validate modules (T015–T019)
- **Developer C**: Phase 3 figure modules (T021–T024) + stats (T020)
- After Phase 3: Developer A starts Phase 4, Developer C starts Phase 5

---

## Notes

- [P] tasks = different files, no dependencies on incomplete tasks in same phase
- [USn] label maps each task to its user story for traceability
- T013 reuses algo-loading block from `scripts/evaluate.py` lines 23–70 — do not rewrite from scratch
- T022 extracts smoothed-returns logic from `scripts/plot_results.py` — review that file before implementing
- T036 (radar) bypasses `BaseFigure.save()` assertion because polar axes require special legend handling — this is intentional and must be noted in a code comment
- `diesel_toggle_count` and `diesel_starts_count` are null-safe throughout — never treat null as 0
- `results/` and `reports/` directories are gitignored; do not commit output files
- Commit after each task or logical group; use conventional commits format
