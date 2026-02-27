"""
run_all: Full pipeline orchestrator.

Runs: eval → tidy → validate → stats → figures → run_report

Exit codes:
  0  All stages complete successfully
  1  Validation failure (NaN, schema, energy-balance)
  2  Missing inputs (no model files, no tidy dataset)
  3  Figure generation error

Usage:
    python -m scripts.run_all
    python -m scripts.run_all --algorithms sac,ddpg,rppo,tqc --seeds 42 --eval-episodes 10
    python -m scripts.run_all --skip-eval --skip-tidy --skip-validate
"""
from __future__ import annotations
import argparse
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _cfg_get(cfg: dict, *keys, default=None):
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _load_pipeline_defaults(config_path: Path) -> dict:
    """
    Load CLI defaults from configs/pipeline.yaml.
    CLI flags still override these values.
    """
    defaults: dict = {}
    if not config_path.exists():
        return defaults
    try:
        cfg = yaml.safe_load(config_path.read_text()) or {}
    except Exception as e:
        logger.warning("Could not parse pipeline config %s: %s", config_path, e)
        return defaults

    algorithms = _cfg_get(cfg, "eval", "algorithms", default=None)
    if isinstance(algorithms, str) and algorithms.lower() == "all":
        algorithms = None
    elif isinstance(algorithms, list):
        algorithms = ",".join(str(a) for a in algorithms)
    seeds = _cfg_get(cfg, "eval", "seeds", default=None)
    if isinstance(seeds, str) and seeds.lower() == "all":
        seeds = None
    elif isinstance(seeds, list):
        seeds = ",".join(str(s) for s in seeds)

    defaults.update({
        "models_root": _cfg_get(cfg, "eval", "models_root", default="outputs/metrics"),
        "algorithms": algorithms,
        "seeds": seeds,
        "eval_episodes": int(_cfg_get(cfg, "eval", "eval_episodes", default=50)),
        "deterministic": bool(_cfg_get(cfg, "eval", "deterministic", default=True)),
        "raw_dir": _cfg_get(
            cfg,
            "eval",
            "out_dir",
            default=_cfg_get(cfg, "tidy", "raw_dir", default="results/raw"),
        ),
        "tidy_dir": _cfg_get(cfg, "tidy", "out_dir", default="results/tidy"),
        "energy_tolerance": float(_cfg_get(cfg, "validate", "energy_tolerance", default=0.05)),
        "variance_threshold": float(_cfg_get(cfg, "validate", "variance_threshold", default=0.5)),
        "significance": bool(_cfg_get(cfg, "stats", "significance", default=False)),
        "ci_method": _cfg_get(cfg, "stats", "ci_method", default="bootstrap"),
        "n_resamples": int(_cfg_get(cfg, "stats", "n_resamples", default=9999)),
        "confidence": float(_cfg_get(cfg, "stats", "confidence", default=0.95)),
        "effect_size": _cfg_get(cfg, "stats", "effect_size", default="hedges_g"),
        "figures": _cfg_get(cfg, "plot", "figures", default="all"),
        "out_dir": _cfg_get(cfg, "plot", "out_dir", default="reports/figures"),
        "style": _cfg_get(cfg, "plot", "style", default="scripts/plot/style.mplstyle"),
    })
    return defaults


def _run_stage(stage_name: str, cmd: list[str]) -> int:
    """Run a pipeline stage as a subprocess. Returns its exit code."""
    logger.info("=== Stage: %s ===", stage_name)
    logger.info("Command: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logger.error("Stage '%s' failed with exit code %d", stage_name, result.returncode)
    else:
        logger.info("Stage '%s' completed successfully", stage_name)
    return result.returncode


def _write_run_report(
    out_path: Path,
    args,
    stages_run: list[str],
    stages_skipped: list[str],
    validation_passed: bool,
    figures_generated: list[str],
) -> None:
    """Write a minimal run report to reports/run_report.md."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        import subprocess as sp
        git_commit = sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_commit = "unknown"

    lines = [
        "# Pipeline Run Report",
        "",
        f"**Timestamp (UTC)**: {timestamp}",
        f"**Git commit**: {git_commit}",
        "",
        "## Stages",
        "",
        "### Run",
        "\n".join(f"- {s}" for s in stages_run) or "- (none)",
        "",
        "### Skipped",
        "\n".join(f"- {s}" for s in stages_skipped) or "- (none)",
        "",
        f"## Validation: {'PASS' if validation_passed else 'FAIL'}",
        "",
        "## Figures Generated",
        "\n".join(f"- {f}" for f in figures_generated) or "- (none)",
        "",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    logger.info("Run report written to %s", out_path)


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="configs/pipeline.yaml",
                     help="Pipeline config YAML (CLI flags override)")
    pre_args, _ = pre.parse_known_args()
    cfg_defaults = _load_pipeline_defaults(Path(pre_args.config))

    p = argparse.ArgumentParser(
        description="Full pipeline orchestrator: eval → tidy → validate → stats → figures",
        parents=[pre],
    )
    # Eval flags (passed through to run_eval)
    p.add_argument("--models-root", default="outputs/metrics")
    p.add_argument("--algorithms", default=None, help="Comma-separated algorithm names")
    p.add_argument("--seeds", default=None, help="Comma-separated seed ints")
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-manifest", default=None)

    # Tidy flags
    p.add_argument("--raw-dir", default="results/raw")
    p.add_argument("--tidy-dir", default="results/tidy")

    # Validate flags
    p.add_argument("--energy-tolerance", type=float, default=0.05)
    p.add_argument("--variance-threshold", type=float, default=0.5)

    # Stats flags
    p.add_argument("--significance", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ci-method", choices=["bootstrap", "se"], default="bootstrap")
    p.add_argument("--n-resamples", type=int, default=9999)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--effect-size", choices=["hedges_g", "cliffs_delta"], default="hedges_g")

    # Figures flags
    p.add_argument("--figures", default="all")
    p.add_argument("--out-dir", default="reports/figures")
    p.add_argument("--style", default="scripts/plot/style.mplstyle")
    p.add_argument("--rollout-logs", default=None)
    p.add_argument("--metrics-root", default="outputs/metrics")

    # Skip flags
    p.add_argument("--skip-eval", action="store_true", default=False)
    p.add_argument("--skip-tidy", action="store_true", default=False)
    p.add_argument("--skip-validate", action="store_true", default=False)
    p.add_argument("--skip-stats", action="store_true", default=False)
    p.add_argument("--skip-figures", action="store_true", default=False)

    p.add_argument("--overwrite", action="store_true", default=False)

    p.set_defaults(**cfg_defaults)
    args = p.parse_args()

    tidy_path = Path(args.tidy_dir) / "master.parquet"
    stages_run: list[str] = []
    stages_skipped: list[str] = []
    validation_passed = True
    figures_generated: list[str] = []

    # ── Stage 1: Evaluate ────────────────────────────────────────────────
    if args.skip_eval:
        logger.info("Skipping evaluation stage (--skip-eval)")
        stages_skipped.append("eval")
    else:
        cmd = [sys.executable, "-m", "scripts.eval.run_eval",
               "--models-root", args.models_root,
               "--eval-episodes", str(args.eval_episodes),
               "--out-dir", args.raw_dir]
        if args.algorithms:
            cmd += ["--algorithms", args.algorithms]
        if args.seeds:
            cmd += ["--seeds", args.seeds]
        if args.run_manifest:
            cmd += ["--run-manifest", args.run_manifest]
        if args.overwrite:
            cmd += ["--overwrite"]
        cmd += ["--deterministic"] if args.deterministic else ["--no-deterministic"]
        if args.rollout_logs:
            cmd += ["--rollout-logs", args.rollout_logs]

        rc = _run_stage("eval", cmd)
        stages_run.append("eval")
        if rc == 2:
            logger.error("No runs found — aborting pipeline")
            sys.exit(2)
        if rc != 0:
            logger.error("Eval stage failed — aborting")
            sys.exit(rc)

    # ── Stage 2: Build tidy dataset ──────────────────────────────────────
    if args.skip_tidy:
        logger.info("Skipping tidy build (--skip-tidy)")
        stages_skipped.append("tidy")
        if not tidy_path.exists():
            logger.error("master.parquet not found at %s and --skip-tidy was set", tidy_path)
            sys.exit(2)
    else:
        cmd = [sys.executable, "-m", "scripts.eval.build_tidy",
               "--raw-dir", args.raw_dir,
               "--out-dir", args.tidy_dir]
        if args.overwrite:
            cmd += ["--overwrite"]

        rc = _run_stage("tidy", cmd)
        stages_run.append("tidy")
        if rc != 0:
            sys.exit(rc)

    # ── Stage 3: Validate ────────────────────────────────────────────────
    if args.skip_validate:
        logger.info("Skipping validation (--skip-validate)")
        stages_skipped.append("validate")
    else:
        cmd = [sys.executable, "-m", "scripts.validate.run_all",
               "--tidy", str(tidy_path),
               "--energy-tolerance", str(args.energy_tolerance),
               "--variance-threshold", str(args.variance_threshold)]
        validate_raw_dir = args.raw_dir
        if validate_raw_dir:
            cmd += ["--raw-dir", validate_raw_dir]
        if args.rollout_logs:
            cmd += ["--rollout-dir", args.rollout_logs]

        rc = _run_stage("validate", cmd)
        stages_run.append("validate")
        if rc != 0:
            validation_passed = False
            _write_run_report(
                Path("reports/run_report.md"),
                args, stages_run, stages_skipped, validation_passed, figures_generated,
            )
            sys.exit(1)

    # ── Stage 4: Stats tables ─────────────────────────────────────────────
    if args.skip_stats:
        logger.info("Skipping stats stage (--skip-stats)")
        stages_skipped.append("stats")
    else:
        try:
            cmd = [sys.executable, "-m", "scripts.stats.export_tables",
                   "--tidy", str(tidy_path),
                   "--out-dir", "reports/tables",
                   "--ci-method", args.ci_method,
                   "--n-resamples", str(args.n_resamples),
                   "--confidence", str(args.confidence),
                   "--effect-size", args.effect_size]
            if args.significance:
                cmd += ["--significance"]
            rc = _run_stage("stats", cmd)
            stages_run.append("stats")
            # Stats failure is non-fatal (warn, don't abort)
            if rc != 0:
                logger.warning("Stats stage exited with code %d — continuing", rc)
        except Exception as e:
            logger.warning("Stats stage not available: %s — continuing", e)
            stages_skipped.append("stats")

    # ── Stage 5: Figures ─────────────────────────────────────────────────
    if args.skip_figures:
        logger.info("Skipping figures (--skip-figures)")
        stages_skipped.append("figures")
    else:
        cmd = [sys.executable, "-m", "scripts.plot.make_all",
               "--tidy", str(tidy_path),
               "--out-dir", args.out_dir,
               "--figures", args.figures,
               "--style", args.style,
               "--metrics-root", args.metrics_root]
        if args.rollout_logs:
            cmd += ["--rollout-logs", args.rollout_logs]
        if args.overwrite:
            cmd += ["--overwrite"]

        rc = _run_stage("figures", cmd)
        stages_run.append("figures")
        if rc == 3:
            _write_run_report(
                Path("reports/run_report.md"),
                args, stages_run, stages_skipped, validation_passed, figures_generated,
            )
            sys.exit(3)
        if rc != 0:
            logger.warning("Figures stage exited with code %d", rc)
        else:
            # Collect generated figure names
            out_dir = Path(args.out_dir)
            if out_dir.exists():
                figures_generated = sorted(p.stem for p in out_dir.glob("*.png"))

    # ── Stage 6: Run report ───────────────────────────────────────────────
    _write_run_report(
        Path("reports/run_report.md"),
        args, stages_run, stages_skipped, validation_passed, figures_generated,
    )

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
