"""
make_all: Generates all requested figure types as PNG + PDF pairs.

MVP figures (Phase 3):
  metric_comparison  — Figure 1: per-metric bar charts
  learning_curves    — Figure 3: episodic return vs timestep
  seed_variability   — Figure 8: per-algorithm boxplots
  pareto             — Figure 9: unmet_kwh vs diesel_liters frontier

Extended figures (Phase 5, registered by T039):
  radar, scenario_sensitivity, time_series, diesel_stability,
  structural_grouped, cross_climate

Usage:
    python -m scripts.plot.make_all --tidy results/tidy/master.parquet
    python -m scripts.plot.make_all --tidy results/tidy/master.parquet \\
        --figures metric_comparison,learning_curves,seed_variability,pareto
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for reproducible rasters
import matplotlib.pyplot as plt
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Registry of MVP figure IDs → (function_name, module_path)
# Extended figures are added by T039 (Phase 5)
_MVP_FIGURES = {"metric_comparison", "learning_curves", "seed_variability", "pareto"}

_FIGURE_REGISTRY: dict[str, str] = {
    # MVP
    "metric_comparison":    "scripts.plot.metric_comparison",
    "learning_curves":      "scripts.plot.learning_curves",
    "seed_variability":     "scripts.plot.seed_variability",
    "pareto":               "scripts.plot.pareto",
    # Extended (Phase 5)
    "location_comparison":  "scripts.plot.location_comparison",
    "radar":                "scripts.plot.radar",
    "scenario_sensitivity": "scripts.plot.scenario_sensitivity",
    "time_series":          "scripts.plot.time_series",
    "diesel_stability":     "scripts.plot.diesel_stability",
    "structural_grouped":   "scripts.plot.structural_grouped",
    "cross_climate":        "scripts.plot.cross_climate",
}

_FUNCTION_MAP: dict[str, str] = {
    "metric_comparison":    "plot_metric_comparison",
    "learning_curves":      "plot_learning_curves",
    "seed_variability":     "plot_seed_variability",
    "pareto":               "plot_pareto",
    "location_comparison":  "plot_location_comparison",
    "radar":                "plot_radar",
    "scenario_sensitivity": "plot_scenario_sensitivity",
    "time_series":          "plot_time_series",
    "diesel_stability":     "plot_diesel_stability",
    "structural_grouped":   "plot_structural_grouped",
    "cross_climate":        "plot_cross_climate",
}

# Figure IDs that require rollout logs (step-level data)
_ROLLOUT_FIGURES = {"time_series", "diesel_stability"}

# Figure IDs that take metrics_root instead of tidy_df
_METRICS_ROOT_FIGURES = {"learning_curves"}


def _load_module_fn(module_path: str, fn_name: str):
    """Dynamically import a plot function."""
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, fn_name)


def run_figure(
    figure_id: str,
    tidy_df: pd.DataFrame,
    out_dir: Path,
    style_path: Path | None,
    metrics_root: Path,
    rollout_logs: Path | None,
    overwrite: bool,
) -> bool:
    """Dispatch one figure. Returns True on success, False on skip/error."""
    out_png = out_dir / f"{figure_id}.png"
    if out_png.exists() and not overwrite:
        logger.info("Skipping %s — already exists (use --overwrite to regenerate)", figure_id)
        return True

    module_path = _FIGURE_REGISTRY.get(figure_id)
    fn_name = _FUNCTION_MAP.get(figure_id)
    if not module_path or not fn_name:
        logger.error("Unknown figure ID: %s", figure_id)
        return False

    # Check rollout log dependency
    if figure_id in _ROLLOUT_FIGURES:
        if rollout_logs is None or not rollout_logs.exists():
            logger.warning(
                "Skipping %s — requires --rollout-logs directory (not provided or missing)",
                figure_id,
            )
            return True  # Skip, not fail

    try:
        fn = _load_module_fn(module_path, fn_name)
    except (ImportError, AttributeError) as e:
        logger.warning("Skipping %s — module not available: %s", figure_id, e)
        return True  # Extended figure not yet implemented — soft skip

    try:
        if figure_id in _METRICS_ROOT_FIGURES:
            fn(metrics_root, out_dir, style_path)
        elif figure_id == "time_series":
            # time_series is called once per run_id (produces per-run files)
            for run_id in tidy_df["run_id"].tolist():
                fn(rollout_logs, run_id, out_dir, style_path)
        elif figure_id == "diesel_stability":
            fn(rollout_logs, tidy_df["run_id"].tolist(), out_dir, style_path)
        else:
            fn(tidy_df, out_dir, style_path)

        logger.info("Generated %s → %s", figure_id, out_dir)
        return True

    except Exception as e:
        logger.error("Failed to generate %s: %s", figure_id, e)
        return False


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate all requested figure types as PNG + PDF pairs"
    )
    p.add_argument("--tidy", required=True, help="Path to master.parquet (or master.csv)")
    p.add_argument("--out-dir", default="reports/figures", help="Output directory")
    p.add_argument(
        "--figures",
        default="all",
        help=(
            "Comma-separated figure IDs, or 'all'. "
            f"Available: {','.join(sorted(_FIGURE_REGISTRY))}"
        ),
    )
    p.add_argument(
        "--style",
        default="scripts/plot/style.mplstyle",
        help="Matplotlib style file path",
    )
    p.add_argument("--overwrite", action="store_true", default=False)
    p.add_argument(
        "--rollout-logs",
        default=None,
        help="Directory of step-level rollout logs (required for time_series, diesel_stability)",
    )
    p.add_argument(
        "--metrics-root",
        default="outputs/metrics",
        help="Root directory with {run_id}/metrics.csv (for learning_curves)",
    )
    args = p.parse_args()

    tidy_path = Path(args.tidy)
    if not tidy_path.exists():
        logger.error(
            "Tidy dataset not found: %s\n"
            "Run 'python -m scripts.eval.build_tidy' first.",
            tidy_path,
        )
        sys.exit(2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    style_path = Path(args.style) if args.style else None

    rollout_logs = Path(args.rollout_logs) if args.rollout_logs else None
    metrics_root = Path(args.metrics_root)

    # Load style
    if style_path and style_path.exists():
        plt.style.use(str(style_path))

    # Load tidy dataset
    if tidy_path.suffix == ".parquet":
        tidy_df = pd.read_parquet(tidy_path)
    else:
        tidy_df = pd.read_csv(tidy_path)

    logger.info("Loaded tidy dataset: %d runs", len(tidy_df))

    # Determine figure list
    if args.figures == "all":
        figure_ids = list(_FIGURE_REGISTRY.keys())
    else:
        figure_ids = [f.strip() for f in args.figures.split(",") if f.strip()]

    unknown = [f for f in figure_ids if f not in _FIGURE_REGISTRY]
    if unknown:
        logger.error("Unknown figure IDs: %s", unknown)
        sys.exit(1)

    n_ok = n_skip = n_fail = 0
    for fig_id in figure_ids:
        ok = run_figure(
            fig_id, tidy_df, out_dir, style_path,
            metrics_root, rollout_logs, args.overwrite,
        )
        if ok:
            n_ok += 1
        else:
            n_fail += 1

    logger.info("Figures: OK=%d  Skip=%d  Failed=%d", n_ok, n_skip, n_fail)
    if n_fail > 0:
        sys.exit(3)


if __name__ == "__main__":
    main()
