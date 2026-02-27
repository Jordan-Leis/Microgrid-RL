"""
learning_curves: Figure 3 — episodic return vs training timestep.

Reads outputs/metrics/{run_id}/metrics.csv for each discovered run,
applies rolling-mean smoothing (window=20), and plots one line per
algorithm coloured by ALGO_COLORS.
"""
from __future__ import annotations
import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure

logger = logging.getLogger(__name__)

_RUN_RE = re.compile(r"^([a-z0-9]+)_(.+)_(\d+)$")
_BASE = BaseFigure()

_SMOOTH_WINDOW = 20


def _smooth(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean with min_periods=1 (matches plot_results.py logic)."""
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=1).mean()


def plot_learning_curves(
    metrics_root: Path | str,
    out_dir: Path | str,
    style_path: Path | str | None = None,
    smooth_window: int = _SMOOTH_WINDOW,
) -> None:
    """
    Plot smoothed mean episodic return vs training timestep for all runs.

    Parameters
    ----------
    metrics_root : root directory containing {run_id}/ subdirs with metrics.csv
                   (typically outputs/metrics/)
    out_dir      : directory to write learning_curves.{png,pdf}
    style_path   : path to style.mplstyle (None = use current style)
    smooth_window: rolling average window size (default 20)
    """
    metrics_root = Path(metrics_root)
    out_dir = Path(out_dir)

    if style_path is not None:
        plt.style.use(str(style_path))

    # Collect one smoothed series per algorithm (average across seeds if multiple)
    algo_series: dict[str, list[pd.DataFrame]] = {}

    for run_dir in sorted(metrics_root.iterdir()):
        if not run_dir.is_dir():
            continue
        m = _RUN_RE.match(run_dir.name)
        if not m:
            continue
        algo = m.group(1)

        csv_path = run_dir / "metrics.csv"
        if not csv_path.exists():
            logger.warning("metrics.csv not found for run %s — skipping", run_dir.name)
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            logger.warning("Could not read %s: %s", csv_path, e)
            continue

        if "timestep" not in df.columns or "mean_reward" not in df.columns:
            logger.warning(
                "metrics.csv for %s missing 'timestep' or 'mean_reward' — skipping",
                run_dir.name,
            )
            continue

        sub = df[["timestep", "mean_reward"]].dropna().sort_values("timestep")
        algo_series.setdefault(algo, []).append(sub)

    if not algo_series:
        logger.warning("No metrics.csv data found under %s — skipping learning_curves", metrics_root)
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    algos = [a for a in ALGO_ORDER if a in algo_series]
    algos += sorted(a for a in algo_series if a not in algos)

    for algo in algos:
        frames = algo_series[algo]
        if not frames:
            continue

        if len(frames) == 1:
            sub = frames[0]
            y = _smooth(sub["mean_reward"], smooth_window)
            ax.plot(
                sub["timestep"].values,
                y.values,
                label=algo,
                color=ALGO_COLORS.get(algo, "#888888"),
            )
        else:
            # Average across seeds on a common timestep index
            merged = frames[0].set_index("timestep")[["mean_reward"]]
            for i, f in enumerate(frames[1:], start=1):
                merged = merged.join(f.set_index("timestep")[["mean_reward"]], how="outer", rsuffix=f"_{i}")
            mean_y = merged.mean(axis=1)
            mean_y_smoothed = _smooth(mean_y, smooth_window)
            ax.plot(
                mean_y_smoothed.index.values,
                mean_y_smoothed.values,
                label=algo,
                color=ALGO_COLORS.get(algo, "#888888"),
            )

    ax.set_xlabel("Training timestep")
    ax.set_ylabel("Mean episodic return (dimensionless)")
    ax.legend()
    fig.tight_layout()

    _BASE.save(fig, "learning_curves", out_dir)
