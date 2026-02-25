"""
time_series: Figure 5 — appendix state/flow time series for one run.

Reads step-level rollout log from rollout_logs_dir/{run_id}/rollout.csv.
Expected columns: step, soc, e_solar, e_load, e_diesel, unmet_kwh
If the file is missing, logs a warning and skips without error.
"""
from __future__ import annotations
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot._base import BaseFigure

logger = logging.getLogger(__name__)
_BASE = BaseFigure()


def plot_time_series(
    rollout_logs_dir: Path | str,
    run_id: str,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Plot multi-panel time series for a single run's rollout log.

    Parameters
    ----------
    rollout_logs_dir : root directory containing {run_id}/rollout.csv
    run_id           : specific run to plot
    out_dir          : directory to write time_series_{run_id}.{png,pdf}
    style_path       : path to style.mplstyle
    """
    rollout_logs_dir = Path(rollout_logs_dir)
    out_dir = Path(out_dir)

    log_path = rollout_logs_dir / run_id / "rollout.csv"
    if not log_path.exists():
        logger.warning("rollout log not found for run_id=%s (expected %s)", run_id, log_path)
        return

    if style_path is not None:
        plt.style.use(str(style_path))

    try:
        df = pd.read_csv(log_path)
    except Exception as e:
        logger.warning("Could not read rollout log for run_id=%s: %s", run_id, e)
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # Panel 1: SOC
    ax0 = axes[0]
    if "soc" in df.columns:
        ax0.plot(df["step"], df["soc"], color="#4C72B0")
    ax0.set_ylabel("SOC (0–1)")
    ax0.set_xlabel("Simulation step")
    handles0 = [plt.Line2D([0], [0], color="#4C72B0", label="SOC")]
    ax0.legend(handles=handles0)

    # Panel 2: Solar vs load
    ax1 = axes[1]
    if "e_solar" in df.columns:
        ax1.plot(df["step"], df["e_solar"], color="#55A868", label="Solar")
    if "e_load" in df.columns:
        ax1.plot(df["step"], df["e_load"], color="#C44E52", label="Load")
    ax1.set_ylabel("Energy (kWh)")
    ax1.set_xlabel("Simulation step")
    ax1.legend()

    # Panel 3: Diesel output
    ax2 = axes[2]
    if "e_diesel" in df.columns:
        ax2.plot(df["step"], df["e_diesel"], color="#937860", label="Diesel")
    ax2.set_ylabel("Diesel output (kWh)")
    ax2.set_xlabel("Simulation step")
    ax2.legend()

    fig.suptitle(f"Time Series: {run_id}", fontsize=12)
    fig.tight_layout()

    _BASE.save(fig, f"time_series_{run_id}", out_dir)
