"""
diesel_stability: Figure 6 — diesel on/off step-function per algorithm.

Reads step-level diesel state from rollout_logs_dir/{run_id}/rollout.csv.
Expects a 'diesel_on' column (bool/int). Plots one staircase line per algorithm.
If rollout logs are missing, logs a warning and skips gracefully.
"""
from __future__ import annotations
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure

import re

_RUN_RE = re.compile(r"^([a-z0-9]+)_(.+)_(\d+)$")
logger = logging.getLogger(__name__)
_BASE = BaseFigure()


def plot_diesel_stability(
    rollout_logs_dir: Path | str,
    run_ids: list[str],
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Plot diesel on/off staircase per algorithm from rollout logs.

    Parameters
    ----------
    rollout_logs_dir : root directory containing {run_id}/rollout.csv
    run_ids          : list of run_ids to include (one per algorithm)
    out_dir          : directory to write diesel_stability.{png,pdf}
    style_path       : path to style.mplstyle
    """
    rollout_logs_dir = Path(rollout_logs_dir)
    out_dir = Path(out_dir)

    if style_path is not None:
        plt.style.use(str(style_path))

    fig, ax = plt.subplots(figsize=(12, 5))
    plotted = 0

    # Respect ALGO_ORDER
    ordered_run_ids = sorted(
        run_ids,
        key=lambda r: (
            ALGO_ORDER.index(_RUN_RE.match(r).group(1))
            if _RUN_RE.match(r) and _RUN_RE.match(r).group(1) in ALGO_ORDER
            else 99
        )
    )

    for run_id in ordered_run_ids:
        log_path = rollout_logs_dir / run_id / "rollout.csv"
        if not log_path.exists():
            logger.warning("Rollout log not found for run_id=%s — skipping", run_id)
            continue

        try:
            df = pd.read_csv(log_path)
        except Exception as e:
            logger.warning("Could not read rollout log for run_id=%s: %s", run_id, e)
            continue

        if "diesel_on" not in df.columns:
            logger.warning("'diesel_on' column missing in rollout log for %s — skipping", run_id)
            continue

        m = _RUN_RE.match(run_id)
        algo = m.group(1) if m else run_id

        ax.step(
            df["step"] if "step" in df.columns else range(len(df)),
            df["diesel_on"].astype(int),
            label=algo,
            color=ALGO_COLORS.get(algo, "#888888"),
            where="post",
            linewidth=1.2,
            alpha=0.85,
        )
        plotted += 1

    if plotted == 0:
        logger.warning("No rollout logs with 'diesel_on' found — skipping diesel_stability")
        plt.close(fig)
        return

    ax.set_xlabel("Step")
    ax.set_ylabel("Diesel on/off")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Off", "On"])
    ax.legend()
    fig.tight_layout()

    _BASE.save(fig, "diesel_stability", out_dir)
