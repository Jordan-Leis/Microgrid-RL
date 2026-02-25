"""
scenario_sensitivity: Figure 4 — reward per scenario per algorithm.

Requires ≥2 distinct scenarios in the tidy dataset.
If only 1 scenario is present, logs a warning and skips without saving.
"""
from __future__ import annotations
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure

logger = logging.getLogger(__name__)
_BASE = BaseFigure()


def plot_scenario_sensitivity(
    tidy_df: pd.DataFrame,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Plot mean episodic return per scenario per algorithm.

    Parameters
    ----------
    tidy_df    : master.parquet as a DataFrame
    out_dir    : directory to write scenario_sensitivity.{png,pdf}
    style_path : path to style.mplstyle
    """
    out_dir = Path(out_dir)

    scenarios = tidy_df["scenario"].unique().tolist()
    if len(scenarios) < 2:
        logger.warning(
            "scenario_sensitivity requires ≥2 scenarios — skipping "
            "(only %d found: %s)", len(scenarios), scenarios
        )
        return

    if style_path is not None:
        plt.style.use(str(style_path))

    algos_in_data = tidy_df["algorithm"].unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = list(range(len(scenarios)))
    bar_width = 0.8 / max(len(algos), 1)

    for i, algo in enumerate(algos):
        means = [
            tidy_df.loc[(tidy_df["algorithm"] == algo) & (tidy_df["scenario"] == s),
                        "reward_mean"].mean()
            for s in scenarios
        ]
        offsets = [xi - 0.4 + (i + 0.5) * bar_width for xi in x]
        ax.bar(offsets, means, width=bar_width,
               color=ALGO_COLORS.get(algo, "#888888"), label=algo, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Mean episodic return (dimensionless)")
    ax.legend()
    fig.tight_layout()

    _BASE.save(fig, "scenario_sensitivity", out_dir)
