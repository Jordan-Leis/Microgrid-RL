"""
cross_climate: Figure 10 — cross-climate generalization comparison.

Requires ≥2 distinct known climate zones in the tidy dataset.
If fewer than 2 known climates present, logs a warning and skips.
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


def plot_cross_climate(
    tidy_df: pd.DataFrame,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Plot reward_mean per climate zone per algorithm.

    Parameters
    ----------
    tidy_df    : master.parquet as a DataFrame
    out_dir    : directory to write cross_climate.{png,pdf}
    style_path : path to style.mplstyle
    """
    out_dir = Path(out_dir)

    known_climates = [c for c in tidy_df["climate"].unique() if c != "unknown"]
    if len(known_climates) < 2:
        logger.warning(
            "cross_climate requires ≥2 known climate zones — skipping "
            "(known climates found: %s)", known_climates
        )
        return

    if style_path is not None:
        plt.style.use(str(style_path))

    df = tidy_df[tidy_df["climate"] != "unknown"].copy()

    algos_in_data = df["algorithm"].unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    climates = sorted(known_climates)
    x = list(range(len(climates)))
    bar_width = 0.8 / max(len(algos), 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, algo in enumerate(algos):
        means = [
            df.loc[(df["algorithm"] == algo) & (df["climate"] == c), "reward_mean"].mean()
            for c in climates
        ]
        offsets = [xi - 0.4 + (i + 0.5) * bar_width for xi in x]
        ax.bar(offsets, means, width=bar_width,
               color=ALGO_COLORS.get(algo, "#888888"), label=algo, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(climates, rotation=15, ha="right")
    ax.set_xlabel("Climate zone")
    ax.set_ylabel("Mean episodic return (dimensionless)")
    ax.legend()
    fig.tight_layout()

    _BASE.save(fig, "cross_climate", out_dir)
