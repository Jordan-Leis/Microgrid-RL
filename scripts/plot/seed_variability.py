"""
seed_variability: Figure 8 — per-algorithm boxplots showing spread across seeds.

For each of the four canonical metrics, produces one grouped boxplot with
one box per algorithm, using per-seed *_mean values from the tidy dataset.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure

_METRICS = [
    ("reward_mean",         "Mean episodic return (dimensionless)"),
    ("unmet_kwh_mean",      "Mean unmet load (kWh)"),
    ("diesel_liters_mean",  "Mean diesel consumption (L)"),
    ("battery_cycles_mean", "Mean battery cycles (EFC)"),
]

_BASE = BaseFigure()


def plot_seed_variability(
    tidy_df: pd.DataFrame,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Generate a 2×2 figure of per-algorithm boxplots (one subplot per metric).

    Each box shows the spread of per-seed *_mean values for that algorithm.

    Parameters
    ----------
    tidy_df    : master.parquet loaded as a DataFrame (one row per run/seed)
    out_dir    : directory to write seed_variability.{png,pdf}
    style_path : path to style.mplstyle (None = use current style)
    """
    out_dir = Path(out_dir)

    if style_path is not None:
        plt.style.use(str(style_path))

    algos_in_data = tidy_df["algorithm"].unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes_flat = axes.flatten()

    for ax, (col, ylabel) in zip(axes_flat, _METRICS):
        if col not in tidy_df.columns:
            ax.set_visible(False)
            continue

        data = [tidy_df.loc[tidy_df["algorithm"] == a, col].dropna().tolist() for a in algos]
        colors = [ALGO_COLORS.get(a, "#888888") for a in algos]

        bp = ax.boxplot(data, patch_artist=True, labels=algos)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.set_xlabel("Algorithm")
        ax.set_ylabel(ylabel)

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=ALGO_COLORS.get(a, "#888888"), alpha=0.75, label=a)
            for a in algos
        ]
        ax.legend(handles=handles, fontsize=8)

    fig.suptitle("Seed Variability by Algorithm", fontsize=13)
    fig.tight_layout()

    _BASE.save(fig, "seed_variability", out_dir)
