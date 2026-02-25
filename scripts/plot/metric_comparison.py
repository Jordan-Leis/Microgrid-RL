"""
metric_comparison: Figure 1 — per-metric grouped bar chart comparing algorithms.

Produces one subplot per metric (reward, unmet_kwh, diesel_liters, battery_cycles)
with one bar per algorithm, coloured by ALGO_COLORS.
When n_seeds > 1 for an algorithm, 95% bootstrap CI error bars are added.
"""
from __future__ import annotations
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure
from scripts.stats.ci import bootstrap_ci

logger = logging.getLogger(__name__)

_METRICS = [
    ("reward_mean",         "Mean episodic return (dimensionless)"),
    ("unmet_kwh_mean",      "Mean unmet load (kWh)"),
    ("diesel_liters_mean",  "Mean diesel consumption (L)"),
    ("battery_cycles_mean", "Mean battery cycles (EFC)"),
]

_BASE = BaseFigure()


def plot_metric_comparison(
    tidy_df: pd.DataFrame,
    out_dir: Path,
    style_path: Path | str | None = None,
) -> None:
    """
    Generate a 2×2 grouped bar chart for the four canonical metrics.

    Parameters
    ----------
    tidy_df    : master.parquet loaded as a DataFrame (one row per run)
    out_dir    : directory to write metric_comparison.{png,pdf}
    style_path : path to style.mplstyle (None = use current style)
    """
    if style_path is not None:
        plt.style.use(str(style_path))

    # Order algorithms as defined, then any extras alphabetically
    algos_in_data = tidy_df["algorithm"].unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes_flat = axes.flatten()

    for ax, (col, ylabel) in zip(axes_flat, _METRICS):
        if col not in tidy_df.columns:
            ax.set_visible(False)
            continue

        means = []
        yerr_lo = []
        yerr_hi = []
        for a in algos:
            vals = tidy_df.loc[tidy_df["algorithm"] == a, col].dropna().tolist()
            m = sum(vals) / len(vals) if vals else float("nan")
            means.append(m)
            if len(vals) > 1:
                ci_lo, ci_hi = bootstrap_ci(vals)
                yerr_lo.append(m - ci_lo)
                yerr_hi.append(ci_hi - m)
            else:
                if len(vals) == 1:
                    logger.warning(
                        "n_seeds=1 for algorithm=%s metric=%s: omitting CI bars", a, col
                    )
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)

        colors = [ALGO_COLORS.get(a, "#888888") for a in algos]
        has_ci = any(lo > 0 or hi > 0 for lo, hi in zip(yerr_lo, yerr_hi))
        yerr_arr = [yerr_lo, yerr_hi] if has_ci else None

        ax.bar(algos, means, color=colors, yerr=yerr_arr, capsize=4, error_kw={"elinewidth": 1.2})
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(ylabel)

        # Minimal legend: one patch per algorithm (placed once on the figure)
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=ALGO_COLORS.get(a, "#888888"), label=a)
            for a in algos
        ]
        ax.legend(handles=handles, fontsize=8)

    fig.suptitle("Algorithm Metric Comparison", fontsize=13)
    fig.tight_layout()

    # BaseFigure.save validates the first axis only — use axes_flat[0] as the check axis
    _BASE.save(fig, "metric_comparison", Path(out_dir))
