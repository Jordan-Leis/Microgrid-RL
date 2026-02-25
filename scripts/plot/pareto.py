"""
pareto: Figure 9 — Pareto frontier scatter plot of unmet load vs diesel consumption.

Each point is one run_id, coloured by algorithm.
Lower-left region is preferred (less unmet load AND less diesel).
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure

_BASE = BaseFigure()


def plot_pareto(
    tidy_df: pd.DataFrame,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Generate a scatter plot of unmet_kwh_mean vs diesel_liters_mean per run_id.

    Parameters
    ----------
    tidy_df    : master.parquet loaded as a DataFrame
    out_dir    : directory to write pareto.{png,pdf}
    style_path : path to style.mplstyle (None = use current style)
    """
    out_dir = Path(out_dir)

    if style_path is not None:
        plt.style.use(str(style_path))

    algos_in_data = tidy_df["algorithm"].unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    fig, ax = plt.subplots(figsize=(8, 6))

    for algo in algos:
        sub = tidy_df[tidy_df["algorithm"] == algo]
        if sub.empty:
            continue
        ax.scatter(
            sub["unmet_kwh_mean"],
            sub["diesel_liters_mean"],
            label=algo,
            color=ALGO_COLORS.get(algo, "#888888"),
            s=80,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )

    ax.set_xlabel("Unmet load (kWh)")
    ax.set_ylabel("Diesel consumption (L)")
    ax.legend()
    fig.tight_layout()

    _BASE.save(fig, "pareto", out_dir)
