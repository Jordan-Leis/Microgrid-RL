"""
location_comparison: Figure — same metrics as metric_comparison, but bars are split
by location so you can see how each algorithm performs across different regions.

Layout: 2×2 subplots (one per metric), x-axis = algorithm, grouped bars = location.
Requires ≥2 distinct locations. If only 1 location, logs a warning and skips.
"""
from __future__ import annotations
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER
from scripts.plot._base import BaseFigure

logger = logging.getLogger(__name__)

_METRICS = [
    ("reward_mean",         "Mean episodic return"),
    ("unmet_kwh_mean",      "Mean unmet load (kWh)"),
    ("diesel_liters_mean",  "Mean diesel consumption (L)"),
    ("battery_cycles_mean", "Mean battery cycles (EFC)"),
]

# Short display names for each known region string
_REGION_SHORT: dict[str, str] = {
    "West Africa / Sahel":          "Niamey",
    "West Africa / Savanna":        "Kumasi",
    "Central Africa / Rainforest":  "Libreville",
    "East Africa / Horn":           "Addis Ababa",
    "West Africa / Coastal":        "Dakar",
    "East Africa":                  "Nairobi",
}

# Distinct location colours (tab10 palette slice)
_LOC_PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
    "#fabed4", "#469990",
]

_BASE = BaseFigure()


def plot_location_comparison(
    tidy_df: pd.DataFrame,
    out_dir: Path,
    style_path: Path | str | None = None,
) -> None:
    """
    Generate a 2×2 grouped bar chart where each algorithm's bar group is split by location.

    Parameters
    ----------
    tidy_df    : master.parquet loaded as a DataFrame (one row per run)
    out_dir    : directory to write location_comparison.{png,pdf}
    style_path : path to style.mplstyle (None = use current style)
    """
    if style_path is not None:
        plt.style.use(str(style_path))

    # Need a region column
    if "region" not in tidy_df.columns:
        logger.warning("location_comparison: 'region' column missing — skipping")
        return

    regions = sorted(tidy_df["region"].dropna().unique().tolist())
    if len(regions) < 2:
        logger.warning(
            "location_comparison requires ≥2 locations — skipping (only %d found: %s)",
            len(regions), regions
        )
        return

    # Short labels
    loc_labels = [_REGION_SHORT.get(r, r.split("/")[-1].strip()) for r in regions]
    loc_colors = {r: _LOC_PALETTE[i % len(_LOC_PALETTE)] for i, r in enumerate(regions)}

    algos_in_data = tidy_df["algorithm"].dropna().unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    n_algos = len(algos)
    n_locs  = len(regions)
    width   = 0.8 / n_locs          # bar width so all locations fit within one algo slot
    x       = np.arange(n_algos)

    fig, axes = plt.subplots(2, 2, figsize=(max(10, n_algos * n_locs * 0.8 + 2), 8))
    axes_flat = axes.flatten()

    for ax, (col, ylabel) in zip(axes_flat, _METRICS):
        if col not in tidy_df.columns:
            ax.set_visible(False)
            continue

        for li, (region, label) in enumerate(zip(regions, loc_labels)):
            offsets = (li - (n_locs - 1) / 2) * width
            heights = []
            for algo in algos:
                mask = (tidy_df["algorithm"] == algo) & (tidy_df["region"] == region)
                vals = tidy_df.loc[mask, col].dropna().tolist()
                heights.append(np.mean(vals) if vals else float("nan"))

            ax.bar(
                x + offsets, heights,
                width=width * 0.9,
                color=loc_colors[region],
                label=label,
                alpha=0.85,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(algos)
        ax.set_xlabel("Algorithm")
        ax.set_ylabel(ylabel)
        ax.legend(title="Location", fontsize=8, title_fontsize=8)

    fig.suptitle("Algorithm Performance by Location", fontsize=13)
    fig.tight_layout()
    _BASE.save(fig, "location_comparison", Path(out_dir))
