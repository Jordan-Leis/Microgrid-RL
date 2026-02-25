"""
radar: Figure 2 — normalized multi-metric radar chart.

Computes per-algorithm min-max normalized scores across four metrics.
Lower-is-better metrics (unmet_kwh, diesel_liters) are inverted so that
larger area on the radar always means better performance.

NOTE: Polar axes require special legend handling and are incompatible with
the BaseFigure.save() assertion on single-axis legends. This figure saves
PNG+PDF directly, bypassing BaseFigure.save() intentionally.
"""
from __future__ import annotations
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.plot import ALGO_COLORS, ALGO_ORDER

logger = logging.getLogger(__name__)

_METRICS = [
    ("reward_mean",         "Return",          False),  # higher = better
    ("unmet_kwh_mean",      "Unmet load",      True),   # lower = better → invert
    ("diesel_liters_mean",  "Diesel",          True),   # lower = better → invert
    ("battery_cycles_mean", "Battery cycles",  False),  # higher = better
]


def plot_radar(
    tidy_df: pd.DataFrame,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Generate a polar-axes radar chart comparing algorithms across metrics.

    Parameters
    ----------
    tidy_df    : master.parquet as a DataFrame
    out_dir    : directory to write radar.{png,pdf}
    style_path : path to style.mplstyle

    NOTE: This figure bypasses BaseFigure.save() because polar axes have
    different legend positioning semantics.
    """
    out_dir = Path(out_dir)

    if style_path is not None:
        plt.style.use(str(style_path))

    algos_in_data = tidy_df["algorithm"].unique().tolist()
    algos = [a for a in ALGO_ORDER if a in algos_in_data]
    algos += sorted(a for a in algos_in_data if a not in algos)

    # Build per-algorithm mean scores
    scores: dict[str, list[float]] = {}
    for algo in algos:
        sub = tidy_df[tidy_df["algorithm"] == algo]
        row = []
        for col, _label, invert in _METRICS:
            if col not in tidy_df.columns:
                row.append(float("nan"))
            else:
                v = float(sub[col].mean()) if not sub.empty else float("nan")
                row.append(v)
        scores[algo] = row

    # Min-max normalise across all algorithms per metric
    n_metrics = len(_METRICS)
    algo_list = list(scores.keys())
    raw = np.array([scores[a] for a in algo_list], dtype=float)  # shape (n_algos, n_metrics)

    normed = np.zeros_like(raw)
    for j in range(n_metrics):
        col_vals = raw[:, j]
        finite = col_vals[np.isfinite(col_vals)]
        if len(finite) == 0:
            continue
        vmin, vmax = finite.min(), finite.max()
        if vmax == vmin:
            normed[:, j] = 0.5
        else:
            normed[:, j] = (col_vals - vmin) / (vmax - vmin)
        # Invert lower-is-better metrics
        if _METRICS[j][2]:
            normed[:, j] = 1.0 - normed[:, j]

    # Radar setup
    labels = [m[1] for m in _METRICS]
    angles = [n * 2 * math.pi / n_metrics for n in range(n_metrics)]
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})

    for i, algo in enumerate(algo_list):
        vals = normed[i].tolist()
        vals += vals[:1]  # close
        ax.plot(angles, vals, label=algo, color=ALGO_COLORS.get(algo, "#888888"), linewidth=1.5)
        ax.fill(angles, vals, color=ALGO_COLORS.get(algo, "#888888"), alpha=0.1)

    ax.set_thetagrids([a * 180 / math.pi for a in angles[:-1]], labels)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    fig.suptitle("Multi-metric Radar: Normalized Performance", fontsize=12)
    fig.tight_layout()

    # Direct save — bypasses BaseFigure assertion (polar axes, external legend)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "radar.png")
    fig.savefig(out_dir / "radar.pdf")
    plt.close(fig)
    logger.info("Generated radar → %s", out_dir)
