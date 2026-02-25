"""
structural_grouped: Figure 7 — grouped bar chart by policy structure.

Groups algorithms by (on_policy, policy_arch) and shows metric averages
for groups: On-policy FNN, On-policy RNN, Off-policy FNN.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot._base import BaseFigure

_METRICS = [
    ("reward_mean",         "Mean episodic return (dimensionless)"),
    ("unmet_kwh_mean",      "Mean unmet load (kWh)"),
    ("diesel_liters_mean",  "Mean diesel consumption (L)"),
    ("battery_cycles_mean", "Mean battery cycles (EFC)"),
]

_GROUP_COLORS = {
    "On-policy FNN":  "#4C72B0",
    "On-policy RNN":  "#C44E52",
    "Off-policy FNN": "#DD8452",
}

_BASE = BaseFigure()


def _group_label(on_policy, policy_arch) -> str:
    prefix = "On-policy" if on_policy else "Off-policy"
    return f"{prefix} {policy_arch}"


def plot_structural_grouped(
    tidy_df: pd.DataFrame,
    out_dir: Path | str,
    style_path: Path | str | None = None,
) -> None:
    """
    Generate a 2×2 figure with one subplot per metric, bars grouped by
    policy structure (on_policy × policy_arch).

    Parameters
    ----------
    tidy_df    : master.parquet as a DataFrame
    out_dir    : directory to write structural_grouped.{png,pdf}
    style_path : path to style.mplstyle
    """
    out_dir = Path(out_dir)

    if style_path is not None:
        plt.style.use(str(style_path))

    df = tidy_df.copy()
    df["group"] = df.apply(
        lambda r: _group_label(r.get("on_policy"), r.get("policy_arch", "FNN")), axis=1
    )
    groups = [g for g in _GROUP_COLORS if g in df["group"].unique()]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes_flat = axes.flatten()

    for ax, (col, ylabel) in zip(axes_flat, _METRICS):
        if col not in df.columns:
            ax.set_visible(False)
            continue

        means = [df.loc[df["group"] == g, col].mean() for g in groups]
        colors = [_GROUP_COLORS.get(g, "#888888") for g in groups]

        ax.bar(groups, means, color=colors)
        ax.set_xlabel("Policy structure")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)

        handles = [
            plt.Rectangle((0, 0), 1, 1, color=_GROUP_COLORS.get(g, "#888888"), label=g)
            for g in groups
        ]
        ax.legend(handles=handles, fontsize=8)

    fig.suptitle("Structural Comparison: On/Off-policy × FNN/RNN", fontsize=13)
    fig.tight_layout()

    _BASE.save(fig, "structural_grouped", out_dir)
