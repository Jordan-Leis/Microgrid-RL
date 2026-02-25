"""
BaseFigure: enforces figure contract (axis labels + legend) and saves PNG + PDF.
All figure modules MUST use BaseFigure.save() to guarantee Constitution Principle V.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt


class BaseFigure:
    """Saves a matplotlib Figure as both PNG and PDF after validating labels."""

    def save(self, fig: plt.Figure, name: str, out_dir: Path) -> None:
        """Save figure as <name>.png and <name>.pdf under out_dir.

        Asserts:
        - x-axis label is set and non-empty
        - y-axis label is set and non-empty
        - at least one legend is present

        Args:
            fig: The matplotlib Figure to save.
            name: Base filename (no extension).
            out_dir: Output directory (created if absent).
        """
        out_dir = Path(out_dir)
        ax = fig.axes[0]

        assert ax.get_xlabel(), (
            f"Figure '{name}': x-axis label is missing. "
            "Set ax.set_xlabel() with units before calling save()."
        )
        assert ax.get_ylabel(), (
            f"Figure '{name}': y-axis label is missing. "
            "Set ax.set_ylabel() with units before calling save()."
        )
        assert ax.get_legend() is not None, (
            f"Figure '{name}': legend is missing. "
            "Call ax.legend() before calling save()."
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png")
        fig.savefig(out_dir / f"{name}.pdf")
        plt.close(fig)
