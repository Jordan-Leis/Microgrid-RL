"""
check_episode_consistency: Checks that episode lengths are consistent within
each scenario group across runs.

Issues warnings (not hard errors) for mismatched episode lengths.
Returns a list of warning strings. Empty list means all clear.
"""
from __future__ import annotations
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def check_episode_consistency(raw_dir: Path) -> list[str]:
    """
    Read episode_length from all eval_episodes.csv files, group by scenario
    (inferred from run_id prefix), and warn if lengths differ within a group.

    Returns a list of warning strings of the form:
    "Episode length inconsistency for scenario {scenario}: {run_ids}"
    Empty list means all episode lengths are consistent.
    """
    warnings: list[str] = []

    # Collect (run_id, scenario, set_of_episode_lengths)
    import re
    _RUN_RE = re.compile(r"^([a-z0-9]+)_(.+)_(\d+)$")

    scenario_lengths: dict[str, dict[str, set[int]]] = {}

    for ep_csv in sorted(raw_dir.glob("*/eval_episodes.csv")):
        run_id = ep_csv.parent.name
        m = _RUN_RE.match(run_id)
        scenario = m.group(2) if m else "unknown"

        try:
            df = pd.read_csv(ep_csv, usecols=["episode_length"])
        except Exception as e:
            logger.warning("Could not read episode_length from %s: %s", ep_csv, e)
            continue

        lengths = set(df["episode_length"].dropna().astype(int).tolist())

        if scenario not in scenario_lengths:
            scenario_lengths[scenario] = {}
        scenario_lengths[scenario][run_id] = lengths

    # Warn if any scenario group has inconsistent episode lengths
    for scenario, run_map in scenario_lengths.items():
        # Flatten all unique length sets
        all_lengths: set[int] = set()
        for lengths in run_map.values():
            all_lengths.update(lengths)

        if len(all_lengths) > 1:
            run_ids = ", ".join(sorted(run_map.keys()))
            warnings.append(
                f"Episode length inconsistency for scenario {scenario}: {run_ids}"
                f" (lengths seen: {sorted(all_lengths)})"
            )

    return warnings
