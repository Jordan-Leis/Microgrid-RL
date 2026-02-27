"""
collect_runs: Discovers available run directories in outputs/metrics/.
Returns run_ids filtered by algorithm and seed where checkpoints exist.
"""
from __future__ import annotations
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_RUN_ID_RE = re.compile(r"^([a-z0-9]+)_(.+)_(\d+)$")


def collect_runs(
    models_root: str | Path = "outputs/metrics",
    models_dir: str | Path | None = None,
    algorithms: list[str] | None = None,
    seeds: list[int] | None = None,
) -> list[str]:
    """Discover run_ids under models_root, filtering by algorithm and seed.

    A run is included only if its .zip checkpoint exists under outputs/models/.

    Args:
        models_root: Root directory containing {run_id}/ subdirectories.
        algorithms: If provided, only include runs matching these algorithm names.
        seeds: If provided, only include runs matching these seed values.

    Returns:
        Sorted list of run_id strings.
    """
    models_root = Path(models_root).resolve()
    if models_dir is not None:
        models_dir = Path(models_dir).resolve()
    else:
        candidates = [
            models_root.parent / "models",                  # outputs/metrics -> outputs/models
            models_root.parent.parent / "models",           # fallback for nested layouts
            models_root.parent.parent / "outputs" / "models",
        ]
        existing = [p for p in candidates if p.exists()]
        models_dir = existing[0] if existing else candidates[0]

    if not models_root.exists():
        logger.warning("models_root %s does not exist", models_root)
        return []

    run_ids: list[str] = []
    for run_dir in sorted(models_root.iterdir()):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        m = _RUN_ID_RE.match(run_id)
        if not m:
            continue
        algo, _scenario, seed_str = m.groups()
        seed = int(seed_str)

        if algorithms is not None and algo not in algorithms:
            continue
        if seeds is not None and seed not in seeds:
            continue

        checkpoint = models_dir / f"{run_id}.zip"
        if not checkpoint.exists():
            logger.warning("Skipping %s — checkpoint not found at %s", run_id, checkpoint)
            continue

        run_ids.append(run_id)

    logger.info("Collected %d run_ids from %s", len(run_ids), models_root)
    return run_ids
