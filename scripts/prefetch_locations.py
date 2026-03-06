"""
prefetch_locations: Pre-warm the NASA POWER cache for all study locations.

Fetches training (2019–2023) and evaluation (2024) weather data for each
of the 5 study locations so that subsequent training runs load from disk
instead of making live API calls.

Usage:
    python scripts/prefetch_locations.py
"""
from __future__ import annotations
import logging
import sys

from data_sources.nasa_power import fetch_power_hourly
try:
    from scripts.location_registry import LOCATION_SPECS
except ModuleNotFoundError:
    # Allow direct invocation: python scripts/prefetch_locations.py
    from location_registry import LOCATION_SPECS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DATE_RANGES = [
    ("2019-01-01", "2023-12-31", "training"),
    ("2024-01-01", "2024-12-31", "evaluation"),
]

PARAMETERS = "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,T2M"


def main() -> None:
    total = len(LOCATION_SPECS) * len(DATE_RANGES)
    done = 0
    errors = 0

    for loc in LOCATION_SPECS:
        for start, end, label in DATE_RANGES:
            done += 1
            logger.info("[%d/%d] Fetching %s data for %s (lat=%.4f, lon=%.4f)",
                        done, total, label, loc.label, loc.lat, loc.lon)
            try:
                df = fetch_power_hourly(
                    loc.lat,
                    loc.lon,
                    start,
                    end,
                    tz=loc.tz,
                    parameters=PARAMETERS,
                )
                logger.info("  -> %d rows cached", len(df))
            except Exception as e:
                logger.error("  -> FAILED for %s %s-%s: %s", loc.label, start, end, e)
                errors += 1

    if errors:
        logger.error("Prefetch complete with %d error(s). Check logs above.", errors)
        sys.exit(1)
    else:
        logger.info("Prefetch complete. All %d datasets cached successfully.", total)


if __name__ == "__main__":
    main()
