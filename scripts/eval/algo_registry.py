"""
Algorithm registry: structural labels, scenario parsing, climate mapping.
Authoritative source for on_policy and policy_arch labels per Constitution VII.
"""
from __future__ import annotations
import re

ALGO_REGISTRY: dict[str, dict] = {
    "a2c":  {"on_policy": True,  "policy_arch": "FNN"},
    "ppo":  {"on_policy": True,  "policy_arch": "FNN"},
    "rppo": {"on_policy": True,  "policy_arch": "RNN"},
    "sac":  {"on_policy": False, "policy_arch": "FNN"},
    "ddpg": {"on_policy": False, "policy_arch": "FNN"},
    "tqc":  {"on_policy": False, "policy_arch": "FNN"},
}

# run_id format: {algo}_{scenario}_{seed}
# scenario format: lat{sign}{int}_{frac}_lon{sign}{int}_{frac}_{days}d
# negative encoded as 'm' prefix, '.' encoded as '_'
_SCENARIO_RE = re.compile(
    r"lat(m?)(\d+)_(\d+)_lon(m?)(\d+)_(\d+)_(\d+)d$"
)


def parse_scenario(scenario_str: str) -> dict:
    """Parse scenario string into lat, lon, days.

    Returns dict with keys: lat (float), lon (float), days (int).
    Raises ValueError if pattern does not match.
    """
    m = _SCENARIO_RE.match(scenario_str)
    if not m:
        raise ValueError(
            f"Cannot parse scenario '{scenario_str}'. "
            "Expected format: latM_NN_lonM_NN_DDd (e.g. latm1_29_lon36_82_30d)"
        )
    lat_sign, lat_int, lat_frac, lon_sign, lon_int, lon_frac, days = m.groups()
    lat = float(f"{lat_int}.{lat_frac}")
    if lat_sign == "m":
        lat = -lat
    lon = float(f"{lon_int}.{lon_frac}")
    if lon_sign == "m":
        lon = -lon
    return {"lat": lat, "lon": lon, "days": int(days)}


# Known (lat, lon) coordinates → (climate_zone, region)
_KNOWN_COORDS: dict[tuple[float, float], tuple[str, str]] = {
    (-1.29, 36.82):  ("Tropical",  "East Africa"),                # Nairobi, Kenya
    (13.51, 2.13):   ("Semi-arid", "West Africa / Sahel"),         # Niamey, Niger
    (6.71, -1.35):   ("Tropical",  "West Africa / Savanna"),       # Kumasi, Ghana
    (0.39, 9.45):    ("Tropical",  "Central Africa / Rainforest"), # Libreville, Gabon
    (9.03, 38.74):   ("Highland",  "East Africa / Horn"),          # Addis Ababa, Ethiopia
    (14.72, -17.47): ("Semi-arid", "West Africa / Coastal"),       # Dakar, Senegal
}


def infer_climate(lat: float, lon: float) -> tuple[str, str]:
    """Return (climate_zone, region) for given coordinates.

    Uses known-coordinates lookup first, then latitude-band fallback.
    Returns ("unknown", "unknown") only if coordinates are invalid.
    """
    key = (round(lat, 2), round(lon, 2))
    if key in _KNOWN_COORDS:
        return _KNOWN_COORDS[key]

    abs_lat = abs(lat)
    if abs_lat <= 23.5:
        return ("Tropical", "unknown")
    if abs_lat <= 35.0:
        return ("Arid", "unknown")
    if abs_lat <= 60.0:
        return ("Temperate", "unknown")
    if abs_lat <= 66.5:
        return ("Continental", "unknown")
    return ("Polar", "unknown")
