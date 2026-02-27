from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LocationSpec:
    key: str
    label: str
    lat: float
    lon: float
    tz: str
    location_cfg: str


LOCATION_SPECS: tuple[LocationSpec, ...] = (
    LocationSpec(
        key="niamey",
        label="Niamey",
        lat=13.5116,
        lon=2.1254,
        tz="Africa/Niamey",
        location_cfg="configs/locations/niamey.yaml",
    ),
    LocationSpec(
        key="kumasi",
        label="Kumasi",
        lat=6.7130,
        lon=-1.3470,
        tz="Africa/Accra",
        location_cfg="configs/locations/kumasi.yaml",
    ),
    LocationSpec(
        key="libreville",
        label="Libreville",
        lat=0.3901,
        lon=9.4536,
        tz="Africa/Libreville",
        location_cfg="configs/locations/libreville.yaml",
    ),
    LocationSpec(
        key="addisababa",
        label="AddisAbaba",
        lat=9.0300,
        lon=38.7400,
        tz="Africa/Addis_Ababa",
        location_cfg="configs/locations/addis_ababa.yaml",
    ),
    LocationSpec(
        key="dakar",
        label="Dakar",
        lat=14.7167,
        lon=-17.4677,
        tz="Africa/Dakar",
        location_cfg="configs/locations/dakar.yaml",
    ),
)


LOCATION_BY_KEY: dict[str, LocationSpec] = {loc.key: loc for loc in LOCATION_SPECS}
