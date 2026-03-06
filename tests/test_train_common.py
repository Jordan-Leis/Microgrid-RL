from pathlib import Path

import yaml

from scripts.train_common import load_effective_config, persist_effective_config


def test_load_effective_config_applies_location_overrides():
    cfg = load_effective_config(
        "configs/default.yaml",
        location_cfg_path="configs/locations/niamey.yaml",
    )
    assert cfg["solar"]["panel_area_m2"] == 40.0
    assert cfg["battery"]["capacity_kwh"] == 60.0
    assert cfg["location"]["tz"] == "Africa/Niamey"


def test_persist_effective_config_writes_both_files(tmp_path):
    cfg = {"location": {"tz": "Africa/Dakar"}, "solar": {"panel_area_m2": 45.0}}
    config_path, effective_path = persist_effective_config(tmp_path, cfg)

    assert config_path.exists()
    assert effective_path.exists()

    loaded_cfg = yaml.safe_load(Path(config_path).read_text())
    loaded_effective = yaml.safe_load(Path(effective_path).read_text())
    assert loaded_cfg == cfg
    assert loaded_effective == cfg
