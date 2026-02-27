from __future__ import annotations
import os
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
import yaml
from data_sources.nasa_power import fetch_power_hourly
from envs.microgrid_env import MicrogridEnv


def synthetic_load(n_steps: int, base_kwh_per_hour: float, evening_mult: float,
                   weekend_mult: float, noise_std: float, step_hours: float = 1.0,
                   seed: int = 42):
    """Generate synthetic load profile scaled to per-step energy.

    Handles sub-hourly timesteps by converting step index to fractional hours.
    base_kwh_per_hour is scaled by step_hours to give kWh per timestep.

    Parameters
    ----------
    seed : int
        RNG seed. Pass the experiment/run seed so that each run gets a distinct
        load noise realisation rather than sharing seed 42 across all runs.
    """
    rng = np.random.default_rng(seed)
    load = np.zeros(n_steps, dtype=float)
    base_per_step = base_kwh_per_hour * step_hours
    for t in range(n_steps):
        frac_hour = t * step_hours
        hour = int(frac_hour) % 24
        val = base_per_step
        if 18 <= hour <= 22:
            val *= evening_mult
        day = int(frac_hour / 24) % 7
        if day in (5, 6):
            val *= weekend_mult
        val *= max(0.0, rng.normal(1.0, noise_std))
        load[t] = val
    return load


def _deep_merge(base: dict, override: dict) -> dict:
    """
    Recursively merge two dictionaries.
    Values in override take precedence over base.
    """
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_effective_config(cfg_path: str, location_cfg_path: str | None = None) -> dict:
    """
    Load base config and apply optional location overrides.
    """
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if location_cfg_path and os.path.exists(location_cfg_path):
        with open(location_cfg_path, "r", encoding="utf-8") as f:
            loc_overrides = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, loc_overrides)

    return cfg


def persist_effective_config(run_dir: str | Path, cfg: dict) -> tuple[Path, Path]:
    """
    Persist merged config files for reproducible training/evaluation parity.

    Writes:
      - config.yaml            (authoritative run config for downstream tools)
      - effective_config.yaml  (explicit merged config snapshot)
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.yaml"
    effective_path = run_dir / "effective_config.yaml"

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(effective_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return config_path, effective_path


def _resample_ghi_pvlib(df: pd.DataFrame, lat: float, lon: float, freq: str = '30min') -> pd.DataFrame:
    """Resample hourly GHI/CLRSKY to sub-hourly using solar-position weighting.

    For each hourly window the two sub-hourly bins receive irradiance proportional to
    cos(solar_zenith) at their midpoints, preserving the total energy per hour.
    Falls back to linear interpolation if pvlib is not installed.
    """
    try:
        import pvlib
    except ImportError:
        df_sub = df.resample(freq).interpolate(method='linear')
        df_sub['hour_of_day'] = df_sub.index.hour
        df_sub['frac_hour'] = df_sub.index.hour + df_sub.index.minute / 60.0
        return df_sub

    # Linear interpolation as baseline (correctly handles nighttime zeros)
    df_sub = df.resample(freq).interpolate(method='linear')
    df_sub['hour_of_day'] = df_sub.index.hour
    df_sub['frac_hour'] = df_sub.index.hour + df_sub.index.minute / 60.0

    # Solar zenith angles at sub-hourly timestamps
    solpos = pvlib.solarposition.get_solarposition(df_sub.index, lat, lon)
    cos_z = np.cos(np.radians(solpos['apparent_zenith'])).clip(lower=0.0)

    # Redistribute each hourly bucket according to cos(zenith) weights
    for col in ['ALLSKY_SFC_SW_DWN', 'CLRSKY_SFC_SW_DWN']:
        if col not in df.columns:
            continue
        for ts in df.index:
            end_ts = ts + pd.Timedelta('1h')
            mask = (df_sub.index >= ts) & (df_sub.index < end_ts)
            w = cos_z[mask]
            w_sum = float(w.sum())
            if w_sum > 0:
                # Scale so sub-hourly values sum to hourly mean × number of sub-steps
                df_sub.loc[mask, col] = float(df.loc[ts, col]) * w.values / w_sum * len(w)
            else:
                df_sub.loc[mask, col] = 0.0

    return df_sub


def build_env(cfg_path: str, lat: float, lon: float, days: int,
              start: str = '2019-01-01', end: str = '2023-12-31',
              seed: int = 0, location_cfg_path: str | None = None):
    """Build and return a MicrogridEnv for the given location and date range.

    Parameters
    ----------
    cfg_path : path to base YAML config file
    lat, lon : location coordinates
    days     : episode length in days
    start    : first date of weather data window (YYYY-MM-DD)
    end      : last date of weather data window (YYYY-MM-DD)
    seed     : forwarded to synthetic_load() so each run seed gets distinct load noise
    location_cfg_path : optional YAML with location-specific overrides (deep-merged over
                        cfg_path; only changed keys need to be listed)
    """
    cfg = load_effective_config(cfg_path, location_cfg_path=location_cfg_path)
    cfg.setdefault("location", {})
    cfg["location"]["lat"] = float(lat)
    cfg["location"]["lon"] = float(lon)

    tz = cfg.get("location", {}).get("tz", "UTC")
    parameters = cfg.get("location", {}).get("parameters", "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,T2M")

    step_hours = cfg.get("time", {}).get("step_hours", 1.0)

    df_all = fetch_power_hourly(lat, lon, start, end, tz=tz, parameters=parameters)

    # Upsample to sub-hourly resolution if needed (NASA POWER provides hourly data).
    # Use pvlib-based solar-position weighting for physically correct dawn/dusk transitions.
    if step_hours < 1.0:
        freq = f"{int(step_hours * 60)}min"
        df_all = _resample_ghi_pvlib(df_all, lat, lon, freq=freq)
    else:
        df_all['hour_of_day'] = df_all.index.hour
        df_all['frac_hour'] = df_all.index.hour + df_all.index.minute / 60.0

    # Cloudiness index feature (ratio; dimensionless, unaffected by W/m² units)
    if "ALLSKY_SFC_SW_DWN" in df_all.columns and "CLRSKY_SFC_SW_DWN" in df_all.columns:
        df_all["cloudiness_index"] = (
            df_all["ALLSKY_SFC_SW_DWN"] / df_all["CLRSKY_SFC_SW_DWN"].replace(0, np.nan)
        ).fillna(0.0).clip(0, 1)
        corr = df_all["cloudiness_index"].corr(df_all["ALLSKY_SFC_SW_DWN"])
        cfg["analysis"] = {"cloudiness_corr": float(corr)}

    # Generate a full-length load matching the entire weather dataset so that
    # random episode starts (env.reset() random offset) always have load coverage.
    # Pass the run seed for distinct per-seed noise realisations.
    l = cfg['load']
    load = synthetic_load(
        len(df_all),
        l['base_kwh_per_hour'],
        l['peak_multiplier_evening'],
        l['weekend_multiplier'],
        l['noise_std_pct'],
        step_hours=step_hours,
        seed=seed,
    )
    return MicrogridEnv(cfg, df_all, load)
