from __future__ import annotations
import numpy as np, yaml
from data_sources.nasa_power import fetch_power_hourly
from envs.microgrid_env import MicrogridEnv


def synthetic_load(n_steps: int, base_kwh_per_hour: float, evening_mult: float,
                   weekend_mult: float, noise_std: float, step_hours: float = 1.0):
    """Generate synthetic load profile scaled to per-step energy.

    Handles sub-hourly timesteps by converting step index to fractional hours.
    base_kwh_per_hour is scaled by step_hours to give kWh per timestep.
    """
    rng = np.random.default_rng(42)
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


def build_env(cfg_path: str, lat: float, lon: float, days: int,
              start: str = '2019-01-01', end: str = '2023-12-31'):
    """Build and return a MicrogridEnv for the given location and date range.

    Parameters
    ----------
    cfg_path : path to YAML config file
    lat, lon : location coordinates
    days     : episode length in days
    start    : first date of weather data window (YYYY-MM-DD)
    end      : last date of weather data window (YYYY-MM-DD)
    """
    cfg = yaml.safe_load(open(cfg_path, 'r'))
    tz = cfg.get("location", {}).get("tz", "UTC")
    parameters = cfg.get("location", {}).get("parameters", "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,T2M")

    step_hours = cfg.get("time", {}).get("step_hours", 1.0)
    n_steps = int(days * 24 / step_hours)

    df_all = fetch_power_hourly(lat, lon, start, end, tz=tz, parameters=parameters)

    # Upsample to sub-hourly resolution if needed (NASA POWER provides hourly data)
    if step_hours < 1.0:
        freq = f"{int(step_hours * 60)}min"
        df_all = df_all.resample(freq).interpolate(method='linear')
        df_all['hour_of_day'] = df_all.index.hour

    df = df_all.iloc[:n_steps].copy()

    # Cloudiness index feature
    if "ALLSKY_SFC_SW_DWN" in df.columns and "CLRSKY_SFC_SW_DWN" in df.columns:
        df["cloudiness_index"] = df["ALLSKY_SFC_SW_DWN"] / df["CLRSKY_SFC_SW_DWN"]
        df["cloudiness_index"] = df["cloudiness_index"].clip(0, 1)
        corr = df["cloudiness_index"].corr(df["ALLSKY_SFC_SW_DWN"])
        cfg["analysis"] = {"cloudiness_corr": float(corr)}

    l = cfg['load']
    load = synthetic_load(
        n_steps,
        l['base_kwh_per_hour'],
        l['peak_multiplier_evening'],
        l['weekend_multiplier'],
        l['noise_std_pct'],
        step_hours=step_hours,
    )
    return MicrogridEnv(cfg, df, load)
