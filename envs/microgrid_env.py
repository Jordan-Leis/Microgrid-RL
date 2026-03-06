# envs/microgrid_env.py
from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
try:
    import rainflow
except ModuleNotFoundError:  # optional dependency used for terminal cycle counting
    rainflow = None


class MicrogridEnv(gym.Env):
    """
    Solar + Battery + Diesel microgrid environment (Gymnasium).

    Action space (continuous):
        [0] a_batt  in [-1, 1]   -> negative: charge, positive: discharge
        [1] a_diesel in [0, 1]   -> throttle fraction of rated kW
            (if >0, a minimum loading constraint is enforced)

    Observation (6-dim):
        [soc, fuel, ghi, temp_norm, hour_norm, load_capped]

        soc, fuel            : [0..1]
        ghi                  : kWh/m^2 over the step (kept as-is, typical 0..1.5)
        temp_norm            : ambient temperature / 50 (rough normalization)
        hour_norm            : hour_of_day / 23
        load_capped          : kWh demand this step, capped at 5 for scaling

    Episode termination:
        - We use Gymnasium's (terminated, truncated) convention.
        - `terminated=False` unless you add a true terminal condition.
        - `truncated=True` when we hit the episode/horizon or run out of data.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: dict, solar_df: pd.DataFrame, load_series: np.ndarray):
        super().__init__()

        # --- Inputs ---
        self.cfg = config
        # Ensure monotonically increasing, positional indexing
        self.df = solar_df.reset_index(drop=True)
        # Preserve or create a datetime column
        if "datetime" in solar_df.columns:
            self.df = solar_df.reset_index(drop=True)
        elif isinstance(solar_df.index, pd.DatetimeIndex):
        # keep the datetime index as a column
            self.df = solar_df.reset_index()
        # name could be None or "datetime"; normalize
            idx_name = solar_df.index.name or "index"
            self.df = self.df.rename(columns={idx_name: "datetime", "index": "datetime"})
        else:   
            raise ValueError("solar_df must have a 'datetime' column or a DatetimeIndex")

        # Ensure hour_of_day exists (lets _obs() avoid per-step datetime parsing)
        if "hour_of_day" not in self.df.columns:
            self.df["hour_of_day"] = pd.to_datetime(self.df["datetime"]).dt.hour

        self.load = np.asarray(load_series, dtype=float)
        assert len(self.df) >= len(self.load), "solar/load length mismatch"

        # Pre-extract frequently accessed columns as numpy arrays.
        # Eliminates ~66% of per-step time (3 pandas iloc calls → direct array indexing).
        self._arr_ghi  = self.df["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=float)
        self._arr_temp = self.df["T2M"].to_numpy(dtype=float)
        if "frac_hour" in self.df.columns:
            self._arr_time     = self.df["frac_hour"].to_numpy(dtype=float)
            self._use_frac_hour = True
        else:
            self._arr_time     = self.df["hour_of_day"].to_numpy(dtype=float)
            self._use_frac_hour = False

        # --- Spaces ---
        # a_batt in [-1..1], a_diesel in [0..1]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
        )
        # obs = [soc, fuel, ghi, temp_norm, hour_norm, load_capped]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -2.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.5, 2.0, 1.0, 5.0], dtype=np.float32),
        )

        # --- Unpack config (short names for performance) ---
        b = self.cfg["battery"]
        d = self.cfg["diesel"]
        s = self.cfg["solar"]

        # --- Inverter (from config) ---
        self.inverter_max_kw = float(self.cfg["inverter_max_kw"])
        self.inverter_eff_curve = self.cfg["inverter_efficiency_curve"]
        self.degradation_weight = float(self.cfg.get("degradation_weight", 0.0))

        # Battery
        self.batt_cap = float(b["capacity_kwh"])
        self.batt_eta_rt = float(b["roundtrip_efficiency"])
        # Split roundtrip into charge/discharge legs
        self.eta_ch = float(np.sqrt(self.batt_eta_rt))
        self.eta_dis = float(np.sqrt(self.batt_eta_rt))
        self.batt_p_max_ch = float(b["max_charge_kw"])
        self.batt_p_max_dis = float(b["max_discharge_kw"])
        self.soc_min = float(b["soc_min_pct"])
        self.soc_max = float(b["soc_max_pct"])

        # Diesel
        self.diesel_kw_rated = float(d["rated_kw"])
        self.diesel_kwh_per_l = float(d["kwh_per_liter"])
        self.diesel_min_frac = float(d["min_loading_pct"])
        self.fuel_tank_l = float(d["fuel_tank_liters"])
        self.fuel_cost = float(d["fuel_cost_per_liter"])
        self.co2_kg_per_l = float(d["co2_kg_per_liter"])
        # Optional diesel advanced settings (backward compatible defaults)
        # Efficiency vs load (specific fuel consumption curve): list of [load_frac, liters_per_kwh]
        self.diesel_sfc_curve = d.get("sfc_liters_per_kwh_curve")  # e.g., [[0.3, 0.33], [0.5, 0.30], [1.0, 0.28]]
        # Startup penalty in liters when transitioning OFF->ON
        self.diesel_startup_liters = float(d.get("startup_liters_penalty", 0.0))
        # Minimum on/off durations in hours
        self.min_on_hours = float(d.get("min_on_hours", 0.0))
        self.min_off_hours = float(d.get("min_off_hours", 0.0))
        # Auto-refuel options
        self.auto_refuel = bool(d.get("auto_refuel", False))
        self.refuel_threshold_pct = float(d.get("refuel_threshold_pct", 0.0))  # trigger when fuel% < threshold
        self.refuel_target_pct = float(d.get("refuel_target_pct", 1.0))        # top up to this level
        self.refuel_cost_per_liter = float(d.get("refuel_cost_per_liter", self.fuel_cost))
        self.refuel_delivery_fee = float(d.get("refuel_delivery_fee", 0.0))
        # Maintenance budget
        self.maintenance_hours_budget_per_week = float(d.get("maintenance_hours_budget_per_week", 0.0))
        self.maintenance_cost_per_hour_over_budget = float(d.get("maintenance_cost_per_hour_over_budget", 0.0))

        # PV
        self.panel_area = float(s["panel_area_m2"])
        self.pv_eff = float(s["efficiency"])
        self.temp_coeff = float(s["temp_coeff_pct_per_C"])
        self.derate_soiling = float(s["derate_soiling"])

        # Reward weights
        self.rw = self.cfg["reward"]

        # Timebase
        self.dt = float(self.cfg["time"]["step_hours"])
        self._episode_steps = int(
            self.cfg["time"]["episode_days"] * 24 / self.cfg["time"]["step_hours"]
        )
        # Compute min on/off steps after dt is known
        self.min_on_steps = int(round(self.min_on_hours / self.dt)) if self.min_on_hours > 0 else 0
        self.min_off_steps = int(round(self.min_off_hours / self.dt)) if self.min_off_hours > 0 else 0

        # Runtime state
        self._t = 0               # current time index (absolute position in data)
        self._steps_taken = 0     # steps taken in current episode (for truncation)
        self._soc = None          # state of charge [0..1]
        self._fuel = None         # fuel level [0..1]
        # Genset state for min on/off and startup penalties
        self._genset_on = False
        self._on_steps = 0
        # Pretend it's been off long enough so we can start immediately unless min_off > 0
        self._off_steps = 0
        # Track maintenance hours for budget enforcement
        self._total_operation_hours = 0.0
        self._maintenance_charged_hours = 0.0  # over-budget hours already penalised

        # ---- Added: episode metrics/state that must always exist ----
        self.battery_cycle_kwh = 0.0
        self._soc_history = []
        self.equiv_full_cycles = None

    # --------------------------------------------------------------------- #
    # Helpers
    # --------------------------------------------------------------------- #
    def _obs(self, t: int | None = None) -> np.ndarray:
        """
        Build observation safely. If t is past the last index, we clamp to the last
        valid row so Pandas is never indexed out of range.
        """
        if t is None:
            t = self._t
        t = int(min(t, len(self.df) - 1))  # clamp for safety

        # Fast numpy array lookups (pre-extracted at __init__ to avoid per-step pandas overhead)
        ghi       = self._arr_ghi[t]  / 1000.0   # W/m² → kW/m²
        temp_norm = self._arr_temp[t] / 50.0
        hour_norm = self._arr_time[t] / (23.5 if self._use_frac_hour else 23.0)
        load_kwh  = self.load[t]

        obs = np.array(
            [
                float(self._soc),
                float(self._fuel),
                ghi,
                temp_norm,
                hour_norm,
                min(load_kwh, 5.0),
            ],
            dtype=np.float32,
        )
        return obs

    # --------------------------------------------------------------------- #
    # Gym API
    # --------------------------------------------------------------------- #
    def reset(self, seed: int | None = None, options=None):
        super().reset(seed=seed)  # initialises self.np_random

        # --- Episode start offset (fix: training sees full multi-year dataset) ---
        # Callers may pass options={'start_offset': N} to pin the start (used in eval).
        # Otherwise a random offset is sampled from [0, len(df) - episode_steps].
        options = options or {}
        max_start = max(0, len(self.df) - self._episode_steps)
        if 'start_offset' in options:
            self._t = int(options['start_offset'])
        elif max_start > 0:
            self._t = int(self.np_random.integers(0, max_start + 1))
        else:
            self._t = 0
        self._steps_taken = 0
        self._soc = float(self.cfg["battery"]["soc_init_pct"])
        self._fuel = float(self.cfg["diesel"]["fuel_init_pct"])

        # Reset genset state; allow immediate start if desired (honor min_off if configured)
        self._genset_on = False
        self._on_steps = 0
        # Initialize off counter to at least min_off to allow start at t=0
        self._off_steps = self.min_off_steps

        # Reset maintenance tracking
        self._total_operation_hours = 0.0
        self._maintenance_charged_hours = 0.0

        # ---- Added: reset episode-scoped metrics ----
        self.battery_cycle_kwh = 0.0
        self._soc_history = [self._soc]
        self.equiv_full_cycles = None

        return self._obs(), {}

    def step(self, action):
        # ------------------ Parse action ------------------ #
        a_batt = float(np.clip(action[0], -1.0, 1.0))
        a_diesel = float(np.clip(action[1], 0.0, 1.0))

        # ------------------ Battery setpoint --------------- #
        # Positive a_batt => discharge; negative => charge
        p_batt = a_batt * (self.batt_p_max_dis if a_batt >= 0 else self.batt_p_max_ch)
        e_batt_req = p_batt * self.dt  # requested AC-side energy (+discharge, -charge)

        # ------------------ Diesel setpoint & fuel use ----- #
        desired_on = a_diesel > 0.0
        started = False
        stopped = False
        # Enforce min on/off gating
        if self._genset_on:
            if (not desired_on) and (self._on_steps >= self.min_on_steps):
                self._genset_on = False
                self._on_steps = 0
                stopped = True
            else:
                # Stay on
                pass
        else:
            if desired_on and (self._off_steps >= self.min_off_steps):
                # Start allowed
                if self.diesel_startup_liters <= self._fuel * self.fuel_tank_l:
                    self._genset_on = True
                    self._off_steps = 0
                    started = True
                else:
                    # Not enough fuel to even start
                    desired_on = False
                    self._genset_on = False

        # Determine setpoint when ON
        if self._genset_on:
            # Enforce minimum loading
            frac = max(a_diesel, self.diesel_min_frac)
            p_diesel = frac * self.diesel_kw_rated
        else:
            p_diesel = 0.0
            frac = 0.0

        # Compute diesel energy produced and liters used, possibly fuel-limited
        e_diesel_req = p_diesel * self.dt  # requested kWh over the step
        liters_available = self._fuel * self.fuel_tank_l

        # Specific fuel consumption (liters per kWh)
        def _diesel_liters_per_kwh(load_frac: float) -> float:
            if self.diesel_sfc_curve and isinstance(self.diesel_sfc_curve, (list, tuple)) and len(self.diesel_sfc_curve) > 0:
                pts = sorted([(float(x), float(y)) for x, y in self.diesel_sfc_curve])
                xs = np.array([p[0] for p in pts], dtype=float)
                ys = np.array([p[1] for p in pts], dtype=float)
                lf = float(np.clip(load_frac, xs[0], xs[-1]))
                return float(np.interp(lf, xs, ys))
            # Fallback to constant efficiency from kWh per liter
            base = self.diesel_kwh_per_l
            return (1.0 / base) if base > 0 else 1e9

        lpkwh = _diesel_liters_per_kwh(frac) if self._genset_on else 0.0
        liters_start = self.diesel_startup_liters if started else 0.0
        liters_need_for_energy = e_diesel_req * lpkwh
        total_liters_needed = liters_start + liters_need_for_energy

        if self._genset_on and total_liters_needed > liters_available:
            # Fuel-limited: reduce energy output
            rem = max(0.0, liters_available - liters_start)
            e_diesel = max(0.0, rem / max(lpkwh, 1e-12))
            liters_used = liters_available  # consume everything
            # Adjust effective fraction for info only
            frac = (e_diesel / max(self.dt, 1e-12)) / max(self.diesel_kw_rated, 1e-12)
            p_diesel = e_diesel / max(self.dt, 1e-12)
        else:
            e_diesel = e_diesel_req if self._genset_on else 0.0
            liters_used = liters_start + (e_diesel * lpkwh if self._genset_on else 0.0)

        # Track operation hours for maintenance budget
        if self._genset_on:
            self._total_operation_hours += self.dt

        # ------------------ PV generation ------------------ #
        # NASA POWER ALLSKY_SFC_SW_DWN is in W/m²; convert to kW/m² so that
        # multiplying by panel_area (m²) × efficiency × derate × dt (h) yields kWh.
        ghi    = self._arr_ghi[self._t]  / 1000.0   # W/m² → kW/m²
        temp_C = self._arr_temp[self._t]

        # ------------------ Temperature-dependent battery efficiency ------------------ #
        eta_temp = np.sqrt(self.batt_eta_rt) * (1.0 + self.temp_coeff * (temp_C - 25.0) / 100)
        self.eta_ch = eta_temp
        self.eta_dis = eta_temp

        pv_eff_temp = self.pv_eff * (1.0 + self.temp_coeff * (temp_C - 25.0))
        e_solar = max(0.0, ghi * self.panel_area * pv_eff_temp * self.derate_soiling * self.dt)

        # ------------------ Load demand -------------------- #
        e_load = float(self.load[self._t])  # kWh this step

        # ------------------ Battery physics ---------------- #
        soc_kwh = self._soc * self.batt_cap
        if e_batt_req >= 0:
            e_deliverable = min(e_batt_req, max(0.0, soc_kwh - self.soc_min * self.batt_cap)) * self.eta_dis
            soc_kwh -= e_deliverable / self.eta_dis
            e_batt_ac = e_deliverable
        else:
            e_store_request = -e_batt_req
            cap_room = max(0.0, self.soc_max * self.batt_cap - soc_kwh)
            e_storable = min(e_store_request * self.eta_ch, cap_room)
            soc_kwh += e_storable
            e_batt_ac = -e_storable / self.eta_ch

        # ------------------ Inverter limit & efficiency ------------------ #
        e_batt_ac = np.clip(e_batt_ac, -self.inverter_max_kw * self.dt, self.inverter_max_kw * self.dt)

        power_pts = [point["power"] for point in self.inverter_eff_curve]
        eff_pts = [point["efficiency"] for point in self.inverter_eff_curve]
        efficiency = np.interp(abs(e_batt_ac), power_pts, eff_pts)

        e_batt_ac *= efficiency

        # ------------------ Track battery throughput ------------------ #
        self.battery_cycle_kwh += abs(e_batt_ac)

        # ------------------ Update SOC ------------------ #
        self._soc = float(np.clip(soc_kwh / self.batt_cap, self.soc_min, self.soc_max))
        self._soc_history.append(self._soc)

        # ------------------ Fuel bookkeeping --------------- #
        fuel_abs = self._fuel * self.fuel_tank_l - liters_used
        fuel_abs = max(0.0, fuel_abs)

        # Optional auto-refuel
        refueled_liters = 0.0
        refuel_cost = 0.0
        if self.auto_refuel and self.refuel_threshold_pct > 0.0:
            fuel_pct = fuel_abs / self.fuel_tank_l if self.fuel_tank_l > 0 else 0.0
            if fuel_pct < self.refuel_threshold_pct:
                target_l = np.clip(self.refuel_target_pct, 0.0, 1.0) * self.fuel_tank_l
                add = max(0.0, target_l - fuel_abs)
                if add > 0:
                    refueled_liters = add
                    # Only charge the flat delivery fee — per-liter fuel cost is already
                    # accounted for in the per-step liters_used × fuel_cost term.
                    refuel_cost = self.refuel_delivery_fee
                    fuel_abs = min(self.fuel_tank_l, fuel_abs + add)

        self._fuel = fuel_abs / self.fuel_tank_l if self.fuel_tank_l > 0 else 0.0

        # ------------------ Maintenance cost calculation ---- #
        # Charge only the INCREMENTAL over-budget hours each step.
        # Without this, the cumulative penalty would be re-applied every step,
        # causing the reward to grow quadratically and dominate the signal.
        maintenance_cost = 0.0
        if self.maintenance_hours_budget_per_week > 0.0:
            elapsed_weeks = (self._t * self.dt) / (7.0 * 24.0)
            budget_hours = elapsed_weeks * self.maintenance_hours_budget_per_week
            over_budget_hours = max(0.0, self._total_operation_hours - budget_hours)
            newly_over = max(0.0, over_budget_hours - self._maintenance_charged_hours)
            maintenance_cost = newly_over * self.maintenance_cost_per_hour_over_budget
            self._maintenance_charged_hours = over_budget_hours

        # ------------------ Power balance ------------------ #
        supply = e_solar + max(0.0, e_batt_ac) + e_diesel
        sinks = e_load + max(0.0, -e_batt_ac)
        residual = supply - sinks
        curtailment = max(0.0, residual)
        unmet = max(0.0, -residual)

        # ------------------ Reward ------------------------- #
        r = 0.0
        r -= float(self.rw["blackout_penalty_per_kwh"]) * unmet
        r -= float(self.rw["diesel_cost_weight"]) * liters_used * self.fuel_cost
        if refuel_cost > 0:
            r -= float(self.rw["diesel_cost_weight"]) * refuel_cost
        if maintenance_cost > 0:
            r -= float(self.rw["diesel_cost_weight"]) * maintenance_cost
        r -= float(self.rw["battery_cycle_weight"]) * abs(e_batt_ac)
        r -= float(self.rw["curtailment_weight"]) * curtailment
        if started:
            r -= float(self.rw["generator_start_penalty"])
        if self._genset_on:
            r -= float(self.rw["generator_operation_hour_penalty"]) * self.dt
        if self.soc_min + 0.05 <= self._soc <= self.soc_max - 0.05:
            r += float(self.rw["keep_soc_in_band_bonus"])

        # ------------------ Degradation penalty ------------------ #
        if self.degradation_weight > 0:
            r -= self.degradation_weight * abs(e_batt_ac)

        # ------------------ Time advance ------------------- #
        next_t = self._t + 1
        self._steps_taken += 1
        truncated = (self._steps_taken >= self._episode_steps) or (next_t >= len(self.load))
        terminated = False

        # Update genset counters for min on/off tracking
        if self._genset_on:
            self._on_steps += 1
            self._off_steps = 0
        else:
            self._off_steps += 1
            self._on_steps = 0

        self._t = min(next_t, len(self.df) - 1)

        throughput_efc = (self.battery_cycle_kwh / (2.0 * self.batt_cap)) if self.batt_cap > 0 else 0.0
        info = {
            "e_solar": e_solar,
            "e_load": e_load,
            "e_batt": e_batt_ac,
            "e_diesel": e_diesel,
            "unmet_kwh": unmet,
            "curtail_kwh": curtailment,
            "liters_used": liters_used,
            "litres_used": liters_used,   # alias for legacy scripts
            "diesel_liters": liters_used,  # canonical eval/stats key
            "soc": self._soc,
            "fuel": self._fuel,
            "genset_on": bool(self._genset_on),
            "diesel_on": bool(self._genset_on),  # alias for eval compatibility
            "diesel_load_frac": float(frac),
            "diesel_liters_per_kwh": float(lpkwh) if self._genset_on else 0.0,
            "startup_liters": float(liters_start),
            "refueled_liters": float(refueled_liters),
            "refuel_cost": float(refuel_cost),
            "maintenance_cost": float(maintenance_cost),
            "battery_cycle_kwh": float(self.battery_cycle_kwh),
            "battery_cycles": float(throughput_efc),
        }

        # ------------------ Equivalent full cycles (Rainflow) ------------------ #
        if terminated or truncated:
            if rainflow is None:
                self.equiv_full_cycles = None
            else:
                try:
                    cycles = rainflow.count_cycles(self._soc_history)
                    equiv = 0.0
                    for c in cycles:
                        # common format: (range, mean, count)
                        if isinstance(c, (tuple, list)) and len(c) >= 3:
                            rng, mean, count = c[0], c[1], c[2]
                            equiv += float(rng) * float(count)
                        else:
                            # fallback: treat as a numeric range
                            equiv += float(c)
                    self.equiv_full_cycles = equiv / 2.0
                except Exception:
                    self.equiv_full_cycles = None

        info["equiv_full_cycles"] = self.equiv_full_cycles
        if self.equiv_full_cycles is not None:
            info["battery_cycles"] = float(self.equiv_full_cycles)

        return self._obs(), float(r), terminated, truncated, info

    def render(self):
        pass
