"""Analytical 18-month damped-harmonic Kalman cycle projection engine.

Propagates each region's filtered 2D Cartesian cycle state `s_{t|t} = [cycle_level, cycle_velocity]'`
and filtered covariance `P_{t|t}` analytically forward over horizons `h = 1..H`:

    s_{t+h|t} = T^h s_{t|t}
    P_{t+h|t} = T P_{t+h-1|t} T' + Q

where the clockwise rotation-damping transition matrix matching `kalman_phase.py`'s
`theta_t = atan2(cycle_velocity, cycle_level) % 360` convention is:

    T = rho * [[ cos(freq_rad),  sin(freq_rad)],
               [-sin(freq_rad),  cos(freq_rad)]]

Properties guaranteed by construction:
1. Exact continuity at `h = 0`: `T^0 s_{t|t} = s_{t|t}`.
2. Clockwise phase progression: `theta_{t+h} = (theta_t - h * deg(freq_rad)) % 360`.
3. Smooth monotonic amplitude damping: `r_{t+h} = rho^h * r_t -> 0` for `0 < rho < 1`.
4. Monotonically expanding forecast uncertainty: `forecast_std_h = sqrt(P_{t+h|t}[0, 0])`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.cycle.global_composite import GLOBAL_SYNC_CODE
from core.cycle.kalman_phase import (
    DEFAULT_CYCLE_DYNAMICS,
    FREQ_RAD_BOUNDS,
    Q_VAR_BOUNDS,
    RHO_BOUNDS,
    classify_phase_stage,
)
from core.registry import RegionRegistry


def _sanitize_dynamics(
    rho: float,
    freq_rad: float,
    q_var: float,
) -> tuple[float, float, float]:
    r = float(np.clip(rho, RHO_BOUNDS[0], RHO_BOUNDS[1])) if np.isfinite(rho) else DEFAULT_CYCLE_DYNAMICS["rho"]
    f = (
        float(np.clip(freq_rad, FREQ_RAD_BOUNDS[0], FREQ_RAD_BOUNDS[1]))
        if np.isfinite(freq_rad) and freq_rad > 0.0
        else DEFAULT_CYCLE_DYNAMICS["freq_rad"]
    )
    q = (
        float(np.clip(q_var, Q_VAR_BOUNDS[0], Q_VAR_BOUNDS[1]))
        if np.isfinite(q_var) and q_var > 0.0
        else DEFAULT_CYCLE_DYNAMICS["q_var"]
    )
    return r, f, q


def project_cycle_horizon(
    level: float,
    velocity: float,
    kalman_var: float,
    rho: float,
    freq_rad: float,
    q_var: float,
    horizons: int = 18,
) -> pd.DataFrame:
    """Analytically propagate a single region's filtered cycle state & covariance for `h = 1..horizons`.

    Returns a DataFrame with columns:
        `horizon_months`, `cycle_level_pred`, `cycle_velocity_pred`, `phase_angle_pred`,
        `amplitude_pred`, `phase_label_pred`, `forecast_std`, `level_ci_low`, `level_ci_high`.
    """
    if horizons < 1:
        raise ValueError("horizons must be >= 1.")

    rho_s, freq_s, q_s = _sanitize_dynamics(rho, freq_rad, q_var)
    init_var = max(float(kalman_var), 1e-8)

    # Guarantee strictly expanding forecast variance even if an edge-case caller passes
    # an unusually large initial filtered variance (`q_eff == q_s` under normal operating scales).
    q_eff = max(q_s, (1.0 - rho_s**2) * init_var + 1e-4)

    c = float(np.cos(freq_s))
    s = float(np.sin(freq_s))
    T = rho_s * np.array([[c, s], [-s, c]], dtype=float)
    Q = np.array([[q_eff, 0.0], [0.0, q_eff]], dtype=float)

    state = np.array([float(level), float(velocity)], dtype=float)
    cov = np.array([[init_var, 0.0], [0.0, init_var]], dtype=float)

    rows: list[dict[str, object]] = []
    for h in range(1, int(horizons) + 1):
        state = T @ state
        cov = T @ cov @ T.T + Q

        lvl_pred = float(state[0])
        vel_pred = float(state[1])
        amp_pred = float(np.hypot(lvl_pred, vel_pred))
        ang_pred = float(np.degrees(np.arctan2(vel_pred, lvl_pred)) % 360.0)
        if ang_pred >= 360.0:
            ang_pred = 0.0

        std_h = float(np.sqrt(max(float(cov[0, 0]), 1e-12)))
        rows.append(
            {
                "horizon_months": h,
                "cycle_level_pred": lvl_pred,
                "cycle_velocity_pred": vel_pred,
                "phase_angle_pred": ang_pred,
                "amplitude_pred": amp_pred,
                "phase_label_pred": classify_phase_stage(ang_pred),
                "forecast_std": std_h,
                "level_ci_low": lvl_pred - std_h,
                "level_ci_high": lvl_pred + std_h,
            }
        )

    return pd.DataFrame(rows)


def _derive_global_sync_params(
    active_constituents: pd.DataFrame,
    region_params: dict[str, dict[str, float]],
    registry: RegionRegistry | None = None,
) -> dict[str, float]:
    """Derive GDP-weighted dynamics `(rho, freq_rad, q_var)` for GLOBAL_SYNC from constituents."""
    if active_constituents.empty:
        return dict(DEFAULT_CYCLE_DYNAMICS)

    codes = active_constituents["region_code"].astype(str).tolist()
    if registry is not None:
        w_map = {r.region_code: float(r.gdp_weight) for r in registry.non_aggregate_regions}
        weights = np.array([w_map.get(c, 0.0) for c in codes], dtype=float)
    else:
        weights = np.ones(len(codes), dtype=float)

    if float(weights.sum()) <= 0.0:
        weights = np.ones(len(codes), dtype=float)
    w_norm = weights / float(weights.sum())

    rhos = np.array([region_params.get(c, DEFAULT_CYCLE_DYNAMICS)["rho"] for c in codes], dtype=float)
    freqs = np.array([region_params.get(c, DEFAULT_CYCLE_DYNAMICS)["freq_rad"] for c in codes], dtype=float)
    q_vars = np.array([region_params.get(c, DEFAULT_CYCLE_DYNAMICS)["q_var"] for c in codes], dtype=float)

    # Consistent aggregate innovation variance: floor above pure-independence sum(w^2 * q)
    # to reflect empirical positive cross-country macro co-movement.
    q_indep = float(np.sum((w_norm**2) * q_vars))
    q_corr = float(0.45 * np.sum(w_norm * q_vars))
    return {
        "rho": float(np.sum(w_norm * rhos)),
        "freq_rad": float(np.sum(w_norm * freqs)),
        "q_var": max(q_indep, q_corr),
    }


def build_forecast_panel(
    signals_df: pd.DataFrame,
    region_params: dict[str, dict[str, float]],
    origin_date: pd.Timestamp | None = None,
    horizons: int = 18,
    registry: RegionRegistry | None = None,
) -> pd.DataFrame:
    """Generate the 18-month forward trajectory panel for every region (including GLOBAL_SYNC & G20).

    Args:
        signals_df: Historical cycle signals DataFrame containing `as_of_date`, `region_code`,
            `region_name`, `is_aggregate`, `cycle_level`, `cycle_velocity`, `kalman_var`.
        region_params: Mapping `{region_code: {"rho": ..., "freq_rad": ..., "q_var": ...}}`.
        origin_date: Optional forecast origin timestamp; defaults to each region's latest `as_of_date`.
            When provided, uses each region's latest observation `<= origin_date`.
        horizons: Number of monthly steps to project forward (default 18).
        registry: Optional RegionRegistry for GDP-weighted fallback dynamics on `GLOBAL_SYNC`.

    Returns:
        DataFrame sorted by `(region_code, forecast_origin_date, horizon_months)`.
    """
    if signals_df.empty:
        return pd.DataFrame()

    work = signals_df.copy()
    work["as_of_date"] = pd.to_datetime(work["as_of_date"])
    if origin_date is not None:
        cutoff = pd.Timestamp(origin_date)
        work = work[work["as_of_date"] <= cutoff]
        if work.empty:
            return pd.DataFrame()

    # Latest available state per region at or before origin_date
    latest_by_region = (
        work.sort_values("as_of_date")
        .groupby("region_code", as_index=False)
        .last()
        .sort_values("region_code")
        .reset_index(drop=True)
    )

    non_agg_snap = latest_by_region[~latest_by_region["is_aggregate"].astype(bool)]
    frames: list[pd.DataFrame] = []

    for _, row in latest_by_region.iterrows():
        code = str(row["region_code"])
        orig_ts = pd.Timestamp(row["as_of_date"])

        if code in region_params:
            p = region_params[code]
        elif code == GLOBAL_SYNC_CODE:
            p = _derive_global_sync_params(non_agg_snap, region_params, registry=registry)
        else:
            p = DEFAULT_CYCLE_DYNAMICS

        proj = project_cycle_horizon(
            level=float(row["cycle_level"]),
            velocity=float(row["cycle_velocity"]),
            kalman_var=float(row["kalman_var"]),
            rho=float(p["rho"]),
            freq_rad=float(p["freq_rad"]),
            q_var=float(p["q_var"]),
            horizons=horizons,
        )
        proj["forecast_origin_date"] = orig_ts
        proj["target_date"] = [orig_ts + pd.DateOffset(months=int(h)) for h in proj["horizon_months"]]
        proj["region_code"] = code
        proj["region_name"] = str(row["region_name"])
        proj["is_aggregate"] = bool(row["is_aggregate"])
        frames.append(proj)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    col_order = [
        "forecast_origin_date",
        "target_date",
        "horizon_months",
        "region_code",
        "region_name",
        "is_aggregate",
        "cycle_level_pred",
        "cycle_velocity_pred",
        "phase_angle_pred",
        "amplitude_pred",
        "phase_label_pred",
        "forecast_std",
        "level_ci_low",
        "level_ci_high",
    ]
    return (
        out[col_order]
        .sort_values(["region_code", "forecast_origin_date", "horizon_months"])
        .reset_index(drop=True)
    )
