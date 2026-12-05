"""Global GDP-Weighted Vector Composite (GLOBAL_SYNC) & Synchronization Index R_t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.cycle.kalman_phase import classify_phase_stage
from core.registry import RegionRegistry

GLOBAL_SYNC_CODE = "GLOBAL_SYNC"
GLOBAL_SYNC_NAME = "Global GDP-Weighted Composite"
GLOBAL_SYNC_ETF = "ACWI"


def compute_circular_global_step(
    angles_deg: np.ndarray,
    amplitudes: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, float]:
    """Compute weighted circular mean angle, synchronization index R_t, and composite amplitude.

    R_t = || sum(w_i * [cos(theta_i), sin(theta_i)]) || in [0, 1]:
    - R_t == 1.0 when all active economies share the identical phase angle.
    - R_t == 0.0 when equal-weight economies sit at exact opposite angles (180° apart).
    """
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("Weights must have positive sum.")
    w_norm = w / w_sum

    rads = np.radians(np.asarray(angles_deg, dtype=float))
    c_bar = float(np.sum(w_norm * np.cos(rads)))
    s_bar = float(np.sum(w_norm * np.sin(rads)))

    sync_r = float(np.clip(np.hypot(c_bar, s_bar), 0.0, 1.0))
    mean_angle = float(np.degrees(np.arctan2(s_bar, c_bar)) % 360.0)
    if mean_angle >= 360.0:
        mean_angle = 0.0

    # Composite amplitude reflects average cyclical intensity modulated by global coherence R_t
    weighted_amp = float(np.sum(w_norm * np.asarray(amplitudes, dtype=float))) * sync_r
    return mean_angle, sync_r, weighted_amp


def build_global_sync_composite(
    phase_panel: pd.DataFrame,
    registry: RegionRegistry,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute GLOBAL_SYNC composite rows and the monthly Global Synchronization Index R_t.

    Returns:
        (global_sync_df, sync_index_series)
        - global_sync_df: Monthly rows for `region_code = 'GLOBAL_SYNC'`
        - sync_index_series: `pd.Series` indexed by `as_of_date` containing `R_t` in `[0, 1]`
    """
    non_agg_codes = {r.region_code for r in registry.non_aggregate_regions}
    raw_weight_map = {r.region_code: float(r.gdp_weight) for r in registry.non_aggregate_regions}

    constituents = phase_panel[phase_panel["region_code"].isin(non_agg_codes)].copy()
    if constituents.empty:
        raise ValueError("No non-aggregate constituent countries found to compute GLOBAL_SYNC.")

    records: list[dict] = []
    sync_map: dict[pd.Timestamp, float] = {}

    for as_of_date, grp in constituents.groupby("as_of_date", sort=True):
        active_codes = grp["region_code"].tolist()
        weights = np.array([raw_weight_map.get(c, 0.0) for c in active_codes], dtype=float)
        if float(weights.sum()) <= 0.0:
            weights = np.ones(len(active_codes), dtype=float)
        w_norm = weights / float(weights.sum())

        mean_angle, sync_r, comp_amp = compute_circular_global_step(
            angles_deg=grp["phase_angle_deg"].to_numpy(dtype=float),
            amplitudes=grp["amplitude"].to_numpy(dtype=float),
            weights=w_norm,
        )
        rad = np.radians(mean_angle)
        cycle_level = float(comp_amp * np.cos(rad))
        cycle_velocity = float(comp_amp * np.sin(rad))

        inf_z = float(np.sum(w_norm * grp["inflation_z"].to_numpy(dtype=float)))
        kalman_var = float(np.sum((w_norm**2) * grp["kalman_var"].to_numpy(dtype=float)))

        ts = pd.Timestamp(as_of_date)
        sync_map[ts] = sync_r
        records.append(
            {
                "as_of_date": ts,
                "region_code": GLOBAL_SYNC_CODE,
                "region_name": GLOBAL_SYNC_NAME,
                "is_aggregate": True,
                "benchmark_etf": GLOBAL_SYNC_ETF,
                "cli": float(np.sum(w_norm * grp["cli"].to_numpy(dtype=float))),
                "cpi_yoy": float(np.sum(w_norm * grp["cpi_yoy"].fillna(0.0).to_numpy(dtype=float))),
                "recession_actual": pd.NA,
                "cycle_level": cycle_level,
                "cycle_velocity": cycle_velocity,
                "phase_angle_deg": mean_angle,
                "amplitude": comp_amp,
                "phase_label": classify_phase_stage(mean_angle),
                "inflation_z": inf_z,
                "kalman_var": max(kalman_var, 1e-8),
                "global_sync_index": sync_r,
            }
        )

    sync_series = pd.Series(sync_map, name="global_sync_index", dtype="float64").sort_index()
    global_df = pd.DataFrame(records).sort_values("as_of_date").reset_index(drop=True)
    global_df["recession_actual"] = global_df["recession_actual"].astype("Int64")
    return global_df, sync_series


def attach_global_composite(
    phase_panel: pd.DataFrame,
    registry: RegionRegistry,
) -> pd.DataFrame:
    """Append GLOBAL_SYNC rows and broadcast monthly `global_sync_index` onto all rows."""
    global_df, sync_series = build_global_sync_composite(phase_panel, registry)
    enriched = phase_panel.copy()
    enriched["global_sync_index"] = enriched["as_of_date"].map(sync_series).fillna(0.0).astype("float64")

    combined = pd.concat([enriched, global_df], ignore_index=True)
    combined["recession_actual"] = combined["recession_actual"].astype("Int64")
    return combined.sort_values(["region_code", "as_of_date"]).reset_index(drop=True)
