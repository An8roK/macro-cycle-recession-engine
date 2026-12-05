"""Unit tests for the GDP-Weighted Global Vector Composite & Synchronization Index R_t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.cycle.global_composite import (
    GLOBAL_SYNC_CODE,
    attach_global_composite,
    compute_circular_global_step,
)
from core.registry import RegionConfig, RegionRegistry


def test_global_sync_identical_angles_equals_one() -> None:
    """Identical phase angles across all economies must yield R_t == 1.0."""
    angles = np.array([65.0, 65.0, 65.0, 65.0])
    amps = np.array([1.2, 0.8, 1.5, 1.0])
    weights = np.array([0.4, 0.3, 0.2, 0.1])

    mean_angle, sync_r, comp_amp = compute_circular_global_step(angles, amps, weights)
    assert np.isclose(sync_r, 1.0, atol=1e-12)
    assert np.isclose(mean_angle, 65.0, atol=1e-9)
    expected_amp = float(np.sum(weights * amps))
    assert np.isclose(comp_amp, expected_amp, atol=1e-12)


def test_global_sync_opposite_angles_equals_zero() -> None:
    """Equal-weight economies at exact opposite angles (180° apart) must yield R_t == 0.0."""
    angles = np.array([40.0, 220.0])
    amps = np.array([1.5, 1.5])
    weights = np.array([0.5, 0.5])

    _, sync_r, comp_amp = compute_circular_global_step(angles, amps, weights)
    assert np.isclose(sync_r, 0.0, atol=1e-12)
    assert np.isclose(comp_amp, 0.0, atol=1e-12)


def test_global_sync_wraps_cleanly_across_zero_degrees() -> None:
    """Circular mean of 350° and 10° with equal weights must equal 0° (not 180°)."""
    mean_angle, sync_r, _ = compute_circular_global_step(
        angles_deg=np.array([350.0, 10.0]),
        amplitudes=np.array([1.0, 1.0]),
        weights=np.array([0.5, 0.5]),
    )
    assert min(mean_angle, 360.0 - mean_angle) < 1e-9
    assert np.isclose(sync_r, np.cos(np.radians(10.0)), atol=1e-9)


def test_attach_global_composite_excludes_aggregates_and_broadcasts_sync() -> None:
    """GLOBAL_SYNC must weight only non-aggregate countries and broadcast R_t to all rows."""
    reg = RegionRegistry(
        regions=[
            RegionConfig(
                region_code="USA", region_name="US", oecd_cli_code="USA", oecd_cpi_code="USA",
                is_aggregate=False, gdp_weight=0.5, benchmark_etf="VTI",
            ),
            RegionConfig(
                region_code="DEU", region_name="DE", oecd_cli_code="DEU", oecd_cpi_code="DEU",
                is_aggregate=False, gdp_weight=0.5, benchmark_etf="EWG",
            ),
            RegionConfig(
                region_code="G20", region_name="G20", oecd_cli_code="G20", oecd_cpi_code="G20",
                is_aggregate=True, gdp_weight=0.0, benchmark_etf="ACWI",
            ),
        ]
    )
    d = pd.Timestamp("2025-01-01")
    panel = pd.DataFrame(
        [
            {
                "as_of_date": d, "region_code": "USA", "region_name": "US", "is_aggregate": False,
                "benchmark_etf": "VTI", "cli": 101.0, "cpi_yoy": 2.5, "recession_actual": 0,
                "cycle_level": 1.0, "cycle_velocity": 0.0, "phase_angle_deg": 0.0, "amplitude": 1.0,
                "phase_label": "Late Upswing / Peak", "inflation_z": 0.2, "kalman_var": 0.1,
            },
            {
                "as_of_date": d, "region_code": "DEU", "region_name": "DE", "is_aggregate": False,
                "benchmark_etf": "EWG", "cli": 99.0, "cpi_yoy": 2.0, "recession_actual": pd.NA,
                "cycle_level": -1.0, "cycle_velocity": 0.0, "phase_angle_deg": 180.0, "amplitude": 1.0,
                "phase_label": "Deep Contraction / Trough", "inflation_z": -0.2, "kalman_var": 0.1,
            },
            {
                "as_of_date": d, "region_code": "G20", "region_name": "G20", "is_aggregate": True,
                "benchmark_etf": "ACWI", "cli": 100.5, "cpi_yoy": 3.0, "recession_actual": pd.NA,
                "cycle_level": 0.5, "cycle_velocity": 0.5, "phase_angle_deg": 45.0, "amplitude": 0.7,
                "phase_label": "Mid Expansion", "inflation_z": 0.5, "kalman_var": 0.1,
            },
        ]
    )

    out = attach_global_composite(panel, reg)
    assert GLOBAL_SYNC_CODE in set(out["region_code"])
    # USA (0°) and DEU (180°) cancel completely -> R_t == 0.0 even though G20 is at 45°
    assert np.allclose(out["global_sync_index"].to_numpy(), 0.0, atol=1e-12)
