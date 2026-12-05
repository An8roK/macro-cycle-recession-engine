"""Strict zero-lookahead causality and clockwise sine-wave sanity tests for Kalman phase engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.cycle.kalman_phase import (
    CLOCKWISE_STAGE_ORDER,
    classify_phase_stage,
    compute_causal_inflation_z,
    compute_kalman_phase_from_activity,
)


def test_kalman_strict_zero_lookahead_under_extreme_future_shock() -> None:
    """Appending an extreme synthetic shock at T-12..T must not alter filtered outputs <= T-24."""
    rng = np.random.default_rng(42)
    n = 240
    dates = pd.date_range("2000-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    base_wave = 1.5 * np.sin(2.0 * np.pi * t / 48.0) + rng.normal(0.0, 0.12, n)
    series_full = pd.Series(base_wave, index=dates)

    # 1. Truncate at T - 24 and run causal Kalman filter
    cutoff = n - 24
    series_trunc = series_full.iloc[:cutoff].copy()
    res_trunc = compute_kalman_phase_from_activity(series_trunc)

    # 2. Append an extreme +50 / -50 shock at T-12..T and re-run on full length
    series_shocked = series_full.copy()
    series_shocked.iloc[n - 12 : n - 6] += 50.0
    series_shocked.iloc[n - 6 :] -= 50.0
    res_shocked = compute_kalman_phase_from_activity(series_shocked).iloc[:cutoff]

    # Assert strict causality within 1e-9 across level, velocity, phase_angle_deg, amplitude, kalman_var
    for col in ("cycle_level", "cycle_velocity", "phase_angle_deg", "amplitude", "kalman_var"):
        np.testing.assert_allclose(
            res_trunc[col].to_numpy(dtype=float),
            res_shocked[col].to_numpy(dtype=float),
            atol=1e-9,
            rtol=1e-9,
            err_msg=f"Look-ahead leakage detected in {col}!",
        )


def test_causal_inflation_z_zero_lookahead() -> None:
    """Future inflation shocks must never perturb historical inflation_z."""
    dates = pd.date_range("2000-01-01", periods=180, freq="MS")
    cpi = pd.Series(2.0 + 0.8 * np.sin(np.arange(180) / 10.0), index=dates)
    cutoff = 156

    z_trunc = compute_causal_inflation_z(cpi.iloc[:cutoff])
    cpi_shocked = cpi.copy()
    cpi_shocked.iloc[cutoff + 6 :] = 95.0
    z_shocked = compute_causal_inflation_z(cpi_shocked).iloc[:cutoff]

    np.testing.assert_allclose(z_trunc.to_numpy(), z_shocked.to_numpy(), atol=1e-12)


def test_pure_sine_wave_rotates_monotonically_clockwise() -> None:
    """A pure 48M sine wave must progress monotonically clockwise across all 4 quadrants / 8 stages."""
    n = 192  # 4 full 48-month cycles
    dates = pd.date_range("1990-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    sine = pd.Series(2.0 * np.sin(2.0 * np.pi * t / 48.0), index=dates)

    res = compute_kalman_phase_from_activity(sine)
    # Inspect settled cycles (months 60..156 = 2 full clean cycles)
    settled = res.iloc[60:156]
    angles = settled["phase_angle_deg"].to_numpy()

    # Clockwise angular step: (prev - curr) % 360 should be strictly positive (~7.5 deg/month)
    cw_steps = (angles[:-1] - angles[1:]) % 360.0
    assert (cw_steps > 2.0).all() and (cw_steps < 18.0).all(), (
        f"Expected smooth clockwise rotation (~7.5°/mo), got min={cw_steps.min():.2f}, max={cw_steps.max():.2f}"
    )

    # All 8 granular stages must be visited in exact clockwise order
    observed_stages: list[str] = []
    for label in settled["phase_label"]:
        if not observed_stages or observed_stages[-1] != label:
            observed_stages.append(label)

    # Find a complete 8-stage loop starting at "Initial Recovery"
    start_idx = observed_stages.index("Initial Recovery")
    cycle_8 = tuple(observed_stages[start_idx : start_idx + 8])
    assert cycle_8 == CLOCKWISE_STAGE_ORDER, (
        f"Expected clockwise 8-stage order {CLOCKWISE_STAGE_ORDER}, got {cycle_8}"
    )


def test_phase_stage_angle_boundaries() -> None:
    """Verify every 45-degree boundary maps cleanly without gaps or out-of-range errors."""
    assert classify_phase_stage(0.0) == "Late Upswing / Peak"
    assert classify_phase_stage(44.99) == "Late Upswing / Peak"
    assert classify_phase_stage(45.0) == "Mid Expansion"
    assert classify_phase_stage(90.0) == "Early Upswing"
    assert classify_phase_stage(135.0) == "Initial Recovery"
    assert classify_phase_stage(180.0) == "Deep Contraction / Trough"
    assert classify_phase_stage(225.0) == "Accelerating Contraction"
    assert classify_phase_stage(270.0) == "Late Slowdown / Stagnation"
    assert classify_phase_stage(315.0) == "Early Slowdown"
    assert classify_phase_stage(359.99) == "Early Slowdown"
