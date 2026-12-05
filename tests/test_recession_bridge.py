"""Calibration, polar-origin safety, base-rate harmony, and lag-1 durability tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.charts_v2 import break_phase_wraparounds
from core.cycle.global_composite import attach_global_composite
from core.cycle.kalman_phase import compute_region_kalman_phases
from core.cycle.recession_bridge import (
    compute_recession_probabilities,
    detect_cli_contractions,
)
from core.registry import RegionConfig, RegionRegistry


def _make_synthetic_panel(periods: int = 240, seed: int = 7) -> tuple[pd.DataFrame, RegionRegistry]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", periods=periods, freq="MS")
    t = np.arange(periods, dtype=float)
    reg = RegionRegistry(
        regions=[
            RegionConfig(
                region_code="DEU", region_name="Germany", oecd_cli_code="DEU", oecd_cpi_code="DEU",
                is_aggregate=False, gdp_weight=0.5, benchmark_etf="EWG",
            ),
            RegionConfig(
                region_code="JPN", region_name="Japan", oecd_cli_code="JPN", oecd_cpi_code="JPN",
                is_aggregate=False, gdp_weight=0.5, benchmark_etf="EWJ",
            ),
        ]
    )

    rows = []
    for idx, r in enumerate(reg.regions):
        # Asymmetric cycle with periodic deeper recessions below 99.5 (~15-20% of months)
        wave = 100.2 + 0.9 * np.sin(2.0 * np.pi * t / 54.0 + idx) - 0.5 * np.maximum(
            -np.sin(2.0 * np.pi * t / 54.0 + idx), 0.0
        ) ** 2
        cli = wave + rng.normal(0.0, 0.06, periods)
        cpi = 2.0 + 0.8 * np.cos(2.0 * np.pi * t / 54.0 + idx)
        for dt, cv, pv in zip(dates, cli, cpi):
            rows.append(
                {
                    "as_of_date": dt,
                    "region_code": r.region_code,
                    "region_name": r.region_name,
                    "is_aggregate": False,
                    "benchmark_etf": r.benchmark_etf,
                    "cli": float(cv),
                    "cpi_yoy": float(pv),
                    "recession_actual": pd.NA,
                }
            )
    df = pd.DataFrame(rows)
    df["recession_actual"] = df["recession_actual"].astype("Int64")
    return df, reg


def test_near_origin_low_amplitude_cannot_blow_up_recession_prob() -> None:
    """Near-origin weak amplitude (r < 0.25) must never trigger extreme recession probability (>= 0.50)."""
    raw_panel, reg = _make_synthetic_panel(periods=240, seed=13)
    phased = compute_region_kalman_phases(raw_panel, blend_us_cfnai=False)

    # Force the final observation of DEU to sit near the polar origin (r ~ 0.12, angle ~ 264°)
    deu_last_idx = phased[phased["region_code"] == "DEU"].index[-1]
    phased.loc[deu_last_idx, "cycle_level"] = -0.015
    phased.loc[deu_last_idx, "cycle_velocity"] = -0.120
    phased.loc[deu_last_idx, "amplitude"] = float(np.hypot(-0.015, -0.120))
    phased.loc[deu_last_idx, "phase_angle_deg"] = float(
        np.degrees(np.arctan2(-0.120, -0.015)) % 360.0
    )

    with_global = attach_global_composite(phased, reg)
    scored, _ = compute_recession_probabilities(with_global, reg)

    deu_last = scored[scored["region_code"] == "DEU"].sort_values("as_of_date").iloc[-1]
    assert float(deu_last["amplitude"]) < 0.25
    assert float(deu_last["recession_prob"]) < 0.50, (
        f"Polar-origin blow-up: amplitude={deu_last['amplitude']:.3f} gave prob={deu_last['recession_prob']:.3f}"
    )


def test_international_target_base_rates_are_realistic_and_lag1_metrics_valid() -> None:
    """International below-trend contraction base rates must stay within [0.08, 0.30]."""
    raw_panel, reg = _make_synthetic_panel(periods=240, seed=19)
    phased = compute_region_kalman_phases(raw_panel, blend_us_cfnai=False)

    for code, grp in phased.groupby("region_code"):
        flags = detect_cli_contractions(grp["cli"], cycle_level=grp["cycle_level"])
        base_rate = float(flags.mean())
        assert 0.08 <= base_rate <= 0.30, (
            f"Unrealistic contraction base rate for {code}: {base_rate:.3f} (expected 0.08..0.30)"
        )

    with_global = attach_global_composite(phased, reg)
    _, metrics = compute_recession_probabilities(with_global, reg)
    assert not metrics.empty
    assert set(metrics["horizon_months"].unique()) == {0, 3, 6, 12, 18}
    now_metrics = metrics[metrics["horizon_months"] == 0]
    assert (now_metrics["base_rate"].between(0.08, 0.30)).all()
    assert now_metrics["lag1_roc_auc"].notna().all()
    assert (now_metrics["lag1_roc_auc"].between(0.5, 1.0)).all()
    assert (now_metrics["lag1_brier_score"].between(0.0, 0.35)).all()


def test_phase_wraparound_inserts_nan_breaks() -> None:
    """Consecutive angle jumps > 180° must insert NaN breaks to prevent vertical sawtooth lines."""
    dates = pd.date_range("2025-01-01", periods=4, freq="MS")
    angles = np.array([10.0, 2.0, 355.0, 348.0])
    out_x, out_y = break_phase_wraparounds(dates, angles)
    assert len(out_x) == 5
    assert np.isnan(out_y[2])
    assert out_y[1] == 2.0 and out_y[3] == 355.0
