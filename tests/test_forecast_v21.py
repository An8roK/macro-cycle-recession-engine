"""v2.1 unit & regression tests: multi-horizon recession embargo, monotonicity, 18M Kalman forecast, and UI."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from core.charts_v2 import (
    build_recession_term_structure_chart,
    build_regional_sine_deep_dive_chart,
    build_sine_wave_cycle_chart,
)
from core.cycle.global_composite import GLOBAL_SYNC_CODE, attach_global_composite
from core.cycle.kalman_forecast import build_forecast_panel, project_cycle_horizon
from core.cycle.kalman_phase import (
    classify_phase_stage,
    compute_region_kalman_phases,
    fit_all_region_cycle_dynamics,
    fit_damped_cycle_dynamics,
)
from core.cycle.recession_bridge import (
    FORWARD_PROB_COLUMNS,
    compute_recession_probabilities,
)
from core.publish.bq_publisher import build_validated_forecast_df
from core.registry import RegionConfig, RegionRegistry


def _make_nber_and_intl_panel(periods: int = 260, seed: int = 11) -> tuple[pd.DataFrame, RegionRegistry]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1998-01-01", periods=periods, freq="MS")
    t = np.arange(periods, dtype=float)
    reg = RegionRegistry(
        regions=[
            RegionConfig(
                region_code="USA",
                region_name="United States",
                oecd_cli_code="USA",
                oecd_cpi_code="USA",
                is_aggregate=False,
                gdp_weight=0.55,
                benchmark_etf="VTI",
                fred_recession_series="USREC",
            ),
            RegionConfig(
                region_code="DEU",
                region_name="Germany",
                oecd_cli_code="DEU",
                oecd_cpi_code="DEU",
                is_aggregate=False,
                gdp_weight=0.45,
                benchmark_etf="EWG",
            ),
            RegionConfig(
                region_code="G20",
                region_name="G20 Global Aggregate",
                oecd_cli_code="G20",
                oecd_cpi_code="G20",
                is_aggregate=True,
                gdp_weight=0.0,
                benchmark_etf="ACWI",
            ),
        ]
    )

    rows: list[dict] = []
    for idx, r in enumerate(reg.regions):
        phase = idx * 0.5
        wave = 100.15 + 1.05 * np.sin(2.0 * np.pi * t / 52.0 + phase) - 0.35 * np.maximum(
            -np.sin(2.0 * np.pi * t / 52.0 + phase), 0.0
        ) ** 2
        cli = wave + rng.normal(0.0, 0.05, periods)
        cpi = 2.2 + 0.9 * np.cos(2.0 * np.pi * t / 52.0 + phase)
        # Explicit synthetic NBER-style recession labels for USA (~15% base rate)
        usrec = ((wave < 99.3) & (np.cos(2.0 * np.pi * t / 52.0 + phase) < 0.15)).astype(int)
        for i, (dt, cv, pv) in enumerate(zip(dates, cli, cpi)):
            rows.append(
                {
                    "as_of_date": dt,
                    "region_code": r.region_code,
                    "region_name": r.region_name,
                    "is_aggregate": r.is_aggregate,
                    "benchmark_etf": r.benchmark_etf,
                    "cli": float(cv),
                    "cpi_yoy": float(pv),
                    "recession_actual": int(usrec[i]) if r.region_code == "USA" else pd.NA,
                }
            )
    df = pd.DataFrame(rows)
    df["recession_actual"] = df["recession_actual"].astype("Int64")
    return df, reg


def test_multi_horizon_recession_strict_causal_embargo() -> None:
    """Mutating future recession labels strictly after index `t` must cause ZERO change in
    `recession_prob` and `rec_prob_{3,6,12,18}m` at all indices `<= t`."""
    raw_panel, reg = _make_nber_and_intl_panel(periods=240, seed=21)
    phased = compute_region_kalman_phases(raw_panel, blend_us_cfnai=False)
    base_panel = attach_global_composite(phased, reg)

    # Pick an OOS cutoff date with plenty of training history before and >40 months after
    usa_dates = sorted(base_panel[base_panel["region_code"] == "USA"]["as_of_date"].unique())
    cutoff_idx = 180
    cutoff_date = pd.Timestamp(usa_dates[cutoff_idx])

    mutated_panel = base_panel.copy()
    future_usa_mask = (mutated_panel["region_code"] == "USA") & (mutated_panel["as_of_date"] > cutoff_date)
    # Invert every USA recession label strictly after cutoff_date
    orig_future = mutated_panel.loc[future_usa_mask, "recession_actual"].astype(int)
    mutated_panel.loc[future_usa_mask, "recession_actual"] = (1 - orig_future).astype("Int64")

    scored_base, _ = compute_recession_probabilities(base_panel, reg)
    scored_mut, _ = compute_recession_probabilities(mutated_panel, reg)

    usa_base = (
        scored_base[(scored_base["region_code"] == "USA") & (scored_base["as_of_date"] <= cutoff_date)]
        .sort_values("as_of_date")
        .reset_index(drop=True)
    )
    usa_mut = (
        scored_mut[(scored_mut["region_code"] == "USA") & (scored_mut["as_of_date"] <= cutoff_date)]
        .sort_values("as_of_date")
        .reset_index(drop=True)
    )

    for col in ("recession_prob", *FORWARD_PROB_COLUMNS):
        np.testing.assert_allclose(
            usa_base[col].to_numpy(dtype=float),
            usa_mut[col].to_numpy(dtype=float),
            atol=1e-12,
            rtol=1e-12,
            err_msg=f"Embargo violation detected in {col}: mutating labels > {cutoff_date.date()} altered <= cutoff!",
        )


def test_multi_horizon_monotonicity_bounds_and_metrics() -> None:
    """All forward probabilities must lie in [0, 1], obey 3M <= 6M <= 12M <= 18M, and emit 5-horizon metrics."""
    raw_panel, reg = _make_nber_and_intl_panel(periods=240, seed=31)
    phased = compute_region_kalman_phases(raw_panel, blend_us_cfnai=False)
    with_global = attach_global_composite(phased, reg)
    scored, metrics = compute_recession_probabilities(with_global, reg)

    for col in ("recession_prob", *FORWARD_PROB_COLUMNS):
        assert scored[col].notna().all()
        assert ((scored[col] >= 0.0) & (scored[col] <= 1.0)).all()

    assert (scored["rec_prob_3m"] <= scored["rec_prob_6m"] + 1e-12).all()
    assert (scored["rec_prob_6m"] <= scored["rec_prob_12m"] + 1e-12).all()
    assert (scored["rec_prob_12m"] <= scored["rec_prob_18m"] + 1e-12).all()

    assert set(metrics["horizon_label"].unique()) == {"Now", "3M", "6M", "12M", "18M"}
    for req_col in ("roc_auc", "brier_score", "base_rate", "mean_pred_prob"):
        assert req_col in metrics.columns
        assert metrics[req_col].notna().all()


def test_kalman_forecast_continuity_clockwise_damping_and_expanding_std() -> None:
    """Verify exact h=0 continuity, clockwise rotation, monotonic amplitude damping, and widening forecast_std."""
    level0 = 1.10
    vel0 = 0.65
    var0 = 0.04
    rho = 0.94
    freq_rad = float(2.0 * np.pi / 48.0)  # 7.5 deg/month
    q_var = 0.06

    fc = project_cycle_horizon(
        level=level0,
        velocity=vel0,
        kalman_var=var0,
        rho=rho,
        freq_rad=freq_rad,
        q_var=q_var,
        horizons=18,
    )
    assert len(fc) == 18
    assert list(fc["horizon_months"]) == list(range(1, 19))

    # 1. Exact analytical continuity from h=0 -> h=1 (T @ [level0, vel0])
    c, s = np.cos(freq_rad), np.sin(freq_rad)
    expected_lvl1 = rho * (c * level0 + s * vel0)
    expected_vel1 = rho * (-s * level0 + c * vel0)
    assert np.isclose(fc.iloc[0]["cycle_level_pred"], expected_lvl1, atol=1e-12)
    assert np.isclose(fc.iloc[0]["cycle_velocity_pred"], expected_vel1, atol=1e-12)

    # 2. Strict clockwise phase progression (theta decreases by deg(freq_rad) per month)
    angle0 = float(np.degrees(np.arctan2(vel0, level0)) % 360.0)
    angles = np.concatenate([[angle0], fc["phase_angle_pred"].to_numpy(dtype=float)])
    cw_steps = (angles[:-1] - angles[1:]) % 360.0
    np.testing.assert_allclose(cw_steps, np.degrees(freq_rad), atol=1e-9)

    # 3. Monotonic amplitude damping matching rho^h * amp0
    amp0 = float(np.hypot(level0, vel0))
    amps = fc["amplitude_pred"].to_numpy(dtype=float)
    expected_amps = amp0 * (rho ** np.arange(1, 19))
    np.testing.assert_allclose(amps, expected_amps, atol=1e-12)
    assert np.all(np.diff(np.concatenate([[amp0], amps])) < 0.0)

    # 4. Monotonically expanding forecast_std and valid ±1σ CI bounds
    stds = fc["forecast_std"].to_numpy(dtype=float)
    assert stds[0] > np.sqrt(var0)
    assert np.all(np.diff(stds) > 0.0)
    np.testing.assert_allclose(
        fc["level_ci_low"].to_numpy(),
        fc["cycle_level_pred"].to_numpy() - stds,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fc["level_ci_high"].to_numpy(),
        fc["cycle_level_pred"].to_numpy() + stds,
        atol=1e-12,
    )


def test_build_forecast_panel_covers_all_regions_and_validates_contract() -> None:
    """`build_forecast_panel` must project all regions including GLOBAL_SYNC & G20 and pass Pydantic."""
    raw_panel, reg = _make_nber_and_intl_panel(periods=180, seed=41)
    phased = compute_region_kalman_phases(raw_panel, blend_us_cfnai=False)
    with_global = attach_global_composite(phased, reg)
    params = fit_all_region_cycle_dynamics(with_global)

    # Sanity-check fitted dynamics on a pure clockwise sine wave
    t = np.arange(120, dtype=float)
    pure_fit = fit_damped_cycle_dynamics(np.sin(2 * np.pi * t / 48.0), np.cos(2 * np.pi * t / 48.0))
    assert np.isclose(pure_fit["freq_rad"], 2 * np.pi / 48.0, atol=0.01)

    fc_panel = build_forecast_panel(with_global, region_params=params, horizons=18, registry=reg)
    validated = build_validated_forecast_df(fc_panel, model_version="v2.1.0")

    expected_regions = {"USA", "DEU", "G20", GLOBAL_SYNC_CODE}
    assert set(validated["region_code"].unique()) == expected_regions
    assert len(validated) == len(expected_regions) * 18

    # Check every region damps smoothly and expands uncertainty monotonically
    for code, grp in validated.groupby("region_code"):
        g = grp.sort_values("horizon_months")
        assert np.all(np.diff(g["forecast_std"].to_numpy()) > 0.0), f"{code} std did not grow monotonically"
        assert np.all(np.diff(g["amplitude_pred"].to_numpy()) <= 1e-12), f"{code} amplitude did not damp"


def test_charts_with_18m_forecast_on_off_and_term_structure() -> None:
    """Single-region & multi-region Sine-Wave charts render cleanly with 18M forecast ON/OFF + historical scrub."""
    raw_panel, reg = _make_nber_and_intl_panel(periods=180, seed=51)
    phased = compute_region_kalman_phases(raw_panel, blend_us_cfnai=False)
    with_global = attach_global_composite(phased, reg)
    scored, _ = compute_recession_probabilities(with_global, reg)
    params = fit_all_region_cycle_dynamics(scored)
    fc_panel = build_forecast_panel(scored, region_params=params, horizons=18, registry=reg)

    dates = sorted(scored["as_of_date"].unique())
    start_dt = pd.Timestamp(dates[-48])
    latest_dt = pd.Timestamp(dates[-1])
    hist_end_dt = pd.Timestamp(dates[-24])

    # Single-region forecast OFF vs ON at latest date
    fig_off = build_sine_wave_cycle_chart(
        scored, start_dt, latest_dt, ["USA"], show_envelope=True, show_forecast=False
    )
    fig_on = build_sine_wave_cycle_chart(
        scored,
        start_dt,
        latest_dt,
        ["USA"],
        show_envelope=True,
        show_forecast=True,
        forecast_df=fc_panel,
        region_params=params,
    )
    names_off = [tr.name for tr in fig_off.data]
    names_on = [tr.name for tr in fig_on.data]
    assert "18M Kalman Forecast (Predicted)" not in names_off
    assert "18M Kalman Forecast (Predicted)" in names_on
    assert "±1σ Forecast Uncertainty Cone" in names_on
    assert "Historical (Realized)" in names_on

    # Verify x-axis extends 18 months beyond latest_dt and h=0 connects seamlessly
    fc_trace = [tr for tr in fig_on.data if tr.name == "18M Kalman Forecast (Predicted)"][0]
    assert len(fc_trace.x) == 19  # h=0..18
    assert pd.Timestamp(fc_trace.x[0]) == latest_dt
    assert pd.Timestamp(fc_trace.x[-1]) == latest_dt + pd.DateOffset(months=18)

    # Confirm horizontal legend sits cleanly below the x-axis (zero title-legend overlap)
    assert fig_on.layout.legend.y < 0.0
    assert fig_on.layout.margin.b >= 100

    # Confirm low-conviction +18M callout guard when amplitude_pred < 0.30
    damped_params = {"USA": {"rho": 0.88, "freq_rad": float(2.0 * np.pi / 48.0), "q_var": 0.06}}
    fig_low_conv = build_sine_wave_cycle_chart(
        scored,
        start_dt,
        latest_dt,
        ["USA"],
        show_envelope=True,
        show_forecast=True,
        forecast_df=None,
        region_params=damped_params,
    )
    ann_texts_low = [str(a.text) for a in fig_low_conv.layout.annotations]
    assert any("+18M Near-Trend (Low Conviction)" in t and "r=" in t for t in ann_texts_low), (
        f"Expected low-conviction +18M callout when amplitude_pred < 0.30, got {ann_texts_low}"
    )
    assert not any("+18M</b>: Deep Contraction" in t for t in ann_texts_low)

    # Confirm high-conviction +18M callout preserves predicted stage when amplitude_pred >= 0.30
    strong_df = scored[scored["region_code"] == "USA"].copy()
    last_idx = strong_df.index[-1]
    strong_df.loc[last_idx, "cycle_level"] = 1.4
    strong_df.loc[last_idx, "cycle_velocity"] = 0.8
    strong_df.loc[last_idx, "amplitude"] = float(np.hypot(1.4, 0.8))
    strong_params = {"USA": {"rho": 0.985, "freq_rad": float(2.0 * np.pi / 60.0), "q_var": 0.04}}
    fig_high_conv = build_sine_wave_cycle_chart(
        strong_df,
        start_dt,
        latest_dt,
        ["USA"],
        show_envelope=True,
        show_forecast=True,
        forecast_df=None,
        region_params=strong_params,
    )
    ann_texts_high = [str(a.text) for a in fig_high_conv.layout.annotations]
    assert any("<b>+18M</b>:" in t and "r=" in t for t in ann_texts_high)
    assert not any("Near-Trend (Low Conviction)" in t for t in ann_texts_high)

    # Single-region historical scrub (end_date < latest_date) computes causal analytical projection
    fig_hist = build_sine_wave_cycle_chart(
        scored,
        start_dt,
        hist_end_dt,
        ["USA"],
        show_envelope=False,
        show_forecast=True,
        forecast_df=fc_panel,
        region_params=params,
    )
    hist_fc_trace = [tr for tr in fig_hist.data if tr.name == "18M Kalman Forecast (Predicted)"][0]
    assert pd.Timestamp(hist_fc_trace.x[0]) == hist_end_dt
    assert pd.Timestamp(hist_fc_trace.x[-1]) == hist_end_dt + pd.DateOffset(months=18)

    # Multi-region forecast ON/OFF
    fig_multi_on = build_sine_wave_cycle_chart(
        scored,
        start_dt,
        latest_dt,
        [GLOBAL_SYNC_CODE, "G20", "USA", "DEU"],
        show_envelope=True,
        show_forecast=True,
        forecast_df=fc_panel,
        region_params=params,
    )
    multi_names = [tr.name for tr in fig_multi_on.data]
    assert "18M Kalman Forecast (Predicted)" in multi_names
    assert "±1σ Forecast Uncertainty Cone" in multi_names

    # Recession Risk Term Structure bar chart & Tab 2 multi-horizon overlays
    usa_df = scored[scored["region_code"] == "USA"].sort_values("as_of_date")
    ts_fig = build_recession_term_structure_chart(usa_df.iloc[-1], "United States", latest_dt.strftime("%Y-%m"))
    assert len(ts_fig.data) == 1
    assert list(ts_fig.data[0].x) == ["Now", "3M", "6M", "12M", "18M"]

    tab2_fig = build_regional_sine_deep_dive_chart(
        usa_df, visible_horizons=["Now", "6M", "12M", "18M"]
    )
    tab2_names = [tr.name for tr in tab2_fig.data]
    assert any("6M Forward" in str(n) for n in tab2_names)
    assert any("12M Forward" in str(n) for n in tab2_names)
    assert any("18M Forward" in str(n) for n in tab2_names)


def test_app_v21_forecast_toggle_and_zero_duplicate_default_warnings(monkeypatch, caplog) -> None:
    """AppTest end-to-end check: Tab 1 18M Kalman Forecast toggle ON/OFF & zero Streamlit logger warnings."""
    from streamlit.testing.v1 import AppTest
    from core.publish import bq_publisher as bq_pub_mod
    from src import warehouse as wh_mod

    caplog.set_level(logging.WARNING, logger="streamlit")
    monkeypatch.setenv("USE_LOCAL_SIGNALS", "0")

    dates = pd.date_range("2010-01-01", periods=180, freq="MS")
    t = np.arange(180, dtype=float)
    rows: list[dict] = []
    for idx, code in enumerate([GLOBAL_SYNC_CODE, "G20", "USA", "DEU"]):
        level = 1.0 * np.sin(2.0 * np.pi * t / 48.0 + idx * 0.4)
        vel = 1.0 * np.cos(2.0 * np.pi * t / 48.0 + idx * 0.4)
        angle = np.degrees(np.arctan2(vel, level)) % 360.0
        amp = np.hypot(level, vel)
        for dt, x, y, a, r in zip(dates, level, vel, angle, amp):
            p_now = 0.12 if x >= 0 else 0.35
            rows.append(
                {
                    "as_of_date": dt,
                    "region_code": code,
                    "region_name": f"Region {code}",
                    "is_aggregate": code in (GLOBAL_SYNC_CODE, "G20"),
                    "benchmark_etf": "VTI",
                    "cycle_level": float(x),
                    "cycle_velocity": float(y),
                    "phase_angle_deg": float(a),
                    "amplitude": float(r),
                    "phase_label": classify_phase_stage(float(a)),
                    "inflation_z": 0.1,
                    "kalman_var": 0.05,
                    "recession_prob": p_now,
                    "rec_prob_3m": p_now,
                    "rec_prob_6m": min(1.0, p_now + 0.05),
                    "rec_prob_12m": min(1.0, p_now + 0.12),
                    "rec_prob_18m": min(1.0, p_now + 0.20),
                    "global_sync_index": 0.72,
                    "model_version": "v2.1.0",
                    "published_at": pd.Timestamp("2026-01-01", tz="UTC"),
                }
            )
    synth_df = pd.DataFrame(rows)
    params = fit_all_region_cycle_dynamics(synth_df)
    fc_df = build_forecast_panel(synth_df, region_params=params, horizons=18)

    fake_pub = MagicMock()
    fake_pub.read_signals.return_value = synth_df
    fake_pub.read_forecasts.return_value = fc_df
    fake_pub.get_contract_metadata.return_value = {
        "table_id": "an8rok-labs.signals_macro.v1_cycle_phase_monthly",
        "location": "US",
        "clustering_fields": ["region_code", "as_of_date"],
        "row_count": len(synth_df),
        "region_count": 4,
        "min_date": "2010-01-01",
        "max_date": "2024-12-01",
        "latest_published_at": "2026-01-01T00:00:00+00:00",
    }
    monkeypatch.setattr(bq_pub_mod, "SignalsMacroPublisher", lambda *a, **kw: fake_pub)

    fake_wh = MagicMock()
    fake_wh.read_all_metrics.return_value = pd.DataFrame()
    fake_wh.read_monthly_features.return_value = pd.DataFrame()
    monkeypatch.setattr(wh_mod, "BigQueryWarehouse", lambda *a, **kw: fake_wh)

    main_path = Path(__file__).resolve().parents[1] / "main.py"
    at = AppTest.from_file(str(main_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Switch to Sine-Wave Cycle View (18M forecast defaults ON)
    sc = [w for w in at.get("segmented_control") if "Polar" in str(w.options)][0]
    sc.set_value("Sine-Wave Cycle View").run()
    assert not at.exception
    assert not at.warning

    # Toggle 18M Kalman Forecast OFF and back ON
    fc_toggle = [tg for tg in at.toggle if "18M Kalman Forecast" in tg.label][0]
    assert fc_toggle.value is True
    fc_toggle.set_value(False).run()
    assert not at.exception
    assert not at.warning
    fc_toggle = [tg for tg in at.toggle if "18M Kalman Forecast" in tg.label][0]
    fc_toggle.set_value(True).run()
    assert not at.exception
    assert not at.warning

    dup_warnings = [
        rec.getMessage()
        for rec in caplog.records
        if "was created with a default value" in rec.getMessage()
    ]
    assert not dup_warnings, f"Unexpected Streamlit duplicate-default warnings: {dup_warnings}"
