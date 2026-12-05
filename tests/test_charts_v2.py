"""Unit tests for v2 Plotly charts: Sine-Wave Cycle View, phase segments, and Polar Clock."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.charts_v2 import (
    QUADRANT_STYLES,
    build_cycle_clock_chart,
    build_sine_wave_cycle_chart,
    quadrant_for_angle,
    split_phase_segments,
)
from core.cycle.global_composite import GLOBAL_SYNC_CODE
from core.cycle.kalman_phase import classify_phase_stage


def _make_synthetic_signals(regions: list[str], periods: int = 48) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=periods, freq="MS")
    t = np.arange(periods, dtype=float)
    rows: list[dict] = []
    for idx, code in enumerate(regions):
        omega = 2.0 * np.pi / 36.0
        phase_shift = idx * 0.6
        level = 1.1 * np.sin(omega * t + phase_shift)
        vel = 1.1 * np.cos(omega * t + phase_shift)
        angle = np.degrees(np.arctan2(vel, level)) % 360.0
        amp = np.hypot(level, vel)
        for dt, x, y, a, r in zip(dates, level, vel, angle, amp):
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
                    "inflation_z": 0.25,
                    "kalman_var": 0.08,
                    "recession_prob": 0.12 if x >= 0 else 0.45,
                    "global_sync_index": 0.72,
                }
            )
    return pd.DataFrame(rows)


def test_split_phase_segments_has_zero_gaps_across_quadrant_transitions() -> None:
    """Adjacent phase segments must share exact boundary (as_of_date, cycle_level) vertices."""
    df = _make_synthetic_signals(["USA"], periods=48)
    segments, turning_df = split_phase_segments(df)

    # 48 months over a 36M cycle crosses all 4 quadrants (>4 segments)
    assert len(segments) >= 5
    assert len(turning_df) == len(segments) - 1

    # Verify exact boundary vertex continuity between every consecutive segment pair
    for (q_prev, seg_prev), (q_next, seg_next) in zip(segments[:-1], segments[1:]):
        assert q_prev != q_next
        assert seg_prev["as_of_date"].iloc[-1] == seg_next["as_of_date"].iloc[0], (
            "Gap detected: adjacent phase segments must share the exact transition timestamp."
        )
        assert np.isclose(
            float(seg_prev["cycle_level"].iloc[-1]),
            float(seg_next["cycle_level"].iloc[0]),
            atol=1e-12,
        )

    # Confirm all 4 quadrants are visited
    visited_quads = {q for q, _ in segments}
    assert visited_quads == set(QUADRANT_STYLES.keys())


def test_single_region_sine_wave_renders_phase_colors_envelope_and_pins() -> None:
    """Single-region mode renders phase-colored fills, ±amplitude envelope, and Start/End pins."""
    df = _make_synthetic_signals(["USA"], periods=48)
    start_dt = pd.Timestamp("2020-01-01")
    end_dt = pd.Timestamp("2023-12-01")

    fig_with_env = build_sine_wave_cycle_chart(
        signals_df=df,
        start_date=start_dt,
        end_date=end_dt,
        selected_regions=["USA"],
        show_envelope=True,
    )
    trace_names = [t.name for t in fig_with_env.data if t.name]

    assert "± Amplitude Envelope (r_t)" in trace_names
    assert "Start Pin" in trace_names
    assert "End Pin" in trace_names
    assert "Quadrant Shift" in trace_names
    for q in ("Recovery", "Expansion", "Slowdown", "Contraction"):
        assert q in trace_names

    # Verify transparent background standards
    assert fig_with_env.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert fig_with_env.layout.plot_bgcolor == "rgba(0,0,0,0)"

    # Toggling show_envelope=False removes envelope traces cleanly
    fig_no_env = build_sine_wave_cycle_chart(
        signals_df=df,
        start_date=start_dt,
        end_date=end_dt,
        selected_regions=["USA"],
        show_envelope=False,
    )
    assert "± Amplitude Envelope (r_t)" not in [t.name for t in fig_no_env.data if t.name]


def test_multi_region_sine_wave_overlays_regions_and_handles_short_windows() -> None:
    """Multi-region mode overlays all selected regions cleanly including 2-month short windows."""
    regions = [GLOBAL_SYNC_CODE, "USA", "DEU", "CHN"]
    df = _make_synthetic_signals(regions, periods=48)

    # Standard multi-year window with GLOBAL_SYNC envelope
    fig = build_sine_wave_cycle_chart(
        signals_df=df,
        start_date=pd.Timestamp("2020-06-01"),
        end_date=pd.Timestamp("2023-06-01"),
        selected_regions=regions,
        show_envelope=True,
    )
    names = [t.name for t in fig.data if t.name]
    for reg in regions:
        assert reg in names
    assert "GLOBAL_SYNC ± Amplitude Envelope (r_t)" in names

    # Short 2-month window edge case (single-region & multi-region)
    short_multi = build_sine_wave_cycle_chart(
        signals_df=df,
        start_date=pd.Timestamp("2023-11-01"),
        end_date=pd.Timestamp("2023-12-01"),
        selected_regions=["USA", "CHN"],
        show_envelope=True,
    )
    assert len(short_multi.data) >= 6  # 2 regions * (line + start pin + end pin)

    short_single = build_sine_wave_cycle_chart(
        signals_df=df,
        start_date=pd.Timestamp("2023-11-01"),
        end_date=pd.Timestamp("2023-12-01"),
        selected_regions=["USA"],
        show_envelope=True,
    )
    assert "Start Pin" in [t.name for t in short_single.data if t.name]
    assert "End Pin" in [t.name for t in short_single.data if t.name]


def test_polar_clock_near_trend_label_sits_off_radial_tick_axis() -> None:
    """Near-Trend ring label should sit at theta=135° away from the 0° radial tick labels."""
    df = _make_synthetic_signals([GLOBAL_SYNC_CODE, "USA", "G20"], periods=12)
    fig = build_cycle_clock_chart(
        signals_df=df,
        selected_date=pd.Timestamp("2020-12-01"),
        selected_regions=[GLOBAL_SYNC_CODE, "USA", "G20"],
    )
    label_traces = [
        t for t in fig.data if getattr(t, "text", None) and "Near-Trend / Low Conviction" in t.text
    ]
    assert len(label_traces) == 1
    assert float(label_traces[0].theta[0]) == 135.0
    assert quadrant_for_angle(135.0) == "Recovery"


def test_tab1_sine_wave_slider_persistence_and_bidirectional_selectboxes(monkeypatch, caplog) -> None:
    """Regression test: manual slider drags must never snap back, sync with Start/End selects,
    and emit zero Streamlit duplicate-default logger warnings."""
    import logging
    from pathlib import Path
    from unittest.mock import MagicMock
    from streamlit.testing.v1 import AppTest
    from core.publish import bq_publisher as bq_pub_mod
    from src import warehouse as wh_mod

    caplog.set_level(logging.WARNING, logger="streamlit")

    # Build a 30-year synthetic panel (1996-01 -> 2025-12) so 1999-03..2003-09, GFC, and 2015..2018 exist
    dates = pd.date_range("1996-01-01", periods=360, freq="MS")
    t = np.arange(360, dtype=float)
    rows: list[dict] = []
    for idx, code in enumerate([GLOBAL_SYNC_CODE, "G20", "USA", "DEU"]):
        level = 1.0 * np.sin(2.0 * np.pi * t / 48.0 + idx * 0.4)
        vel = 1.0 * np.cos(2.0 * np.pi * t / 48.0 + idx * 0.4)
        angle = np.degrees(np.arctan2(vel, level)) % 360.0
        amp = np.hypot(level, vel)
        for dt, x, y, a, r in zip(dates, level, vel, angle, amp):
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
                    "recession_prob": 0.10 if x >= 0 else 0.40,
                    "global_sync_index": 0.70,
                    "model_version": "v2.0.0",
                    "published_at": pd.Timestamp("2026-01-01", tz="UTC"),
                }
            )
    synth_df = pd.DataFrame(rows)

    fake_pub = MagicMock()
    fake_pub.read_signals.return_value = synth_df
    fake_pub.get_contract_metadata.return_value = {
        "table_id": "an8rok-labs.signals_macro.v1_cycle_phase_monthly",
        "location": "US",
        "clustering_fields": ["region_code", "as_of_date"],
        "row_count": len(synth_df),
        "region_count": 4,
        "min_date": "1996-01-01",
        "max_date": "2025-12-01",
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

    # 1. Switch Tab 1 to "Sine-Wave Cycle View"
    sc = [w for w in at.get("segmented_control") if "Polar" in str(w.options)][0]
    sc.set_value("Sine-Wave Cycle View").run()
    assert not at.exception
    assert not at.warning

    def _active_slider():
        rev = int(at.session_state["_sine_slider_rev"]) if "_sine_slider_rev" in at.session_state else 0
        return at.select_slider(key=f"sine_window_{rev}")

    # 2. Click "2008 GFC" preset and confirm slider + Start/End selectboxes update
    gfc_btn = [b for b in at.button if b.label == "2008 GFC"][0]
    gfc_btn.click().run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["_sine_window_saved"] == ("2007-06", "2010-06")
    assert _active_slider().value == ("2007-06", "2010-06")
    assert at.session_state["sine_start_select"] == "2007-06"
    assert at.session_state["sine_end_select"] == "2010-06"

    # 3. Manually set slider to an arbitrary non-preset window ("1999-03", "2003-09")
    _active_slider().set_range("1999-03", "2003-09").run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["_sine_window_saved"] == ("1999-03", "2003-09")
    assert _active_slider().value == ("1999-03", "2003-09")
    assert at.session_state["sine_start_select"] == "1999-03"
    assert at.session_state["sine_end_select"] == "2003-09"

    # Trigger another unrelated interaction (toggle ± Amplitude Envelope) — slider must NOT snap back
    env_toggle = [t for t in at.toggle if "Amplitude" in t.label][0]
    env_toggle.set_value(False).run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["_sine_window_saved"] == ("1999-03", "2003-09")
    assert _active_slider().value == ("1999-03", "2003-09")

    # 4. Change Start Month / End Month selectboxes -> slider must sync cleanly (including start > end guard)
    at.selectbox(key="sine_start_select").select("2015-04").run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["_sine_window_saved"] == ("2015-04", "2015-04")
    assert _active_slider().value == ("2015-04", "2015-04")
    assert at.session_state["sine_end_select"] == "2015-04"

    at.selectbox(key="sine_end_select").select("2018-11").run()
    assert not at.exception
    assert not at.warning
    assert at.session_state["_sine_window_saved"] == ("2015-04", "2018-11")
    assert _active_slider().value == ("2015-04", "2018-11")

    # Confirm manual drag STILL works immediately after selectbox edits, and survives view switching
    _active_slider().set_range("2012-01", "2016-06").run()
    assert not at.exception
    assert at.session_state["_sine_window_saved"] == ("2012-01", "2016-06")
    assert _active_slider().value == ("2012-01", "2016-06")
    sc = [w for w in at.get("segmented_control") if "Polar" in str(w.options)][0]
    sc.set_value("360° Polar Clock").run()
    sc = [w for w in at.get("segmented_control") if "Polar" in str(w.options)][0]
    sc.set_value("Sine-Wave Cycle View").run()
    assert not at.exception
    assert _active_slider().value == ("2012-01", "2016-06")

    # 5. Assert zero Streamlit duplicate-default warnings across all interactions
    dup_warnings = [
        rec.getMessage()
        for rec in caplog.records
        if "was created with a default value" in rec.getMessage()
    ]
    assert not dup_warnings, f"Unexpected Streamlit duplicate-default warnings: {dup_warnings}"
