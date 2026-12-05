"""Standalone Multi-Region Streamlit UI — Global Business Cycle & Sine-Curve Phase Engine v2.1."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from core.charts_v2 import (
    build_cycle_clock_chart,
    build_lead_lag_heatmap,
    build_multi_region_comparison_chart,
    build_recession_term_structure_chart,
    build_regional_sine_deep_dive_chart,
    build_sine_wave_cycle_chart,
)
from core.cycle.global_composite import GLOBAL_SYNC_CODE
from core.cycle.kalman_phase import fit_all_region_cycle_dynamics
from core.cycle.recession_bridge import (
    ALL_HORIZON_SPECS,
    FORWARD_PROB_COLUMNS,
    compute_oos_and_lagged_metrics,
    detect_cli_contractions,
)
from core.pipeline import run_v2_pipeline
from core.publish.bq_publisher import (
    CONTRACT_BQ_SCHEMA,
    FORECAST_BQ_SCHEMA,
    SignalsMacroPublisher,
)
from core.registry import RegionRegistry, load_regions_registry
from src.warehouse import BigQueryWarehouse

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_PREVIEW_DIR = PROJECT_ROOT / "cache"
LOCAL_PREVIEW_SIGNALS = LOCAL_PREVIEW_DIR / "v2_1_signals_preview.parquet"
LOCAL_PREVIEW_FORECAST = LOCAL_PREVIEW_DIR / "v2_1_forecast_preview.parquet"
LOCAL_PREVIEW_PARAMS = LOCAL_PREVIEW_DIR / "v2_1_region_params.json"

REGIME_WINDOWS: dict[str, tuple[str | None, str | None]] = {
    "Full History (1970–Present)": (None, None),
    "Post-2022 Tightening (2022–Present)": ("2022-01-01", None),
    "COVID Shock & Rebound (2019–2021)": ("2019-01-01", "2021-12-01"),
    "Euro Sovereign Crisis (2010–2013)": ("2010-01-01", "2013-12-01"),
    "Global Financial Crisis (2007–2010)": ("2007-01-01", "2010-06-01"),
    "Dot-Com & Early 2000s (1999–2003)": ("1999-01-01", "2003-12-01"),
}

V2_TO_V1_REGION: dict[str, str] = {
    "USA": "US",
    "G4E": "EU",
    "DEU": "EU",
    "JPN": "JP",
    "CHN": "CN",
    "IND": "IN",
    "GLOBAL_SYNC": "GLOBAL",
    "G20": "GLOBAL",
}


@st.cache_data(ttl=3600, show_spinner="Loading Global Business Cycle signals...")
def _load_v2_signals(
    use_local_preview: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]], dict[str, object], str]:
    """Read Gold signal + 18M forecast contracts from local preview, BigQuery, or local fallback."""
    if use_local_preview and LOCAL_PREVIEW_SIGNALS.exists():
        df = pd.read_parquet(LOCAL_PREVIEW_SIGNALS)
        df["as_of_date"] = pd.to_datetime(df["as_of_date"])

        if LOCAL_PREVIEW_FORECAST.exists():
            fc_df = pd.read_parquet(LOCAL_PREVIEW_FORECAST)
            if not fc_df.empty:
                fc_df["forecast_origin_date"] = pd.to_datetime(fc_df["forecast_origin_date"])
                fc_df["target_date"] = pd.to_datetime(fc_df["target_date"])
        else:
            fc_df = pd.DataFrame()

        if LOCAL_PREVIEW_PARAMS.exists():
            region_params = json.loads(LOCAL_PREVIEW_PARAMS.read_text(encoding="utf-8"))
        else:
            region_params = fit_all_region_cycle_dynamics(df)

        meta = {
            "table_id": f"local-preview ({LOCAL_PREVIEW_SIGNALS.name})",
            "location": "local",
            "clustering_fields": ["region_code", "as_of_date"],
            "row_count": len(df),
            "forecast_row_count": len(fc_df),
            "region_count": int(df["region_code"].nunique()),
            "min_date": str(df["as_of_date"].min().date()),
            "max_date": str(df["as_of_date"].max().date()),
            "latest_published_at": str(df["published_at"].max()) if "published_at" in df.columns else "-",
        }
        return df, fc_df, region_params, meta, "Local Preview (v2.1)"

    try:
        pub = SignalsMacroPublisher()
        df = pub.read_signals()
        meta = pub.get_contract_metadata()
        raw_fc = pub.read_forecasts() if hasattr(pub, "read_forecasts") else pd.DataFrame()
        fc_df = raw_fc if isinstance(raw_fc, pd.DataFrame) else pd.DataFrame()
        if not df.empty:
            region_params = fit_all_region_cycle_dynamics(df)
            meta = dict(meta)
            meta["forecast_row_count"] = len(fc_df)
            return df, fc_df, region_params, meta, "BigQuery Gold Contract"
    except Exception as exc:
        err_msg = str(exc)
    else:
        err_msg = "Empty BigQuery table"

    artifacts = run_v2_pipeline()
    df = artifacts.contract_df.copy()
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    fc_df = artifacts.forecast_df.copy()
    if not fc_df.empty:
        fc_df["forecast_origin_date"] = pd.to_datetime(fc_df["forecast_origin_date"])
        fc_df["target_date"] = pd.to_datetime(fc_df["target_date"])
    meta = {
        "table_id": "local-fallback (BigQuery unavailable)",
        "location": "local",
        "clustering_fields": ["region_code", "as_of_date"],
        "row_count": len(df),
        "forecast_row_count": len(fc_df),
        "region_count": int(df["region_code"].nunique()),
        "min_date": str(df["as_of_date"].min().date()),
        "max_date": str(df["as_of_date"].max().date()),
        "latest_published_at": str(df["published_at"].max()),
        "fallback_reason": err_msg,
    }
    return df, fc_df, artifacts.region_params, meta, "Local Fallback"


@st.cache_data(ttl=3600, show_spinner=False)
def _load_v1_metrics_optional() -> pd.DataFrame:
    """Optionally load Phase 1/2 v1 multi-horizon OOS metrics for continuity comparison."""
    try:
        return BigQueryWarehouse().read_all_metrics()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def _load_us_nber_flags() -> pd.Series:
    """Load US NBER USREC flags from v1 monthly_features for Tab 2 shading & OOS validation."""
    try:
        us_f = BigQueryWarehouse().read_monthly_features(region="US")
        if not us_f.empty:
            dates_ms = us_f["as_of_date"].dt.to_period("M").dt.to_timestamp()
            return pd.Series(
                us_f["target_recession"].to_numpy(),
                index=dates_ms,
                dtype="Int64",
            )
    except Exception:
        pass
    return pd.Series(dtype="Int64")


def _inflation_regime_badge(z_val: float) -> str:
    if z_val >= 0.75:
        return "Reflationary / Hot"
    if z_val <= -0.75:
        return "Disinflationary / Cool"
    return "Neutral"


def _sync_regime_label(r_val: float) -> str:
    if r_val >= 0.75:
        return "High Global Sync"
    if r_val >= 0.45:
        return "Moderate Co-Movement"
    return "Regional Divergence"


def _risk_delta_color(prob: float, phase_label: str) -> str:
    """Use red/inverse warning only for elevated recession risk or contraction; else neutral off."""
    if prob >= 0.35 or "Contraction" in phase_label:
        return "inverse"
    return "off"


def _clamp_date_str(target: str, options: list[str]) -> str:
    """Snap a preset YYYY-MM target to the closest valid option inside `options`."""
    if target in options:
        return target
    if target <= options[0]:
        return options[0]
    if target >= options[-1]:
        return options[-1]
    for opt in options:
        if opt >= target:
            return opt
    return options[-1]


def _bump_sine_slider_rev() -> None:
    """Increment the slider widget revision so programmatic updates re-seed `value=` without Session State collision."""
    st.session_state["_sine_slider_rev"] = int(st.session_state.get("_sine_slider_rev", 0)) + 1


def _apply_window_preset(start_str: str, end_str: str) -> None:
    """Atomically sync _sine_window_saved, slider, and Start/End selectboxes on preset click."""
    pair = (start_str, end_str) if start_str <= end_str else (end_str, start_str)
    st.session_state["_sine_window_saved"] = pair
    st.session_state["sine_start_select"] = pair[0]
    st.session_state["sine_end_select"] = pair[1]
    _bump_sine_slider_rev()


def _sync_from_slider(slider_key: str) -> None:
    """Propagate manual two-point slider drags to _sine_window_saved and Start/End selectboxes."""
    val = st.session_state.get(slider_key)
    if not (isinstance(val, (tuple, list)) and len(val) == 2):
        return
    s0, s1 = str(val[0]), str(val[1])
    if s0 > s1:
        s0, s1 = s1, s0
    st.session_state["_sine_window_saved"] = (s0, s1)
    st.session_state["sine_start_select"] = s0
    st.session_state["sine_end_select"] = s1


def _sync_from_start_select() -> None:
    """Propagate Start Month dropdown edits to slider & _sine_window_saved while enforcing start <= end."""
    s0 = str(st.session_state["sine_start_select"])
    s1 = str(st.session_state.get("sine_end_select", st.session_state["_sine_window_saved"][1]))
    if s0 > s1:
        s1 = s0
        st.session_state["sine_end_select"] = s1
    st.session_state["_sine_window_saved"] = (s0, s1)
    _bump_sine_slider_rev()


def _sync_from_end_select() -> None:
    """Propagate End Month dropdown edits to slider & _sine_window_saved while enforcing start <= end."""
    s0 = str(st.session_state.get("sine_start_select", st.session_state["_sine_window_saved"][0]))
    s1 = str(st.session_state["sine_end_select"])
    if s1 < s0:
        s0 = s1
        st.session_state["sine_start_select"] = s0
    st.session_state["_sine_window_saved"] = (s0, s1)
    _bump_sine_slider_rev()


def _ensure_sine_window_saved(date_strs: list[str]) -> tuple[str, str]:
    """Maintain single source of truth in `_sine_window_saved` and initialize missing select keys."""
    valid_set = set(date_strs)
    default_pair = (_clamp_date_str("2021-01", date_strs), date_strs[-1])
    clamped = False

    if "_sine_window_saved" not in st.session_state:
        st.session_state["_sine_window_saved"] = default_pair
    else:
        val = st.session_state["_sine_window_saved"]
        if not (isinstance(val, (tuple, list)) and len(val) == 2):
            st.session_state["_sine_window_saved"] = default_pair
            clamped = True
        else:
            s0, s1 = str(val[0]), str(val[1])
            if s0 not in valid_set or s1 not in valid_set:
                s0 = _clamp_date_str(s0, date_strs)
                s1 = _clamp_date_str(s1, date_strs)
                if s0 > s1:
                    s0, s1 = s1, s0
                st.session_state["_sine_window_saved"] = (s0, s1)
                clamped = True

    saved_start, saved_end = st.session_state["_sine_window_saved"]

    # Initialize selectbox keys from `_sine_window_saved` so we can omit `index=` cleanly.
    if clamped or st.session_state.get("sine_start_select") not in valid_set:
        st.session_state["sine_start_select"] = saved_start
    if clamped or st.session_state.get("sine_end_select") not in valid_set:
        st.session_state["sine_end_select"] = saved_end

    if clamped:
        _bump_sine_slider_rev()

    return saved_start, saved_end


def _has_forward_horizons(df: pd.DataFrame) -> bool:
    return all(col in df.columns for col in FORWARD_PROB_COLUMNS)


def _render_recession_term_structure_strip(
    row: pd.Series,
    title_label: str,
    show_chart: bool = False,
    as_of_label: str = "",
) -> None:
    """Render a compact 5-horizon (`Now | 3M | 6M | 12M | 18M`) recession risk strip (+ optional bar chart)."""
    available_specs = [
        (h_lbl, col)
        for _, h_lbl, col in ALL_HORIZON_SPECS
        if col in row.index and pd.notna(row[col])
    ]
    if not available_specs:
        return

    st.markdown(f"**{title_label}**")
    stage = str(row.get("phase_label", ""))
    cols = st.columns(len(available_specs))
    for ui_col, (h_lbl, col_name) in zip(cols, available_specs):
        prob = float(row[col_name])
        sub_txt = "Contemporaneous" if h_lbl == "Now" else f"Cumulative ≤ {h_lbl}"
        ui_col.metric(
            f"Recession Risk ({h_lbl})",
            f"{prob * 100.0:.1f}%",
            delta=sub_txt,
            delta_color=_risk_delta_color(prob, stage if h_lbl == "Now" else ""),
            delta_arrow="off",
        )

    if show_chart and len(available_specs) >= 2:
        ts_fig = build_recession_term_structure_chart(
            row=row,
            region_label=str(row.get("region_name", row.get("region_code", ""))),
            as_of_label=as_of_label,
        )
        st.plotly_chart(ts_fig, theme="streamlit", width="stretch")


def _render_tab1_cycle_clock(
    signals_df: pd.DataFrame,
    clock_regions: list[str],
    forecast_df: pd.DataFrame,
    region_params: dict[str, dict[str, float]],
) -> None:
    all_dates = sorted(signals_df["as_of_date"].unique())
    scrubber_dates = [pd.Timestamp(d) for d in all_dates if pd.Timestamp(d) >= pd.Timestamp("1975-01-01")]
    if not scrubber_dates:
        scrubber_dates = [pd.Timestamp(d) for d in all_dates]

    date_strs = [d.strftime("%Y-%m") for d in scrubber_dates]
    str_to_ts = {s: d for s, d in zip(date_strs, scrubber_dates)}

    view_mode = (
        st.segmented_control(
            "Tab 1 Cycle View",
            options=["360° Polar Clock", "Sine-Wave Cycle View"],
            default="360° Polar Clock",
            label_visibility="collapsed",
        )
        or "360° Polar Clock"
    )

    show_envelope = True
    show_forecast = True
    start_date = scrubber_dates[0]
    selected_date = scrubber_dates[-1]

    if view_mode == "360° Polar Clock":
        selected_date = st.select_slider(
            "Historical Date Scrubber (Replay 2008 GFC, 2020 COVID, 2022–2024 Tightening, Today)",
            options=scrubber_dates,
            value=scrubber_dates[-1],
            format_func=lambda d: d.strftime("%Y-%m"),
        )
    else:
        latest_str = date_strs[-1]
        last5_start = date_strs[max(0, len(date_strs) - 60)]
        saved_start, saved_end = _ensure_sine_window_saved(date_strs)

        # Synchronized Start Month dropdown | Two-point range slider | End Month dropdown.
        # Omit `index=` on selectboxes (Session State is sole source of truth).
        # For `st.select_slider`, always pass a 2-tuple `value=` so SelectSliderSerde keeps
        # range-drag deserialization (`is_range=True`) active, and bump `_sine_slider_rev` on
        # preset/dropdown updates instead of writing the widget key directly (zero warnings).
        slider_rev = int(st.session_state.get("_sine_slider_rev", 0))
        slider_key = f"sine_window_{slider_rev}"
        c_start, c_slider, c_end = st.columns([1.15, 4.0, 1.15])
        c_start.selectbox(
            "Start Month",
            options=date_strs,
            key="sine_start_select",
            on_change=_sync_from_start_select,
        )
        start_str, end_str = c_slider.select_slider(
            "Business Cycle Window (Start → End)",
            options=date_strs,
            value=(saved_start, saved_end),
            key=slider_key,
            on_change=_sync_from_slider,
            args=(slider_key,),
        )
        c_end.selectbox(
            "End Month",
            options=date_strs,
            key="sine_end_select",
            on_change=_sync_from_end_select,
        )
        start_date = str_to_ts[start_str]
        selected_date = str_to_ts[end_str]

        # Compact 1-click cycle preset buttons + amplitude envelope & 18M Kalman forecast toggles
        p1, p2, p3, p4, p5, p6 = st.columns([1.05, 1.05, 1.15, 0.95, 1.4, 1.4])
        p1.button(
            "2008 GFC",
            help="2007-06 → 2010-06",
            width="stretch",
            on_click=_apply_window_preset,
            args=(_clamp_date_str("2007-06", date_strs), _clamp_date_str("2010-06", date_strs)),
        )
        p2.button(
            "2020 COVID",
            help="2019-06 → 2022-06",
            width="stretch",
            on_click=_apply_window_preset,
            args=(_clamp_date_str("2019-06", date_strs), _clamp_date_str("2022-06", date_strs)),
        )
        p3.button(
            "Post-2021 Cycle",
            help="2021-01 → Latest",
            width="stretch",
            on_click=_apply_window_preset,
            args=(_clamp_date_str("2021-01", date_strs), latest_str),
        )
        p4.button(
            "Last 5 Years",
            help=f"{last5_start} → {latest_str}",
            width="stretch",
            on_click=_apply_window_preset,
            args=(last5_start, latest_str),
        )
        show_envelope = p5.toggle("Show ± Amplitude Impact Envelope (r_t)", value=True)
        show_forecast = p6.toggle("Show 18M Kalman Forecast", value=True)

        n_months = (selected_date.year - start_date.year) * 12 + (selected_date.month - start_date.month) + 1
        st.caption(
            f"Window: `{start_str}` → `{end_str}` ({n_months} month{'s' if n_months != 1 else ''})  |  "
            "KPI strip, term structure, and snapshot table synced to window end date. "
            "Tip: Select a single region in the sidebar for phase-colored quadrant fills & turning-point markers."
        )

    snap = signals_df[signals_df["as_of_date"] == selected_date].copy()
    glob_row = snap[snap["region_code"] == GLOBAL_SYNC_CODE]
    g20_row = snap[snap["region_code"] == "G20"]
    non_agg_count = int((~snap["is_aggregate"]).sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    if not glob_row.empty:
        g = glob_row.iloc[0]
        k1.metric(
            "Global Cycle Stage",
            str(g["phase_label"]),
            delta="GLOBAL_SYNC",
            delta_color="off",
            delta_arrow="off",
        )
        k2.metric(
            "Global Phase Angle",
            f"{float(g['phase_angle_deg']):.1f}°",
            delta=f"Amp {float(g['amplitude']):.2f}",
            delta_color="off",
            delta_arrow="off",
        )
        r_val = float(g["global_sync_index"])
        k3.metric(
            "Global Sync Index (R_t)",
            f"{r_val:.2f}",
            delta=_sync_regime_label(r_val),
            delta_color="off",
            delta_arrow="off",
        )
    else:
        k1.metric("Global Cycle Stage", "N/A")
        k2.metric("Global Phase Angle", "N/A")
        k3.metric("Global Sync Index (R_t)", "N/A")

    if not g20_row.empty:
        g20 = g20_row.iloc[0]
        g20_prob = float(g20["recession_prob"])
        g20_stage = str(g20["phase_label"])
        g20_amp = float(g20["amplitude"])
        g20_sub = f"Low Conviction (r={g20_amp:.2f})" if g20_amp < 0.30 else g20_stage
        k4.metric(
            "G20 Recession Risk",
            f"{g20_prob * 100:.1f}%",
            delta=g20_sub,
            delta_color=_risk_delta_color(g20_prob, g20_stage),
            delta_arrow="off",
        )
    else:
        k4.metric("G20 Recession Risk", "N/A")

    k5.metric(
        "Active Regions Tracked",
        f"{len(snap)}",
        delta=f"{non_agg_count} countries + {len(snap) - non_agg_count} agg",
        delta_color="off",
        delta_arrow="off",
    )

    active_clock = [r for r in clock_regions if r in set(snap["region_code"])]
    chosen_regions = active_clock or sorted(snap["region_code"].unique())

    if view_mode == "360° Polar Clock":
        fig = build_cycle_clock_chart(
            signals_df=signals_df,
            selected_date=selected_date,
            selected_regions=chosen_regions,
            tail_months=6,
        )
    else:
        fig = build_sine_wave_cycle_chart(
            signals_df=signals_df,
            start_date=start_date,
            end_date=selected_date,
            selected_regions=chosen_regions,
            show_envelope=show_envelope,
            show_forecast=show_forecast,
            forecast_df=forecast_df,
            region_params=region_params,
        )
    st.plotly_chart(fig, theme="streamlit", width="stretch")

    # Compact Recession Risk Term Structure (Now -> 18M) synced to active date & focus region
    if not snap.empty and _has_forward_horizons(snap):
        if len(chosen_regions) == 1:
            focus_code = chosen_regions[0]
        elif "G20" in set(snap["region_code"]):
            focus_code = "G20"
        elif GLOBAL_SYNC_CODE in set(snap["region_code"]):
            focus_code = GLOBAL_SYNC_CODE
        else:
            focus_code = chosen_regions[0]
        focus_match = snap[snap["region_code"] == focus_code]
        if not focus_match.empty:
            focus_row = focus_match.iloc[0]
            _render_recession_term_structure_strip(
                row=focus_row,
                title_label=(
                    f"Recession Risk Term Structure (Now → 18M) — "
                    f"{focus_row['region_name']} ({focus_code}, {selected_date.strftime('%Y-%m')})"
                ),
                show_chart=True,
                as_of_label=selected_date.strftime("%Y-%m"),
            )

    st.subheader(f"Regional Business Cycle Snapshot ({selected_date.strftime('%Y-%m')})")
    table_df = snap.sort_values("phase_angle_deg", ascending=False).copy()
    table_df["Inflation State"] = table_df["inflation_z"].map(_inflation_regime_badge)
    table_df["Rec. Now (%)"] = table_df["recession_prob"] * 100.0
    show_cols = [
        "region_code",
        "region_name",
        "phase_label",
        "phase_angle_deg",
        "amplitude",
        "inflation_z",
        "Inflation State",
        "Rec. Now (%)",
    ]
    fmt_map: dict[str, str] = {
        "Phase Angle (°)": "{:.1f}°",
        "Amplitude": "{:.2f}",
        "Inflation z": "{:+.2f}",
        "Rec. Now (%)": "{:.1f}%",
    }
    if _has_forward_horizons(table_df):
        table_df["Rec. 6M (%)"] = table_df["rec_prob_6m"] * 100.0
        table_df["Rec. 12M (%)"] = table_df["rec_prob_12m"] * 100.0
        table_df["Rec. 18M (%)"] = table_df["rec_prob_18m"] * 100.0
        show_cols.extend(["Rec. 6M (%)", "Rec. 12M (%)", "Rec. 18M (%)"])
        fmt_map.update(
            {
                "Rec. 6M (%)": "{:.1f}%",
                "Rec. 12M (%)": "{:.1f}%",
                "Rec. 18M (%)": "{:.1f}%",
            }
        )
    show_cols.append("benchmark_etf")
    renamed = table_df[show_cols].rename(
        columns={
            "region_code": "Code",
            "region_name": "Region",
            "phase_label": "Cycle Stage",
            "phase_angle_deg": "Phase Angle (°)",
            "amplitude": "Amplitude",
            "inflation_z": "Inflation z",
            "benchmark_etf": "ETF",
        }
    )
    st.dataframe(
        renamed.style.format(fmt_map),
        width="stretch",
        hide_index=True,
    )


def _render_tab2_regional_deep_dive(
    signals_df: pd.DataFrame,
    selected_region: str,
    us_nber_flags: pd.Series,
    v1_metrics: pd.DataFrame,
) -> None:
    r_df = signals_df[signals_df["region_code"] == selected_region].sort_values("as_of_date").copy()
    if r_df.empty:
        st.warning(f"No signal rows found for region `{selected_region}`.")
        return

    latest = r_df.iloc[-1]
    latest_prob = float(latest["recession_prob"])
    latest_stage = str(latest["phase_label"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Current Stage",
        latest_stage,
        delta=f"{latest['as_of_date'].strftime('%Y-%m')}",
        delta_color="off",
        delta_arrow="off",
    )
    c2.metric(
        "Phase Angle / Amp",
        f"{float(latest['phase_angle_deg']):.1f}°",
        delta=f"r = {float(latest['amplitude']):.2f}",
        delta_color="off",
        delta_arrow="off",
    )
    c3.metric(
        "Inflation Momentum",
        f"{float(latest['inflation_z']):+.2f}σ",
        delta=_inflation_regime_badge(float(latest["inflation_z"])),
        delta_color="off",
        delta_arrow="off",
    )
    c4.metric(
        "Recession Probability",
        f"{latest_prob * 100:.1f}%",
        delta=f"ETF: {latest['benchmark_etf']}",
        delta_color=_risk_delta_color(latest_prob, latest_stage),
        delta_arrow="off",
    )

    if _has_forward_horizons(r_df):
        _render_recession_term_structure_strip(
            row=latest,
            title_label=f"Recession Risk Term Structure (Now → 18M) — {selected_region} ({latest['as_of_date'].strftime('%Y-%m')})",
            show_chart=False,
        )
        visible_horizons = st.multiselect(
            "Overlay Forward Recession Horizons (Bottom Subplot)",
            options=["Now", "3M", "6M", "12M", "18M"],
            default=["Now", "6M", "12M", "18M"],
        )
    else:
        visible_horizons = ["Now"]

    if selected_region == "USA" and not us_nber_flags.empty:
        rec_flags = r_df["as_of_date"].map(us_nber_flags)
        rec_label = "NBER US Recessions"
    else:
        rec_flags = detect_cli_contractions(
            r_df["cycle_level"] + 100.0,
            cycle_level=r_df["cycle_level"],
        )
        rec_label = "OECD CLI Below-Trend Contractions"

    fig = build_regional_sine_deep_dive_chart(
        region_df=r_df,
        recession_flags=rec_flags,
        recession_label=rec_label,
        visible_horizons=visible_horizons or ["Now"],
    )
    st.plotly_chart(fig, theme="streamlit", width="stretch")

    # Standard OOS + 1-Month Lagged Publication Robustness Metrics
    eval_df = pd.DataFrame(
        {"y": rec_flags.to_numpy(), "p": r_df["recession_prob"].to_numpy(dtype=float)}
    ).dropna()
    eval_oos = eval_df.iloc[48:] if len(eval_df) > 72 else eval_df
    if len(eval_oos) >= 24 and eval_oos["y"].nunique() == 2:
        stats = compute_oos_and_lagged_metrics(
            eval_oos["y"].astype(int).to_numpy(),
            eval_oos["p"].astype(float).to_numpy(),
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "v2 OOS ROC-AUC",
            f"{stats['roc_auc']:.3f}",
            delta=rec_label,
            delta_color="off",
            delta_arrow="off",
        )
        m2.metric(
            "v2 OOS Brier",
            f"{stats['brier_score']:.4f}",
            delta=f"Base {stats['base_rate'] * 100:.1f}%",
            delta_color="off",
            delta_arrow="off",
        )
        m3.metric(
            "1M-Lagged ROC-AUC",
            f"{stats['lag1_roc_auc']:.3f}",
            delta="OECD release-lag check",
            delta_color="off",
            delta_arrow="off",
        )
        m4.metric(
            "1M-Lagged Brier",
            f"{stats['lag1_brier_score']:.4f}",
            delta="p(t-1) vs y(t)",
            delta_color="off",
            delta_arrow="off",
        )
        m5.metric(
            "OOS Sample",
            f"{len(eval_oos)} mo",
            delta=f"PR-AUC {stats['pr_auc']:.3f}",
            delta_color="off",
            delta_arrow="off",
        )

    v1_code = V2_TO_V1_REGION.get(selected_region)
    if v1_code and not v1_metrics.empty:
        sub_v1 = v1_metrics[v1_metrics["region"] == v1_code]
        if not sub_v1.empty:
            with st.expander(f"v1 Multi-Horizon Recession Backtest Reference ({v1_code}, 0M–18M)"):
                disp = sub_v1[
                    ["horizon_months", "model_name", "roc_auc", "pr_auc", "brier_score", "base_rate", "n_obs"]
                ].copy()
                disp["horizon_months"] = disp["horizon_months"].map(lambda h: f"{int(h)}M")
                st.dataframe(
                    disp.rename(
                        columns={
                            "horizon_months": "Horizon",
                            "model_name": "Model",
                            "roc_auc": "ROC-AUC",
                            "pr_auc": "PR-AUC",
                            "brier_score": "Brier",
                            "base_rate": "Base Rate",
                            "n_obs": "OOS Mo",
                        }
                    ).style.format(
                        {"ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Brier": "{:.4f}", "Base Rate": "{:.3f}"}
                    ),
                    width="stretch",
                    hide_index=True,
                )


def _render_tab3_multi_region_comparison(signals_df: pd.DataFrame, regime_name: str) -> None:
    available = sorted(signals_df["region_code"].unique())
    default_picks = [r for r in ("USA", "DEU", "CHN", "IND", "JPN") if r in available]
    if not default_picks:
        default_picks = available[:5]

    selected = st.multiselect(
        "Compare Economies on Aligned Timeline",
        options=available,
        default=default_picks,
    )
    if not selected:
        st.info("Select at least one region above to compare timelines.")
        return

    min_dt = pd.Timestamp(signals_df["as_of_date"].min())
    max_dt = pd.Timestamp(signals_df["as_of_date"].max())
    r_start_str, r_end_str = REGIME_WINDOWS.get(regime_name, (None, None))
    start_dt = pd.Timestamp(r_start_str) if r_start_str else min_dt
    end_dt = pd.Timestamp(r_end_str) if r_end_str else max_dt

    fig_cmp = build_multi_region_comparison_chart(
        signals_df=signals_df,
        selected_regions=selected,
        start_date=start_dt,
        end_date=end_dt,
    )
    st.plotly_chart(fig_cmp, theme="streamlit", width="stretch")

    if len(selected) >= 2:
        st.subheader("Lead / Lag Cross-Correlation Matrix")
        fig_hm = build_lead_lag_heatmap(
            signals_df=signals_df,
            selected_regions=selected,
            start_date=start_dt,
            end_date=end_dt,
        )
        st.plotly_chart(fig_hm, theme="streamlit", width="stretch")


def _render_tab4_registry_and_contract(
    registry: RegionRegistry,
    signals_df: pd.DataFrame,
    meta: dict[str, object],
    source_label: str,
) -> None:
    st.subheader("BigQuery Gold Signal Contract Status")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Contract Source",
        source_label,
        delta=str(meta.get("location", "US")),
        delta_color="off",
        delta_arrow="off",
    )
    m2.metric(
        "Published Rows",
        f"{int(meta.get('row_count', len(signals_df))):,}",
        delta_color="off",
        delta_arrow="off",
    )
    m3.metric(
        "Regions in Contract",
        f"{int(meta.get('region_count', signals_df['region_code'].nunique()))}",
        delta_color="off",
        delta_arrow="off",
    )
    m4.metric(
        "Latest As-Of Date",
        str(meta.get("max_date", "-")),
        delta=f"Clustered: {', '.join(meta.get('clustering_fields', []))}",
        delta_color="off",
        delta_arrow="off",
    )

    st.caption(
        f"Target Table: `{meta.get('table_id')}`  |  History: `{meta.get('min_date')}` → "
        f"`{meta.get('max_date')}`  |  Published: `{meta.get('latest_published_at')}`"
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Active Declarative Registry (`config/regions.yaml`)")
        reg_rows = [
            {
                "Code": r.region_code,
                "Region": r.region_name,
                "OECD CLI": r.oecd_cli_code,
                "OECD CPI": r.oecd_cpi_code,
                "Aggregate": r.is_aggregate,
                "GDP Weight": f"{r.gdp_weight * 100:.0f}%" if not r.is_aggregate else "—",
                "ETF": r.benchmark_etf,
                "FRED Target": r.fred_recession_series or "—",
            }
            for r in registry.regions
        ]
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    with col_right:
        st.subheader(f"{len(CONTRACT_BQ_SCHEMA)}-Column Signals Schema (`v1_cycle_phase_monthly`)")
        schema_df = pd.DataFrame(
            [{"Column": f.name, "Type": f.field_type, "Mode": f.mode} for f in CONTRACT_BQ_SCHEMA]
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)

        with st.expander(f"{len(FORECAST_BQ_SCHEMA)}-Column Forecast Schema (`v1_cycle_forecast_monthly`)"):
            fc_schema_df = pd.DataFrame(
                [{"Column": f.name, "Type": f.field_type, "Mode": f.mode} for f in FORECAST_BQ_SCHEMA]
            )
            st.dataframe(fc_schema_df, width="stretch", hide_index=True)

    st.subheader("Zero-Code Country Onboarding (6-Line Edit in `config/regions.yaml`)")
    st.code(
        """  - region_code: "AUS"
    region_name: "Australia"
    oecd_cli_code: "AUS"
    oecd_cpi_code: "AUS"
    is_aggregate: false
    gdp_weight: 0.02
    benchmark_etf: "EWA\"""",
        language="yaml",
    )
    st.caption(
        "Re-run `python scripts/publish_signals.py` after adding a country block — the new economy "
        "automatically joins the batched OECD fetch, causal Kalman clock, GLOBAL_SYNC vector composite, "
        "BigQuery Gold contract, and all 4 dashboard tabs."
    )


def render_dashboard() -> None:
    """Main Streamlit UI entry point for Global Business Cycle & Sine-Curve Phase Engine v2."""
    st.set_page_config(
        page_title="Global Business Cycle & Sine-Curve Phase Engine",
        page_icon="🌐",
        layout="wide",
    )

    registry = load_regions_registry()
    use_local_preview = os.getenv("USE_LOCAL_SIGNALS", "0").strip() == "1"
    signals_df, forecast_df, region_params, meta, source_label = _load_v2_signals(
        use_local_preview=use_local_preview
    )
    if signals_df.empty:
        st.error("No cycle phase signals available. Run `python scripts/publish_signals.py` first.")
        return

    all_codes = sorted(signals_df["region_code"].unique())
    default_clock = [GLOBAL_SYNC_CODE, "G20"] + [
        r.region_code for r in registry.non_aggregate_regions if r.region_code in all_codes
    ]

    st.sidebar.title("Global Cycle Phase v2.1")
    st.sidebar.caption("Strictly causal Kalman sine-curve engine, 18M projection & multi-horizon risk")

    ordered_deep = [GLOBAL_SYNC_CODE, "G20"] + [
        c for c in all_codes if c not in (GLOBAL_SYNC_CODE, "G20")
    ]
    selected_region = st.sidebar.selectbox(
        "Deep-Dive Region (Tab 2)",
        options=ordered_deep,
        index=ordered_deep.index("USA") if "USA" in ordered_deep else 0,
    )

    clock_regions = st.sidebar.multiselect(
        "Business Cycle Clock Regions (Tab 1)",
        options=all_codes,
        default=[c for c in default_clock if c in all_codes],
    )

    regime_name = st.sidebar.selectbox(
        "Historical Regime Preset (Tab 3)",
        options=list(REGIME_WINDOWS.keys()),
        index=0,
    )

    st.sidebar.divider()
    if st.sidebar.button("Refresh BigQuery Cache", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.title("Global Business Cycle & Sine-Curve Phase Engine")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Global Business Cycle Clock",
            "Regional Sine-Curve Deep Dive",
            "Multi-Region Comparison & Divergence",
            "Registry & BigQuery Signal Contract",
        ]
    )

    with tab1:
        _render_tab1_cycle_clock(signals_df, clock_regions, forecast_df, region_params)
    with tab2:
        _render_tab2_regional_deep_dive(
            signals_df=signals_df,
            selected_region=selected_region,
            us_nber_flags=_load_us_nber_flags(),
            v1_metrics=_load_v1_metrics_optional(),
        )
    with tab3:
        _render_tab3_multi_region_comparison(signals_df, regime_name)
    with tab4:
        _render_tab4_registry_and_contract(registry, signals_df, meta, source_label)


if __name__ == "__main__":
    render_dashboard()
