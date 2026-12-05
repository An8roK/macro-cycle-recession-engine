"""Standalone Multi-Region Streamlit UI — Global Business Cycle & Sine-Curve Phase Engine v2."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.charts_v2 import (
    build_cycle_clock_chart,
    build_lead_lag_heatmap,
    build_multi_region_comparison_chart,
    build_regional_sine_deep_dive_chart,
)
from core.cycle.global_composite import GLOBAL_SYNC_CODE
from core.cycle.recession_bridge import compute_oos_and_lagged_metrics, detect_cli_contractions
from core.pipeline import run_v2_pipeline
from core.publish.bq_publisher import (
    CONTRACT_BQ_SCHEMA,
    SignalsMacroPublisher,
)
from core.registry import RegionRegistry, load_regions_registry
from src.warehouse import BigQueryWarehouse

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


@st.cache_data(ttl=3600, show_spinner="Loading Global Business Cycle signals from BigQuery...")
def _load_v2_signals() -> tuple[pd.DataFrame, dict[str, object], str]:
    """Read Gold signal contract from BigQuery, falling back to local causal run if offline."""
    try:
        pub = SignalsMacroPublisher()
        df = pub.read_signals()
        meta = pub.get_contract_metadata()
        if not df.empty:
            return df, meta, "BigQuery Gold Contract"
    except Exception as exc:
        err_msg = str(exc)
    else:
        err_msg = "Empty BigQuery table"

    artifacts = run_v2_pipeline()
    df = artifacts.contract_df.copy()
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    meta = {
        "table_id": "local-fallback (BigQuery unavailable)",
        "location": "local",
        "clustering_fields": ["region_code", "as_of_date"],
        "row_count": len(df),
        "region_count": int(df["region_code"].nunique()),
        "min_date": str(df["as_of_date"].min().date()),
        "max_date": str(df["as_of_date"].max().date()),
        "latest_published_at": str(df["published_at"].max()),
        "fallback_reason": err_msg,
    }
    return df, meta, "Local Fallback"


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


def _render_tab1_cycle_clock(signals_df: pd.DataFrame, clock_regions: list[str]) -> None:
    all_dates = sorted(signals_df["as_of_date"].unique())
    scrubber_dates = [pd.Timestamp(d) for d in all_dates if pd.Timestamp(d) >= pd.Timestamp("1975-01-01")]
    if not scrubber_dates:
        scrubber_dates = [pd.Timestamp(d) for d in all_dates]

    selected_date = st.select_slider(
        "Historical Date Scrubber (Replay 2008 GFC, 2020 COVID, 2022–2024 Tightening, Today)",
        options=scrubber_dates,
        value=scrubber_dates[-1],
        format_func=lambda d: d.strftime("%Y-%m"),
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
    fig = build_cycle_clock_chart(
        signals_df=signals_df,
        selected_date=selected_date,
        selected_regions=active_clock or sorted(snap["region_code"].unique()),
        tail_months=6,
    )
    st.plotly_chart(fig, theme="streamlit", width="stretch")

    st.subheader(f"Regional Business Cycle Snapshot ({selected_date.strftime('%Y-%m')})")
    table_df = snap.sort_values("phase_angle_deg", ascending=False).copy()
    table_df["Inflation State"] = table_df["inflation_z"].map(_inflation_regime_badge)
    table_df["Recession Prob (%)"] = table_df["recession_prob"] * 100.0
    show_cols = [
        "region_code",
        "region_name",
        "phase_label",
        "phase_angle_deg",
        "amplitude",
        "inflation_z",
        "Inflation State",
        "Recession Prob (%)",
        "benchmark_etf",
    ]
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
        renamed.style.format(
            {
                "Phase Angle (°)": "{:.1f}°",
                "Amplitude": "{:.2f}",
                "Inflation z": "{:+.2f}",
                "Recession Prob (%)": "{:.1f}%",
            }
        ),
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
        st.subheader("16-Column BigQuery Schema")
        schema_df = pd.DataFrame(
            [{"Column": f.name, "Type": f.field_type, "Mode": f.mode} for f in CONTRACT_BQ_SCHEMA]
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)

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
    signals_df, meta, source_label = _load_v2_signals()
    if signals_df.empty:
        st.error("No cycle phase signals available. Run `python scripts/publish_signals.py` first.")
        return

    all_codes = sorted(signals_df["region_code"].unique())
    default_clock = [GLOBAL_SYNC_CODE, "G20"] + [
        r.region_code for r in registry.non_aggregate_regions if r.region_code in all_codes
    ]

    st.sidebar.title("Global Cycle Phase v2")
    st.sidebar.caption("Strictly causal Kalman sine-curve engine + BigQuery Gold contract")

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
        _render_tab1_cycle_clock(signals_df, clock_regions)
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
