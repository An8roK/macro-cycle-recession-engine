"""Dark/light-adaptive Plotly builders for the v2 Global Business Cycle & Sine-Curve UI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.cycle.global_composite import GLOBAL_SYNC_CODE

REGION_PALETTE: dict[str, str] = {
    "GLOBAL_SYNC": "#06B6D4",
    "G20": "#0EA5E9",
    "G4E": "#14B8A6",
    "USA": "#2563EB",
    "CHN": "#EF4444",
    "IND": "#F59E0B",
    "DEU": "#10B981",
    "JPN": "#8B5CF6",
    "GBR": "#EC4899",
    "FRA": "#6366F1",
    "BRA": "#84CC16",
    "CAN": "#F97316",
    "KOR": "#A855F7",
}

QUADRANT_SECTORS: tuple[tuple[float, float, str, str], ...] = (
    (0.0, 90.0, "Expansion", "rgba(16, 185, 129, 0.10)"),
    (90.0, 180.0, "Recovery", "rgba(59, 130, 246, 0.10)"),
    (180.0, 270.0, "Contraction", "rgba(239, 68, 68, 0.10)"),
    (270.0, 360.0, "Slowdown", "rgba(245, 158, 11, 0.10)"),
)

QUADRANT_STYLES: dict[str, dict[str, str]] = {
    "Recovery": {"line": "#3B82F6", "fill": "rgba(59, 130, 246, 0.18)"},
    "Expansion": {"line": "#10B981", "fill": "rgba(16, 185, 129, 0.18)"},
    "Slowdown": {"line": "#F59E0B", "fill": "rgba(245, 158, 11, 0.18)"},
    "Contraction": {"line": "#EF4444", "fill": "rgba(239, 68, 68, 0.18)"},
}


def quadrant_for_angle(angle_deg: float) -> str:
    """Map continuous phase angle in [0, 360) to its 4-quadrant business-cycle regime."""
    a = float(angle_deg) % 360.0
    if 0.0 <= a < 90.0:
        return "Expansion"
    if 90.0 <= a < 180.0:
        return "Recovery"
    if 180.0 <= a < 270.0:
        return "Contraction"
    return "Slowdown"


def split_phase_segments(
    region_df: pd.DataFrame,
) -> tuple[list[tuple[str, pd.DataFrame]], pd.DataFrame]:
    """Split a sorted single-region timeline into gap-free contiguous quadrant segments.

    Continuity rule: Each segment after the first prepends the exact boundary vertex
    `(date_{k-1}, cycle_level_{k-1})` of the preceding segment so phase-colored wave
    segments connect seamlessly with zero visual gaps across quadrant transitions.

    Returns:
        (segments, turning_points_df) where each element of `segments` is
        `(quadrant_name, segment_df)` and `turning_points_df` contains rows where the
        quadrant shifts, annotated with `transition_label`.
    """
    sub = region_df.sort_values("as_of_date").reset_index(drop=True).copy()
    if sub.empty:
        return [], pd.DataFrame()

    quads = [quadrant_for_angle(a) for a in sub["phase_angle_deg"].to_numpy(dtype=float)]
    sub["_quadrant"] = quads

    segments: list[tuple[str, pd.DataFrame]] = []
    turning_rows: list[dict] = []

    run_start = 0
    for i in range(1, len(sub)):
        if quads[i] != quads[i - 1]:
            seg_slice = sub.iloc[max(0, run_start - 1) if run_start > 0 else 0 : i].copy()
            segments.append((quads[run_start], seg_slice))
            tp = sub.iloc[i].to_dict()
            tp["transition_label"] = f"{quads[i - 1]} → {quads[i]}"
            turning_rows.append(tp)
            run_start = i

    final_slice = sub.iloc[max(0, run_start - 1) if run_start > 0 else 0 :].copy()
    segments.append((quads[run_start], final_slice))

    turning_df = pd.DataFrame(turning_rows) if turning_rows else pd.DataFrame()
    return segments, turning_df


def _color_for_region(code: str) -> str:
    if code in REGION_PALETTE:
        return REGION_PALETTE[code]
    palette = list(REGION_PALETTE.values())
    return palette[abs(hash(code)) % len(palette)]


def _apply_transparent_layout(fig: go.Figure, title: str, yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=48, r=28, t=64, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        xaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title=yaxis_title, showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
    )
    return fig


def break_phase_wraparounds(
    dates: pd.Series | np.ndarray,
    angles: pd.Series | np.ndarray,
    jump_threshold: float = 180.0,
) -> tuple[list, list[float]]:
    """Insert None/NaN gaps wherever consecutive phase angles wrap across 0°/360°.

    Eliminates distracting vertical sawtooth wrap lines in continuous phase-angle charts.
    """
    d_list = list(pd.to_datetime(dates))
    a_arr = np.asarray(angles, dtype=float)
    out_x: list = []
    out_y: list[float] = []
    for i, (dt, ang) in enumerate(zip(d_list, a_arr)):
        if i > 0 and np.isfinite(ang) and np.isfinite(a_arr[i - 1]):
            if abs(ang - a_arr[i - 1]) > jump_threshold:
                out_x.append(dt)
                out_y.append(np.nan)
        out_x.append(dt)
        out_y.append(float(ang))
    return out_x, out_y


def _extract_binary_spans(
    dates: pd.Series,
    flags: pd.Series,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    work = pd.DataFrame({"d": pd.to_datetime(dates), "f": flags}).dropna().sort_values("d")
    if work.empty:
        return []
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    in_span = False
    start_dt: pd.Timestamp | None = None
    prev_dt: pd.Timestamp | None = None
    for d, f in zip(work["d"], work["f"].astype(int)):
        ts = pd.Timestamp(d)
        if f == 1 and not in_span:
            start_dt = ts
            in_span = True
        elif f == 0 and in_span and start_dt is not None and prev_dt is not None:
            spans.append((start_dt, prev_dt + pd.offsets.MonthBegin(1)))
            in_span = False
            start_dt = None
        prev_dt = ts
    if in_span and start_dt is not None and prev_dt is not None:
        spans.append((start_dt, prev_dt + pd.offsets.MonthBegin(1)))
    return spans


def _compute_staggered_polar_labels(
    points: list[dict],
    r_max: float,
) -> dict[str, tuple[float, float, bool]]:
    """Deterministically stagger nearby country labels on the polar clock to prevent overlaps.

    Returns `{region_code: (r_label, theta_label_deg, needs_leader)}`.
    """
    min_dist = 0.21 * r_max
    placed_xy: list[tuple[float, float]] = []
    result: dict[str, tuple[float, float, bool]] = {}

    # Place prominent aggregates first so their labels anchor cleanly, then countries by angle
    ordered = sorted(
        points,
        key=lambda p: (0 if p["code"] in (GLOBAL_SYNC_CODE, "G20") else 1, p["theta"]),
    )

    candidate_offsets = [
        (0.08 * r_max, 0.0),
        (0.14 * r_max, 7.0),
        (0.14 * r_max, -7.0),
        (-0.10 * r_max, 11.0),
        (0.22 * r_max, 13.0),
        (0.22 * r_max, -13.0),
        (0.28 * r_max, 20.0),
        (0.28 * r_max, -20.0),
        (-0.16 * r_max, -14.0),
        (0.35 * r_max, 0.0),
    ]

    for pt in ordered:
        r0 = float(pt["r"])
        th0 = float(pt["theta"])
        best_r, best_th = r0, th0
        best_clearance = -1.0

        for idx, (dr, dth) in enumerate(candidate_offsets):
            cand_r = float(np.clip(r0 + dr, 0.14 * r_max, 0.94 * r_max))
            cand_th = (th0 + dth) % 360.0
            rad = np.radians(cand_th)
            cx, cy = cand_r * np.cos(rad), cand_r * np.sin(rad)

            if not placed_xy:
                best_r, best_th = cand_r, cand_th
                best_clearance = float("inf")
                break

            clearance = min(np.hypot(cx - px, cy - py) for px, py in placed_xy)
            if clearance >= min_dist:
                best_r, best_th = cand_r, cand_th
                best_clearance = clearance
                break
            if clearance > best_clearance:
                best_clearance = clearance
                best_r, best_th = cand_r, cand_th

        rad_f = np.radians(best_th)
        placed_xy.append((best_r * np.cos(rad_f), best_r * np.sin(rad_f)))
        dist_from_dot = np.hypot(
            best_r * np.cos(rad_f) - r0 * np.cos(np.radians(th0)),
            best_r * np.sin(rad_f) - r0 * np.sin(np.radians(th0)),
        )
        result[pt["code"]] = (best_r, best_th, dist_from_dot > 0.10 * r_max)

    return result


def build_cycle_clock_chart(
    signals_df: pd.DataFrame,
    selected_date: pd.Timestamp,
    selected_regions: list[str],
    tail_months: int = 6,
) -> go.Figure:
    """Tab 1 flagship 360-degree Polar Business Cycle Clock with 6M trailing comet tails.

    Includes:
    - Adaptive radial scaling `r_max = max(1.8, max_visible_r * 1.25)`
    - Subtle dashed low-conviction ring at `r = 0.30` ("Near-Trend / Low Conviction")
    - Non-overlapping staggered country labels with faint leader lines in dense quadrants
    """
    fig = go.Figure()
    target_ts = pd.Timestamp(selected_date)
    tail_start = target_ts - pd.DateOffset(months=tail_months)

    sub_all = signals_df[
        signals_df["region_code"].isin(selected_regions)
        & (signals_df["as_of_date"] >= tail_start)
        & (signals_df["as_of_date"] <= target_ts)
    ].copy()

    max_visible_r = float(sub_all["amplitude"].max()) if not sub_all.empty else 1.2
    r_max = max(1.8, max_visible_r * 1.25)

    # Shaded 4-quadrant sector wedges
    for low_deg, high_deg, q_name, fill_rgba in QUADRANT_SECTORS:
        mid = (low_deg + high_deg) / 2.0
        fig.add_trace(
            go.Barpolar(
                r=[r_max],
                theta=[mid],
                width=[high_deg - low_deg],
                marker_color=fill_rgba,
                marker_line_color="rgba(148,163,184,0.28)",
                marker_line_width=1,
                hoverinfo="skip",
                showlegend=False,
                name=q_name,
            )
        )

    # Dashed circular ring at r = 0.30 marking Near-Trend / Low Conviction zone
    ring_theta = np.linspace(0.0, 360.0, 181)
    fig.add_trace(
        go.Scatterpolar(
            r=np.full_like(ring_theta, 0.30),
            theta=ring_theta,
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.65)", width=1.4, dash="dash"),
            name="Near-Trend / Low Conviction (r = 0.30)",
            hovertemplate="Near-Trend / Low Conviction Zone (r = 0.30)<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=[0.36],
            theta=[135.0],
            mode="text",
            text=["Near-Trend / Low Conviction"],
            textfont=dict(size=9, color="rgba(148, 163, 184, 0.85)"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    ordered = sorted(
        selected_regions,
        key=lambda r: (r in (GLOBAL_SYNC_CODE, "G20"), r),
    )

    current_points: list[dict] = []
    latest_by_reg: dict[str, pd.Series] = {}
    for reg in ordered:
        r_df = sub_all[sub_all["region_code"] == reg].sort_values("as_of_date")
        if r_df.empty:
            continue
        cur = r_df.iloc[-1]
        latest_by_reg[reg] = cur
        current_points.append(
            {
                "code": reg,
                "r": float(cur["amplitude"]),
                "theta": float(cur["phase_angle_deg"]),
            }
        )

    label_positions = _compute_staggered_polar_labels(current_points, r_max=r_max)

    for reg in ordered:
        if reg not in latest_by_reg:
            continue
        r_df = sub_all[sub_all["region_code"] == reg].sort_values("as_of_date")
        cur = latest_by_reg[reg]
        color = _color_for_region(reg)
        is_glob = reg in (GLOBAL_SYNC_CODE, "G20")
        r_cur = float(cur["amplitude"])
        th_cur = float(cur["phase_angle_deg"])

        # 6-month trailing comet tail
        if len(r_df) > 1:
            fig.add_trace(
                go.Scatterpolar(
                    r=r_df["amplitude"],
                    theta=r_df["phase_angle_deg"],
                    mode="lines+markers",
                    line=dict(color=color, width=3.0 if is_glob else 1.8),
                    marker=dict(
                        size=[4] * (len(r_df) - 1) + [12 if is_glob else 9],
                        color=color,
                        opacity=0.65,
                    ),
                    opacity=0.85 if is_glob else 0.55,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        # Current marker dot with institutional hover card
        fig.add_trace(
            go.Scatterpolar(
                r=[r_cur],
                theta=[th_cur],
                mode="markers",
                name=f"{reg} ({cur['phase_label']})",
                marker=dict(
                    size=14 if is_glob else 10,
                    symbol="diamond" if reg == GLOBAL_SYNC_CODE else ("star" if reg == "G20" else "circle"),
                    color=color,
                    line=dict(color="white", width=1.2),
                ),
                customdata=[
                    [
                        str(cur["region_name"]),
                        str(cur["phase_label"]),
                        th_cur,
                        r_cur,
                        float(cur["inflation_z"]),
                        float(cur["recession_prob"]) * 100.0,
                        str(cur["benchmark_etf"]),
                    ]
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[6]})<br>"
                    "Stage: %{customdata[1]}<br>"
                    "Angle: %{customdata[2]:.1f}° | Amp: %{customdata[3]:.2f}<br>"
                    "Inflation z: %{customdata[4]:+.2f} | Rec. Prob: %{customdata[5]:.1f}%"
                    "<extra></extra>"
                ),
            )
        )

        # De-overlapped label + subtle leader line when nudged in crowded quadrants
        lbl_r, lbl_th, needs_leader = label_positions[reg]
        if needs_leader:
            fig.add_trace(
                go.Scatterpolar(
                    r=[r_cur, lbl_r],
                    theta=[th_cur, lbl_th],
                    mode="lines",
                    line=dict(color="rgba(148, 163, 184, 0.45)", width=1.0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatterpolar(
                r=[lbl_r],
                theta=[lbl_th],
                mode="text",
                text=[f"<b>{reg}</b>" if is_glob else reg],
                textfont=dict(size=11 if is_glob else 10, color=color),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"360° Global Business Cycle Clock — {target_ts.strftime('%Y-%m')} (Clockwise Trajectory, {tail_months}M Tails)",
            font=dict(size=16),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=610,
        margin=dict(l=40, r=40, t=68, b=44),
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                range=[0, r_max],
                showticklabels=True,
                tickfont=dict(size=10),
                gridcolor="rgba(148,163,184,0.22)",
                linecolor="rgba(148,163,184,0.3)",
            ),
            angularaxis=dict(
                direction="counterclockwise",
                rotation=0,
                tickmode="array",
                tickvals=[22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5],
                ticktext=[
                    "Late Upswing / Peak (0–45°)",
                    "Mid Expansion (45–90°)",
                    "Early Upswing (90–135°)",
                    "Initial Recovery (135–180°)",
                    "Deep Contraction / Trough (180–225°)",
                    "Accel. Contraction (225–270°)",
                    "Late Slowdown (270–315°)",
                    "Early Slowdown (315–360°)",
                ],
                tickfont=dict(size=10),
                gridcolor="rgba(148,163,184,0.25)",
                linecolor="rgba(148,163,184,0.35)",
            ),
        ),
    )
    return fig


def build_regional_sine_deep_dive_chart(
    region_df: pd.DataFrame,
    recession_flags: pd.Series | None = None,
    recession_label: str = "Historical Contractions",
) -> go.Figure:
    """Tab 2 multi-panel chart with clean elevated legend and gap-broken phase wrap-arounds."""
    sub = region_df.sort_values("as_of_date").copy()
    region_code = str(sub["region_code"].iloc[0])
    region_name = str(sub["region_name"].iloc[0])
    color = _color_for_region(region_code)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.44, 0.28, 0.28],
        subplot_titles=(
            f"{region_name} ({region_code}) — Filtered Kalman Cycle Level (±1σ Uncertainty)",
            "Continuous Sine-Curve Phase Angle (0–360° Clockwise) & Inflation Momentum (z)",
            f"Derived Out-of-Sample Recession Probability (%) — Shaded: {recession_label}",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
    )

    sigma = np.sqrt(np.maximum(sub["kalman_var"].to_numpy(dtype=float), 0.0))
    upper = sub["cycle_level"].to_numpy(dtype=float) + sigma
    lower = sub["cycle_level"].to_numpy(dtype=float) - sigma

    # Row 1: ±1σ Kalman uncertainty band + Cycle Level + Velocity
    fig.add_trace(
        go.Scatter(
            x=sub["as_of_date"], y=upper, mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["as_of_date"], y=lower, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor="rgba(37, 99, 235, 0.16)",
            name="Kalman ±1σ Band", hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["as_of_date"], y=sub["cycle_level"], mode="lines",
            name="Cycle Level (x_t)", line=dict(color=color, width=2.4),
            hovertemplate="%{x|%Y-%m}: x=%{y:+.2f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["as_of_date"], y=sub["cycle_velocity"], mode="lines",
            name="Cycle Velocity (x_dot_t)", line=dict(color="#94A3B8", width=1.4, dash="dot"),
            hovertemplate="%{x|%Y-%m}: x_dot=%{y:+.2f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_hline(y=0.0, line_width=1, line_color="rgba(148,163,184,0.5)", row=1, col=1)

    # Row 2: Phase Angle with clean NaN wrap-around breaks + Inflation z-score
    phase_x, phase_y = break_phase_wraparounds(sub["as_of_date"], sub["phase_angle_deg"])
    fig.add_trace(
        go.Scatter(
            x=phase_x, y=phase_y, mode="lines",
            name="Phase Angle (°)", line=dict(color="#06B6D4", width=1.8),
            connectgaps=False,
            hovertemplate="%{x|%Y-%m}: %{y:.1f}°<extra></extra>",
        ),
        row=2, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["as_of_date"], y=sub["inflation_z"], mode="lines",
            name="Inflation Momentum (z_pi)", line=dict(color="#F59E0B", width=1.6, dash="dash"),
            hovertemplate="%{x|%Y-%m}: z_pi=%{y:+.2f}<extra></extra>",
        ),
        row=2, col=1, secondary_y=True,
    )

    # Row 3: Recession Probability
    fig.add_trace(
        go.Scatter(
            x=sub["as_of_date"], y=sub["recession_prob"] * 100.0, mode="lines",
            name="Recession Prob (%)", line=dict(color="#EF4444", width=2.2),
            fill="tozeroy", fillcolor="rgba(239, 68, 68, 0.14)",
            hovertemplate="%{x|%Y-%m}: %{y:.1f}%<extra></extra>",
        ),
        row=3, col=1,
    )

    if recession_flags is not None and not recession_flags.empty:
        spans = _extract_binary_spans(sub["as_of_date"], recession_flags)
        for s_dt, e_dt in spans:
            fig.add_vrect(
                x0=s_dt, x1=e_dt,
                fillcolor="rgba(148, 163, 184, 0.22)",
                line_width=0, layer="below",
            )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=790,
        hovermode="x unified",
        margin=dict(l=52, r=52, t=96, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text="Std Units", showgrid=True, gridcolor="rgba(128,128,128,0.18)", row=1, col=1)
    fig.update_yaxes(title_text="Degrees (°)", range=[0, 360], showgrid=True, gridcolor="rgba(128,128,128,0.18)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Inflation z", showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Prob (%)", range=[0, 100], showgrid=True, gridcolor="rgba(128,128,128,0.18)", row=3, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    return fig


def build_multi_region_comparison_chart(
    signals_df: pd.DataFrame,
    selected_regions: list[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> go.Figure:
    """Tab 3 aligned multi-region comparison with gap-broken phase wrap-arounds and R_t."""
    sub = signals_df[
        (signals_df["as_of_date"] >= start_date) & (signals_df["as_of_date"] <= end_date)
    ].copy()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.42, 0.30, 0.28],
        subplot_titles=(
            "Aligned Filtered Business Cycle Levels (x_t)",
            "Aligned Sine-Curve Phase Angles (0–360°, Clean Wrap-Around Breaks)",
            "Global Synchronization Index R_t (1.0 = Full Global Co-Movement)",
        ),
    )

    for reg in selected_regions:
        r_df = sub[sub["region_code"] == reg].sort_values("as_of_date")
        if r_df.empty:
            continue
        color = _color_for_region(reg)
        width = 2.6 if reg in (GLOBAL_SYNC_CODE, "G20") else 1.8
        fig.add_trace(
            go.Scatter(
                x=r_df["as_of_date"], y=r_df["cycle_level"],
                name=reg, mode="lines", line=dict(color=color, width=width),
                legendgroup=reg,
                hovertemplate=f"{reg} %{{x|%Y-%m}}: %{{y:+.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )
        phase_x, phase_y = break_phase_wraparounds(r_df["as_of_date"], r_df["phase_angle_deg"])
        fig.add_trace(
            go.Scatter(
                x=phase_x, y=phase_y,
                name=reg, mode="lines", line=dict(color=color, width=1.6),
                connectgaps=False, legendgroup=reg, showlegend=False,
                hovertemplate=f"{reg} %{{x|%Y-%m}}: %{{y:.1f}}°<extra></extra>",
            ),
            row=2, col=1,
        )

    sync_df = (
        sub[["as_of_date", "global_sync_index"]]
        .drop_duplicates(subset=["as_of_date"])
        .sort_values("as_of_date")
    )
    if not sync_df.empty:
        fig.add_trace(
            go.Scatter(
                x=sync_df["as_of_date"], y=sync_df["global_sync_index"],
                name="Global Sync R_t", mode="lines",
                line=dict(color="#06B6D4", width=2.2),
                fill="tozeroy", fillcolor="rgba(6, 182, 212, 0.14)",
                hovertemplate="%{x|%Y-%m}: R_t=%{y:.3f}<extra></extra>",
            ),
            row=3, col=1,
        )
        fig.add_hline(
            y=0.75, line_dash="dot", line_color="rgba(239, 68, 68, 0.7)",
            annotation_text="High Sync (0.75)", row=3, col=1,
        )

    fig.add_hline(y=0.0, line_width=1, line_color="rgba(148,163,184,0.5)", row=1, col=1)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=790,
        hovermode="x unified",
        margin=dict(l=52, r=28, t=96, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text="Level (x_t)", showgrid=True, gridcolor="rgba(128,128,128,0.18)", row=1, col=1)
    fig.update_yaxes(title_text="Angle (°)", range=[0, 360], showgrid=True, gridcolor="rgba(128,128,128,0.18)", row=2, col=1)
    fig.update_yaxes(title_text="R_t", range=[0, 1.05], showgrid=True, gridcolor="rgba(128,128,128,0.18)", row=3, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    return fig


def build_lead_lag_heatmap(
    signals_df: pd.DataFrame,
    selected_regions: list[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    max_lag: int = 9,
) -> go.Figure:
    """Tab 3 pairwise peak cross-correlation heatmap with adaptive high-contrast cell text."""
    sub = signals_df[
        signals_df["region_code"].isin(selected_regions)
        & (signals_df["as_of_date"] >= start_date)
        & (signals_df["as_of_date"] <= end_date)
    ]
    wide = sub.pivot_table(index="as_of_date", columns="region_code", values="cycle_level").sort_index()
    cols = [r for r in selected_regions if r in wide.columns]

    n = len(cols)
    z_corr = np.eye(n, dtype=float)
    text_grid = [[""] * n for _ in range(n)]
    annotations: list[dict] = []

    for i, r_i in enumerate(cols):
        for j, r_j in enumerate(cols):
            if i == j:
                val = 1.0
                label = "1.00 (0M)"
            else:
                s_i = wide[r_i]
                s_j = wide[r_j]
                best_corr = np.nan
                best_lag = 0
                for lag in range(-max_lag, max_lag + 1):
                    c = s_i.corr(s_j.shift(-lag))
                    if pd.notna(c) and (pd.isna(best_corr) or abs(c) > abs(best_corr)):
                        best_corr = float(c)
                        best_lag = lag
                if pd.notna(best_corr):
                    val = best_corr
                    sign = "+" if best_lag > 0 else ""
                    label = f"{best_corr:.2f} ({sign}{best_lag}M)"
                else:
                    val = 0.0
                    label = "N/A"

            z_corr[i, j] = val
            text_grid[i][j] = label
            # High-contrast adaptive text: crisp white on dark RdBu extremes, dark ink on pale center
            txt_color = "#FFFFFF" if abs(val) >= 0.45 else "#111827"
            annotations.append(
                dict(
                    x=r_j,
                    y=r_i,
                    text=f"<b>{label}</b>",
                    showarrow=False,
                    font=dict(color=txt_color, size=11),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_corr,
            x=cols,
            y=cols,
            customdata=text_grid,
            colorscale="RdBu",
            zmid=0.0,
            zmin=-1.0,
            zmax=1.0,
            colorbar=dict(title="Peak r"),
            hovertemplate="Row %{y} vs Col %{x}: %{customdata}<extra></extra>",
        )
    )
    _apply_transparent_layout(
        fig,
        title="Pairwise Lead/Lag Cross-Correlation (+kM = Row Region Leads Column Region)",
        yaxis_title="Leading / Reference Region",
    )
    fig.update_layout(
        height=max(360, 50 * n + 140),
        hovermode="closest",
        annotations=annotations,
    )
    return fig


def _sine_hover_customdata(df: pd.DataFrame) -> np.ndarray:
    return np.stack(
        [
            df["region_code"].astype(str),
            df["phase_label"].astype(str),
            df["phase_angle_deg"].to_numpy(dtype=float),
            df["cycle_level"].to_numpy(dtype=float),
            df["cycle_velocity"].to_numpy(dtype=float),
            df["amplitude"].to_numpy(dtype=float),
            df["inflation_z"].to_numpy(dtype=float),
            df["recession_prob"].to_numpy(dtype=float) * 100.0,
        ],
        axis=-1,
    )


SINE_HOVER_TEMPLATE = (
    "<b>%{customdata[0]}</b> — %{x|%Y-%m}<br>"
    "Stage: %{customdata[1]}<br>"
    "Phase Angle: %{customdata[2]:.1f}° | Amplitude (r_t): %{customdata[5]:.2f}<br>"
    "Cycle Level (x_t): %{customdata[3]:+.2f} | Velocity (x_dot_t): %{customdata[4]:+.2f}<br>"
    "Inflation z: %{customdata[6]:+.2f} | Recession Prob: %{customdata[7]:.1f}%"
    "<extra></extra>"
)


def _add_amplitude_envelope(fig: go.Figure, df: pd.DataFrame, label_prefix: str = "") -> None:
    """Overlay subtle dashed +amplitude / -amplitude impact envelope with translucent fill."""
    amp = df["amplitude"].to_numpy(dtype=float)
    name_tag = f"{label_prefix}± Amplitude Envelope (r_t)" if label_prefix else "± Amplitude Envelope (r_t)"
    fig.add_trace(
        go.Scatter(
            x=df["as_of_date"],
            y=amp,
            mode="lines",
            name=name_tag,
            line=dict(color="rgba(148, 163, 184, 0.50)", width=1.2, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["as_of_date"],
            y=-amp,
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.50)", width=1.2, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(148, 163, 184, 0.08)",
            showlegend=False,
            hoverinfo="skip",
        )
    )


def build_sine_wave_cycle_chart(
    signals_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    selected_regions: list[str],
    show_envelope: bool = True,
) -> go.Figure:
    """Tab 1 alternate Sine-Wave Cycle View across a user-selected [start_date, end_date] window.

    - Single-region mode: Contiguous phase-colored segments with soft fill-to-zero,
      optional ±amplitude (`±r_t`) impact envelope, turning-point quadrant markers,
      and Start/End pins.
    - Multi-region mode: Uncluttered region-colored waves with Start/End pins and
      optional `GLOBAL_SYNC` ±amplitude envelope when present.
    """
    fig = go.Figure()
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    sub = signals_df[
        signals_df["region_code"].isin(selected_regions)
        & (signals_df["as_of_date"] >= start_ts)
        & (signals_df["as_of_date"] <= end_ts)
    ].copy()

    active_regions = [r for r in selected_regions if r in set(sub["region_code"])]

    # Reference guides: neutral y=0 line + Near-Trend / Low Conviction band [-0.30, +0.30]
    fig.add_hrect(
        y0=-0.30,
        y1=0.30,
        fillcolor="rgba(148, 163, 184, 0.10)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(y=0.30, line_width=0.9, line_dash="dot", line_color="rgba(148, 163, 184, 0.40)")
    fig.add_hline(y=-0.30, line_width=0.9, line_dash="dot", line_color="rgba(148, 163, 184, 0.40)")
    fig.add_hline(y=0.0, line_width=1.4, line_color="rgba(148, 163, 184, 0.70)")

    if not active_regions:
        _apply_transparent_layout(
            fig,
            title="Sine-Wave Cycle View — No observations in selected range",
            yaxis_title="Filtered Cycle Level (x_t)",
        )
        return fig

    is_single = len(active_regions) == 1

    if is_single:
        reg = active_regions[0]
        r_df = sub[sub["region_code"] == reg].sort_values("as_of_date").reset_index(drop=True)

        if show_envelope:
            _add_amplitude_envelope(fig, r_df)

        segments, turning_df = split_phase_segments(r_df)
        seen_quads: set[str] = set()
        for quad_name, seg_df in segments:
            style = QUADRANT_STYLES[quad_name]
            show_leg = quad_name not in seen_quads
            seen_quads.add(quad_name)
            fig.add_trace(
                go.Scatter(
                    x=seg_df["as_of_date"],
                    y=seg_df["cycle_level"],
                    mode="lines",
                    name=quad_name,
                    line=dict(color=style["line"], width=2.8),
                    fill="tozeroy",
                    fillcolor=style["fill"],
                    legendgroup=quad_name,
                    showlegend=show_leg,
                    hoverinfo="skip",
                )
            )

        # Unified rich hover layer along the full curve (prevents duplicate hovers at shared vertices)
        fig.add_trace(
            go.Scatter(
                x=r_df["as_of_date"],
                y=r_df["cycle_level"],
                mode="markers",
                marker=dict(size=6, opacity=0.0),
                customdata=_sine_hover_customdata(r_df),
                hovertemplate=SINE_HOVER_TEMPLATE,
                showlegend=False,
                name=reg,
            )
        )

        # Turning-point dots where quadrant changes
        if not turning_df.empty:
            tp_colors = [
                QUADRANT_STYLES[quadrant_for_angle(a)]["line"]
                for a in turning_df["phase_angle_deg"]
            ]
            fig.add_trace(
                go.Scatter(
                    x=turning_df["as_of_date"],
                    y=turning_df["cycle_level"],
                    mode="markers",
                    name="Quadrant Shift",
                    marker=dict(
                        size=7,
                        color=tp_colors,
                        line=dict(color="white", width=1.1),
                    ),
                    customdata=np.stack(
                        [
                            turning_df["transition_label"].astype(str),
                            turning_df["phase_angle_deg"].to_numpy(dtype=float),
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>Quadrant Shift</b> (%{x|%Y-%m})<br>"
                        "%{customdata[0]} (%{customdata[1]:.1f}°)<extra></extra>"
                    ),
                )
            )

        # Start Pin (hollow circle) & End Pin (glowing filled marker + stage annotation)
        start_row = r_df.iloc[0]
        end_row = r_df.iloc[-1]
        start_color = QUADRANT_STYLES[quadrant_for_angle(float(start_row["phase_angle_deg"]))]["line"]
        end_color = QUADRANT_STYLES[quadrant_for_angle(float(end_row["phase_angle_deg"]))]["line"]

        fig.add_trace(
            go.Scatter(
                x=[start_row["as_of_date"]],
                y=[float(start_row["cycle_level"])],
                mode="markers",
                name="Start Pin",
                marker=dict(
                    symbol="circle-open",
                    size=11,
                    color=start_color,
                    line=dict(color=start_color, width=2.5),
                ),
                hovertemplate=(
                    f"<b>Start ({reg})</b>: %{{x|%Y-%m}}<br>"
                    f"Stage: {start_row['phase_label']} ({float(start_row['phase_angle_deg']):.1f}°)<extra></extra>"
                ),
            )
        )
        # Subtle outer glow ring + solid core at End Pin
        fig.add_trace(
            go.Scatter(
                x=[end_row["as_of_date"]],
                y=[float(end_row["cycle_level"])],
                mode="markers",
                marker=dict(size=20, color=end_color, opacity=0.28),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[end_row["as_of_date"]],
                y=[float(end_row["cycle_level"])],
                mode="markers",
                name="End Pin",
                marker=dict(
                    symbol="circle",
                    size=11,
                    color=end_color,
                    line=dict(color="white", width=1.8),
                ),
                hovertemplate=(
                    f"<b>End ({reg})</b>: %{{x|%Y-%m}}<br>"
                    f"Stage: {end_row['phase_label']} ({float(end_row['phase_angle_deg']):.1f}°, r={float(end_row['amplitude']):.2f})<extra></extra>"
                ),
            )
        )
        fig.add_annotation(
            x=end_row["as_of_date"],
            y=float(end_row["cycle_level"]),
            text=(
                f"<b>{reg}</b>: {end_row['phase_label']}<br>"
                f"{float(end_row['phase_angle_deg']):.1f}° · r={float(end_row['amplitude']):.2f}"
            ),
            showarrow=True,
            arrowhead=2,
            ax=-26,
            ay=-42 if float(end_row["cycle_level"]) >= 0 else 42,
            font=dict(size=10),
            bgcolor="rgba(15, 23, 42, 0.78)",
            bordercolor=end_color,
            borderwidth=1,
            borderpad=4,
        )

        title = (
            f"{r_df['region_name'].iloc[0]} ({reg}) — Sine-Wave Cycle View "
            f"({start_ts.strftime('%Y-%m')} → {end_ts.strftime('%Y-%m')})"
        )
    else:
        # Multi-region comparison mode (uncluttered lines + Start/End pins)
        if show_envelope and GLOBAL_SYNC_CODE in active_regions:
            g_df = sub[sub["region_code"] == GLOBAL_SYNC_CODE].sort_values("as_of_date")
            if not g_df.empty:
                _add_amplitude_envelope(fig, g_df, label_prefix="GLOBAL_SYNC ")

        ordered = sorted(
            active_regions,
            key=lambda r: (r in (GLOBAL_SYNC_CODE, "G20"), r),
        )
        for reg in ordered:
            r_df = sub[sub["region_code"] == reg].sort_values("as_of_date").reset_index(drop=True)
            if r_df.empty:
                continue
            color = _color_for_region(reg)
            is_glob = reg in (GLOBAL_SYNC_CODE, "G20")

            fig.add_trace(
                go.Scatter(
                    x=r_df["as_of_date"],
                    y=r_df["cycle_level"],
                    mode="lines",
                    name=reg,
                    line=dict(color=color, width=3.0 if is_glob else 1.9),
                    legendgroup=reg,
                    customdata=_sine_hover_customdata(r_df),
                    hovertemplate=SINE_HOVER_TEMPLATE,
                )
            )
            # Start Pin (hollow) and End Pin (filled)
            fig.add_trace(
                go.Scatter(
                    x=[r_df["as_of_date"].iloc[0]],
                    y=[float(r_df["cycle_level"].iloc[0])],
                    mode="markers",
                    marker=dict(
                        symbol="circle-open",
                        size=9 if is_glob else 7,
                        color=color,
                        line=dict(color=color, width=2.0),
                    ),
                    legendgroup=reg,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[r_df["as_of_date"].iloc[-1]],
                    y=[float(r_df["cycle_level"].iloc[-1])],
                    mode="markers",
                    marker=dict(
                        symbol="diamond" if reg == GLOBAL_SYNC_CODE else "circle",
                        size=11 if is_glob else 8,
                        color=color,
                        line=dict(color="white", width=1.2),
                    ),
                    legendgroup=reg,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        title = (
            f"Multi-Region Sine-Wave Cycle View ({len(active_regions)} Regions, "
            f"{start_ts.strftime('%Y-%m')} → {end_ts.strftime('%Y-%m')})"
        )

    # Subtle annotation for the Near-Trend / Low Conviction (±0.30) horizontal band
    fig.add_annotation(
        xref="paper",
        x=0.01,
        y=0.31,
        text="Near-Trend / Low Conviction (±0.30)",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font=dict(size=10, color="rgba(148, 163, 184, 0.85)"),
    )

    _apply_transparent_layout(fig, title=title, yaxis_title="Filtered Cycle Level (x_t)")
    fig.update_layout(
        height=560,
        hovermode="x unified",
        margin=dict(l=52, r=28, t=96, b=48),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
    )
    return fig
