"""Strictly causal one-sided Kalman Business Cycle & 360-degree Phase Angle engine.

Zero Streamlit imports. Guarantees strict zero-lookahead bias:
- Uses `UnobservedComponents(..., level='local linear trend').filter(FIXED_PARAMS)` so
  hyperparameters are NEVER fitted on future observations and ONLY one-sided filtered
  states (`states.filtered`, `filtered_state_cov`) are extracted (NEVER `smoothed`).
- Uses strictly causal expanding/rolling standardization up to time `t`.

Clockwise 360-degree Polar Geometry (`x = cycle_level`, `y = cycle_velocity`):
On a standard sine wave `x(t) = sin(wt), y(t) = cos(wt)`, time moves CLOCKWISE:
  - [135, 180): Initial Recovery          (x < 0, y > 0; turning up off trough)
  - [ 90, 135): Early Upswing             (x < 0, y > 0; crossing toward 0 with strong velocity)
  - [ 45,  90): Mid Expansion             (x > 0, y > 0; strong positive momentum)
  - [  0,  45): Late Upswing / Peak       (x > 0, y > 0; velocity decelerating near peak)
  - [315, 360): Early Slowdown            (x > 0, y < 0; rolling over from peak)
  - [270, 315): Late Slowdown / Stagnation(x > 0, y < 0; approaching 0 downward)
  - [225, 270): Accelerating Contraction  (x < 0, y < 0; falling fastest below trend)
  - [180, 225): Deep Contraction / Trough (x < 0, y < 0; bottoming near trough)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents

# Fixed structural variance ratios [sigma2.irregular, sigma2.level, sigma2.trend] on
# unit-scale standardized activity. Keeping these fixed guarantees exact causal invariance
# (appending future shocks changes filtered states at <= T-k by strictly 0.0).
DEFAULT_KALMAN_PARAMS: tuple[float, float, float] = (0.06, 0.03, 0.012)

PHASE_STAGES: tuple[tuple[float, float, str], ...] = (
    (0.0, 45.0, "Late Upswing / Peak"),
    (45.0, 90.0, "Mid Expansion"),
    (90.0, 135.0, "Early Upswing"),
    (135.0, 180.0, "Initial Recovery"),
    (180.0, 225.0, "Deep Contraction / Trough"),
    (225.0, 270.0, "Accelerating Contraction"),
    (270.0, 315.0, "Late Slowdown / Stagnation"),
    (315.0, 360.0, "Early Slowdown"),
)

# Clockwise progression order starting from Initial Recovery off the trough
CLOCKWISE_STAGE_ORDER: tuple[str, ...] = (
    "Initial Recovery",
    "Early Upswing",
    "Mid Expansion",
    "Late Upswing / Peak",
    "Early Slowdown",
    "Late Slowdown / Stagnation",
    "Accelerating Contraction",
    "Deep Contraction / Trough",
)


def classify_phase_stage(angle_deg: float) -> str:
    """Map continuous phase angle in [0, 360) into 8 granular clockwise business-cycle stages."""
    a = float(angle_deg) % 360.0
    for low, high, label in PHASE_STAGES:
        if low <= a < high:
            return label
    return PHASE_STAGES[0][2]


def _causal_scale(series: pd.Series, min_periods: int = 12, floor: float = 0.20) -> pd.Series:
    """Strictly causal expanding standard deviation with safe floor (never looks ahead)."""
    exp_std = series.expanding(min_periods=min_periods).std(ddof=0)
    # Warm-start initial observations with expanding RMS so scaling stays finite and causal
    rms = np.sqrt((series**2).expanding(min_periods=1).mean())
    scale = exp_std.fillna(rms).clip(lower=floor)
    return scale


def compute_causal_inflation_z(cpi_yoy: pd.Series, window: int = 60, min_periods: int = 12) -> pd.Series:
    """Compute strictly causal 5-year rolling z-score of regional CPI YoY inflation.

    Using a 60-month causal rolling window (instead of an unbounded expanding window)
    prevents historical hyperinflation episodes (e.g., 1980s–1990s Brazil) from permanently
    flattening modern inflation z-scores while remaining 100% look-ahead free.
    """
    s = pd.to_numeric(cpi_yoy, errors="coerce")
    if s.notna().sum() < 2:
        return pd.Series(0.0, index=s.index, dtype="float64")

    roll_mean = s.rolling(window=window, min_periods=min_periods).mean()
    roll_std = s.rolling(window=window, min_periods=min_periods).std(ddof=0)

    # Warm-start the first `min_periods - 1` observations causally via expanding stats
    exp_mean = s.expanding(min_periods=1).mean()
    exp_std = s.expanding(min_periods=2).std(ddof=0)

    mu = roll_mean.fillna(exp_mean)
    sigma = roll_std.fillna(exp_std).clip(lower=0.25)
    z = ((s - mu) / sigma).fillna(0.0).clip(-5.0, 5.0)
    return z.astype("float64")


def compute_kalman_phase_from_activity(
    activity: pd.Series,
    kalman_params: tuple[float, float, float] = DEFAULT_KALMAN_PARAMS,
) -> pd.DataFrame:
    """Run strictly one-sided Kalman local-linear-trend filter on a single activity series.

    Args:
        activity: Monthly activity deviation series (e.g., `CLI - 100.0` or synthetic sine wave).
        kalman_params: Fixed variance parameters `(sigma2_irreg, sigma2_level, sigma2_trend)`.

    Returns:
        DataFrame indexed by `activity.index` with columns:
        `cycle_level`, `cycle_velocity`, `phase_angle_deg`, `amplitude`, `phase_label`, `kalman_var`.
    """
    s = pd.to_numeric(activity, errors="coerce").astype("float64")
    if s.dropna().empty:
        raise ValueError("Activity series contains no valid numeric observations.")

    # Causal standardization of the input deviation around 0 (strictly up to time t)
    input_scale = _causal_scale(s, min_periods=12, floor=0.25)
    y_norm = (s / input_scale).astype("float64")

    # One-sided Kalman filter ONLY — never `fit()` on full sample, never `smoothed` states
    model = UnobservedComponents(y_norm.to_numpy(dtype=float), level="local linear trend")
    res = model.filter(list(kalman_params))

    # Extract strictly one-sided filtered states (row 0 = level, row 1 = trend/velocity)
    # and one-sided filtered level variance from filtered_state_cov.
    raw_level = pd.Series(np.asarray(res.filtered_state[0], dtype=float), index=s.index)
    raw_velocity = pd.Series(np.asarray(res.filtered_state[1], dtype=float), index=s.index)
    level_var = pd.Series(
        np.maximum(np.asarray(res.filtered_state_cov[0, 0, :], dtype=float), 1e-8),
        index=s.index,
        dtype="float64",
    )

    # Put filtered level and filtered monthly slope on comparable causal unit scale so
    # (cycle_level, cycle_velocity) traces a well-proportioned 360-degree circle.
    lvl_scale = _causal_scale(raw_level, min_periods=18, floor=0.25)
    vel_scale = _causal_scale(raw_velocity, min_periods=18, floor=0.05)

    cycle_level = (raw_level / lvl_scale).fillna(0.0)
    cycle_velocity = (raw_velocity / vel_scale).fillna(0.0)
    kalman_var = (level_var / (lvl_scale**2)).clip(lower=1e-8).fillna(1.0)

    angle_deg = (np.degrees(np.arctan2(cycle_velocity, cycle_level)) % 360.0).astype("float64")
    # Guard floating-point edge where `-1e-16 % 360.0 == 360.0`
    angle_deg = angle_deg.where(angle_deg < 360.0, 0.0)
    amplitude = np.hypot(cycle_level, cycle_velocity).astype("float64")
    phase_labels = [classify_phase_stage(a) for a in angle_deg]

    return pd.DataFrame(
        {
            "cycle_level": cycle_level.to_numpy(dtype=float),
            "cycle_velocity": cycle_velocity.to_numpy(dtype=float),
            "phase_angle_deg": angle_deg.to_numpy(dtype=float),
            "amplitude": amplitude.to_numpy(dtype=float),
            "phase_label": phase_labels,
            "kalman_var": kalman_var.to_numpy(dtype=float),
        },
        index=s.index,
    )


def compute_region_kalman_phases(
    aligned_panel: pd.DataFrame,
    blend_us_cfnai: bool = True,
) -> pd.DataFrame:
    """Compute strictly causal Kalman phase coordinates and inflation_z for every region."""
    frames: list[pd.DataFrame] = []

    for region_code, grp in aligned_panel.groupby("region_code", sort=True):
        sub = grp.sort_values("as_of_date").reset_index(drop=True).copy()
        cli_dev = pd.Series(sub["cli"].to_numpy(dtype=float) - 100.0, index=sub["as_of_date"])

        activity = cli_dev
        # Optional causal US growth blend when CFNAI is present in supplementary FRED columns
        if blend_us_cfnai and region_code == "USA" and "fred_cfnai" in sub.columns:
            cfnai = pd.Series(sub["fred_cfnai"].to_numpy(dtype=float), index=sub["as_of_date"])
            if cfnai.notna().sum() >= 24:
                cli_z = cli_dev / _causal_scale(cli_dev, min_periods=12, floor=0.25)
                cfnai_z = cfnai / _causal_scale(cfnai, min_periods=12, floor=0.25)
                # Blend only on months where CFNAI is available; keep pure CLI prior to CFNAI start
                activity = cli_z.where(cfnai_z.isna(), 0.80 * cli_z + 0.20 * cfnai_z)

        phase_df = compute_kalman_phase_from_activity(activity)
        cpi_series = pd.Series(sub["cpi_yoy"].to_numpy(dtype=float), index=sub["as_of_date"])
        inf_z = compute_causal_inflation_z(cpi_series)

        sub["cycle_level"] = phase_df["cycle_level"].to_numpy(dtype=float)
        sub["cycle_velocity"] = phase_df["cycle_velocity"].to_numpy(dtype=float)
        sub["phase_angle_deg"] = phase_df["phase_angle_deg"].to_numpy(dtype=float)
        sub["amplitude"] = phase_df["amplitude"].to_numpy(dtype=float)
        sub["phase_label"] = phase_df["phase_label"].to_numpy()
        sub["kalman_var"] = phase_df["kalman_var"].to_numpy(dtype=float)
        sub["inflation_z"] = inf_z.to_numpy(dtype=float)
        frames.append(sub)

    return pd.concat(frames, ignore_index=True).sort_values(["region_code", "as_of_date"]).reset_index(drop=True)


# Safe economically grounded bounds & fallbacks for damped clockwise business-cycle dynamics:
# Period in [24M, 120M] (freq_rad in [2*pi/120, 2*pi/24], default ~54M Juglar cycle),
# damping rho in [0.88, 0.985] (default 0.95), innovation variance q_var in [0.015, 0.35].
DEFAULT_CYCLE_DYNAMICS: dict[str, float] = {
    "rho": 0.95,
    "freq_rad": float(2.0 * np.pi / 54.0),
    "q_var": 0.06,
}
RHO_BOUNDS: tuple[float, float] = (0.88, 0.985)
FREQ_RAD_BOUNDS: tuple[float, float] = (float(2.0 * np.pi / 120.0), float(2.0 * np.pi / 24.0))
Q_VAR_BOUNDS: tuple[float, float] = (0.015, 0.35)


def fit_damped_cycle_dynamics(
    cycle_level: pd.Series | np.ndarray,
    cycle_velocity: pd.Series | np.ndarray,
    min_obs: int = 24,
) -> dict[str, float]:
    """Fit per-region damped clockwise harmonic dynamics `(rho, freq_rad, q_var)` via closed-form OLS.

    Matches the exact clockwise polar convention `theta_t = atan2(y_t, x_t) % 360`:
        x_{t+1} =  a * x_t + b * y_t + eps_x
        y_{t+1} = -b * x_t + a * y_t + eps_y
    where `a = rho * cos(freq_rad)` and `b = rho * sin(freq_rad)`.
    Returns safe bounded fallbacks if history is too short or hits numerical boundaries.
    """
    x = np.asarray(cycle_level, dtype=float)
    y = np.asarray(cycle_velocity, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if len(x) < min_obs:
        return dict(DEFAULT_CYCLE_DYNAMICS)

    # Skip initial warm-up months if ample history exists so transient scaling doesn't skew fit
    if len(x) > 48:
        x = x[12:]
        y = y[12:]

    x_prev, x_next = x[:-1], x[1:]
    y_prev, y_next = y[:-1], y[1:]
    denom = float(np.sum(x_prev**2 + y_prev**2))
    if denom <= 1e-8:
        return dict(DEFAULT_CYCLE_DYNAMICS)

    a_hat = float(np.sum(x_prev * x_next + y_prev * y_next) / denom)
    b_hat = float(np.sum(y_prev * x_next - x_prev * y_next) / denom)

    rho_raw = float(np.hypot(a_hat, b_hat))
    freq_raw = float(np.arctan2(b_hat, a_hat))

    # If the raw rotation angle is non-positive or implausibly extreme, fall back cleanly
    if not np.isfinite(rho_raw) or not np.isfinite(freq_raw):
        return dict(DEFAULT_CYCLE_DYNAMICS)

    rho = float(np.clip(rho_raw, RHO_BOUNDS[0], RHO_BOUNDS[1]))
    if freq_raw <= 0.0:
        freq_rad = DEFAULT_CYCLE_DYNAMICS["freq_rad"]
    else:
        freq_rad = float(np.clip(freq_raw, FREQ_RAD_BOUNDS[0], FREQ_RAD_BOUNDS[1]))

    # Compute 1-step innovation variance under the bounded transition matrix
    a_eff = rho * float(np.cos(freq_rad))
    b_eff = rho * float(np.sin(freq_rad))
    res_x = x_next - (a_eff * x_prev + b_eff * y_prev)
    res_y = y_next - (-b_eff * x_prev + a_eff * y_prev)
    q_raw = float(0.5 * (np.mean(res_x**2) + np.mean(res_y**2)))
    q_var = (
        float(np.clip(q_raw, Q_VAR_BOUNDS[0], Q_VAR_BOUNDS[1]))
        if np.isfinite(q_raw)
        else DEFAULT_CYCLE_DYNAMICS["q_var"]
    )

    return {
        "rho": rho,
        "freq_rad": freq_rad,
        "q_var": q_var,
    }


def fit_all_region_cycle_dynamics(
    signals_df: pd.DataFrame,
    as_of_cutoff: pd.Timestamp | None = None,
) -> dict[str, dict[str, float]]:
    """Fit damped clockwise harmonic dynamics `(rho, freq_rad, q_var)` for every region in `signals_df`.

    When `as_of_cutoff` is supplied, only observations `<= as_of_cutoff` are used (strictly causal).
    """
    work = signals_df
    if as_of_cutoff is not None:
        cutoff_ts = pd.Timestamp(as_of_cutoff)
        work = signals_df[pd.to_datetime(signals_df["as_of_date"]) <= cutoff_ts]

    params: dict[str, dict[str, float]] = {}
    for region_code, grp in work.groupby("region_code", sort=True):
        sub = grp.sort_values("as_of_date")
        params[str(region_code)] = fit_damped_cycle_dynamics(
            sub["cycle_level"].to_numpy(dtype=float),
            sub["cycle_velocity"].to_numpy(dtype=float),
        )
    return params
