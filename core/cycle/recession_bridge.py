"""Strictly out-of-sample multi-horizon recession probability bridge from amplitude-weighted states.

Calibration & robustness design:
- Uses amplitude-weighted Cartesian coordinates (`cycle_level`, `cycle_velocity`,
  `cycle_level * cycle_velocity`, `amplitude`, plus optional US yield-curve/HY-spread overlay)
  instead of unweighted unit-circle `sin(theta)`/`cos(theta)` so low-amplitude near-origin
  states (e.g., `r < 0.30`) stay anchored near the base rate rather than blowing up.
- Harmonizes cross-country recession base rates: `USA` targets official NBER `USREC` (~11.4%),
  while international economies and `G20` target OECD CLI peak-to-trough downswings that
  actually breach below trend (`CLI < 99.5` or `cycle_level < -0.35`, with `+6M` embargo).
- Extends contemporaneous `recession_prob` (Now) with cumulative forward contraction
  probabilities for horizons `3M, 6M, 12M, 18M` (`rec_prob_3m`, `rec_prob_6m`,
  `rec_prob_12m`, `rec_prob_18m`) using strict `s <= t - h` causal embargo (plus `+6M`
  turning-point buffer for CLI contractions) and exact PAVA isotonic monotonicity across
  horizons (`rec_prob_3m <= rec_prob_6m <= rec_prob_12m <= rec_prob_18m`).
- Evaluates both standard OOS metrics and 1-month lagged OOS metrics (`p_{t-1}` vs `y_t`)
  across all 5 horizons (`Now, 3M, 6M, 12M, 18M`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.cycle.global_composite import GLOBAL_SYNC_CODE
from core.registry import RegionRegistry

FORWARD_HORIZONS: tuple[int, ...] = (3, 6, 12, 18)
FORWARD_PROB_COLUMNS: tuple[str, ...] = (
    "rec_prob_3m",
    "rec_prob_6m",
    "rec_prob_12m",
    "rec_prob_18m",
)
ALL_HORIZON_SPECS: tuple[tuple[int, str, str], ...] = (
    (0, "Now", "recession_prob"),
    (3, "3M", "rec_prob_3m"),
    (6, "6M", "rec_prob_6m"),
    (12, "12M", "rec_prob_12m"),
    (18, "18M", "rec_prob_18m"),
)


def detect_cli_contractions(
    cli: pd.Series,
    cycle_level: pd.Series | None = None,
    window_half: int = 5,
    min_phase_months: int = 6,
    min_drop: float = 0.6,
    cli_below_trend: float = 99.5,
    level_below_trend: float = -0.35,
) -> pd.Series:
    """Identify below-trend OECD CLI peak-to-trough contraction episodes (Bry-Boschan style).

    Requires BOTH a genuine peak-to-trough CLI downswing AND a breach below trend
    (`CLI < 99.5` or `cycle_level < -0.35`), harmonizing international contraction base rates
    into an apples-to-apples ~12–22% range comparable to US NBER `USREC`.
    When used inside walk-forward OOS training, a `+6M` embargo (`t_train + 6 <= t_eval`)
    guarantees turning-point confirmation never leaks into out-of-sample predictions.
    """
    vals = pd.to_numeric(cli, errors="coerce").ffill().bfill().to_numpy(dtype=float)
    n = len(vals)
    below_trend = vals < cli_below_trend
    if cycle_level is not None and len(cycle_level) == n:
        lvl = pd.to_numeric(cycle_level, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        below_trend = below_trend | (lvl < level_below_trend)

    if n < 24:
        return pd.Series(below_trend.astype(int), index=cli.index, dtype="Int64")

    # Locate candidate local peaks and troughs within +/- window_half months
    turns: list[tuple[int, str]] = []
    for i in range(window_half, n - window_half):
        seg = vals[i - window_half : i + window_half + 1]
        if vals[i] == np.max(seg) and vals[i] > np.min(seg):
            turns.append((i, "P"))
        elif vals[i] == np.min(seg) and vals[i] < np.max(seg):
            turns.append((i, "T"))

    # Enforce strict alternation (P -> T -> P) keeping the more extreme turning point
    filtered: list[tuple[int, str]] = []
    for idx, kind in turns:
        if not filtered:
            filtered.append((idx, kind))
            continue
        prev_idx, prev_kind = filtered[-1]
        if kind == prev_kind:
            if (kind == "P" and vals[idx] > vals[prev_idx]) or (
                kind == "T" and vals[idx] < vals[prev_idx]
            ):
                filtered[-1] = (idx, kind)
        elif idx - prev_idx >= min_phase_months:
            filtered.append((idx, kind))

    downswing = np.zeros(n, dtype=bool)
    for k in range(len(filtered) - 1):
        i1, k1 = filtered[k]
        i2, k2 = filtered[k + 1]
        if k1 == "P" and k2 == "T" and (vals[i1] - vals[i2]) >= min_drop:
            downswing[i1 + 1 : i2 + 1] = True

    flags = (downswing & below_trend).astype(int)

    # Fallback if a short/synthetic series had no full turning-point pairs
    if flags.sum() == 0:
        flags = below_trend.astype(int)

    return pd.Series(flags, index=cli.index, dtype="Int64")


def _causal_prior_prob(cycle_level: np.ndarray, cycle_velocity: np.ndarray) -> np.ndarray:
    """Smooth causal fallback probability during initial warm-up anchored near ~14% base rate."""
    logit = -1.10 * cycle_level - 0.75 * cycle_velocity - 1.85
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))


def _causal_horizon_prior_prob(
    cycle_level: np.ndarray,
    cycle_velocity: np.ndarray,
    horizon_months: int,
) -> np.ndarray:
    """Smooth monotone cumulative fallback probability for horizon `h` during initial warm-up."""
    base = _causal_prior_prob(cycle_level, cycle_velocity)
    if horizon_months <= 0:
        return base
    # Cumulative hazard scaling: monotonically non-decreasing in horizon_months
    scale = 1.0 + 0.14 * float(horizon_months)
    return np.clip(1.0 - np.power(1.0 - np.clip(base, 1e-4, 0.90), scale), 0.0, 0.95)


def build_forward_contraction_target(y_now: pd.Series, horizon_months: int) -> pd.Series:
    """Construct cumulative forward contraction target `1[any contraction in t+1..t+h]`.

    Rows whose `[t+1, t+h]` window extends past the end of the series (or contains `NA`
    without an already-observed `1`) are left as `pd.NA` so incomplete future windows are
    never falsely labeled `0`.
    """
    if horizon_months <= 0:
        return y_now.astype("Int64")

    arr = y_now.to_numpy()
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    for t in range(n):
        end = t + horizon_months + 1
        if end > n:
            continue
        window = arr[t + 1 : end]
        if pd.isna(window).any():
            known = [int(v) for v in window if not pd.isna(v)]
            if 1 in known:
                out[t] = 1.0
            continue
        out[t] = 1.0 if np.any(window.astype(int) == 1) else 0.0
    return pd.Series(out, index=y_now.index).astype("Int64")


def _isotonic_nondecreasing(values: np.ndarray) -> np.ndarray:
    """Exact L2-optimal Pool-Adjacent-Violators (PAVA) projection onto `q_0 <= q_1 <= ... <= q_k`.

    Preserves the mean predicted probability (zero upward bias compared to naive cummax)
    while strictly enforcing logical cumulative monotonicity across forward horizons.
    """
    blocks: list[list[float]] = []  # [sum_val, count]
    for v in np.asarray(values, dtype=float):
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]

    out = np.empty(len(values), dtype=float)
    pos = 0
    for total, cnt in blocks:
        n_cnt = int(cnt)
        out[pos : pos + n_cnt] = total / cnt
        pos += n_cnt
    return np.clip(out, 0.0, 1.0)


def _enforce_horizon_monotonicity(prob_matrix: np.ndarray) -> np.ndarray:
    """Apply row-wise PAVA across forward horizons `(3M, 6M, 12M, 18M)`."""
    out = np.empty_like(prob_matrix, dtype=float)
    for i in range(prob_matrix.shape[0]):
        out[i] = _isotonic_nondecreasing(prob_matrix[i])
    return out


def _fit_expanding_oos_horizon(
    X: np.ndarray,
    y_vals: np.ndarray,
    prior_probs: np.ndarray,
    embargo_months: int,
    min_train_months: int,
    refit_interval: int,
    c_reg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run strictly causal expanding-window L2 logistic regression with `s <= t - embargo`."""
    n = len(X)
    probs = prior_probs.copy()
    oos_mask = np.zeros(n, dtype=bool)
    cached_model: Pipeline | None = None
    steps_since_fit = refit_interval

    for t in range(n):
        train_end = t - embargo_months
        if train_end < min_train_months:
            continue

        y_slice = y_vals[: train_end + 1]
        valid_train = ~pd.isna(y_slice)
        if int(valid_train.sum()) < min_train_months:
            continue

        y_train = y_slice[valid_train].astype(int)
        if len(np.unique(y_train)) < 2:
            continue

        if cached_model is None or steps_since_fit >= refit_interval or t == n - 1:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=c_reg, max_iter=500)),
                ]
            )
            pipe.fit(X[: train_end + 1][valid_train], y_train)
            cached_model = pipe
            steps_since_fit = 1
        else:
            steps_since_fit += 1

        probs[t] = float(np.clip(cached_model.predict_proba(X[t : t + 1])[0, 1], 0.0, 1.0))
        oos_mask[t] = True

    return probs, oos_mask


def _build_bridge_features(sub: pd.DataFrame, region_code: str) -> np.ndarray:
    """Construct amplitude-weighted Cartesian state features (+ optional USA yield/credit overlay).

    Explicitly avoids unweighted `sin(theta)` / `cos(theta)` unit vectors so near-origin
    low-amplitude regimes cannot produce extreme probabilities.
    """
    lvl = sub["cycle_level"].to_numpy(dtype=float)
    vel = sub["cycle_velocity"].to_numpy(dtype=float)
    amp = sub["amplitude"].to_numpy(dtype=float)
    cols = [
        lvl,
        vel,
        lvl * vel,
        amp,
    ]

    if region_code == "USA":
        for opt_col in ("fred_t10y2y", "fred_bamlh0a0hym2"):
            if opt_col in sub.columns:
                raw = pd.Series(sub[opt_col].to_numpy(dtype=float))
                if raw.notna().sum() >= 36:
                    mu = raw.expanding(min_periods=12).mean()
                    sd = raw.expanding(min_periods=12).std(ddof=0).clip(lower=0.10)
                    z = ((raw - mu) / sd).fillna(0.0).clip(-4.0, 4.0)
                    cols.append(z.to_numpy(dtype=float))

    return np.column_stack(cols)


def compute_oos_and_lagged_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute standard OOS metrics, mean predicted probability, and 1-month lagged OOS metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    both = len(np.unique(y)) == 2

    res = {
        "base_rate": float(np.mean(y)),
        "mean_pred_prob": float(np.mean(p)),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "brier_score": float(brier_score_loss(y, p)),
        "lag1_roc_auc": float("nan"),
        "lag1_brier_score": float("nan"),
    }

    if len(y) >= 12:
        y_lag = y[1:]
        p_lag = p[:-1]
        both_lag = len(np.unique(y_lag)) == 2
        res["lag1_roc_auc"] = float(roc_auc_score(y_lag, p_lag)) if both_lag else float("nan")
        res["lag1_brier_score"] = float(brier_score_loss(y_lag, p_lag))

    return res


def compute_recession_probabilities(
    panel_with_global: pd.DataFrame,
    registry: RegionRegistry,
    min_train_months: int = 48,
    refit_interval: int = 3,
    c_reg: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach strictly OOS multi-horizon recession probabilities (`Now, 3M, 6M, 12M, 18M`)
    and compute per-horizon OOS calibration & durability metrics.

    Returns:
        (enriched_df, validation_metrics_df)
    """
    work = panel_with_global.copy()
    work["recession_prob"] = np.nan
    for col in FORWARD_PROB_COLUMNS:
        work[col] = np.nan
    work["recession_target"] = pd.Series([pd.NA] * len(work), dtype="Int64")
    work["is_oos_scored"] = False

    metric_rows: list[dict] = []

    for region_code, grp in work.groupby("region_code", sort=True):
        if region_code == GLOBAL_SYNC_CODE:
            continue

        sub = grp.sort_values("as_of_date").copy()
        idx_positions = sub.index.to_numpy()
        n = len(sub)

        has_nber = sub["recession_actual"].notna().sum() >= 36
        if has_nber:
            y_now_series = sub["recession_actual"].copy()
            base_embargo = 1
            target_kind = "NBER USREC"
        else:
            y_now_series = detect_cli_contractions(sub["cli"], cycle_level=sub["cycle_level"])
            # +6M embargo guarantees Bry-Boschan turning-point confirmation never leaks
            base_embargo = 6
            target_kind = "OECD CLI Below-Trend Contraction"

        X = _build_bridge_features(sub, region_code=region_code)
        lvl_arr = sub["cycle_level"].to_numpy(dtype=float)
        vel_arr = sub["cycle_velocity"].to_numpy(dtype=float)

        # 1. Contemporaneous (Now, h=0)
        y_now_vals = y_now_series.to_numpy()
        probs_now, oos_now = _fit_expanding_oos_horizon(
            X=X,
            y_vals=y_now_vals,
            prior_probs=_causal_prior_prob(lvl_arr, vel_arr),
            embargo_months=base_embargo,
            min_train_months=min_train_months,
            refit_interval=refit_interval,
            c_reg=c_reg,
        )

        # 2. Forward cumulative horizons h in (3, 6, 12, 18) with strict s <= t - h embargo
        # (plus Bry-Boschan +6M confirmation buffer for CLI-derived contraction targets)
        fwd_raw = np.empty((n, len(FORWARD_HORIZONS)), dtype=float)
        fwd_targets: dict[int, np.ndarray] = {}
        fwd_oos_masks: dict[int, np.ndarray] = {}
        for j, h in enumerate(FORWARD_HORIZONS):
            y_h_series = build_forward_contraction_target(y_now_series, horizon_months=h)
            y_h_vals = y_h_series.to_numpy()
            embargo_h = h if has_nber else (h + base_embargo)
            probs_h, oos_h = _fit_expanding_oos_horizon(
                X=X,
                y_vals=y_h_vals,
                prior_probs=_causal_horizon_prior_prob(lvl_arr, vel_arr, horizon_months=h),
                embargo_months=embargo_h,
                min_train_months=min_train_months,
                refit_interval=refit_interval,
                c_reg=c_reg,
            )
            fwd_raw[:, j] = probs_h
            fwd_targets[h] = y_h_vals
            fwd_oos_masks[h] = oos_h

        # Enforce strict cumulative monotonicity: rec_prob_3m <= rec_prob_6m <= rec_prob_12m <= rec_prob_18m
        fwd_mono = _enforce_horizon_monotonicity(fwd_raw)

        work.loc[idx_positions, "recession_prob"] = probs_now
        for j, col in enumerate(FORWARD_PROB_COLUMNS):
            work.loc[idx_positions, col] = fwd_mono[:, j]
        work.loc[idx_positions, "recession_target"] = y_now_vals
        work.loc[idx_positions, "is_oos_scored"] = oos_now

        # 3. Record per-horizon OOS evaluation metrics (after monotonicity adjustment)
        horizon_arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            0: (y_now_vals, probs_now, oos_now),
        }
        for j, h in enumerate(FORWARD_HORIZONS):
            horizon_arrays[h] = (fwd_targets[h], fwd_mono[:, j], fwd_oos_masks[h])

        for h, h_label, _ in ALL_HORIZON_SPECS:
            y_h_vals, p_h_vals, oos_h_mask = horizon_arrays[h]
            eval_mask = oos_h_mask & (~pd.isna(y_h_vals))
            if int(eval_mask.sum()) >= 24:
                y_eval = y_h_vals[eval_mask].astype(int)
                p_eval = p_h_vals[eval_mask]
                stats = compute_oos_and_lagged_metrics(y_eval, p_eval)
                metric_rows.append(
                    {
                        "region_code": region_code,
                        "region_name": str(sub["region_name"].iloc[0]),
                        "horizon_months": int(h),
                        "horizon_label": h_label,
                        "target_kind": target_kind,
                        "eval_start": pd.Timestamp(sub["as_of_date"].iloc[np.where(eval_mask)[0][0]]),
                        "eval_end": pd.Timestamp(sub["as_of_date"].iloc[np.where(eval_mask)[0][-1]]),
                        "n_oos": int(eval_mask.sum()),
                        "n_recessions": int(y_eval.sum()),
                        **stats,
                    }
                )

    # Compute GDP-weighted probabilities for GLOBAL_SYNC across all 5 horizons
    non_agg_weights = {r.region_code: float(r.gdp_weight) for r in registry.non_aggregate_regions}
    constituents = work[work["region_code"].isin(non_agg_weights.keys())].copy()
    constituents["_w"] = constituents["region_code"].map(non_agg_weights).astype(float)
    w_sums = constituents.groupby("as_of_date")["_w"].transform("sum")
    constituents["_wnorm"] = constituents["_w"] / w_sums

    glob_mask = work["region_code"] == GLOBAL_SYNC_CODE
    for _, _, prob_col in ALL_HORIZON_SPECS:
        constituents["_wp"] = constituents["_wnorm"] * constituents[prob_col]
        glob_prob_map = constituents.groupby("as_of_date")["_wp"].sum().clip(0.0, 1.0)
        work.loc[glob_mask, prob_col] = (
            work.loc[glob_mask, "as_of_date"].map(glob_prob_map).fillna(0.0).to_numpy(dtype=float)
        )
        work[prob_col] = work[prob_col].clip(0.0, 1.0).astype("float64")

    # Guard against floating-point rounding violations on GLOBAL_SYNC forward horizons
    if bool(glob_mask.any()):
        glob_fwd = work.loc[glob_mask, list(FORWARD_PROB_COLUMNS)].to_numpy(dtype=float)
        work.loc[glob_mask, list(FORWARD_PROB_COLUMNS)] = _enforce_horizon_monotonicity(glob_fwd)

    work["recession_target"] = work["recession_target"].astype("Int64")

    metrics_df = (
        pd.DataFrame(metric_rows)
        .sort_values(["region_code", "horizon_months"])
        .reset_index(drop=True)
        if metric_rows
        else pd.DataFrame()
    )
    return work, metrics_df
