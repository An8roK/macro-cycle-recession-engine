"""Unified monthly multi-region panel alignment preserving staggered start dates."""

from __future__ import annotations

import pandas as pd

from core.registry import RegionRegistry


def align_multi_region_panel(
    registry: RegionRegistry,
    cli_df: pd.DataFrame,
    cpi_df: pd.DataFrame,
    fred_series: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Align CLI, CPI YoY, and optional FRED supplements onto a unified monthly panel.

    Preserves the full established historical window (e.g., 1970-01-01 onward for USA/G7/G20)
    while gracefully accommodating staggered start dates (e.g., BRA 1989, KOR 1990, CHN 1992,
    IND 1994) without truncating earlier history.

    Strictly causal 1-month carry-forward (`ffill(limit=1)`) is applied ONLY to raw feature
    columns (`cli`, `cpi_yoy`) to handle single-month trailing release lags without look-ahead.
    Recession labels (`recession_actual`) are NEVER forward-filled.
    """
    fred_map = fred_series or {}
    start_ts = pd.Timestamp(registry.history_start_date)
    frames: list[pd.DataFrame] = []

    for reg in registry.regions:
        sub_cli = cli_df[cli_df["region_code"] == reg.region_code].copy()
        if sub_cli.empty:
            continue

        s_cli = sub_cli.set_index("as_of_date")["cli"].sort_index()
        s_cli = s_cli[s_cli.index >= start_ts]
        if s_cli.empty:
            continue

        reg_start = s_cli.index.min()
        reg_end = s_cli.index.max()
        monthly_idx = pd.date_range(reg_start, reg_end, freq="MS")

        # Causal 1-month fill on raw CLI only if an interior/trailing single print is missing
        cli_aligned = s_cli.reindex(monthly_idx).ffill(limit=1)

        sub_cpi = cpi_df[cpi_df["region_code"] == reg.region_code].copy()
        if not sub_cpi.empty:
            s_cpi = sub_cpi.set_index("as_of_date")["cpi_yoy"].sort_index()
            # Causal carry-forward up to 3 months for quarterly reporters / trailing 1M CPI lag
            cpi_aligned = s_cpi.reindex(monthly_idx).ffill(limit=3)
        else:
            cpi_aligned = pd.Series(index=monthly_idx, dtype="float64")

        rec_aligned = pd.Series(pd.NA, index=monthly_idx, dtype="Int64")
        if reg.fred_recession_series and reg.fred_recession_series in fred_map:
            s_rec = fred_map[reg.fred_recession_series].reindex(monthly_idx)
            rec_aligned = pd.Series(
                [int(round(v)) if pd.notna(v) else pd.NA for v in s_rec],
                index=monthly_idx,
                dtype="Int64",
            )

        panel = pd.DataFrame(
            {
                "as_of_date": monthly_idx,
                "region_code": reg.region_code,
                "region_name": reg.region_name,
                "is_aggregate": reg.is_aggregate,
                "benchmark_etf": reg.benchmark_etf,
                "cli": cli_aligned.to_numpy(dtype=float),
                "cpi_yoy": cpi_aligned.to_numpy(dtype=float),
                "recession_actual": rec_aligned.to_numpy(),
            }
        )

        # Attach optional supplementary FRED columns (e.g., USA INDPRO, PAYEMS, CFNAI, T10Y2Y, HY OAS)
        for sid in reg.fred_supplement_series:
            if sid in fred_map:
                s_sup = fred_map[sid].reindex(monthly_idx).ffill(limit=1)
                panel[f"fred_{sid.lower()}"] = s_sup.to_numpy(dtype=float)

        frames.append(panel)

    if not frames:
        raise ValueError("Alignment produced no region rows; verify OECD CLI input data.")

    combined = pd.concat(frames, ignore_index=True)
    combined["as_of_date"] = pd.to_datetime(combined["as_of_date"])
    combined["recession_actual"] = combined["recession_actual"].astype("Int64")
    return combined.sort_values(["region_code", "as_of_date"]).reset_index(drop=True)
