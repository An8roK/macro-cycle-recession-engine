"""Batched zero-key OECD SDMX REST CSV loader with BIS CPI fallback and disk caching.

Zero Streamlit imports. Respects OECD's 60 req/hr limit by issuing ONE batched CLI
request and ONE batched CPI YoY request for all configured `regions.yaml` codes.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core.registry import RegionRegistry

logger = logging.getLogger(__name__)
logging.getLogger("urllib3").setLevel(logging.ERROR)

OECD_CLI_URL_TPL = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI/"
    "{joined_codes}.M.LI...AA...H"
    "?startPeriod={start_period}&dimensionAtObservation=AllDimensions&format=csvfile"
)
OECD_CPI_URL_TPL = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
    "{joined_codes}.M.N.CPI.PA._T.N.GY"
    "?startPeriod={start_period}&dimensionAtObservation=AllDimensions&format=csvfile"
)
BIS_CPI_URL_TPL = "https://stats.bis.org/api/v1/data/WS_LONG_CPI/M.{joined_areas}.628?format=csv"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "macro_v2"
DEFAULT_CACHE_TTL_SECONDS = 6 * 3600


def _build_session(total_retries: int = 3, backoff_factor: float = 0.8) -> requests.Session:
    retry = Retry(
        total=total_retries,
        connect=total_retries,
        read=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.headers.update({"User-Agent": "macro-cycle-engine/2.0"})
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _normalize_period_to_month_start(period: str) -> pd.Timestamp | None:
    """Normalize YYYY-MM, YYYY-MM-DD, or YYYY-Q# period strings to month-start YYYY-MM-01."""
    p = str(period).strip()
    if not p:
        return None
    try:
        if "Q" in p and len(p) in (6, 7):
            # Map quarterly release (e.g. 2025-Q3) to quarter-end month start (2025-09-01)
            q_end = pd.Period(p.replace("-", ""), freq="Q").to_timestamp(how="end")
            return pd.Timestamp(year=q_end.year, month=q_end.month, day=1)
        if len(p) == 7 and p[4] == "-":
            return pd.Timestamp(f"{p}-01")
        ts = pd.to_datetime(p)
        return pd.Timestamp(year=ts.year, month=ts.month, day=1)
    except Exception:
        return None


def _read_cached_text(cache_path: Path, ttl_seconds: int) -> str | None:
    if not cache_path.exists():
        return None
    age = time.time() - cache_path.stat().st_mtime
    if age <= ttl_seconds:
        return cache_path.read_text(encoding="utf-8")
    return None


def _write_cached_text(cache_path: Path, text: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")


def _fetch_csv_text(
    url: str,
    cache_key: str,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    session: requests.Session | None = None,
    timeout: int = 45,
) -> str:
    """Fetch CSV text with optional local disk cache to respect OECD rate limits."""
    cache_path: Path | None = None
    if cache_dir is not None:
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
        cache_path = cache_dir / f"{digest}.csv"
        cached = _read_cached_text(cache_path, ttl_seconds=ttl_seconds)
        if cached is not None:
            logger.info("Loaded cached CSV (%s)", cache_path.name)
            return cached

    own_session = session is None
    http = session or _build_session()
    try:
        resp = http.get(url, timeout=timeout)
        resp.raise_for_status()
        text = resp.text
    finally:
        if own_session:
            http.close()

    if cache_path is not None:
        _write_cached_text(cache_path, text)
    return text


def parse_oecd_sdmx_csv(csv_text: str, value_col_name: str = "value") -> pd.DataFrame:
    """Parse OECD SDMX CSV text into tidy [oecd_code, as_of_date, <value_col_name>]."""
    df = pd.read_csv(io.StringIO(csv_text), low_memory=False)
    area_col = "REF_AREA" if "REF_AREA" in df.columns else df.columns[0]
    time_col = "TIME_PERIOD" if "TIME_PERIOD" in df.columns else "Time"
    obs_col = "OBS_VALUE" if "OBS_VALUE" in df.columns else "Value"

    out = df[[area_col, time_col, obs_col]].copy()
    out.columns = ["oecd_code", "raw_period", value_col_name]
    out["oecd_code"] = out["oecd_code"].astype(str).str.strip().str.upper()
    out["as_of_date"] = out["raw_period"].map(_normalize_period_to_month_start)
    out[value_col_name] = pd.to_numeric(out[value_col_name], errors="coerce")
    out = out.dropna(subset=["as_of_date", value_col_name])
    out = (
        out[["oecd_code", "as_of_date", value_col_name]]
        .sort_values(["oecd_code", "as_of_date"])
        .drop_duplicates(subset=["oecd_code", "as_of_date"], keep="last")
        .reset_index(drop=True)
    )
    return out


def fetch_oecd_cli_batch(
    oecd_codes: Iterable[str],
    start_period: str = "1970-01",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    offline_csv_path: Path | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch Amplitude-Adjusted OECD CLI for all codes in ONE batched SDMX request."""
    codes = sorted({c.strip().upper() for c in oecd_codes if c})
    if not codes:
        raise ValueError("No OECD CLI codes provided.")

    if offline_csv_path is not None:
        text = Path(offline_csv_path).read_text(encoding="utf-8")
    else:
        joined = "+".join(codes)
        url = OECD_CLI_URL_TPL.format(joined_codes=joined, start_period=start_period)
        logger.info("Fetching batched OECD CLI (%d codes)...", len(codes))
        text = _fetch_csv_text(
            url=url,
            cache_key=f"oecd_cli:{joined}:{start_period}",
            cache_dir=cache_dir,
            ttl_seconds=ttl_seconds,
            session=session,
        )

    parsed = parse_oecd_sdmx_csv(text, value_col_name="cli")
    return parsed[parsed["oecd_code"].isin(codes)].reset_index(drop=True)


def fetch_oecd_cpi_batch(
    oecd_codes: Iterable[str],
    start_period: str = "1970-01",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    offline_csv_path: Path | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch OECD monthly CPI YoY inflation for all codes in ONE batched SDMX request.

    Handles quarterly-only CPI reporters (e.g., AUS) via strictly causal `ffill(limit=3)`
    on a monthly grid so quarterly inflation prints persist cleanly until the next quarter.
    """
    codes = sorted({c.strip().upper() for c in oecd_codes if c})
    if not codes:
        raise ValueError("No OECD CPI codes provided.")

    if offline_csv_path is not None:
        text = Path(offline_csv_path).read_text(encoding="utf-8")
    else:
        joined = "+".join(codes)
        url = OECD_CPI_URL_TPL.format(joined_codes=joined, start_period=start_period)
        logger.info("Fetching batched OECD CPI YoY (%d codes)...", len(codes))
        text = _fetch_csv_text(
            url=url,
            cache_key=f"oecd_cpi:{joined}:{start_period}",
            cache_dir=cache_dir,
            ttl_seconds=ttl_seconds,
            session=session,
        )

    parsed = parse_oecd_sdmx_csv(text, value_col_name="cpi_yoy")
    parsed = parsed[parsed["oecd_code"].isin(codes)]

    # Expand quarterly-only CPI reporters (e.g. AUS) causally to monthly via ffill(limit=3)
    expanded: list[pd.DataFrame] = []
    for code, grp in parsed.groupby("oecd_code", sort=True):
        s = grp.set_index("as_of_date")["cpi_yoy"].sort_index()
        full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        s_monthly = s.reindex(full_idx).ffill(limit=3).dropna()
        expanded.append(
            pd.DataFrame(
                {
                    "oecd_code": code,
                    "as_of_date": s_monthly.index,
                    "cpi_yoy": s_monthly.to_numpy(dtype=float),
                }
            )
        )
    if not expanded:
        return pd.DataFrame(columns=["oecd_code", "as_of_date", "cpi_yoy"])
    return pd.concat(expanded, ignore_index=True)


def _fetch_bis_cpi_yoy_supplement(
    bis_codes: Iterable[str],
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Zero-key BIS SDMX WS_LONG_CPI fallback for countries whose OECD CPI feed lags."""
    areas = sorted({c.strip().upper() for c in bis_codes if c})
    if not areas:
        return pd.DataFrame(columns=["bis_code", "as_of_date", "cpi_yoy"])

    joined = "+".join(areas)
    url = BIS_CPI_URL_TPL.format(joined_areas=joined)
    try:
        logger.info("Fetching BIS WS_LONG_CPI supplement (%d areas)...", len(areas))
        text = _fetch_csv_text(
            url=url,
            cache_key=f"bis_cpi:{joined}",
            cache_dir=cache_dir,
            ttl_seconds=ttl_seconds,
            session=session,
            timeout=35,
        )
        df = pd.read_csv(io.StringIO(text), low_memory=False)
    except Exception as exc:
        logger.warning("BIS CPI supplement unavailable (%s); continuing with OECD CPI only.", exc)
        return pd.DataFrame(columns=["bis_code", "as_of_date", "cpi_yoy"])

    area_col = next((c for c in ("REF_AREA", "Reference area") if c in df.columns), None)
    time_col = next((c for c in ("TIME_PERIOD", "Time Period", "PERIOD") if c in df.columns), None)
    val_col = next((c for c in ("OBS_VALUE", "Observation Value", "VALUE") if c in df.columns), None)
    if not (area_col and time_col and val_col):
        return pd.DataFrame(columns=["bis_code", "as_of_date", "cpi_yoy"])

    df["_area"] = df[area_col].astype(str).str.split(":").str[0].str.strip().str.upper()
    frames: list[pd.DataFrame] = []
    for area in areas:
        sub = df[df["_area"] == area].copy()
        if sub.empty:
            continue
        sub["as_of_date"] = sub[time_col].map(_normalize_period_to_month_start)
        sub["val"] = pd.to_numeric(sub[val_col], errors="coerce")
        sub = sub.dropna(subset=["as_of_date", "val"]).sort_values("as_of_date")
        sub = sub.drop_duplicates(subset=["as_of_date"], keep="last")
        s = sub.set_index("as_of_date")["val"]
        full_idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        s = s.reindex(full_idx).ffill(limit=1)
        yoy = ((s / s.shift(12)) - 1.0) * 100.0
        yoy = yoy.dropna()
        frames.append(
            pd.DataFrame(
                {
                    "bis_code": area,
                    "as_of_date": yoy.index,
                    "cpi_yoy": yoy.to_numpy(dtype=float),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["bis_code", "as_of_date", "cpi_yoy"])
    return pd.concat(frames, ignore_index=True)


def load_oecd_macro_bundle(
    registry: RegionRegistry,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    offline_fixtures_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load region-mapped CLI and CPI YoY DataFrames for all entries in RegionRegistry.

    Returns:
        (cli_df, cpi_df) with columns:
          - cli_df: [region_code, as_of_date, cli]
          - cpi_df: [region_code, as_of_date, cpi_yoy]
    """
    start_period = registry.history_start_date[:7]
    cli_codes = [r.oecd_cli_code for r in registry.regions]
    cpi_codes = [r.oecd_cpi_code for r in registry.regions]

    cli_fixture = offline_fixtures_dir / "oecd_cli.csv" if offline_fixtures_dir else None
    cpi_fixture = offline_fixtures_dir / "oecd_cpi.csv" if offline_fixtures_dir else None

    with _build_session() as session:
        raw_cli = fetch_oecd_cli_batch(
            cli_codes,
            start_period=start_period,
            cache_dir=cache_dir,
            ttl_seconds=ttl_seconds,
            offline_csv_path=cli_fixture,
            session=session,
        )
        raw_cpi = fetch_oecd_cpi_batch(
            cpi_codes,
            start_period=start_period,
            cache_dir=cache_dir,
            ttl_seconds=ttl_seconds,
            offline_csv_path=cpi_fixture,
            session=session,
        )

        # Map OECD area codes back to declarative region_codes
        cli_frames: list[pd.DataFrame] = []
        cpi_frames: list[pd.DataFrame] = []
        stale_bis_codes: dict[str, str] = {}

        for reg in registry.regions:
            sub_cli = raw_cli[raw_cli["oecd_code"] == reg.oecd_cli_code].copy()
            if not sub_cli.empty:
                sub_cli["region_code"] = reg.region_code
                cli_frames.append(sub_cli[["region_code", "as_of_date", "cli"]])
                cli_max = sub_cli["as_of_date"].max()
            else:
                cli_max = None

            sub_cpi = raw_cpi[raw_cpi["oecd_code"] == reg.oecd_cpi_code].copy()
            if not sub_cpi.empty:
                sub_cpi["region_code"] = reg.region_code
                cpi_frames.append(sub_cpi[["region_code", "as_of_date", "cpi_yoy"]])
                cpi_max = sub_cpi["as_of_date"].max()
            else:
                cpi_max = None

            # Identify countries whose OECD CPI feed lags CLI by >3 months (e.g., JPN 2021, FRA/EA20 2025)
            if (
                offline_fixtures_dir is None
                and reg.bis_cpi_code
                and cli_max is not None
                and (cpi_max is None or (cli_max - cpi_max).days > 95)
            ):
                stale_bis_codes[reg.region_code] = reg.bis_cpi_code

        # Backfill only the missing/stale tail months from BIS SDMX WS_LONG_CPI (zero API key)
        if stale_bis_codes:
            bis_df = _fetch_bis_cpi_yoy_supplement(
                stale_bis_codes.values(),
                cache_dir=cache_dir,
                ttl_seconds=ttl_seconds,
                session=session,
            )
            if not bis_df.empty:
                existing_cpi = (
                    pd.concat(cpi_frames, ignore_index=True)
                    if cpi_frames
                    else pd.DataFrame(columns=["region_code", "as_of_date", "cpi_yoy"])
                )
                for reg_code, bis_code in stale_bis_codes.items():
                    bis_sub = bis_df[bis_df["bis_code"] == bis_code].copy()
                    if bis_sub.empty:
                        continue
                    cur = existing_cpi[existing_cpi["region_code"] == reg_code]
                    if not cur.empty:
                        cur_max = cur["as_of_date"].max()
                        bis_sub = bis_sub[bis_sub["as_of_date"] > cur_max]
                    if not bis_sub.empty:
                        bis_sub["region_code"] = reg_code
                        cpi_frames.append(bis_sub[["region_code", "as_of_date", "cpi_yoy"]])

    cli_df = (
        pd.concat(cli_frames, ignore_index=True)
        .sort_values(["region_code", "as_of_date"])
        .drop_duplicates(subset=["region_code", "as_of_date"], keep="last")
        .reset_index(drop=True)
        if cli_frames
        else pd.DataFrame(columns=["region_code", "as_of_date", "cli"])
    )
    cpi_df = (
        pd.concat(cpi_frames, ignore_index=True)
        .sort_values(["region_code", "as_of_date"])
        .drop_duplicates(subset=["region_code", "as_of_date"], keep="last")
        .reset_index(drop=True)
        if cpi_frames
        else pd.DataFrame(columns=["region_code", "as_of_date", "cpi_yoy"])
    )
    return cli_df, cpi_df
