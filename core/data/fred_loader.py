"""Zero-key FRED CSV loader with disk cache and optional FRED REST API fallback.

Zero Streamlit imports. Uses `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>`
as the primary zero-key transport, falling back cleanly to the FRED JSON API only if
`fredgraph.csv` times out and `FRED_API_KEY` is available in `.env` / environment.
"""

from __future__ import annotations

import io
import logging
import os
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core.data.oecd_loader import DEFAULT_CACHE_DIR, DEFAULT_CACHE_TTL_SECONDS

logger = logging.getLogger(__name__)
logging.getLogger("urllib3").setLevel(logging.ERROR)

FRED_CSV_URL_TPL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"


def _build_session() -> requests.Session:
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "Mozilla/5.0 (compatible; macro-cycle-engine/2.0)"}
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _parse_fred_csv(csv_text: str, series_id: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(csv_text))
    if df.shape[1] < 2:
        raise ValueError(f"Unexpected FRED CSV format for {series_id}")
    date_col, val_col = df.columns[0], df.columns[1]
    dates = pd.to_datetime(df[date_col], errors="coerce")
    vals = pd.to_numeric(df[val_col], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=float), index=dates, name=series_id).dropna()
    s = s.sort_index()
    # Normalize to month-start YYYY-MM-01 via month-end last value (pandas 3.x safe)
    s_m = s.resample("MS").last().dropna()
    s_m.index.name = "as_of_date"
    return s_m


def _fetch_fred_via_rest_fallback(
    series_id: str,
    start_date: str,
    session: requests.Session,
    timeout: int = 20,
) -> pd.Series:
    load_dotenv()
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(f"fredgraph.csv failed for {series_id} and FRED_API_KEY is unset.")

    resp = session.get(
        FRED_API_URL,
        params={
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start_date,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    obs = resp.json().get("observations", [])
    rows = []
    for o in obs:
        v = o.get("value")
        if v not in (None, "."):
            try:
                rows.append((pd.Timestamp(o["date"]), float(v)))
            except ValueError:
                pass
    if not rows:
        raise RuntimeError(f"No valid observations returned by FRED API for {series_id}.")
    s = pd.Series(dict(rows), name=series_id).sort_index()
    s_m = s.resample("MS").last().dropna()
    s_m.index.name = "as_of_date"
    return s_m


def fetch_fred_monthly_series(
    series_id: str,
    start_date: str = "1970-01-01",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    offline_csv_path: Path | None = None,
    session: requests.Session | None = None,
    timeout: int = 6,
    prefer_rest_fallback: bool = False,
) -> tuple[pd.Series, bool]:
    """Fetch a single FRED series normalized to month-start (`MS`, `YYYY-MM-01`).

    Returns `(series, used_rest_fallback)` so batch callers can trip a circuit-breaker
    if `fredgraph.csv` is timing out and `FRED_API_KEY` is configured.
    """
    sid = series_id.strip().upper()
    if offline_csv_path is not None and Path(offline_csv_path).exists():
        text = Path(offline_csv_path).read_text(encoding="utf-8")
        s = _parse_fred_csv(text, sid)
        return s[s.index >= pd.Timestamp(start_date)], False

    cache_path = cache_dir / f"fred_{sid}.csv" if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        if time.time() - cache_path.stat().st_mtime <= ttl_seconds:
            s = _parse_fred_csv(cache_path.read_text(encoding="utf-8"), sid)
            return s[s.index >= pd.Timestamp(start_date)], False

    own_session = session is None
    http = session or _build_session()
    used_fallback = False
    try:
        if prefer_rest_fallback:
            s = _fetch_fred_via_rest_fallback(sid, start_date=start_date, session=http)
            used_fallback = True
        else:
            url = FRED_CSV_URL_TPL.format(series_id=sid)
            try:
                resp = http.get(url, timeout=timeout)
                resp.raise_for_status()
                s = _parse_fred_csv(resp.text, sid)
            except Exception as exc:
                logger.info("fredgraph.csv fallback for %s (%s); using FRED API.", sid, type(exc).__name__)
                s = _fetch_fred_via_rest_fallback(sid, start_date=start_date, session=http)
                used_fallback = True
    finally:
        if own_session:
            http.close()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out_df = s.reset_index()
        out_df.columns = ["observation_date", sid]
        out_df.to_csv(cache_path, index=False)

    return s[s.index >= pd.Timestamp(start_date)], used_fallback


def load_fred_bundle(
    series_ids: Iterable[str],
    start_date: str = "1970-01-01",
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    offline_fixtures_dir: Path | None = None,
) -> dict[str, pd.Series]:
    """Fetch a dict of `{series_id: monthly_Series}` cleanly with failure isolation."""
    unique_ids = sorted({s.strip().upper() for s in series_ids if s})
    out: dict[str, pd.Series] = {}
    csv_tripped = False
    with _build_session() as session:
        for sid in unique_ids:
            fixture = (
                offline_fixtures_dir / f"fred_{sid}.csv" if offline_fixtures_dir is not None else None
            )
            try:
                series, used_fb = fetch_fred_monthly_series(
                    sid,
                    start_date=start_date,
                    cache_dir=cache_dir,
                    ttl_seconds=ttl_seconds,
                    offline_csv_path=fixture,
                    session=session,
                    prefer_rest_fallback=csv_tripped,
                )
                if used_fb:
                    csv_tripped = True
                out[sid] = series
            except Exception as exc:
                logger.warning("Skipping unavailable FRED series %s: %s", sid, exc)
    return out
