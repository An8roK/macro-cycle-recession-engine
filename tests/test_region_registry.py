"""Declarative region registry & zero-code extensibility tests (offline deterministic fixtures)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from core.cycle.global_composite import GLOBAL_SYNC_CODE
from core.pipeline import run_v2_pipeline
from core.publish.bq_publisher import CONTRACT_COLUMNS
from core.registry import load_regions_registry


def _write_offline_oecd_fixtures(fixtures_dir: Path, codes: list[str], periods: int = 96) -> None:
    """Create deterministic offline OECD CLI & CPI CSV fixtures (including quarterly AUS CPI)."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2015-01-01", periods=periods, freq="MS")
    t = np.arange(periods, dtype=float)

    cli_rows = []
    cpi_rows = []
    for idx, code in enumerate(codes):
        phase_shift = idx * 0.7
        cli_vals = 100.0 + 1.4 * np.sin(2.0 * np.pi * t / 42.0 + phase_shift)
        cpi_vals = 2.5 + 1.1 * np.cos(2.0 * np.pi * t / 42.0 + phase_shift)
        for m_idx, (dt, cv, pv) in enumerate(zip(dates, cli_vals, cpi_vals)):
            cli_rows.append({"REF_AREA": code, "TIME_PERIOD": dt.strftime("%Y-%m"), "OBS_VALUE": cv})
            # Simulate quarterly-only CPI reporting for AUS (every 3rd month)
            if code == "AUS" and m_idx % 3 != 2:
                continue
            cpi_rows.append({"REF_AREA": code, "TIME_PERIOD": dt.strftime("%Y-%m"), "OBS_VALUE": pv})

    pd.DataFrame(cli_rows).to_csv(fixtures_dir / "oecd_cli.csv", index=False)
    pd.DataFrame(cpi_rows).to_csv(fixtures_dir / "oecd_cpi.csv", index=False)


def test_default_regions_yaml_loads_cleanly() -> None:
    """Verify production config/regions.yaml validates and includes all core regions."""
    reg = load_regions_registry()
    codes = set(reg.by_code.keys())
    expected = {"USA", "DEU", "FRA", "GBR", "JPN", "CHN", "IND", "CAN", "BRA", "KOR", "G20", "G4E"}
    assert expected.issubset(codes)
    weights = reg.normalized_gdp_weights()
    assert np.isclose(sum(weights.values()), 1.0, atol=1e-12)
    assert "G20" not in weights and "G4E" not in weights


def test_adding_new_country_in_yaml_requires_zero_python_edits(tmp_path: Path) -> None:
    """Dynamically adding AUS (quarterly CPI) and MEX in YAML flows cleanly into contract rows."""
    yaml_data = {
        "model_version": "v2.0.0-test",
        "history_start_date": "2015-01-01",
        "regions": [
            {
                "region_code": "USA",
                "region_name": "United States",
                "oecd_cli_code": "USA",
                "oecd_cpi_code": "USA",
                "is_aggregate": False,
                "gdp_weight": 0.50,
                "benchmark_etf": "VTI",
            },
            {
                "region_code": "MEX",
                "region_name": "Mexico",
                "oecd_cli_code": "MEX",
                "oecd_cpi_code": "MEX",
                "is_aggregate": False,
                "gdp_weight": 0.25,
                "benchmark_etf": "EWW",
            },
            {
                "region_code": "AUS",
                "region_name": "Australia",
                "oecd_cli_code": "AUS",
                "oecd_cpi_code": "AUS",
                "is_aggregate": False,
                "gdp_weight": 0.25,
                "benchmark_etf": "EWA",
            },
            {
                "region_code": "G20",
                "region_name": "G20 Global Aggregate",
                "oecd_cli_code": "G20",
                "oecd_cpi_code": "G20",
                "is_aggregate": True,
                "gdp_weight": 0.0,
                "benchmark_etf": "ACWI",
            },
        ],
    }
    yaml_path = tmp_path / "regions.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_data), encoding="utf-8")

    fixtures_dir = tmp_path / "fixtures"
    _write_offline_oecd_fixtures(fixtures_dir, ["USA", "MEX", "AUS", "G20"], periods=96)

    artifacts = run_v2_pipeline(
        registry_path=yaml_path,
        cache_dir=None,
        offline_fixtures_dir=fixtures_dir,
        blend_us_cfnai=False,
    )
    df = artifacts.contract_df
    assert tuple(df.columns) == CONTRACT_COLUMNS
    assert set(df["region_code"].unique()) == {"USA", "MEX", "AUS", "G20", GLOBAL_SYNC_CODE}
    # Confirm quarterly AUS CPI was causally forward-filled with zero NaNs
    aus_rows = df[df["region_code"] == "AUS"]
    assert len(aus_rows) == 96
    assert aus_rows["inflation_z"].notna().all()
    assert (aus_rows["benchmark_etf"] == "EWA").all()
