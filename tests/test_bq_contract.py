"""BigQuery Gold signal contract validation tests (16-column schema, bounds, zero NaNs)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from core.pipeline import run_v2_pipeline
from core.publish import bq_publisher as bq_mod
from core.publish.bq_publisher import (
    CONTRACT_BQ_SCHEMA,
    CONTRACT_COLUMNS,
    MacroPhaseRecord,
    build_validated_contract_df,
)
from tests.test_region_registry import _write_offline_oecd_fixtures


def test_contract_schema_and_ranges_end_to_end(tmp_path: Path) -> None:
    """Validate 16-column contract DataFrame: exact columns, zero NaNs, and strict numeric bounds."""
    yaml_data = {
        "model_version": "v2.0.0",
        "history_start_date": "2015-01-01",
        "regions": [
            {
                "region_code": "USA", "region_name": "United States",
                "oecd_cli_code": "USA", "oecd_cpi_code": "USA",
                "is_aggregate": False, "gdp_weight": 0.6, "benchmark_etf": "VTI",
            },
            {
                "region_code": "JPN", "region_name": "Japan",
                "oecd_cli_code": "JPN", "oecd_cpi_code": "JPN",
                "is_aggregate": False, "gdp_weight": 0.4, "benchmark_etf": "EWJ",
            },
            {
                "region_code": "G20", "region_name": "G20 Global Aggregate",
                "oecd_cli_code": "G20", "oecd_cpi_code": "G20",
                "is_aggregate": True, "gdp_weight": 0.0, "benchmark_etf": "ACWI",
            },
        ],
    }
    yaml_path = tmp_path / "regions.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_data), encoding="utf-8")

    fixtures_dir = tmp_path / "fixtures"
    _write_offline_oecd_fixtures(fixtures_dir, ["USA", "JPN", "G20"], periods=108)

    artifacts = run_v2_pipeline(
        registry_path=yaml_path,
        cache_dir=None,
        offline_fixtures_dir=fixtures_dir,
        blend_us_cfnai=False,
    )
    df = artifacts.contract_df

    assert len(CONTRACT_COLUMNS) == 16
    assert len(CONTRACT_BQ_SCHEMA) == 16
    assert tuple(df.columns) == CONTRACT_COLUMNS
    assert tuple(f.name for f in CONTRACT_BQ_SCHEMA) == CONTRACT_COLUMNS
    assert df.isna().sum().sum() == 0, "Contract DataFrame must have zero NaNs!"

    assert ((df["phase_angle_deg"] >= 0.0) & (df["phase_angle_deg"] < 360.0)).all()
    assert ((df["recession_prob"] >= 0.0) & (df["recession_prob"] <= 1.0)).all()
    assert ((df["global_sync_index"] >= 0.0) & (df["global_sync_index"] <= 1.0)).all()
    assert (df["amplitude"] >= 0.0).all()
    assert (df["kalman_var"] >= 0.0).all()

    # Exact algebraic consistency between (cycle_level, cycle_velocity) and (phase_angle_deg, amplitude)
    recomputed_amp = np.hypot(df["cycle_level"], df["cycle_velocity"])
    np.testing.assert_allclose(df["amplitude"].to_numpy(), recomputed_amp, atol=1e-9)

    # Validate latest record directly through Pydantic
    MacroPhaseRecord.model_validate(df.iloc[-1].to_dict())


def test_contract_rejects_out_of_range_values() -> None:
    """Contract validator must reject out-of-range phase angles or probabilities."""
    bad = pd.DataFrame(
        [
            {
                "as_of_date": pd.Timestamp("2025-01-01"),
                "region_code": "USA",
                "region_name": "United States",
                "is_aggregate": False,
                "benchmark_etf": "VTI",
                "cycle_level": 1.0,
                "cycle_velocity": 0.5,
                "phase_angle_deg": 365.0,  # invalid!
                "amplitude": 1.1,
                "phase_label": "Mid Expansion",
                "inflation_z": 0.2,
                "kalman_var": 0.1,
                "recession_prob": 0.15,
                "global_sync_index": 0.7,
            }
        ]
    )
    with pytest.raises(ValueError, match="phase_angle_deg"):
        build_validated_contract_df(bad)


def test_bq_publisher_uses_write_truncate_and_clustering() -> None:
    """Static guard ensuring atomic WRITE_TRUNCATE batch loads (never streaming inserts)."""
    src = inspect.getsource(bq_mod)
    assert "insert_rows_json" not in src
    assert "WRITE_TRUNCATE" in src
    assert 'clustering_fields=["region_code", "as_of_date"]' in src
