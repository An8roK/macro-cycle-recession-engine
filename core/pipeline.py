"""End-to-end orchestrator for the v2.1 Global Business Cycle, Multi-Horizon Risk & Forecast Engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from core.cycle.global_composite import attach_global_composite
from core.cycle.kalman_forecast import build_forecast_panel
from core.cycle.kalman_phase import (
    compute_region_kalman_phases,
    fit_all_region_cycle_dynamics,
)
from core.cycle.recession_bridge import compute_recession_probabilities
from core.data.alignment import align_multi_region_panel
from core.data.fred_loader import load_fred_bundle
from core.data.oecd_loader import DEFAULT_CACHE_DIR, load_oecd_macro_bundle
from core.publish.bq_publisher import (
    build_validated_contract_df,
    build_validated_forecast_df,
)
from core.registry import RegionRegistry, load_regions_registry

logger = logging.getLogger(__name__)


@dataclass
class V2PipelineArtifacts:
    """Outputs of a single causal v2.1 pipeline execution."""

    registry: RegionRegistry
    full_panel: pd.DataFrame
    contract_df: pd.DataFrame
    validation_metrics: pd.DataFrame
    forecast_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    region_params: dict[str, dict[str, float]] = field(default_factory=dict)


def run_v2_pipeline(
    registry_path: str | Path | None = None,
    registry: RegionRegistry | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    offline_fixtures_dir: Path | None = None,
    blend_us_cfnai: bool = True,
    forecast_horizons: int = 18,
) -> V2PipelineArtifacts:
    """Run batched ingestion -> alignment -> causal Kalman phase -> Global Sync -> multi-horizon bridge -> 18M forecast."""
    reg = registry or load_regions_registry(registry_path)

    logger.info("Loading OECD CLI & CPI YoY for %d configured regions...", len(reg.regions))
    cli_df, cpi_df = load_oecd_macro_bundle(
        registry=reg,
        cache_dir=cache_dir,
        offline_fixtures_dir=offline_fixtures_dir,
    )

    fred_ids: set[str] = set()
    for r in reg.regions:
        if r.fred_recession_series:
            fred_ids.add(r.fred_recession_series)
        fred_ids.update(r.fred_supplement_series)

    fred_series: dict[str, pd.Series] = {}
    if fred_ids:
        logger.info("Loading %d supplementary/recession FRED series...", len(fred_ids))
        fred_series = load_fred_bundle(
            series_ids=fred_ids,
            start_date=reg.history_start_date,
            cache_dir=cache_dir,
            offline_fixtures_dir=offline_fixtures_dir,
        )

    aligned = align_multi_region_panel(
        registry=reg,
        cli_df=cli_df,
        cpi_df=cpi_df,
        fred_series=fred_series,
    )
    phased = compute_region_kalman_phases(aligned, blend_us_cfnai=blend_us_cfnai)
    with_global = attach_global_composite(phased, registry=reg)
    scored_panel, validation_metrics = compute_recession_probabilities(with_global, registry=reg)
    contract_df = build_validated_contract_df(scored_panel, model_version=reg.model_version)

    region_params = fit_all_region_cycle_dynamics(scored_panel)
    raw_forecast = build_forecast_panel(
        signals_df=scored_panel,
        region_params=region_params,
        origin_date=None,
        horizons=forecast_horizons,
        registry=reg,
    )
    forecast_df = build_validated_forecast_df(raw_forecast, model_version=reg.model_version)

    return V2PipelineArtifacts(
        registry=reg,
        full_panel=scored_panel,
        contract_df=contract_df,
        validation_metrics=validation_metrics,
        forecast_df=forecast_df,
        region_params=region_params,
    )
