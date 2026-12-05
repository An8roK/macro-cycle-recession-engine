"""Declarative region registry loader backed by config/regions.yaml (Pydantic-validated)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "config" / "regions.yaml"


class RegionConfig(BaseModel):
    """Schema for a single configured region in config/regions.yaml."""

    region_code: str = Field(..., min_length=2, max_length=16)
    region_name: str = Field(..., min_length=2, max_length=80)
    oecd_cli_code: str = Field(..., min_length=2, max_length=16)
    oecd_cpi_code: str = Field(..., min_length=2, max_length=16)
    bis_cpi_code: str | None = Field(default=None, max_length=8)
    is_aggregate: bool = False
    gdp_weight: float = Field(default=0.0, ge=0.0)
    benchmark_etf: str = Field(..., min_length=2, max_length=12)
    fred_recession_series: str | None = None
    fred_supplement_series: list[str] = Field(default_factory=list)

    @field_validator("region_code", "oecd_cli_code", "oecd_cpi_code", "benchmark_etf")
    @classmethod
    def _strip_upper(cls, value: str) -> str:
        return value.strip().upper()


class RegionRegistry(BaseModel):
    """Top-level validated registry loaded from config/regions.yaml."""

    model_version: str = "v2.0.0"
    history_start_date: str = "1970-01-01"
    regions: list[RegionConfig] = Field(..., min_length=1)

    @property
    def by_code(self) -> dict[str, RegionConfig]:
        return {r.region_code: r for r in self.regions}

    @property
    def non_aggregate_regions(self) -> list[RegionConfig]:
        return [r for r in self.regions if not r.is_aggregate]

    @property
    def aggregate_regions(self) -> list[RegionConfig]:
        return [r for r in self.regions if r.is_aggregate]

    def normalized_gdp_weights(self, active_codes: set[str] | None = None) -> dict[str, float]:
        """Return GDP weights normalized to sum to 1.0 across active non-aggregate countries."""
        candidates = [
            r
            for r in self.non_aggregate_regions
            if r.gdp_weight > 0 and (active_codes is None or r.region_code in active_codes)
        ]
        total = sum(r.gdp_weight for r in candidates)
        if total <= 0.0:
            if not candidates:
                return {}
            equal = 1.0 / len(candidates)
            return {r.region_code: equal for r in candidates}
        return {r.region_code: r.gdp_weight / total for r in candidates}


def load_regions_registry(path: str | Path | None = None) -> RegionRegistry:
    """Load and validate config/regions.yaml into a typed RegionRegistry."""
    target = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML structure in {target}")
    registry = RegionRegistry.model_validate(raw)

    seen: set[str] = set()
    for reg in registry.regions:
        if reg.region_code in seen:
            raise ValueError(f"Duplicate region_code '{reg.region_code}' in {target}")
        seen.add(reg.region_code)
    return registry
