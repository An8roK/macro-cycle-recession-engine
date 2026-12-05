"""CLI script to run the v2.1 causal cycle & forecast engine and publish to BigQuery Gold contracts.

Usage:
    python scripts/publish_signals.py
    python scripts/publish_signals.py --dry-run
    python scripts/publish_signals.py --grant-viewer <service-account@project.iam.gserviceaccount.com>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline import run_v2_pipeline
from core.publish.bq_publisher import SignalsMacroPublisher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

PREVIEW_DIR = PROJECT_ROOT / "cache"
PREVIEW_SIGNALS_PATH = PREVIEW_DIR / "v2_1_signals_preview.parquet"
PREVIEW_FORECAST_PATH = PREVIEW_DIR / "v2_1_forecast_preview.parquet"
PREVIEW_PARAMS_PATH = PREVIEW_DIR / "v2_1_region_params.json"


def _save_local_preview_artifacts(
    contract_df,
    forecast_df,
    region_params: dict[str, dict[str, float]],
) -> None:
    """Persist validated v2.1 preview artifacts locally under `cache/` without touching BigQuery."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    contract_df.to_parquet(PREVIEW_SIGNALS_PATH, index=False)
    forecast_df.to_parquet(PREVIEW_FORECAST_PATH, index=False)
    PREVIEW_PARAMS_PATH.write_text(json.dumps(region_params, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run causal v2.1 Global Business Cycle & Forecast engine and publish to BigQuery."
    )
    parser.add_argument("--registry", type=str, default=None, help="Path to regions.yaml")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute, validate, print OOS metrics & save local cache/v2_1_* preview files without BigQuery write",
    )
    parser.add_argument(
        "--grant-viewer",
        action="append",
        default=[],
        help="Optional service account email(s) to grant roles/bigquery.dataViewer on signals_macro",
    )
    args = parser.parse_args()

    load_dotenv()
    t0 = time.perf_counter()

    artifacts = run_v2_pipeline(registry_path=args.registry)
    contract_df = artifacts.contract_df
    forecast_df = artifacts.forecast_df
    region_params = artifacts.region_params
    metrics_df = artifacts.validation_metrics

    published_rows = 0
    published_forecast_rows = 0
    if args.dry_run:
        _save_local_preview_artifacts(contract_df, forecast_df, region_params)
    else:
        publisher = SignalsMacroPublisher()
        published_rows = publisher.publish(contract_df)
        published_forecast_rows = publisher.publish_forecasts(forecast_df)
        for sa in args.grant_viewer:
            if sa.strip():
                publisher.grant_data_viewer(sa.strip())

    elapsed = time.perf_counter() - t0
    print(f"\n=== Global Cycle Phase v2.1 Pipeline Complete ({elapsed:.1f}s) ===")
    print(
        f"Contract rows: {len(contract_df):,} | Forecast rows: {len(forecast_df):,} | "
        f"Regions: {contract_df['region_code'].nunique()}"
    )
    if args.dry_run:
        print(f"Dry-run preview saved to:")
        print(f"  - {PREVIEW_SIGNALS_PATH}")
        print(f"  - {PREVIEW_FORECAST_PATH}")
        print(f"  - {PREVIEW_PARAMS_PATH}")
    else:
        print(f"Published signals:   an8rok-labs.signals_macro.v1_cycle_phase_monthly ({published_rows:,} rows)")
        print(f"Published forecasts: an8rok-labs.signals_macro.v1_cycle_forecast_monthly ({published_forecast_rows:,} rows)")

    # Print latest reading + recession risk term structure for every region
    latest = (
        contract_df.sort_values("as_of_date")
        .groupby("region_code", as_index=False)
        .last()
        .sort_values("phase_angle_deg", ascending=False)
    )
    print("\n=== Latest Regional Cycle Phase & Multi-Horizon Recession Risk ===")
    cols = [
        "region_code",
        "as_of_date",
        "phase_angle_deg",
        "amplitude",
        "phase_label",
        "recession_prob",
        "rec_prob_3m",
        "rec_prob_6m",
        "rec_prob_12m",
        "rec_prob_18m",
    ]
    print(latest[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if not metrics_df.empty:
        print("\n=== Out-of-Sample Multi-Horizon Calibration Summary (Mean Across Regions) ===")
        summary = (
            metrics_df.groupby(["horizon_months", "horizon_label"], as_index=False)[
                ["base_rate", "mean_pred_prob", "roc_auc", "brier_score", "lag1_roc_auc", "lag1_brier_score"]
            ]
            .mean(numeric_only=True)
            .sort_values("horizon_months")
        )
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        print("\n=== Out-of-Sample Multi-Horizon Validation by Region (Now / 3M / 6M / 12M / 18M) ===")
        m_cols = [
            "region_code",
            "horizon_label",
            "target_kind",
            "n_oos",
            "base_rate",
            "mean_pred_prob",
            "roc_auc",
            "brier_score",
        ]
        print(metrics_df[m_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if not forecast_df.empty:
        print("\n=== Sample 18-Month Kalman Cycle Forecasts (+3M, +6M, +12M, +18M) ===")
        sample_regions = [r for r in ("USA", "G20", "GLOBAL_SYNC") if r in set(forecast_df["region_code"])]
        sample_fc = forecast_df[
            forecast_df["region_code"].isin(sample_regions)
            & forecast_df["horizon_months"].isin([3, 6, 12, 18])
        ]
        fc_cols = [
            "region_code",
            "forecast_origin_date",
            "target_date",
            "horizon_months",
            "cycle_level_pred",
            "phase_angle_pred",
            "amplitude_pred",
            "phase_label_pred",
            "forecast_std",
            "level_ci_low",
            "level_ci_high",
        ]
        print(sample_fc[fc_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
