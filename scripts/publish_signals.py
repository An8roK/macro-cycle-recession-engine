"""CLI script to run the v2 causal cycle engine and publish to BigQuery Gold contract.

Usage:
    python scripts/publish_signals.py
    python scripts/publish_signals.py --dry-run
    python scripts/publish_signals.py --grant-viewer <service-account@project.iam.gserviceaccount.com>
"""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run causal v2 Global Business Cycle engine and publish to BigQuery."
    )
    parser.add_argument("--registry", type=str, default=None, help="Path to regions.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Compute & validate without BigQuery write")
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
    metrics_df = artifacts.validation_metrics

    published_rows = 0
    if not args.dry_run:
        publisher = SignalsMacroPublisher()
        published_rows = publisher.publish(contract_df)
        for sa in args.grant_viewer:
            if sa.strip():
                publisher.grant_data_viewer(sa.strip())

    elapsed = time.perf_counter() - t0
    print(f"\n=== Global Cycle Phase v2 Pipeline Complete ({elapsed:.1f}s) ===")
    print(f"Contract rows: {len(contract_df):,} | Regions: {contract_df['region_code'].nunique()}")
    if not args.dry_run:
        print(f"Published to:  an8rok-labs.signals_macro.v1_cycle_phase_monthly ({published_rows:,} rows)")

    # Print latest reading for every region
    latest = (
        contract_df.sort_values("as_of_date")
        .groupby("region_code", as_index=False)
        .last()
        .sort_values("phase_angle_deg", ascending=False)
    )
    print("\n=== Latest Regional Cycle Phase Readings ===")
    cols = [
        "region_code",
        "as_of_date",
        "phase_angle_deg",
        "amplitude",
        "phase_label",
        "inflation_z",
        "recession_prob",
        "global_sync_index",
    ]
    print(latest[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if not metrics_df.empty:
        print("\n=== Out-of-Sample Recession Bridge Validation ===")
        m_cols = [
            "region_code",
            "target_kind",
            "n_oos",
            "base_rate",
            "roc_auc",
            "brier_score",
            "lag1_roc_auc",
            "lag1_brier_score",
        ]
        print(metrics_df[m_cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
