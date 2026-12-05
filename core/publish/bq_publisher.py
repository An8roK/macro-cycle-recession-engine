"""BigQuery Gold signal contract publisher (`an8rok-labs.signals_macro.v1_cycle_phase_monthly`)."""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timezone

import pandas as pd
from google.cloud import bigquery
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

GCP_PROJECT_ID: str = os.getenv("GCP_PROJECT_ID", "an8rok-labs")
SIGNALS_DATASET: str = os.getenv("SIGNALS_MACRO_DATASET", "signals_macro")
SIGNALS_TABLE: str = os.getenv("SIGNALS_MACRO_TABLE", "v1_cycle_phase_monthly")
# Co-located with `equity_raw`, `equity_core`, and `equity_marts` in multi-region `US`
# so cross-dataset joins from `portfolio-optimizer` work with zero location errors.
SIGNALS_LOCATION: str = os.getenv("SIGNALS_MACRO_LOCATION", "US")

CONTRACT_COLUMNS: tuple[str, ...] = (
    "as_of_date",
    "region_code",
    "region_name",
    "is_aggregate",
    "benchmark_etf",
    "cycle_level",
    "cycle_velocity",
    "phase_angle_deg",
    "amplitude",
    "phase_label",
    "inflation_z",
    "kalman_var",
    "recession_prob",
    "global_sync_index",
    "model_version",
    "published_at",
)

CONTRACT_BQ_SCHEMA: list[bigquery.SchemaField] = [
    bigquery.SchemaField("as_of_date", "DATE", mode="REQUIRED"),
    bigquery.SchemaField("region_code", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("region_name", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("is_aggregate", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("benchmark_etf", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("cycle_level", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("cycle_velocity", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("phase_angle_deg", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("amplitude", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("phase_label", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("inflation_z", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("kalman_var", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("recession_prob", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("global_sync_index", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("model_version", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("published_at", "TIMESTAMP", mode="REQUIRED"),
]


class MacroPhaseRecord(BaseModel):
    """Exact 16-column Gold signal contract record for `signals_macro.v1_cycle_phase_monthly`."""

    as_of_date: date
    region_code: str = Field(..., min_length=2, max_length=24)
    region_name: str = Field(..., min_length=2, max_length=80)
    is_aggregate: bool
    benchmark_etf: str = Field(..., min_length=2, max_length=12)
    cycle_level: float
    cycle_velocity: float
    phase_angle_deg: float = Field(..., ge=0.0, lt=360.0)
    amplitude: float = Field(..., ge=0.0)
    phase_label: str = Field(..., min_length=3, max_length=64)
    inflation_z: float
    kalman_var: float = Field(..., ge=0.0)
    recession_prob: float = Field(..., ge=0.0, le=1.0)
    global_sync_index: float = Field(..., ge=0.0, le=1.0)
    model_version: str = Field(..., min_length=2, max_length=32)
    published_at: datetime


def build_validated_contract_df(
    panel_df: pd.DataFrame,
    model_version: str = "v2.0.0",
    published_at: datetime | None = None,
    validate_sample: int | None = None,
) -> pd.DataFrame:
    """Shape and strictly validate the 16-column Gold contract DataFrame via Pydantic."""
    pub_ts = published_at or datetime.now(timezone.utc)
    work = panel_df.copy()
    work["model_version"] = model_version
    work["published_at"] = pd.Timestamp(pub_ts)

    missing_cols = [c for c in CONTRACT_COLUMNS if c not in work.columns]
    if missing_cols:
        raise ValueError(f"Contract DataFrame missing required columns: {missing_cols}")

    out = work[list(CONTRACT_COLUMNS)].copy()
    out["as_of_date"] = pd.to_datetime(out["as_of_date"]).dt.date
    out["published_at"] = pd.to_datetime(out["published_at"], utc=True)
    out["is_aggregate"] = out["is_aggregate"].astype("bool")
    for str_col in ("region_code", "region_name", "benchmark_etf", "phase_label", "model_version"):
        out[str_col] = out[str_col].astype(str)
    float_cols = (
        "cycle_level",
        "cycle_velocity",
        "phase_angle_deg",
        "amplitude",
        "inflation_z",
        "kalman_var",
        "recession_prob",
        "global_sync_index",
    )
    for fcol in float_cols:
        out[fcol] = out[fcol].astype("float64")

    # Fast vectorized contract checks across all rows
    null_counts = out.isna().sum()
    bad_nulls = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise ValueError(f"Null values found in required contract columns: {bad_nulls.to_dict()}")

    if not ((out["phase_angle_deg"] >= 0.0) & (out["phase_angle_deg"] < 360.0)).all():
        raise ValueError("phase_angle_deg out of [0, 360) bounds.")
    if not ((out["recession_prob"] >= 0.0) & (out["recession_prob"] <= 1.0)).all():
        raise ValueError("recession_prob out of [0, 1] bounds.")
    if not ((out["global_sync_index"] >= 0.0) & (out["global_sync_index"] <= 1.0)).all():
        raise ValueError("global_sync_index out of [0, 1] bounds.")
    if not (out["amplitude"] >= 0.0).all() or not (out["kalman_var"] >= 0.0).all():
        raise ValueError("Negative amplitude or kalman_var detected.")

    # Pydantic record-level validation (all rows by default, or sampled if explicitly requested)
    records_to_check = (
        out.head(validate_sample).to_dict(orient="records")
        if validate_sample is not None
        else out.to_dict(orient="records")
    )
    for rec in records_to_check:
        MacroPhaseRecord.model_validate(rec)

    return out.sort_values(["region_code", "as_of_date"]).reset_index(drop=True)


class SignalsMacroPublisher:
    """Publishes and reads `an8rok-labs.signals_macro.v1_cycle_phase_monthly` (batch WRITE_TRUNCATE)."""

    def __init__(
        self,
        project_id: str = GCP_PROJECT_ID,
        dataset_id: str = SIGNALS_DATASET,
        table_id: str = SIGNALS_TABLE,
        location: str = SIGNALS_LOCATION,
    ) -> None:
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.table_id = table_id
        self.location = location
        self.client = bigquery.Client(project=project_id, location=location)

    @property
    def full_dataset_id(self) -> str:
        return f"{self.project_id}.{self.dataset_id}"

    @property
    def full_table_id(self) -> str:
        return f"{self.project_id}.{self.dataset_id}.{self.table_id}"

    def ensure_dataset(self) -> bigquery.Dataset:
        dataset = bigquery.Dataset(self.full_dataset_id)
        dataset.location = self.location
        dataset.description = (
            "Gold read-only macroeconomic cycle phase signals contract published by "
            "macro-recession-predictor for portfolio-optimizer and downstream consumers."
        )
        created = self.client.create_dataset(dataset, exists_ok=True)
        logger.info("Ensured BigQuery dataset %s (location=%s).", self.full_dataset_id, self.location)
        return created

    def grant_data_viewer(self, service_account_email: str) -> None:
        """Grant `roles/bigquery.dataViewer` on `signals_macro` to a Cloud Run service account."""
        dataset = self.client.get_dataset(self.full_dataset_id)
        entries = list(dataset.access_entries)
        new_entry = bigquery.AccessEntry(
            role="roles/bigquery.dataViewer",
            entity_type="userByEmail",
            entity_id=service_account_email,
        )
        if not any(
            e.role == new_entry.role and e.entity_id == new_entry.entity_id for e in entries
        ):
            entries.append(new_entry)
            dataset.access_entries = entries
            self.client.update_dataset(dataset, ["access_entries"])
            logger.info(
                "Granted roles/bigquery.dataViewer on %s to %s.",
                self.full_dataset_id,
                service_account_email,
            )

    def publish(self, contract_df: pd.DataFrame) -> int:
        """Atomically overwrite `signals_macro.v1_cycle_phase_monthly` via WRITE_TRUNCATE."""
        self.ensure_dataset()
        job_config = bigquery.LoadJobConfig(
            schema=CONTRACT_BQ_SCHEMA,
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            clustering_fields=["region_code", "as_of_date"],
        )
        load_job = self.client.load_table_from_dataframe(
            contract_df,
            self.full_table_id,
            job_config=job_config,
            location=self.location,
        )
        load_job.result()
        table = self.client.get_table(self.full_table_id)
        logger.info(
            "Published %d rows into %s (location=%s, clustered by region_code, as_of_date).",
            table.num_rows,
            self.full_table_id,
            self.location,
        )
        return int(table.num_rows)

    def read_signals(self) -> pd.DataFrame:
        """Read the full published Gold contract table for the Streamlit dashboard."""
        cols = ", ".join(CONTRACT_COLUMNS)
        sql = f"""
            SELECT {cols}
            FROM `{self.full_table_id}`
            ORDER BY region_code, as_of_date
        """
        df = self.client.query(sql, location=self.location).to_dataframe(
            create_bqstorage_client=False
        )
        if not df.empty:
            df["as_of_date"] = pd.to_datetime(df["as_of_date"])
        return df

    def get_contract_metadata(self) -> dict[str, object]:
        """Return lightweight table metadata (row count, location, clustering, latest date)."""
        table = self.client.get_table(self.full_table_id)
        sql = f"""
            SELECT
                COUNT(*) AS row_count,
                COUNT(DISTINCT region_code) AS region_count,
                MIN(as_of_date) AS min_date,
                MAX(as_of_date) AS max_date,
                MAX(published_at) AS latest_published_at
            FROM `{self.full_table_id}`
        """
        stats = (
            self.client.query(sql, location=self.location)
            .to_dataframe(create_bqstorage_client=False)
            .iloc[0]
        )
        return {
            "table_id": self.full_table_id,
            "location": table.location,
            "clustering_fields": list(table.clustering_fields or []),
            "row_count": int(stats["row_count"]),
            "region_count": int(stats["region_count"]),
            "min_date": str(stats["min_date"]),
            "max_date": str(stats["max_date"]),
            "latest_published_at": str(stats["latest_published_at"]),
        }
