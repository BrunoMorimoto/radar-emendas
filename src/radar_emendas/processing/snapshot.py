"""Compact read-only snapshot exporter for Streamlit Community Cloud deployment."""

from __future__ import annotations

import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from radar_emendas.analytics.services import get_supplier_coverage_summary
from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.quality import persist_quality_report, run_data_quality_checks

logger = logging.getLogger(__name__)

SNAPSHOT_TABLES: tuple[tuple[str, str], ...] = (
    ("marts", "dim_municipalities"),
    ("marts", "dim_municipality_idhm"),
    ("marts", "dim_parliamentarians"),
    ("marts", "dim_companies"),
    ("marts", "dim_company_cnaes"),
    ("marts", "fct_supplier_campaign_matches"),
    ("marts", "fct_municipal_outcomes"),
    ("marts", "fct_causal_panel"),
    ("marts", "fct_sanctioned_amendment_payments"),
    ("marts", "fct_osint_media_mentions"),
    ("marts", "data_quality_checks"),
    ("features", "municipality_year_scored"),
    ("features", "municipality_risk_profile"),
    ("features", "author_electoral_disconnect"),
    ("features", "workplan_nlp_scored"),
    ("features", "supplier_network_risk"),
    ("features", "network_edges"),
    ("features", "causal_event_study"),
    ("features", "causal_cate_summary"),
    ("features", "causal_rdd_results"),
    ("features", "counterfactual_reallocation"),
    ("features", "supplier_sanctions_summary"),
    ("features", "supplier_corporate_flags"),
    ("features", "shared_partner_clusters"),
    ("features", "municipality_efficiency_matrix"),
)


class SnapshotExportSummary(BaseModel):
    """Result summary produced after exporting the trimmed cloud snapshot."""

    snapshot_path: str
    size_bytes: int
    size_mb: float
    tables_copied: int
    geojson_files_copied: int


def _count_raw_files(raw_dir: Path) -> int:
    if not raw_dir.exists():
        return 0
    return sum(
        1
        for p in raw_dir.rglob("*")
        if p.is_file() and p.name != ".gitkeep" and not p.name.endswith(".sha256")
    )


def export_web_snapshot(settings: Settings) -> SnapshotExportSummary:
    """Export curated dashboard marts/features and IBGE GeoJSON cache for web publishing."""
    source_path = settings.primary_duckdb_path
    if not source_path.exists():
        raise FileNotFoundError(f"Primary DuckDB not found at {source_path}")

    settings.published_dir.mkdir(parents=True, exist_ok=True)
    target_path = settings.published_duckdb_path
    tmp_target = target_path.with_suffix(".tmp.duckdb")
    if tmp_target.exists():
        tmp_target.unlink()

    sup_cov = get_supplier_coverage_summary(settings)
    raw_files_count = _count_raw_files(settings.raw_dir)

    source_mgr = DuckDBManager(source_path)
    schema_tables: dict[str, int] = {"raw": 0, "staging": 0, "marts": 0, "features": 0}
    schema_rows: dict[str, int] = {"raw": 0, "staging": 0, "marts": 0, "features": 0}
    available_tables: set[tuple[str, str]] = set()
    has_persisted_dq = False

    with source_mgr.connect(read_only=True) as src_conn:
        tables = src_conn.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_schema IN ('raw', 'staging', 'marts', 'features')
            """
        ).fetchall()
        for sch, tbl in tables:
            sch_str = str(sch)
            tbl_str = str(tbl)
            available_tables.add((sch_str, tbl_str))
            schema_tables[sch_str] = schema_tables.get(sch_str, 0) + 1
            cnt_row = src_conn.execute(f'SELECT COUNT(*) FROM "{sch_str}"."{tbl_str}"').fetchone()
            row_cnt = int(cnt_row[0] or 0) if cnt_row else 0
            schema_rows[sch_str] = schema_rows.get(sch_str, 0) + row_cnt
            if sch_str == "marts" and tbl_str == "data_quality_checks" and row_cnt > 0:
                has_persisted_dq = True

    dq_fallback = None if has_persisted_dq else run_data_quality_checks(settings, persist=False)

    snap_mgr = DuckDBManager(tmp_target)
    tables_copied = 0
    with snap_mgr.connect() as dst_conn:
        dst_conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
        dst_conn.execute("CREATE SCHEMA IF NOT EXISTS features")
        dst_conn.execute("ATTACH ? AS src (READ_ONLY)", [str(source_path)])
        try:
            for schema_name, table_name in SNAPSHOT_TABLES:
                if (schema_name, table_name) not in available_tables:
                    continue
                dst_conn.execute(
                    f'CREATE OR REPLACE TABLE "{schema_name}"."{table_name}" '
                    f'AS SELECT * FROM src."{schema_name}"."{table_name}"'
                )
                tables_copied += 1
        finally:
            dst_conn.execute("DETACH src")

        dst_conn.execute(
            """
            CREATE OR REPLACE TABLE marts.dim_published_metadata (
                exported_at TIMESTAMPTZ NOT NULL,
                raw_files_count BIGINT NOT NULL,
                staging_tables_count INTEGER NOT NULL,
                staging_rows_count BIGINT NOT NULL,
                marts_tables_count INTEGER NOT NULL,
                marts_rows_count BIGINT NOT NULL,
                features_tables_count INTEGER NOT NULL,
                features_rows_count BIGINT NOT NULL,
                total_duckdb_tables INTEGER NOT NULL,
                total_private_cnpjs BIGINT NOT NULL,
                total_private_brl DOUBLE NOT NULL,
                enriched_cnpjs_count BIGINT NOT NULL,
                enriched_brl DOUBLE NOT NULL,
                coverage_pct DOUBLE NOT NULL
            )
            """
        )
        dst_conn.execute(
            """
            INSERT INTO marts.dim_published_metadata VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                datetime.now(UTC),
                raw_files_count,
                schema_tables.get("staging", 0),
                schema_rows.get("staging", 0),
                schema_tables.get("marts", 0),
                schema_rows.get("marts", 0),
                schema_tables.get("features", 0),
                schema_rows.get("features", 0),
                sum(schema_tables.values()),
                sup_cov.total_private_cnpjs,
                sup_cov.total_private_brl,
                sup_cov.enriched_cnpjs_count,
                sup_cov.enriched_brl,
                sup_cov.coverage_pct,
            ],
        )
        dst_conn.execute("CHECKPOINT")

    if dq_fallback is not None:
        persist_quality_report(snap_mgr, dq_fallback)
        tables_copied += 1

    tmp_target.replace(target_path)

    geo_src_dir = settings.raw_dir / "ibge_geo"
    geo_dst_dir = settings.published_dir / "ibge_geo"
    geo_dst_dir.mkdir(parents=True, exist_ok=True)
    geojson_copied = 0
    if geo_src_dir.exists():
        for src_file in sorted(geo_src_dir.glob("*.geojson")):
            shutil.copy2(src_file, geo_dst_dir / src_file.name)
            geojson_copied += 1

    size_bytes = target_path.stat().st_size
    size_mb = round(size_bytes / (1024.0 * 1024.0), 2)
    logger.info(
        "Exported web snapshot to %s (%.2f MB, %d tables, %d geojson files)",
        target_path,
        size_mb,
        tables_copied,
        geojson_copied,
    )
    return SnapshotExportSummary(
        snapshot_path=str(target_path),
        size_bytes=size_bytes,
        size_mb=size_mb,
        tables_copied=tables_copied,
        geojson_files_copied=geojson_copied,
    )
