"""Wave 2 DuckDB analytical marts builder (workplans and PNCP procurement)."""

from __future__ import annotations

import logging
from pathlib import Path

from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


def _register_parquet_table(
    db_manager: DuckDBManager,
    schema_name: str,
    table_name: str,
    parquet_path: Path,
) -> int:
    with db_manager.connect() as conn:
        conn.execute(
            f"CREATE OR REPLACE TABLE {schema_name}.{table_name} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )
        row = conn.execute(f"SELECT COUNT(*) FROM {schema_name}.{table_name}").fetchone()
    return int(row[0]) if row else 0


def build_wave2_marts(settings: Settings) -> dict[str, int]:
    """Load Wave 2 staging Parquet tables and materialize unified workplan & PNCP marts."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    staging_files = {
        "cgu_workplans": settings.staging_dir / "cgu_workplans.parquet",
        "transferegov_workplans": settings.staging_dir / "transferegov_workplans.parquet",
        "transferegov_executors": settings.staging_dir / "transferegov_executors.parquet",
        "pncp_contracts": settings.staging_dir / "pncp_contracts.parquet",
    }

    loaded: dict[str, int] = {}
    for table_name, parquet_path in staging_files.items():
        if parquet_path.exists():
            loaded[f"staging.{table_name}"] = _register_parquet_table(
                db_manager, "staging", table_name, parquet_path
            )

    with db_manager.connect() as conn:
        has_dim_muni = bool(
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'marts' AND table_name = 'dim_municipalities'"
            ).fetchall()
        )
        has_pix_mart = bool(
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'marts' AND table_name = 'fct_emendas_pix'"
            ).fetchall()
        )

        workplan_parts: list[str] = []
        if "staging.cgu_workplans" in loaded:
            muni_join = (
                "LEFT JOIN marts.dim_municipalities AS m ON w.ibge_code = m.ibge_code"
                if has_dim_muni
                else ""
            )
            muni_name_col = (
                "m.municipality_name," if has_dim_muni else "NULL::VARCHAR AS municipality_name,"
            )
            region_col = "m.region," if has_dim_muni else "NULL::VARCHAR AS region,"
            workplan_parts.append(
                f"""
                SELECT
                    'cgu_workplan' AS source_system,
                    COALESCE(w.plan_code, w.amendment_code, '') || ':' ||
                        COALESCE(w.beneficiary_cnpj, '') AS workplan_key,
                    w.fiscal_year,
                    w.amendment_code,
                    w.author_name_norm,
                    w.beneficiary_cnpj,
                    w.ibge_code,
                    {muni_name_col}
                    w.uf,
                    {region_col}
                    w.workplan_status,
                    NULL::INTEGER AS execution_months,
                    FALSE AS has_delay_justification,
                    FALSE AS has_paralysis_justification,
                    w.object_text,
                    w.amount_brl
                FROM staging.cgu_workplans AS w
                {muni_join}
                """
            )

        if "staging.transferegov_executors" in loaded and has_pix_mart:
            wp_join = (
                """
                LEFT JOIN (
                    SELECT
                        plan_id,
                        ANY_VALUE(workplan_status) AS workplan_status,
                        MAX(execution_months) AS execution_months,
                        BOOL_OR(has_delay_justification) AS has_delay_justification,
                        BOOL_OR(has_paralysis_justification) AS has_paralysis_justification
                    FROM staging.transferegov_workplans
                    GROUP BY plan_id
                ) AS wp ON ex.plan_id = wp.plan_id
                """
                if "staging.transferegov_workplans" in loaded
                else ""
            )
            wp_cols = (
                "wp.workplan_status, wp.execution_months, "
                "COALESCE(wp.has_delay_justification, FALSE) AS has_delay_justification, "
                "COALESCE(wp.has_paralysis_justification, FALSE) AS has_paralysis_justification,"
                if "staging.transferegov_workplans" in loaded
                else (
                    "p.status AS workplan_status, NULL::INTEGER AS execution_months, "
                    "FALSE AS has_delay_justification, FALSE AS has_paralysis_justification,"
                )
            )
            workplan_parts.append(
                f"""
                SELECT
                    'transferegov_executor' AS source_system,
                    COALESCE(ex.plan_id, '') || ':' || COALESCE(ex.executor_id, '')
                        AS workplan_key,
                    p.fiscal_year,
                    p.amendment_code,
                    p.author_name_norm,
                    COALESCE(ex.executor_cnpj, p.beneficiary_cnpj) AS beneficiary_cnpj,
                    p.ibge_code,
                    p.municipality_name,
                    p.beneficiary_uf AS uf,
                    p.region,
                    {wp_cols}
                    ex.object_text,
                    ex.amount_total_brl AS amount_brl
                FROM staging.transferegov_executors AS ex
                LEFT JOIN marts.fct_emendas_pix AS p
                    ON ex.plan_id = p.plan_id
                {wp_join}
                """
            )

        if workplan_parts:
            union_sql = " UNION ALL BY NAME ".join(workplan_parts)
            conn.execute(f"CREATE OR REPLACE TABLE marts.fct_workplans_unified AS {union_sql}")
            cnt_row = conn.execute("SELECT COUNT(*) FROM marts.fct_workplans_unified").fetchone()
            loaded["marts.fct_workplans_unified"] = int(cnt_row[0]) if cnt_row else 0

        if "staging.pncp_contracts" in loaded:
            muni_join = (
                "LEFT JOIN marts.dim_municipalities AS m ON c.ibge_code = m.ibge_code"
                if has_dim_muni
                else ""
            )
            muni_cols = (
                "m.municipality_name, m.region, m.population_tier"
                if has_dim_muni
                else (
                    "NULL::VARCHAR AS municipality_name, "
                    "NULL::VARCHAR AS region, NULL::VARCHAR AS population_tier"
                )
            )
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE marts.fct_pncp_contracts AS
                SELECT
                    c.*,
                    {muni_cols}
                FROM staging.pncp_contracts AS c
                {muni_join}
                """
            )
            pncp_cnt = conn.execute("SELECT COUNT(*) FROM marts.fct_pncp_contracts").fetchone()
            loaded["marts.fct_pncp_contracts"] = int(pncp_cnt[0]) if pncp_cnt else 0

    logger.info("Built Wave 2 DuckDB marts: %s", loaded)
    return loaded
