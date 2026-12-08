"""Wave 2 NLP feature materialization pipeline (workplans and PNCP contracts)."""

from __future__ import annotations

import logging

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.modeling.nlp import detect_unit_price_dispersion, score_workplans_dataframe
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


def _table_exists(db_manager: DuckDBManager, schema_name: str, table_name: str) -> bool:
    rows = db_manager.query_fetchall(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema_name, table_name],
    )
    return bool(rows)


def run_wave2_nlp_pipeline(settings: Settings) -> dict[str, int]:
    """Score Wave 2 workplans and PNCP contracts for specificity, themes, and price dispersion."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()
    counts: dict[str, int] = {}

    if _table_exists(db_manager, "marts", "fct_workplans_unified"):
        wp_df = db_manager.query_polars("SELECT * FROM marts.fct_workplans_unified")
        scored_wp = detect_unit_price_dispersion(
            score_workplans_dataframe(
                wp_df,
                id_col="workplan_key",
                text_col="object_text",
                amount_col="amount_brl",
                months_col="execution_months",
            )
        )
        wp_parquet = settings.features_dir / "workplan_nlp_scored.parquet"
        scored_wp.write_parquet(wp_parquet)
        with db_manager.connect() as conn:
            conn.execute(
                """
                CREATE OR REPLACE TABLE features.workplan_nlp_scored AS
                SELECT * FROM read_parquet(?)
                """,
                [str(wp_parquet)],
            )
        counts["features.workplan_nlp_scored"] = scored_wp.height

        muni_wp = (
            scored_wp.filter(
                pl.col("ibge_code").is_not_null()
                & pl.col("fiscal_year").is_not_null()
                & ~pl.col("is_placeholder_text").fill_null(False)
            )
            .group_by(["source_system", "fiscal_year", "ibge_code"])
            .agg(
                pl.len().alias("workplans_count"),
                pl.col("specificity_score").mean().round(3).alias("mean_specificity_score"),
                pl.col("vagueness_index").mean().round(2).alias("mean_vagueness_index"),
                pl.col("generic_phrase_detected").mean().round(4).alias("vague_workplan_share"),
                (
                    pl.col("has_delay_justification").fill_null(False)
                    | pl.col("has_paralysis_justification").fill_null(False)
                )
                .mean()
                .round(4)
                .alias("delayed_or_paralyzed_share"),
                pl.col("is_unit_price_outlier")
                .fill_null(False)
                .sum()
                .alias("unit_price_outliers_count"),
            )
        )
        muni_wp_parquet = settings.features_dir / "municipality_workplan_quality.parquet"
        muni_wp.write_parquet(muni_wp_parquet)
        with db_manager.connect() as conn:
            conn.execute(
                """
                CREATE OR REPLACE TABLE features.municipality_workplan_quality AS
                SELECT * FROM read_parquet(?)
                """,
                [str(muni_wp_parquet)],
            )
        counts["features.municipality_workplan_quality"] = muni_wp.height

        if _table_exists(db_manager, "features", "municipality_year_scored"):
            risk_df = db_manager.query_polars(
                """
                WITH wp_agg AS (
                    SELECT
                        fiscal_year,
                        ibge_code,
                        SUM(workplans_count) AS workplans_count,
                        ROUND(
                            SUM(mean_specificity_score * workplans_count)
                            / NULLIF(SUM(workplans_count), 0),
                            3
                        ) AS mean_specificity_score,
                        ROUND(
                            SUM(mean_vagueness_index * workplans_count)
                            / NULLIF(SUM(workplans_count), 0),
                            2
                        ) AS mean_vagueness_index,
                        ROUND(
                            SUM(vague_workplan_share * workplans_count)
                            / NULLIF(SUM(workplans_count), 0),
                            4
                        ) AS vague_workplan_share,
                        ROUND(MAX(delayed_or_paralyzed_share), 4)
                            AS max_delayed_or_paralyzed_share,
                        SUM(unit_price_outliers_count) AS unit_price_outliers_count
                    FROM features.municipality_workplan_quality
                    GROUP BY fiscal_year, ibge_code
                )
                SELECT
                    s.*,
                    COALESCE(w.workplans_count, 0) AS workplans_count,
                    w.mean_specificity_score,
                    w.mean_vagueness_index,
                    COALESCE(w.vague_workplan_share, 0.0) AS vague_workplan_share,
                    COALESCE(w.max_delayed_or_paralyzed_share, 0.0)
                        AS max_delayed_or_paralyzed_share,
                    COALESCE(w.unit_price_outliers_count, 0) AS unit_price_outliers_count
                FROM features.municipality_year_scored AS s
                LEFT JOIN wp_agg AS w
                    ON s.fiscal_year = w.fiscal_year
                    AND s.ibge_code = w.ibge_code
                """
            )
            risk_parquet = settings.features_dir / "municipality_risk_profile.parquet"
            risk_df.write_parquet(risk_parquet)
            with db_manager.connect() as conn:
                conn.execute(
                    """
                    CREATE OR REPLACE TABLE features.municipality_risk_profile AS
                    SELECT * FROM read_parquet(?)
                    """,
                    [str(risk_parquet)],
                )
            counts["features.municipality_risk_profile"] = risk_df.height

    if _table_exists(db_manager, "marts", "fct_pncp_contracts"):
        pncp_df = db_manager.query_polars("SELECT * FROM marts.fct_pncp_contracts")
        if not pncp_df.is_empty():
            scored_pncp = detect_unit_price_dispersion(
                score_workplans_dataframe(
                    pncp_df,
                    id_col="contract_id",
                    text_col="object_text",
                    amount_col="contract_value_brl",
                )
            )
            pncp_parquet = settings.features_dir / "pncp_contracts_scored.parquet"
            scored_pncp.write_parquet(pncp_parquet)
            with db_manager.connect() as conn:
                conn.execute(
                    """
                    CREATE OR REPLACE TABLE features.pncp_contracts_scored AS
                    SELECT * FROM read_parquet(?)
                    """,
                    [str(pncp_parquet)],
                )
            counts["features.pncp_contracts_scored"] = scored_pncp.height

    logger.info("Materialized Wave 2 NLP feature tables: %s", counts)
    return counts
