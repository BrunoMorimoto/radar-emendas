"""Wave 4 DuckDB analytical marts builder (outcomes and longitudinal causal panel)."""

from __future__ import annotations

import logging
from pathlib import Path

from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


def _table_exists(conn: object, schema_name: str, table_name: str) -> bool:
    rows = conn.execute(  # type: ignore[attr-defined]
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema_name, table_name],
    ).fetchall()
    return bool(rows)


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


def build_wave4_marts(settings: Settings) -> dict[str, int]:
    """Load Wave 4 staging Parquet and materialize outcome and causal panel marts."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    loaded: dict[str, int] = {}
    outcomes_parquet = settings.staging_dir / "municipal_outcomes.parquet"
    if not outcomes_parquet.exists():
        logger.warning("Wave 4 staging file not found at %s; skipping marts.", outcomes_parquet)
        return loaded

    loaded["staging.municipal_outcomes"] = _register_parquet_table(
        db_manager, "staging", "municipal_outcomes", outcomes_parquet
    )

    with db_manager.connect() as conn:
        has_dim_muni = _table_exists(conn, "marts", "dim_municipalities")
        has_funding = _table_exists(conn, "marts", "fct_municipality_year_funding")
        has_risk = _table_exists(conn, "features", "municipality_risk_profile")
        has_scored = _table_exists(conn, "features", "municipality_year_scored")

        if has_dim_muni:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_municipal_outcomes AS
                SELECT
                    o.ibge_code,
                    o.year,
                    o.ideb_anos_iniciais,
                    o.ideb_anos_finais,
                    o.infant_mortality_rate,
                    m.municipality_name,
                    m.uf,
                    m.region,
                    m.population_reference,
                    m.population_tier
                FROM staging.municipal_outcomes AS o
                LEFT JOIN marts.dim_municipalities AS m
                    ON o.ibge_code = m.ibge_code
                """
            )
        else:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_municipal_outcomes AS
                SELECT
                    o.ibge_code,
                    o.year,
                    o.ideb_anos_iniciais,
                    o.ideb_anos_finais,
                    o.infant_mortality_rate,
                    CAST(NULL AS VARCHAR) AS municipality_name,
                    CAST(NULL AS VARCHAR) AS uf,
                    CAST(NULL AS VARCHAR) AS region,
                    CAST(NULL AS BIGINT) AS population_reference,
                    CAST(NULL AS VARCHAR) AS population_tier
                FROM staging.municipal_outcomes AS o
                """
            )
        out_cnt = conn.execute("SELECT COUNT(*) FROM marts.fct_municipal_outcomes").fetchone()
        loaded["marts.fct_municipal_outcomes"] = int(out_cnt[0]) if out_cnt else 0

        funding_cte = (
            """
            funding_agg AS (
                SELECT
                    ibge_code,
                    SUM(
                        CASE
                            WHEN source_system = 'transferegov_pix' AND fiscal_year = 2023
                            THEN amount_brl ELSE 0.0
                        END
                    ) AS pix_2023_brl,
                    SUM(
                        CASE
                            WHEN source_system = 'transferegov_pix'
                            THEN amount_brl ELSE 0.0
                        END
                    ) AS total_pix_2023_2025_brl,
                    SUM(amount_brl) AS total_amendments_2023_2025_brl
                FROM marts.fct_municipality_year_funding
                GROUP BY ibge_code
            ),
            """
            if has_funding
            else """
            funding_agg AS (
                SELECT
                    CAST(NULL AS VARCHAR) AS ibge_code,
                    0.0 AS pix_2023_brl,
                    0.0 AS total_pix_2023_2025_brl,
                    0.0 AS total_amendments_2023_2025_brl
                WHERE FALSE
            ),
            """
        )

        if has_risk:
            risk_cte = """
            risk_agg AS (
                SELECT
                    ibge_code,
                    AVG(COALESCE(atypicality_score, 0.0)) AS avg_atypicality_score,
                    AVG(COALESCE(mean_vagueness_index, 50.0)) AS avg_vagueness_index
                FROM features.municipality_risk_profile
                GROUP BY ibge_code
            ),
            """
        elif has_scored:
            risk_cte = """
            risk_agg AS (
                SELECT
                    ibge_code,
                    AVG(COALESCE(atypicality_score, 0.0)) AS avg_atypicality_score,
                    50.0 AS avg_vagueness_index
                FROM features.municipality_year_scored
                GROUP BY ibge_code
            ),
            """
        else:
            risk_cte = """
            risk_agg AS (
                SELECT
                    CAST(NULL AS VARCHAR) AS ibge_code,
                    0.0 AS avg_atypicality_score,
                    50.0 AS avg_vagueness_index
                WHERE FALSE
            ),
            """

        conn.execute(
            f"""
            CREATE OR REPLACE TABLE marts.fct_causal_panel AS
            WITH
            {funding_cte}
            {risk_cte}
            muni_base AS (
                SELECT DISTINCT
                    ibge_code,
                    COALESCE(population_reference, 1) AS pop_ref,
                    COALESCE(population_tier, 'unknown') AS pop_tier
                FROM marts.fct_municipal_outcomes
            ),
            muni_exposure AS (
                SELECT
                    b.ibge_code,
                    b.pop_tier,
                    COALESCE(f.pix_2023_brl, 0.0) AS pix_2023_brl,
                    COALESCE(f.total_pix_2023_2025_brl, 0.0) AS total_pix_2023_2025_brl,
                    COALESCE(f.total_amendments_2023_2025_brl, 0.0)
                        AS total_amendments_2023_2025_brl,
                    COALESCE(f.pix_2023_brl, 0.0) / NULLIF(CAST(b.pop_ref AS DOUBLE), 0.0)
                        AS pix_2023_per_capita,
                    LN(
                        1.0 + COALESCE(f.pix_2023_brl, 0.0)
                        / NULLIF(CAST(b.pop_ref AS DOUBLE), 0.0)
                    ) AS log_pix_2023_per_capita
                FROM muni_base AS b
                LEFT JOIN funding_agg AS f
                    ON b.ibge_code = f.ibge_code
            ),
            tier_thresholds AS (
                SELECT
                    pop_tier,
                    QUANTILE_CONT(log_pix_2023_per_capita, 0.75) AS q75_log_pix
                FROM muni_exposure
                GROUP BY pop_tier
            )
            SELECT
                o.ibge_code,
                o.year,
                o.ideb_anos_iniciais,
                o.ideb_anos_finais,
                o.infant_mortality_rate,
                o.municipality_name,
                o.uf,
                o.region,
                o.population_reference,
                o.population_tier,
                e.pix_2023_brl,
                e.total_pix_2023_2025_brl,
                e.total_amendments_2023_2025_brl,
                e.pix_2023_per_capita,
                e.log_pix_2023_per_capita,
                CASE
                    WHEN e.log_pix_2023_per_capita > 0.0
                         AND e.log_pix_2023_per_capita >= COALESCE(t.q75_log_pix, 0.0)
                    THEN 1.0
                    ELSE 0.0
                END AS high_pix_exposure,
                COALESCE(r.avg_atypicality_score, 0.0) AS avg_atypicality_score,
                COALESCE(r.avg_vagueness_index, 50.0) AS avg_vagueness_index
            FROM marts.fct_municipal_outcomes AS o
            LEFT JOIN muni_exposure AS e
                ON o.ibge_code = e.ibge_code
            LEFT JOIN tier_thresholds AS t
                ON COALESCE(o.population_tier, 'unknown') = t.pop_tier
            LEFT JOIN risk_agg AS r
                ON o.ibge_code = r.ibge_code
            ORDER BY o.ibge_code, o.year
            """
        )
        panel_cnt = conn.execute("SELECT COUNT(*) FROM marts.fct_causal_panel").fetchone()
        loaded["marts.fct_causal_panel"] = int(panel_cnt[0]) if panel_cnt else 0

    logger.info("Built Wave 4 DuckDB marts: %s", loaded)
    return loaded
