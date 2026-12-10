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

    idhm_parquet = settings.staging_dir / "municipality_idhm.parquet"
    if idhm_parquet.exists():
        loaded["staging.municipality_idhm"] = _register_parquet_table(
            db_manager, "staging", "municipality_idhm", idhm_parquet
        )

    mayoral_parquet = settings.staging_dir / "tse_mayoral_elections.parquet"
    if mayoral_parquet.exists():
        loaded["staging.tse_mayoral_elections"] = _register_parquet_table(
            db_manager, "staging", "tse_mayoral_elections", mayoral_parquet
        )

    with db_manager.connect() as conn:
        has_dim_muni = _table_exists(conn, "marts", "dim_municipalities")
        has_funding = _table_exists(conn, "marts", "fct_municipality_year_funding")
        has_risk = _table_exists(conn, "features", "municipality_risk_profile")
        has_scored = _table_exists(conn, "features", "municipality_year_scored")

        has_idhm = "staging.municipality_idhm" in loaded
        if has_idhm:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.dim_municipality_idhm AS
                SELECT ibge_code, idhm_2010, idhm_tier
                FROM staging.municipality_idhm
                """
            )
            loaded["marts.dim_municipality_idhm"] = loaded["staging.municipality_idhm"]

        idhm_join = (
            "LEFT JOIN marts.dim_municipality_idhm AS idhm ON o.ibge_code = idhm.ibge_code"
            if has_idhm
            else ""
        )
        idhm_cols = (
            "idhm.idhm_2010, idhm.idhm_tier,"
            if has_idhm
            else "CAST(NULL AS DOUBLE) AS idhm_2010, CAST(NULL AS VARCHAR) AS idhm_tier,"
        )

        if has_dim_muni:
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE marts.fct_municipal_outcomes AS
                SELECT
                    o.ibge_code,
                    o.year,
                    o.ideb_anos_iniciais,
                    o.ideb_anos_finais,
                    o.infant_mortality_rate,
                    o.gdp_per_capita_brl,
                    CASE
                        WHEN o.gdp_per_capita_brl IS NOT NULL AND o.gdp_per_capita_brl >= 0.0
                        THEN LN(1.0 + o.gdp_per_capita_brl)
                    END AS log_gdp_per_capita,
                    o.formal_jobs_count,
                    CASE
                        WHEN o.formal_jobs_count IS NOT NULL
                             AND COALESCE(m.population_reference, 0) > 0
                        THEN 1000.0 * o.formal_jobs_count / CAST(m.population_reference AS DOUBLE)
                    END AS formal_jobs_per_1k_pop,
                    o.avg_monthly_wage_sm,
                    {idhm_cols}
                    m.municipality_name,
                    m.uf,
                    m.region,
                    m.population_reference,
                    m.population_tier
                FROM staging.municipal_outcomes AS o
                LEFT JOIN marts.dim_municipalities AS m
                    ON o.ibge_code = m.ibge_code
                {idhm_join}
                """
            )
        else:
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE marts.fct_municipal_outcomes AS
                SELECT
                    o.ibge_code,
                    o.year,
                    o.ideb_anos_iniciais,
                    o.ideb_anos_finais,
                    o.infant_mortality_rate,
                    o.gdp_per_capita_brl,
                    CASE
                        WHEN o.gdp_per_capita_brl IS NOT NULL AND o.gdp_per_capita_brl >= 0.0
                        THEN LN(1.0 + o.gdp_per_capita_brl)
                    END AS log_gdp_per_capita,
                    o.formal_jobs_count,
                    CAST(NULL AS DOUBLE) AS formal_jobs_per_1k_pop,
                    o.avg_monthly_wage_sm,
                    {idhm_cols}
                    CAST(NULL AS VARCHAR) AS municipality_name,
                    CAST(NULL AS VARCHAR) AS uf,
                    CAST(NULL AS VARCHAR) AS region,
                    CAST(NULL AS BIGINT) AS population_reference,
                    CAST(NULL AS VARCHAR) AS population_tier
                FROM staging.municipal_outcomes AS o
                {idhm_join}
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
                            WHEN source_system = 'transferegov_pix' AND fiscal_year = 2021
                            THEN amount_brl ELSE 0.0
                        END
                    ) AS pix_2021_brl,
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
                    0.0 AS pix_2021_brl,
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
                    COALESCE(f.pix_2021_brl, 0.0) AS pix_2021_brl,
                    COALESCE(f.pix_2023_brl, 0.0) AS pix_2023_brl,
                    COALESCE(f.total_pix_2023_2025_brl, 0.0) AS total_pix_2023_2025_brl,
                    COALESCE(f.total_amendments_2023_2025_brl, 0.0)
                        AS total_amendments_2023_2025_brl,
                    COALESCE(f.pix_2021_brl, 0.0) / NULLIF(CAST(b.pop_ref AS DOUBLE), 0.0)
                        AS pix_2021_per_capita,
                    LN(
                        1.0 + COALESCE(f.pix_2021_brl, 0.0)
                        / NULLIF(CAST(b.pop_ref AS DOUBLE), 0.0)
                    ) AS log_pix_2021_per_capita,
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
                    QUANTILE_CONT(log_pix_2021_per_capita, 0.75) AS q75_log_pix_2021,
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
                o.gdp_per_capita_brl,
                o.log_gdp_per_capita,
                o.formal_jobs_count,
                o.formal_jobs_per_1k_pop,
                o.avg_monthly_wage_sm,
                o.idhm_2010,
                o.idhm_tier,
                o.municipality_name,
                o.uf,
                o.region,
                o.population_reference,
                o.population_tier,
                e.pix_2021_brl,
                e.pix_2021_per_capita,
                e.log_pix_2021_per_capita,
                CASE
                    WHEN e.log_pix_2021_per_capita > 0.0
                         AND e.log_pix_2021_per_capita >= COALESCE(t.q75_log_pix_2021, 0.0)
                    THEN 1.0
                    ELSE 0.0
                END AS high_pix_2021_exposure,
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

        if "staging.tse_mayoral_elections" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_mayoral_elections AS
                SELECT * FROM staging.tse_mayoral_elections
                """
            )
            may_cnt = conn.execute("SELECT COUNT(*) FROM marts.fct_mayoral_elections").fetchone()
            loaded["marts.fct_mayoral_elections"] = int(may_cnt[0]) if may_cnt else 0

            has_pix = _table_exists(conn, "marts", "fct_emendas_pix")
            has_parl = _table_exists(conn, "marts", "dim_parliamentarians")
            if has_pix and has_parl:
                conn.execute(
                    """
                    CREATE OR REPLACE TABLE marts.fct_rdd_municipal_panel AS
                    WITH author_party_totals AS (
                        SELECT
                            e.ibge_code,
                            p.party,
                            SUM(e.amount_total_brl) AS party_brl,
                            ROW_NUMBER() OVER (
                                PARTITION BY e.ibge_code
                                ORDER BY SUM(e.amount_total_brl) DESC, p.party ASC
                            ) AS rn
                        FROM marts.fct_emendas_pix AS e
                        INNER JOIN marts.dim_parliamentarians AS p
                            ON e.author_name_norm = p.name_norm
                        WHERE e.ibge_code IS NOT NULL
                            AND p.party IS NOT NULL
                            AND e.fiscal_year BETWEEN 2021 AND 2023
                        GROUP BY e.ibge_code, p.party
                    ),
                    top_author_party AS (
                        SELECT ibge_code, party AS top_author_party, party_brl
                        FROM author_party_totals
                        WHERE rn = 1
                    ),
                    outcomes_2023 AS (
                        SELECT
                            ibge_code,
                            MAX(CASE WHEN year = 2023 THEN ideb_anos_iniciais END)
                                AS ideb_anos_iniciais_2023,
                            MAX(CASE WHEN year = 2023 THEN ideb_anos_finais END)
                                AS ideb_anos_finais_2023,
                            MAX(CASE WHEN year = 2022 THEN infant_mortality_rate END)
                                AS infant_mortality_2022,
                            MAX(CASE WHEN year = 2023 THEN infant_mortality_rate END)
                                AS infant_mortality_2023,
                            MAX(CASE WHEN year = 2023 THEN log_gdp_per_capita END)
                                AS log_gdp_per_capita_2023,
                            MAX(CASE WHEN year = 2023 THEN formal_jobs_per_1k_pop END)
                                AS formal_jobs_per_1k_2023,
                            MAX(CASE WHEN year = 2023 THEN avg_monthly_wage_sm END)
                                AS avg_monthly_wage_sm_2023
                        FROM marts.fct_municipal_outcomes
                        GROUP BY ibge_code
                    ),
                    panel_muni AS (
                        SELECT DISTINCT
                            ibge_code,
                            COALESCE(population_reference, 1) AS population_reference,
                            COALESCE(pix_2021_brl, 0.0) + COALESCE(pix_2023_brl, 0.0)
                                AS pix_2021_2023_brl
                        FROM marts.fct_causal_panel
                    )
                    SELECT
                        me.ibge_code,
                        me.election_year,
                        tap.top_author_party,
                        me.winner_party,
                        me.runner_up_party,
                        me.vote_margin_abs,
                        CASE
                            WHEN tap.top_author_party = me.winner_party THEN me.vote_margin_abs
                            ELSE -me.vote_margin_abs
                        END AS allied_mayor_vote_margin,
                        o.ideb_anos_iniciais_2023,
                        o.ideb_anos_finais_2023,
                        o.infant_mortality_2022,
                        o.infant_mortality_2023,
                        o.log_gdp_per_capita_2023,
                        o.formal_jobs_per_1k_2023,
                        o.avg_monthly_wage_sm_2023,
                        pm.pix_2021_2023_brl / NULLIF(CAST(pm.population_reference AS DOUBLE), 0.0)
                            AS pix_post_per_capita,
                        LN(
                            1.0 + pm.pix_2021_2023_brl
                            / NULLIF(CAST(pm.population_reference AS DOUBLE), 0.0)
                        ) AS log_pix_post_per_capita
                    FROM marts.fct_mayoral_elections AS me
                    INNER JOIN top_author_party AS tap
                        ON me.ibge_code = tap.ibge_code
                    LEFT JOIN outcomes_2023 AS o
                        ON me.ibge_code = o.ibge_code
                    LEFT JOIN panel_muni AS pm
                        ON me.ibge_code = pm.ibge_code
                    WHERE me.election_year = 2020
                        AND me.winner_party <> me.runner_up_party
                        AND tap.top_author_party IN (me.winner_party, me.runner_up_party)
                    """
                )
                rdd_cnt = conn.execute(
                    "SELECT COUNT(*) FROM marts.fct_rdd_municipal_panel"
                ).fetchone()
                loaded["marts.fct_rdd_municipal_panel"] = int(rdd_cnt[0]) if rdd_cnt else 0

    logger.info("Built Wave 4 DuckDB marts: %s", loaded)
    return loaded
