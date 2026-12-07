"""DuckDB analytical marts builder consuming staging Parquet files."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.author_resolution import resolve_authors_to_tse
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


def _register_parquet_table(
    db_manager: DuckDBManager,
    schema_name: str,
    table_name: str,
    parquet_path: Path,
) -> int:
    """Load a staging Parquet file into a DuckDB table using parameterized path binding."""
    with db_manager.connect() as conn:
        conn.execute(
            f"CREATE OR REPLACE TABLE {schema_name}.{table_name} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )
        count_row = conn.execute(f"SELECT COUNT(*) FROM {schema_name}.{table_name}").fetchone()
    return int(count_row[0]) if count_row else 0


def build_wave1_marts(settings: Settings) -> dict[str, int]:
    """Load staging Parquet tables into DuckDB and build Wave 1 curated analytical marts."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    staging_files = {
        "ibge_municipalities": settings.staging_dir / "ibge_municipalities.parquet",
        "ibge_population_annual": settings.staging_dir / "ibge_population_annual.parquet",
        "parliamentarians": settings.staging_dir / "parliamentarians.parquet",
        "emendas_pix": settings.staging_dir / "emendas_pix.parquet",
        "cgu_amendments": settings.staging_dir / "cgu_amendments.parquet",
        "cgu_favorecidos": settings.staging_dir / "cgu_favorecidos.parquet",
        "tse_votes_municipality": settings.staging_dir / "tse_votes_municipality.parquet",
    }

    loaded: dict[str, int] = {}
    for table_name, parquet_path in staging_files.items():
        if parquet_path.exists():
            loaded[f"staging.{table_name}"] = _register_parquet_table(
                db_manager, "staging", table_name, parquet_path
            )

    with db_manager.connect() as conn:
        # 1. Dimension: Municipalities (with IBGE population tiers)
        if "staging.ibge_municipalities" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.dim_municipalities AS
                SELECT
                    ibge_code,
                    municipality_name,
                    municipality_name_norm,
                    uf,
                    uf_name,
                    region,
                    municipality_key,
                    COALESCE(population_latest, population_2022) AS population_reference,
                    population_2022,
                    population_latest,
                    population_latest_year,
                    CASE
                        WHEN COALESCE(population_latest, population_2022) <= 10000
                            THEN 'micro_up_to_10k'
                        WHEN COALESCE(population_latest, population_2022) <= 50000
                            THEN 'small_10k_to_50k'
                        WHEN COALESCE(population_latest, population_2022) <= 100000
                            THEN 'medium_50k_to_100k'
                        WHEN COALESCE(population_latest, population_2022) <= 500000
                            THEN 'large_100k_to_500k'
                        ELSE 'metropolis_over_500k'
                    END AS population_tier
                FROM staging.ibge_municipalities
                """
            )
            loaded["marts.dim_municipalities"] = int(
                conn.execute("SELECT COUNT(*) FROM marts.dim_municipalities").fetchone()[0]
            )

        # 2. Dimension: Parliamentarians
        if "staging.parliamentarians" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.dim_parliamentarians AS
                SELECT * FROM staging.parliamentarians
                """
            )
            loaded["marts.dim_parliamentarians"] = int(
                conn.execute("SELECT COUNT(*) FROM marts.dim_parliamentarians").fetchone()[0]
            )

        # 3. Fact: Emendas Pix (Transferegov)
        if "staging.emendas_pix" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_emendas_pix AS
                SELECT
                    e.*,
                    m.municipality_name,
                    m.region,
                    m.population_reference,
                    m.population_tier
                FROM staging.emendas_pix AS e
                LEFT JOIN marts.dim_municipalities AS m
                    ON e.ibge_code = m.ibge_code
                """
            )
            loaded["marts.fct_emendas_pix"] = int(
                conn.execute("SELECT COUNT(*) FROM marts.fct_emendas_pix").fetchone()[0]
            )

        # 4. Fact: Consolidated Parliamentary Amendments (CGU)
        if "staging.cgu_amendments" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_amendments AS
                SELECT
                    c.*,
                    m.municipality_name,
                    m.region,
                    m.population_reference,
                    m.population_tier
                FROM staging.cgu_amendments AS c
                LEFT JOIN marts.dim_municipalities AS m
                    ON c.ibge_code = m.ibge_code
                """
            )
            loaded["marts.fct_amendments"] = int(
                conn.execute("SELECT COUNT(*) FROM marts.fct_amendments").fetchone()[0]
            )

        # 4b. Fact: CGU Amendments by Beneficiary/Recipient (PorFavorecido)
        if "staging.cgu_favorecidos" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_amendments_favorecidos AS
                SELECT
                    f.*,
                    m.municipality_name,
                    m.region,
                    m.population_reference,
                    m.population_tier
                FROM staging.cgu_favorecidos AS f
                LEFT JOIN marts.dim_municipalities AS m
                    ON f.ibge_code = m.ibge_code
                """
            )
            fav_cnt = conn.execute(
                "SELECT COUNT(*) FROM marts.fct_amendments_favorecidos"
            ).fetchone()
            loaded["marts.fct_amendments_favorecidos"] = int(fav_cnt[0]) if fav_cnt else 0

        # 5. Fact: Electoral Votes by Municipality (TSE) with vote share per candidate
        if "staging.tse_votes_municipality" in loaded:
            conn.execute(
                """
                CREATE OR REPLACE TABLE marts.fct_electoral_votes AS
                WITH aggregated AS (
                    SELECT
                        election_year,
                        office,
                        uf,
                        ibge_code,
                        candidate_name_norm,
                        ballot_name_norm,
                        party,
                        SUM(valid_votes) AS municipality_votes
                    FROM staging.tse_votes_municipality
                    WHERE ibge_code IS NOT NULL
                    GROUP BY ALL
                ),
                totals AS (
                    SELECT
                        election_year,
                        office,
                        uf,
                        candidate_name_norm,
                        SUM(municipality_votes) AS candidate_total_votes
                    FROM aggregated
                    GROUP BY ALL
                )
                SELECT
                    a.election_year,
                    a.office,
                    a.uf,
                    a.ibge_code,
                    a.candidate_name_norm,
                    a.ballot_name_norm,
                    a.party,
                    a.municipality_votes,
                    t.candidate_total_votes,
                    CASE
                        WHEN t.candidate_total_votes > 0
                        THEN CAST(a.municipality_votes AS DOUBLE) / t.candidate_total_votes
                        ELSE 0.0
                    END AS municipality_vote_share
                FROM aggregated AS a
                INNER JOIN totals AS t
                    ON a.election_year = t.election_year
                    AND a.office = t.office
                    AND a.uf = t.uf
                    AND a.candidate_name_norm = t.candidate_name_norm
                """
            )
            loaded["marts.fct_electoral_votes"] = int(
                conn.execute("SELECT COUNT(*) FROM marts.fct_electoral_votes").fetchone()[0]
            )

        # 6. Unified Municipality-Year Funding Mart (primary base for anomaly & prescriptive)
        funding_sources: list[str] = []
        if "marts.fct_emendas_pix" in loaded:
            funding_sources.append(
                """
                SELECT
                    'transferegov_pix' AS source_system,
                    fiscal_year,
                    ibge_code,
                    author_name_norm,
                    amount_total_brl AS amount_brl,
                    amount_total_brl AS pix_amount_brl
                FROM marts.fct_emendas_pix
                WHERE fiscal_year IS NOT NULL AND ibge_code IS NOT NULL AND amount_total_brl > 0
                """
            )
        if "marts.fct_amendments" in loaded:
            funding_sources.append(
                """
                SELECT
                    'cgu_amendments' AS source_system,
                    fiscal_year,
                    ibge_code,
                    author_name_norm,
                    GREATEST(amount_committed_brl, amount_paid_brl) AS amount_brl,
                    CASE
                        WHEN is_emenda_pix THEN GREATEST(amount_committed_brl, amount_paid_brl)
                        ELSE 0.0
                    END AS pix_amount_brl
                FROM marts.fct_amendments
                WHERE fiscal_year IS NOT NULL AND ibge_code IS NOT NULL
                    AND GREATEST(amount_committed_brl, amount_paid_brl) > 0
                """
            )

        if funding_sources and "marts.dim_municipalities" in loaded:
            union_sql = " UNION ALL ".join(funding_sources)
            has_annual_pop = "staging.ibge_population_annual" in loaded
            pop_join = (
                """
                LEFT JOIN staging.ibge_population_annual AS pop_yr
                    ON agg.ibge_code = pop_yr.ibge_code AND agg.fiscal_year = pop_yr.year
                """
                if has_annual_pop
                else ""
            )
            pop_expr = (
                "COALESCE(pop_yr.population, m.population_reference)"
                if has_annual_pop
                else "m.population_reference"
            )
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE marts.fct_municipality_year_funding AS
                WITH base AS (
                    {union_sql}
                ),
                author_totals AS (
                    SELECT
                        source_system,
                        fiscal_year,
                        ibge_code,
                        COALESCE(author_name_norm, 'UNKNOWN') AS author_key,
                        SUM(amount_brl) AS author_amount_brl
                    FROM base
                    GROUP BY ALL
                ),
                muni_totals AS (
                    SELECT
                        source_system,
                        fiscal_year,
                        ibge_code,
                        SUM(amount_brl) AS amount_brl,
                        SUM(pix_amount_brl) AS pix_amount_brl,
                        COUNT(*) AS amendment_count,
                        COUNT(DISTINCT author_name_norm) AS distinct_authors
                    FROM base
                    GROUP BY ALL
                ),
                hhi_calc AS (
                    SELECT
                        a.source_system,
                        a.fiscal_year,
                        a.ibge_code,
                        SUM(POWER(a.author_amount_brl / NULLIF(t.amount_brl, 0), 2)) AS author_hhi
                    FROM author_totals AS a
                    INNER JOIN muni_totals AS t
                        ON a.source_system = t.source_system
                        AND a.fiscal_year = t.fiscal_year
                        AND a.ibge_code = t.ibge_code
                    GROUP BY ALL
                )
                SELECT
                    agg.source_system,
                    agg.fiscal_year,
                    agg.ibge_code,
                    m.municipality_name,
                    m.uf,
                    m.region,
                    {pop_expr} AS population,
                    agg.amount_brl,
                    agg.pix_amount_brl,
                    CASE
                        WHEN agg.amount_brl > 0 THEN agg.pix_amount_brl / agg.amount_brl
                        ELSE 0.0
                    END AS pix_share,
                    agg.amendment_count,
                    agg.distinct_authors,
                    COALESCE(h.author_hhi, 1.0) AS author_hhi
                FROM muni_totals AS agg
                INNER JOIN marts.dim_municipalities AS m
                    ON agg.ibge_code = m.ibge_code
                LEFT JOIN hhi_calc AS h
                    ON agg.source_system = h.source_system
                    AND agg.fiscal_year = h.fiscal_year
                    AND agg.ibge_code = h.ibge_code
                {pop_join}
                """
            )
            row_cnt = conn.execute(
                "SELECT COUNT(*) FROM marts.fct_municipality_year_funding"
            ).fetchone()
            loaded["marts.fct_municipality_year_funding"] = int(row_cnt[0]) if row_cnt else 0

        # 7. Canonical Author -> TSE Resolution & Author-Municipality-Year ("Emendas sem Voto")
        if funding_sources and "marts.dim_municipalities" in loaded:
            union_sql = " UNION ALL ".join(funding_sources)
            has_votes = "marts.fct_electoral_votes" in loaded
            if has_votes:
                author_rows = conn.execute(
                    f"""
                    WITH base AS (
                        {union_sql}
                    )
                    SELECT DISTINCT author_name_norm
                    FROM base
                    WHERE author_name_norm IS NOT NULL AND author_name_norm <> ''
                    """
                ).fetchall()
                authors = [str(r[0]) for r in author_rows]
                parl_df = (
                    pl.from_arrow(
                        conn.sql(
                            "SELECT name, full_name, name_norm FROM marts.dim_parliamentarians"
                        ).to_arrow_table()
                    )
                    if "marts.dim_parliamentarians" in loaded
                    else None
                )
                tse_cand_df = pl.from_arrow(
                    conn.sql(
                        """
                        SELECT DISTINCT candidate_name_norm, ballot_name_norm
                        FROM marts.fct_electoral_votes
                        """
                    ).to_arrow_table()
                )
                assert isinstance(tse_cand_df, pl.DataFrame)
                author_map_df = resolve_authors_to_tse(
                    authors,
                    parl_df if isinstance(parl_df, pl.DataFrame) else None,
                    tse_cand_df,
                )
                conn.register("_author_map_df", author_map_df)
                conn.execute(
                    """
                    CREATE OR REPLACE TABLE marts.dim_author_electoral_map AS
                    SELECT * FROM _author_map_df
                    """
                )
                conn.unregister("_author_map_df")
                loaded["marts.dim_author_electoral_map"] = author_map_df.height

                conn.execute(
                    f"""
                    CREATE OR REPLACE TABLE marts.fct_author_municipality_year AS
                    WITH base AS (
                        {union_sql}
                    ),
                    author_muni AS (
                        SELECT
                            source_system,
                            fiscal_year,
                            author_name_norm,
                            ibge_code,
                            SUM(amount_brl) AS amount_brl,
                            COUNT(*) AS amendment_count
                        FROM base
                        WHERE author_name_norm IS NOT NULL AND author_name_norm <> ''
                        GROUP BY ALL
                    ),
                    author_year_totals AS (
                        SELECT
                            source_system,
                            fiscal_year,
                            author_name_norm,
                            SUM(amount_brl) AS author_total_brl
                        FROM author_muni
                        GROUP BY ALL
                    ),
                    candidate_muni_votes AS (
                        SELECT
                            ibge_code,
                            candidate_name_norm,
                            MAX(municipality_votes) AS municipality_votes,
                            MAX(municipality_vote_share) AS municipality_vote_share
                        FROM marts.fct_electoral_votes
                        GROUP BY ALL
                    )
                    SELECT
                        am.source_system,
                        am.fiscal_year,
                        am.author_name_norm,
                        COALESCE(amap.author_type, 'individual') AS author_type,
                        COALESCE(amap.author_matched_tse, FALSE) AS author_matched_tse,
                        COALESCE(amap.match_confidence, 0.0) AS match_confidence,
                        COALESCE(amap.match_method, 'unmatched') AS match_method,
                        amap.matched_tse_name,
                        am.ibge_code,
                        m.municipality_name,
                        m.uf,
                        m.region,
                        am.amount_brl,
                        am.amendment_count,
                        am.amount_brl / NULLIF(ayt.author_total_brl, 0)
                            AS municipality_amount_share,
                        COALESCE(v.municipality_votes, 0) AS municipality_votes,
                        COALESCE(v.municipality_vote_share, 0.0) AS municipality_vote_share
                    FROM author_muni AS am
                    INNER JOIN author_year_totals AS ayt
                        ON am.source_system = ayt.source_system
                        AND am.fiscal_year = ayt.fiscal_year
                        AND am.author_name_norm = ayt.author_name_norm
                    INNER JOIN marts.dim_municipalities AS m
                        ON am.ibge_code = m.ibge_code
                    LEFT JOIN marts.dim_author_electoral_map AS amap
                        ON am.author_name_norm = amap.author_name_norm
                    LEFT JOIN candidate_muni_votes AS v
                        ON am.ibge_code = v.ibge_code
                        AND amap.matched_tse_name = v.candidate_name_norm
                    """
                )
                auth_cnt = conn.execute(
                    "SELECT COUNT(*) FROM marts.fct_author_municipality_year"
                ).fetchone()
                loaded["marts.fct_author_municipality_year"] = int(auth_cnt[0]) if auth_cnt else 0

    logger.info("Built Wave 1 DuckDB marts: %s", loaded)
    return loaded
