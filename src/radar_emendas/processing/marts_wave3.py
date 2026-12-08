"""Wave 3 DuckDB analytical marts builder (corporate QSA/CNAEs & campaign finance)."""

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


def build_wave3_marts(settings: Settings) -> dict[str, int]:
    """Load Wave 3 staging Parquet files and build corporate/campaign-match DuckDB marts."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    staging_files = {
        "rfb_companies": settings.staging_dir / "rfb_companies.parquet",
        "rfb_cnaes": settings.staging_dir / "rfb_cnaes.parquet",
        "rfb_qsa": settings.staging_dir / "rfb_qsa.parquet",
        "tse_campaign_links": settings.staging_dir / "tse_campaign_links.parquet",
    }

    loaded: dict[str, int] = {}
    for table_name, parquet_path in staging_files.items():
        if parquet_path.exists():
            loaded[f"staging.{table_name}"] = _register_parquet_table(
                db_manager, "staging", table_name, parquet_path
            )

    with db_manager.connect() as conn:
        if "staging.rfb_companies" in loaded:
            conn.execute(
                "CREATE OR REPLACE TABLE marts.dim_companies AS SELECT * FROM staging.rfb_companies"
            )
            loaded["marts.dim_companies"] = loaded["staging.rfb_companies"]
        if "staging.rfb_cnaes" in loaded:
            conn.execute(
                "CREATE OR REPLACE TABLE marts.dim_company_cnaes AS SELECT * FROM staging.rfb_cnaes"
            )
            loaded["marts.dim_company_cnaes"] = loaded["staging.rfb_cnaes"]
        if "staging.rfb_qsa" in loaded:
            conn.execute(
                "CREATE OR REPLACE TABLE marts.dim_company_qsa AS SELECT * FROM staging.rfb_qsa"
            )
            loaded["marts.dim_company_qsa"] = loaded["staging.rfb_qsa"]
        if "staging.tse_campaign_links" in loaded:
            conn.execute(
                "CREATE OR REPLACE TABLE marts.fct_tse_campaign_links AS "
                "SELECT * FROM staging.tse_campaign_links"
            )
            loaded["marts.fct_tse_campaign_links"] = loaded["staging.tse_campaign_links"]

        has_fav = bool(
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'marts' AND table_name = 'fct_amendments_favorecidos'"
            ).fetchall()
        )
        has_campaign = "marts.fct_tse_campaign_links" in loaded
        has_qsa = "marts.dim_company_qsa" in loaded
        has_comp = "marts.dim_companies" in loaded

        if has_campaign and (has_comp or has_fav):
            match_queries: list[str] = []

            if has_fav:
                match_queries.append(
                    """
                    SELECT DISTINCT
                        fav.favorecido_cnpj AS supplier_cnpj,
                        t.candidate_name_norm,
                        t.candidate_uf,
                        t.party,
                        t.election_year,
                        t.link_role,
                        t.counterparty_name_norm,
                        t.total_amount_brl AS campaign_amount_brl,
                        1.0::DOUBLE AS match_confidence,
                        'exact_cnpj' AS match_method
                    FROM (
                        SELECT DISTINCT favorecido_cnpj
                        FROM marts.fct_amendments_favorecidos
                        WHERE favorecido_cnpj IS NOT NULL
                    ) AS fav
                    INNER JOIN marts.fct_tse_campaign_links AS t
                        ON fav.favorecido_cnpj = t.counterparty_cnpj
                    """
                )

            if has_qsa:
                # Never hard-join masked QSA CPFs solely by name: require middle6 + name_norm
                match_queries.append(
                    """
                    SELECT DISTINCT
                        q.cnpj AS supplier_cnpj,
                        t.candidate_name_norm,
                        t.candidate_uf,
                        t.party,
                        t.election_year,
                        t.link_role,
                        t.counterparty_name_norm,
                        t.total_amount_brl AS campaign_amount_brl,
                        0.98::DOUBLE AS match_confidence,
                        'masked_cpf_and_name' AS match_method
                    FROM marts.dim_company_qsa AS q
                    INNER JOIN marts.fct_tse_campaign_links AS t
                        ON q.partner_cpf_middle6 IS NOT NULL
                        AND t.counterparty_cpf_middle6 IS NOT NULL
                        AND q.partner_cpf_middle6 = t.counterparty_cpf_middle6
                        AND q.partner_name_norm = t.counterparty_name_norm
                    """
                )
                match_queries.append(
                    """
                    SELECT DISTINCT
                        q.cnpj AS supplier_cnpj,
                        t.candidate_name_norm,
                        t.candidate_uf,
                        t.party,
                        t.election_year,
                        t.link_role,
                        t.counterparty_name_norm,
                        t.total_amount_brl AS campaign_amount_brl,
                        1.0::DOUBLE AS match_confidence,
                        'qsa_partner_cnpj' AS match_method
                    FROM marts.dim_company_qsa AS q
                    INNER JOIN marts.fct_tse_campaign_links AS t
                        ON q.partner_cnpj IS NOT NULL
                        AND t.counterparty_cnpj IS NOT NULL
                        AND q.partner_cnpj = t.counterparty_cnpj
                    """
                )

            if match_queries:
                union_sql = " UNION ALL ".join(match_queries)
                conn.execute(
                    f"CREATE OR REPLACE TABLE marts.fct_supplier_campaign_matches AS {union_sql}"
                )
                m_cnt = conn.execute(
                    "SELECT COUNT(*) FROM marts.fct_supplier_campaign_matches"
                ).fetchone()
                loaded["marts.fct_supplier_campaign_matches"] = int(m_cnt[0]) if m_cnt else 0

    logger.info("Built Wave 3 DuckDB marts: %s", loaded)
    return loaded
