"""Wave 3 corporate & campaign finance network feature pipeline."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.modeling.graph import EntityEdge, compute_network_metrics
from radar_emendas.modeling.nlp import compute_cnae_text_alignment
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


def _compute_age_days(opening_date_str: str | None, ref_date: date | None = None) -> int | None:
    if not opening_date_str:
        return None
    try:
        opened = date.fromisoformat(opening_date_str[:10])
    except ValueError:
        return None
    reference = ref_date or date.today()
    return max((reference - opened).days, 0)


def run_wave3_graph_pipeline(settings: Settings) -> dict[str, int]:
    """Build directed corporate/campaign network, compute igraph metrics & all-CNAE alignment."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    if not _table_exists(db_manager, "marts", "dim_companies"):
        logger.warning("marts.dim_companies not found; skipping Wave 3 graph pipeline.")
        return {}

    companies_df = db_manager.query_polars("SELECT * FROM marts.dim_companies")
    target_cnpjs = set(companies_df["cnpj"].to_list())
    if not target_cnpjs:
        return {}

    edges: list[EntityEdge] = []
    entity_states: dict[str, set[str]] = defaultdict(set)
    supplier_amounts: dict[str, float] = defaultdict(float)

    if _table_exists(db_manager, "marts", "fct_amendments_favorecidos"):
        fav_rows = db_manager.query_fetchall(
            """
            SELECT
                COALESCE(author_name_norm, 'UNKNOWN') AS author_name_norm,
                favorecido_cnpj,
                uf,
                SUM(amount_received_brl) AS total_brl
            FROM marts.fct_amendments_favorecidos
            WHERE favorecido_cnpj IS NOT NULL
            GROUP BY ALL
            """
        )
        for author, cnpj, uf, total_brl in fav_rows:
            if cnpj not in target_cnpjs:
                continue
            sup_node = f"CNPJ:{cnpj}"
            edges.append(
                EntityEdge(
                    source_id=f"PARL:{author}",
                    source_type="parliamentarian",
                    target_id=sup_node,
                    target_type="supplier_cnpj",
                    relation="funded_via_amendment",
                    weight_brl=max(float(total_brl or 0.0), 0.0),
                    match_confidence=1.0,
                )
            )
            supplier_amounts[cnpj] += float(total_brl or 0.0)
            if uf:
                entity_states[sup_node].add(str(uf))

    if _table_exists(db_manager, "marts", "dim_company_qsa"):
        qsa_rows = db_manager.query_fetchall(
            """
            SELECT DISTINCT cnpj, partner_name_norm, partner_cpf_middle6, partner_cnpj
            FROM marts.dim_company_qsa
            WHERE partner_name_norm IS NOT NULL
            """
        )
        for cnpj, p_name, p_mid6, p_cnpj in qsa_rows:
            if cnpj not in target_cnpjs:
                continue
            if p_cnpj:
                partner_node = f"CNPJ:{p_cnpj}"
            elif p_mid6:
                partner_node = f"QSA:{p_name}:{p_mid6}"
            else:
                partner_node = f"QSA:{p_name}"
            edges.append(
                EntityEdge(
                    source_id=partner_node,
                    source_type="partner_qsa",
                    target_id=f"CNPJ:{cnpj}",
                    target_type="supplier_cnpj",
                    relation="qsa_partner_of",
                    weight_brl=0.0,
                    match_confidence=1.0,
                )
            )

    direct_campaign_links: dict[str, int] = defaultdict(int)
    qsa_campaign_links: dict[str, int] = defaultdict(int)
    if _table_exists(db_manager, "marts", "fct_supplier_campaign_matches"):
        camp_rows = db_manager.query_fetchall(
            """
            SELECT
                supplier_cnpj,
                candidate_name_norm,
                link_role,
                counterparty_name_norm,
                campaign_amount_brl,
                match_confidence,
                match_method
            FROM marts.fct_supplier_campaign_matches
            """
        )
        for sup_cnpj, cand_name, role, cp_name, camp_brl, conf, method in camp_rows:
            if sup_cnpj not in target_cnpjs:
                continue
            sup_node = f"CNPJ:{sup_cnpj}"
            cand_node = f"PARL:{cand_name}"
            if method == "exact_cnpj":
                direct_campaign_links[sup_cnpj] += 1
                donor_node = f"CAMP:{sup_cnpj}:{role}"
            else:
                qsa_campaign_links[sup_cnpj] += 1
                donor_node = f"CAMP:{cp_name}"
            edges.append(
                EntityEdge(
                    source_id=sup_node,
                    source_type="supplier_cnpj",
                    target_id=donor_node,
                    target_type="campaign_donor",
                    relation=f"campaign_{role}",
                    weight_brl=max(float(camp_brl or 0.0), 0.0),
                    match_confidence=float(conf),
                )
            )
            edges.append(
                EntityEdge(
                    source_id=donor_node,
                    source_type="campaign_donor",
                    target_id=cand_node,
                    target_type="parliamentarian",
                    relation=f"financed_{role}",
                    weight_brl=max(float(camp_brl or 0.0), 0.0),
                    match_confidence=float(conf),
                )
            )

    # All-CNAE alignment against workplan/amendment texts for each enriched CNPJ
    cnaes_by_cnpj: dict[str, list[str]] = defaultdict(list)
    if _table_exists(db_manager, "marts", "dim_company_cnaes"):
        for cnpj, desc in db_manager.query_fetchall(
            "SELECT cnpj, cnae_description FROM marts.dim_company_cnaes"
        ):
            if desc:
                cnaes_by_cnpj[str(cnpj)].append(str(desc))

    texts_by_cnpj: dict[str, list[str]] = defaultdict(list)
    if _table_exists(db_manager, "marts", "fct_workplans_unified"):
        for cnpj, obj_txt in db_manager.query_fetchall(
            """
            SELECT beneficiary_cnpj, object_text
            FROM marts.fct_workplans_unified
            WHERE beneficiary_cnpj IS NOT NULL AND object_text IS NOT NULL
            """
        ):
            if cnpj in target_cnpjs:
                texts_by_cnpj[str(cnpj)].append(str(obj_txt))

    if _table_exists(db_manager, "marts", "fct_amendments_favorecidos"):
        for cnpj, fav_name, nat in db_manager.query_fetchall(
            """
            SELECT DISTINCT favorecido_cnpj, favorecido_name, legal_nature
            FROM marts.fct_amendments_favorecidos
            WHERE favorecido_cnpj IS NOT NULL
            """
        ):
            if cnpj in target_cnpjs and not texts_by_cnpj[str(cnpj)]:
                texts_by_cnpj[str(cnpj)].append(f"{fav_name or ''} {nat or ''}".strip())

    # Materialize edges table
    edge_records = [edge.model_dump() for edge in edges]
    edge_df = pl.DataFrame(
        edge_records,
        schema={
            "source_id": pl.String,
            "source_type": pl.String,
            "target_id": pl.String,
            "target_type": pl.String,
            "relation": pl.String,
            "weight_brl": pl.Float64,
            "match_confidence": pl.Float64,
        },
    )
    edges_parquet = settings.features_dir / "network_edges.parquet"
    edge_df.write_parquet(edges_parquet)
    with db_manager.connect() as conn:
        conn.execute(
            """
            CREATE OR REPLACE TABLE features.network_edges AS
            SELECT * FROM read_parquet(?)
            """,
            [str(edges_parquet)],
        )

    summaries = compute_network_metrics(edges, entity_states=entity_states)
    summary_by_node = {item.entity_id: item for item in summaries}

    risk_rows: list[dict[str, object]] = []
    for comp in companies_df.iter_rows(named=True):
        cnpj = str(comp["cnpj"])
        node_id = f"CNPJ:{cnpj}"
        net = summary_by_node.get(node_id)
        cnae_sim = compute_cnae_text_alignment(
            texts_by_cnpj.get(cnpj, []),
            cnaes_by_cnpj.get(cnpj, []),
        )
        risk_rows.append(
            {
                "cnpj": cnpj,
                "razao_social": comp.get("razao_social"),
                "uf": comp.get("uf"),
                "opening_date": comp.get("opening_date"),
                "company_age_days": _compute_age_days(comp.get("opening_date")),
                "share_capital_brl": comp.get("share_capital_brl"),
                "secondary_cnaes_count": comp.get("secondary_cnaes_count"),
                "total_received_brl": round(supplier_amounts.get(cnpj, 0.0), 2),
                "community_id": net.community_id if net else -1,
                "pagerank": net.pagerank if net else 0.0,
                "distinct_parliamentarians": net.distinct_parliamentarians if net else 0,
                "distinct_states": net.distinct_states if net else 0,
                "shortest_path_to_campaign_donor": (
                    net.shortest_path_to_campaign_donor if net else None
                ),
                "direct_campaign_matches": direct_campaign_links.get(cnpj, 0),
                "qsa_campaign_matches": qsa_campaign_links.get(cnpj, 0),
                "max_cnae_similarity": cnae_sim,
            }
        )

    risk_df = pl.DataFrame(
        risk_rows,
        schema={
            "cnpj": pl.String,
            "razao_social": pl.String,
            "uf": pl.String,
            "opening_date": pl.String,
            "company_age_days": pl.Int64,
            "share_capital_brl": pl.Float64,
            "secondary_cnaes_count": pl.Int32,
            "total_received_brl": pl.Float64,
            "community_id": pl.Int32,
            "pagerank": pl.Float64,
            "distinct_parliamentarians": pl.Int32,
            "distinct_states": pl.Int32,
            "shortest_path_to_campaign_donor": pl.Int32,
            "direct_campaign_matches": pl.Int32,
            "qsa_campaign_matches": pl.Int32,
            "max_cnae_similarity": pl.Float64,
        },
    )
    risk_parquet = settings.features_dir / "supplier_network_risk.parquet"
    risk_df.write_parquet(risk_parquet)
    with db_manager.connect() as conn:
        conn.execute(
            """
            CREATE OR REPLACE TABLE features.supplier_network_risk AS
            SELECT * FROM read_parquet(?)
            """,
            [str(risk_parquet)],
        )

    counts = {
        "features.network_edges": edge_df.height,
        "features.supplier_network_risk": risk_df.height,
    }
    logger.info("Materialized Wave 3 network feature tables: %s", counts)
    return counts
