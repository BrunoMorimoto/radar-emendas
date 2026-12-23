"""Unified Wave 1-4 analytical service layer independent of web/UI frameworks."""

from __future__ import annotations

import math
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, Field

from radar_emendas.analytics.metrics import (
    _build_where_clause,
    _has_table,
    build_audit_plan_from_duckdb,
)
from radar_emendas.config import Settings
from radar_emendas.prescriptive.optimizer import AuditOptimizationConstraints, AuditPlan
from radar_emendas.prescriptive.simulator import (
    ReallocationCandidate,
    ReallocationConstraints,
    ReallocationSimulationResult,
    simulate_counterfactual_reallocation,
)
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.normalization import normalize_cnpj
from radar_emendas.processing.quality import (
    CheckStatus,
    DataQualityReport,
    QualityCheckResult,
    run_data_quality_checks,
)

METHODOLOGICAL_DISCLAIMER = (
    "Sinais de atipicidade estatistica, centralidade em grafos ou dispersao de precos "
    "indicam desvios em relacao a pares estratificados e servem exclusivamente para "
    "priorizacao investigativa — nao constituem prova juridica de irregularidade."
)


class MunicipalityCohortRecord(BaseModel):
    """Fiscal-year municipality risk record across Waves 1 and 2."""

    source_system: str
    fiscal_year: int
    amount_brl: float
    amount_per_capita: float | None = None
    stratum_median_per_capita: float | None = None
    peer_per_capita_ratio: float | None = None
    modified_z_score: float | None = None
    atypicality_score: float
    risk_priority: str
    is_statistical_outlier: bool
    top_contributing_features: str | None = None
    workplans_count: int = 0
    mean_specificity_score: float | None = None
    mean_vagueness_index: float | None = None


class MunicipalityWorkplanSample(BaseModel):
    """Real workplan object text excerpt linked to a municipality."""

    fiscal_year: int
    source_system: str
    amount_brl: float
    inferred_theme: str | None = None
    vagueness_index: float | None = None
    object_text: str


class MunicipalityAuthorTransfer(BaseModel):
    """Top parliamentarian/author transfer to a municipality with TSE vote context."""

    fiscal_year: int
    author_name_norm: str
    amount_brl: float
    municipality_votes: int | None = None
    zero_vote_municipality: bool = False
    author_matched_tse: bool = False


class MunicipalityOutcomePoint(BaseModel):
    """Official municipal education, health, GDP, and labor outcome snapshot for a given year."""

    year: int
    ideb_anos_iniciais: float | None = None
    ideb_anos_finais: float | None = None
    infant_mortality_rate: float | None = None
    gdp_per_capita_brl: float | None = None
    formal_jobs_per_1k_pop: float | None = None
    avg_monthly_wage_sm: float | None = None


class MunicipalityReallocationSummary(BaseModel):
    """Baseline vs. counterfactual simulated Pix budget for a municipality."""

    baseline_brl: float
    simulated_brl: float
    delta_brl: float
    expected_outcome_gain: float
    solver_status: str


class OSINTMentionRow(BaseModel):
    """Filtered news/control-body OSINT mention with anti-homonym confidence."""

    entity_type: str
    entity_id: str
    entity_label: str
    uf: str | None = None
    title: str
    source_name: str
    source_domain: str | None = None
    published_at: str | None = None
    url: str
    mention_category: str
    match_confidence: float


class MunicipalityDossier(BaseModel):
    """Unified Wave 1-5 analytical dossier for a single Brazilian municipality."""

    ibge_code: str
    municipality_name: str
    uf: str
    region: str
    population_reference: int | None = None
    population_tier: str | None = None
    idhm_2010: float | None = None
    idhm_tier: str | None = None
    efficiency_quadrant: str | None = None
    social_progress_z: float | None = None
    sanctioned_suppliers_count: int = 0
    sanctioned_amount_brl: float = 0.0
    cohorts: list[MunicipalityCohortRecord] = Field(default_factory=list)
    outcomes: list[MunicipalityOutcomePoint] = Field(default_factory=list)
    workplan_samples: list[MunicipalityWorkplanSample] = Field(default_factory=list)
    top_authors: list[MunicipalityAuthorTransfer] = Field(default_factory=list)
    reallocation: MunicipalityReallocationSummary | None = None
    osint_mentions: list[OSINTMentionRow] = Field(default_factory=list)
    methodological_disclaimer: str = METHODOLOGICAL_DISCLAIMER


class SupplierCNAEItem(BaseModel):
    """Single CNAE activity linked to a corporate beneficiary."""

    cnae_code: str
    cnae_description: str | None = None
    is_primary: bool


class SupplierCampaignLink(BaseModel):
    """Resolved link between a supplier/partner and a 2022 federal campaign."""

    candidate_name_norm: str
    candidate_uf: str | None = None
    party: str | None = None
    election_year: int
    link_role: str
    counterparty_name_norm: str
    campaign_amount_brl: float
    match_confidence: float = Field(ge=0.0, le=1.0)
    match_method: str


class SupplierRiskListItem(BaseModel):
    """Ranked supplier network risk summary row."""

    cnpj: str
    razao_social: str | None = None
    uf: str | None = None
    total_received_brl: float
    community_id: int | None = None
    pagerank: float
    distinct_parliamentarians: int
    distinct_states: int
    shortest_path_to_campaign_donor: int | None = None
    direct_campaign_matches: int = 0
    qsa_campaign_matches: int = 0
    max_cnae_similarity: float
    red_flags_count: int = 0
    has_official_sanction: bool = False
    rfb_status: str | None = None
    flag_summary_ptbr: str | None = None
    worst_sanction_temporal_status: str | None = None
    amount_during_sanction_brl: float = 0.0
    amount_while_listed_ceis_brl: float = 0.0
    rfb_status_timing: str | None = None
    first_payment_ym: str | None = None
    last_payment_ym: str | None = None


class SupplierCoverageSummary(BaseModel):
    """Coverage ratio of RFB-enriched private CNPJs relative to all private beneficiaries."""

    enriched_cnpjs_count: int = 0
    enriched_brl: float = 0.0
    total_private_cnpjs: int = 0
    total_private_brl: float = 0.0
    coverage_pct: float = 0.0


class SupplierDossier(BaseModel):
    """Unified Wave 3 corporate, multi-CNAE, and campaign-network supplier dossier."""

    cnpj: str
    razao_social: str | None = None
    uf: str | None = None
    municipality_raw: str | None = None
    opening_date: str | None = None
    share_capital_brl: float | None = None
    porte: str | None = None
    total_received_brl: float = 0.0
    community_id: int | None = None
    pagerank: float | None = None
    distinct_parliamentarians: int = 0
    distinct_states: int = 0
    shortest_path_to_campaign_donor: int | None = None
    direct_campaign_matches: int = 0
    qsa_campaign_matches: int = 0
    max_cnae_similarity: float | None = None
    cnaes: list[SupplierCNAEItem] = Field(default_factory=list)
    campaign_matches: list[SupplierCampaignLink] = Field(default_factory=list)
    has_official_sanction: bool = False
    rfb_status: str | None = None
    rfb_status_date: str | None = None
    rfb_status_reason: str | None = None
    rfb_status_timing: str | None = None
    first_payment_ym: str | None = None
    last_payment_ym: str | None = None
    red_flags_count: int = 0
    flag_summary_ptbr: str | None = None
    sanction_registries: str | None = None
    sanction_temporal_status: str | None = None
    sanction_start_date: str | None = None
    sanction_first_seen_date: str | None = None
    amount_during_sanction_brl: float = 0.0
    amount_while_listed_ceis_brl: float = 0.0
    has_pre_payment_shared_partner: bool = False
    is_critical_rfb_status_flag: bool = False
    is_capital_mismatch_flag: bool = False
    is_young_company_flag: bool = False
    is_shared_partner_flag: bool = False
    is_shared_address_flag: bool = False
    is_shared_phone_flag: bool = False
    is_umbrella_cnae_flag: bool = False
    is_single_parliamentarian_flag: bool = False
    osint_mentions: list[OSINTMentionRow] = Field(default_factory=list)
    methodological_disclaimer: str = METHODOLOGICAL_DISCLAIMER


class EventStudySeriesRow(BaseModel):
    """Single relative-time Event-Study DiD point stored in DuckDB."""

    outcome_col: str
    treatment_col: str
    reference_event_time: int
    event_time: int
    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_obs: int
    n_units: int
    pre_trend_wald_stat: float | None = None
    pre_trend_pvalue: float | None = None
    parallel_trends_pass: bool | None = None
    methodological_note: str


class CATESummaryRow(BaseModel):
    """Stratified Conditional Average Treatment Effect summary row."""

    outcome_col: str
    stratum_col: str
    stratum_value: str
    n_units: int
    n_obs: int
    att_estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float


class RDDResultRow(BaseModel):
    """Close-election sharp RDD summary stored in DuckDB."""

    outcome_col: str
    running_variable_col: str
    bandwidth: float
    polynomial_order: int
    kernel: str
    n_left: int
    n_right: int
    local_ate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float


def validate_ibge_code(ibge_code: str) -> str:
    """Validate and return a 7-digit IBGE municipality code."""
    cleaned = ibge_code.strip()
    if len(cleaned) != 7 or not cleaned.isdigit():
        raise ValueError(f"Invalid 7-digit IBGE municipality code: {ibge_code!r}.")
    return cleaned


def validate_cnpj_code(cnpj: str) -> str:
    """Validate and normalize a 14-digit Brazilian CNPJ."""
    normalized = normalize_cnpj(cnpj)
    if normalized is None:
        raise ValueError(f"Invalid 14-digit CNPJ: {cnpj!r}.")
    return normalized


def get_municipality_dossier(settings: Settings, ibge_code: str) -> MunicipalityDossier | None:
    """Assemble a unified Wave 1-4 dossier for a single municipality."""
    code = validate_ibge_code(ibge_code)
    if not _has_table(settings, "marts", "dim_municipalities"):
        return None

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        muni_rows = conn.execute(
            """
            SELECT ibge_code, municipality_name, uf, region, population_reference, population_tier
            FROM marts.dim_municipalities
            WHERE ibge_code = ?
            """,
            [code],
        ).fetchall()
        if not muni_rows:
            return None
        m = muni_rows[0]

        cohorts: list[MunicipalityCohortRecord] = []
        has_risk = _has_table(settings, "features", "municipality_risk_profile")
        has_scored = _has_table(settings, "features", "municipality_year_scored")
        if has_risk:
            cohort_rows = conn.execute(
                """
                SELECT
                    source_system, fiscal_year, amount_brl, amount_per_capita,
                    stratum_median, modified_z_score,
                    atypicality_score, risk_priority, is_statistical_outlier,
                    top_contributing_features, COALESCE(workplans_count, 0),
                    mean_specificity_score, mean_vagueness_index
                FROM features.municipality_risk_profile
                WHERE ibge_code = ?
                ORDER BY fiscal_year DESC, source_system ASC
                """,
                [code],
            ).fetchall()
        elif has_scored:
            cohort_rows = conn.execute(
                """
                SELECT
                    source_system, fiscal_year, amount_brl, amount_per_capita,
                    stratum_median, modified_z_score,
                    atypicality_score, risk_priority, is_statistical_outlier,
                    top_contributing_features, 0, NULL, NULL
                FROM features.municipality_year_scored
                WHERE ibge_code = ?
                ORDER BY fiscal_year DESC, source_system ASC
                """,
                [code],
            ).fetchall()
        else:
            cohort_rows = []

        for r in cohort_rows:
            amount_pc = float(r[3]) if r[3] is not None else None
            stratum_med = float(r[4]) if r[4] is not None else None
            stratum_median_pc = (
                round(max(math.expm1(stratum_med), 0.0), 2) if stratum_med is not None else None
            )
            peer_ratio = (
                round(amount_pc / stratum_median_pc, 2)
                if (
                    amount_pc is not None
                    and stratum_median_pc is not None
                    and stratum_median_pc > 0.0
                )
                else None
            )
            cohorts.append(
                MunicipalityCohortRecord(
                    source_system=str(r[0]),
                    fiscal_year=int(r[1]),
                    amount_brl=float(r[2]),
                    amount_per_capita=amount_pc,
                    stratum_median_per_capita=stratum_median_pc,
                    peer_per_capita_ratio=peer_ratio,
                    modified_z_score=float(r[5]) if r[5] is not None else None,
                    atypicality_score=float(r[6]),
                    risk_priority=str(r[7]),
                    is_statistical_outlier=bool(r[8]),
                    top_contributing_features=str(r[9]) if r[9] is not None else None,
                    workplans_count=int(r[10] or 0),
                    mean_specificity_score=float(r[11]) if r[11] is not None else None,
                    mean_vagueness_index=float(r[12]) if r[12] is not None else None,
                )
            )

        idhm_val: float | None = None
        idhm_tier_val: str | None = None
        if _has_table(settings, "marts", "dim_municipality_idhm"):
            idhm_rows = conn.execute(
                """
                SELECT idhm_2010, idhm_tier
                FROM marts.dim_municipality_idhm
                WHERE ibge_code = ?
                """,
                [code],
            ).fetchall()
            if idhm_rows:
                idhm_val = float(idhm_rows[0][0]) if idhm_rows[0][0] is not None else None
                idhm_tier_val = str(idhm_rows[0][1]) if idhm_rows[0][1] is not None else None

        outcomes: list[MunicipalityOutcomePoint] = []
        if _has_table(settings, "marts", "fct_municipal_outcomes"):
            cols = {
                str(r[0])
                for r in conn.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'marts' AND table_name = 'fct_municipal_outcomes'
                    """
                ).fetchall()
            }
            gdp_expr = (
                "gdp_per_capita_brl"
                if "gdp_per_capita_brl" in cols
                else "CAST(NULL AS DOUBLE) AS gdp_per_capita_brl"
            )
            jobs_expr = (
                "formal_jobs_per_1k_pop"
                if "formal_jobs_per_1k_pop" in cols
                else "CAST(NULL AS DOUBLE) AS formal_jobs_per_1k_pop"
            )
            wage_expr = (
                "avg_monthly_wage_sm"
                if "avg_monthly_wage_sm" in cols
                else "CAST(NULL AS DOUBLE) AS avg_monthly_wage_sm"
            )
            out_rows = conn.execute(
                f"""
                SELECT
                    year, ideb_anos_iniciais, ideb_anos_finais, infant_mortality_rate,
                    {gdp_expr}, {jobs_expr}, {wage_expr}
                FROM marts.fct_municipal_outcomes
                WHERE ibge_code = ?
                ORDER BY year ASC
                """,
                [code],
            ).fetchall()
            for r in out_rows:
                outcomes.append(
                    MunicipalityOutcomePoint(
                        year=int(r[0]),
                        ideb_anos_iniciais=float(r[1]) if r[1] is not None else None,
                        ideb_anos_finais=float(r[2]) if r[2] is not None else None,
                        infant_mortality_rate=float(r[3]) if r[3] is not None else None,
                        gdp_per_capita_brl=float(r[4]) if r[4] is not None else None,
                        formal_jobs_per_1k_pop=float(r[5]) if r[5] is not None else None,
                        avg_monthly_wage_sm=float(r[6]) if r[6] is not None else None,
                    )
                )

        workplan_samples: list[MunicipalityWorkplanSample] = []
        if _has_table(settings, "features", "workplan_nlp_scored"):
            wp_rows = conn.execute(
                """
                SELECT
                    MAX(fiscal_year) AS fiscal_year,
                    ANY_VALUE(source_system) AS source_system,
                    MAX(amount_brl) AS amount_brl,
                    ANY_VALUE(inferred_theme) AS inferred_theme,
                    AVG(vagueness_index) AS vagueness_index,
                    ANY_VALUE(TRIM(object_text)) AS object_text
                FROM features.workplan_nlp_scored
                WHERE ibge_code = ?
                    AND object_text IS NOT NULL
                    AND LENGTH(TRIM(object_text)) >= 12
                    AND NOT COALESCE(is_placeholder_text, FALSE)
                GROUP BY LOWER(TRIM(object_text))
                ORDER BY MAX(amount_brl) DESC, MAX(fiscal_year) DESC
                LIMIT 6
                """,
                [code],
            ).fetchall()
            for r in wp_rows:
                workplan_samples.append(
                    MunicipalityWorkplanSample(
                        fiscal_year=int(r[0]),
                        source_system=str(r[1]),
                        amount_brl=float(r[2] or 0.0),
                        inferred_theme=str(r[3]) if r[3] is not None else None,
                        vagueness_index=float(r[4]) if r[4] is not None else None,
                        object_text=str(r[5]),
                    )
                )

        top_authors: list[MunicipalityAuthorTransfer] = []
        if _has_table(settings, "features", "author_electoral_disconnect"):
            auth_rows = conn.execute(
                """
                SELECT
                    fiscal_year,
                    author_name_norm,
                    SUM(amount_brl) AS total_amount_brl,
                    MAX(municipality_votes) AS municipality_votes,
                    BOOL_OR(COALESCE(zero_vote_municipality, FALSE)) AS zero_vote_municipality,
                    BOOL_OR(COALESCE(author_matched_tse, FALSE)) AS author_matched_tse
                FROM features.author_electoral_disconnect
                WHERE ibge_code = ?
                GROUP BY fiscal_year, author_name_norm
                ORDER BY total_amount_brl DESC, fiscal_year DESC
                LIMIT 6
                """,
                [code],
            ).fetchall()
            for r in auth_rows:
                top_authors.append(
                    MunicipalityAuthorTransfer(
                        fiscal_year=int(r[0]),
                        author_name_norm=str(r[1]),
                        amount_brl=float(r[2] or 0.0),
                        municipality_votes=int(r[3]) if r[3] is not None else None,
                        zero_vote_municipality=bool(r[4]),
                        author_matched_tse=bool(r[5]),
                    )
                )

        reallocation: MunicipalityReallocationSummary | None = None
        if _has_table(settings, "features", "counterfactual_reallocation"):
            sim_rows = conn.execute(
                """
                SELECT baseline_brl, simulated_brl, delta_brl, expected_outcome_gain, solver_status
                FROM features.counterfactual_reallocation
                WHERE ibge_code = ?
                """,
                [code],
            ).fetchall()
            if sim_rows:
                sr = sim_rows[0]
                reallocation = MunicipalityReallocationSummary(
                    baseline_brl=float(sr[0]),
                    simulated_brl=float(sr[1]),
                    delta_brl=float(sr[2]),
                    expected_outcome_gain=float(sr[3]),
                    solver_status=str(sr[4]),
                )

        eff_quad: str | None = None
        soc_z: float | None = None
        sanc_cnt = 0
        sanc_brl = 0.0
        if _has_table(settings, "features", "municipality_efficiency_matrix"):
            eff_rows = conn.execute(
                """
                SELECT
                    efficiency_quadrant,
                    social_progress_z,
                    sanctioned_suppliers_count,
                    sanctioned_amount_brl
                FROM features.municipality_efficiency_matrix
                WHERE ibge_code = ?
                """,
                [code],
            ).fetchall()
            if eff_rows:
                er = eff_rows[0]
                eff_quad = str(er[0]) if er[0] is not None else None
                soc_z = float(er[1]) if er[1] is not None else None
                sanc_cnt = int(er[2] or 0)
                sanc_brl = float(er[3] or 0.0)

    osint_mentions = get_entity_osint_mentions(settings, "municipality", code, limit=6)

    return MunicipalityDossier(
        ibge_code=str(m[0]),
        municipality_name=str(m[1]),
        uf=str(m[2]),
        region=str(m[3]),
        population_reference=int(m[4]) if m[4] is not None else None,
        population_tier=str(m[5]) if m[5] is not None else None,
        idhm_2010=idhm_val,
        idhm_tier=idhm_tier_val,
        efficiency_quadrant=eff_quad,
        social_progress_z=soc_z,
        sanctioned_suppliers_count=sanc_cnt,
        sanctioned_amount_brl=sanc_brl,
        cohorts=cohorts,
        outcomes=outcomes,
        workplan_samples=workplan_samples,
        top_authors=top_authors,
        reallocation=reallocation,
        osint_mentions=osint_mentions,
    )


def get_supplier_coverage_summary(settings: Settings) -> SupplierCoverageSummary:
    """Compute how much of total private-entity amendment BRL is covered by enriched CNPJs."""
    has_net = _has_table(settings, "features", "supplier_network_risk")
    if not has_net:
        return SupplierCoverageSummary()

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        net_row = conn.execute(
            """
            SELECT COUNT(DISTINCT cnpj), COALESCE(SUM(total_received_brl), 0.0)
            FROM features.supplier_network_risk
            """
        ).fetchone()
        enr_cnt = int(net_row[0] or 0) if net_row else 0
        enr_brl = float(net_row[1] or 0.0) if net_row else 0.0

        has_fav = _has_table(settings, "marts", "fct_amendments_favorecidos")
        if has_fav:
            priv_row = conn.execute(
                """
                WITH priv AS (
                    SELECT favorecido_cnpj AS cnpj, SUM(amount_received_brl) AS total_brl
                    FROM marts.fct_amendments_favorecidos
                    WHERE favorecido_cnpj IS NOT NULL
                        AND legal_nature IS NOT NULL
                        AND legal_nature NOT LIKE '%Público%'
                        AND legal_nature NOT LIKE '%Autarquia%'
                        AND legal_nature NOT IN (
                            'Município',
                            'Estado ou Distrito Federal',
                            'Sociedade de Economia Mista',
                            'Empresa Pública'
                        )
                    GROUP BY favorecido_cnpj
                )
                SELECT
                    COUNT(*),
                    COALESCE(SUM(p.total_brl), 0.0),
                    COUNT(s.cnpj),
                    COALESCE(SUM(CASE WHEN s.cnpj IS NOT NULL THEN p.total_brl ELSE 0.0 END), 0.0)
                FROM priv AS p
                LEFT JOIN features.supplier_network_risk AS s ON p.cnpj = s.cnpj
                """
            ).fetchone()
            if priv_row and float(priv_row[1] or 0.0) > 0.0:
                tot_cnpjs = int(priv_row[0] or 0)
                tot_brl = float(priv_row[1] or 0.0)
                matched_cnt = int(priv_row[2] or enr_cnt)
                matched_brl = float(priv_row[3] or enr_brl)
                return SupplierCoverageSummary(
                    enriched_cnpjs_count=matched_cnt or enr_cnt,
                    enriched_brl=matched_brl or enr_brl,
                    total_private_cnpjs=tot_cnpjs,
                    total_private_brl=tot_brl,
                    coverage_pct=round(100.0 * (matched_brl or enr_brl) / tot_brl, 1),
                )

        if _has_table(settings, "marts", "dim_published_metadata"):
            meta_row = conn.execute(
                """
                SELECT
                    enriched_cnpjs_count,
                    enriched_brl,
                    total_private_cnpjs,
                    total_private_brl,
                    coverage_pct
                FROM marts.dim_published_metadata
                LIMIT 1
                """
            ).fetchone()
            if meta_row and float(meta_row[3] or 0.0) > 0.0:
                return SupplierCoverageSummary(
                    enriched_cnpjs_count=int(meta_row[0] or enr_cnt),
                    enriched_brl=float(meta_row[1] or enr_brl),
                    total_private_cnpjs=int(meta_row[2] or enr_cnt),
                    total_private_brl=float(meta_row[3] or enr_brl),
                    coverage_pct=float(meta_row[4] or 0.0),
                )

    return SupplierCoverageSummary(
        enriched_cnpjs_count=enr_cnt,
        enriched_brl=enr_brl,
        total_private_cnpjs=enr_cnt,
        total_private_brl=enr_brl,
        coverage_pct=100.0 if enr_cnt > 0 else 0.0,
    )


def list_top_network_suppliers(
    settings: Settings,
    *,
    limit: int = 50,
    community_id: int | None = None,
) -> list[SupplierRiskListItem]:
    """Return top private suppliers ranked by graph PageRank and funding materiality."""
    if not _has_table(settings, "features", "supplier_network_risk"):
        return []
    where_sql, params = _build_where_clause({"community_id": community_id})
    has_flags = _has_table(settings, "features", "supplier_corporate_flags")
    params.append(int(limit))
    manager = DuckDBManager(settings.duckdb_path)
    if has_flags:
        with manager.connect(read_only=True) as conn:
            f_cols = {
                str(r[0])
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'features' AND table_name = 'supplier_corporate_flags'"
                ).fetchall()
            }
            has_chrono = {
                "worst_sanction_temporal_status",
                "amount_during_sanction_brl",
                "amount_while_listed_ceis_brl",
                "rfb_status_timing",
                "first_payment_ym",
                "last_payment_ym",
            }.issubset(f_cols)
            chrono_select = (
                """
                f.worst_sanction_temporal_status,
                COALESCE(f.amount_during_sanction_brl, 0.0),
                COALESCE(f.amount_while_listed_ceis_brl, 0.0),
                f.rfb_status_timing,
                f.first_payment_ym,
                f.last_payment_ym
                """
                if has_chrono
                else (
                    "f.worst_sanction_temporal_status, 0.0, 0.0, "
                    "CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR)"
                )
            )
            rows = conn.execute(
                f"""
                SELECT
                    s.cnpj, s.razao_social, s.uf, s.total_received_brl, s.community_id, s.pagerank,
                    s.distinct_parliamentarians, s.distinct_states,
                    s.shortest_path_to_campaign_donor,
                    s.direct_campaign_matches, s.qsa_campaign_matches, s.max_cnae_similarity,
                    COALESCE(f.red_flags_count, 0),
                    COALESCE(f.has_official_sanction, FALSE),
                    f.rfb_status,
                    f.flag_summary_ptbr,
                    {chrono_select}
                FROM features.supplier_network_risk AS s
                LEFT JOIN features.supplier_corporate_flags AS f ON s.cnpj = f.cnpj
                {where_sql.replace('community_id', 's.community_id')}
                ORDER BY s.pagerank DESC, s.total_received_brl DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            SupplierRiskListItem(
                cnpj=str(r[0]),
                razao_social=str(r[1]) if r[1] is not None else None,
                uf=str(r[2]) if r[2] is not None else None,
                total_received_brl=float(r[3] or 0.0),
                community_id=int(r[4]) if r[4] is not None else None,
                pagerank=float(r[5] or 0.0),
                distinct_parliamentarians=int(r[6] or 0),
                distinct_states=int(r[7] or 0),
                shortest_path_to_campaign_donor=int(r[8]) if r[8] is not None else None,
                direct_campaign_matches=int(r[9] or 0),
                qsa_campaign_matches=int(r[10] or 0),
                max_cnae_similarity=float(r[11] or 0.0),
                red_flags_count=int(r[12] or 0),
                has_official_sanction=bool(r[13]),
                rfb_status=str(r[14]) if r[14] is not None else None,
                flag_summary_ptbr=str(r[15]) if r[15] is not None else None,
                worst_sanction_temporal_status=str(r[16]) if r[16] is not None else None,
                amount_during_sanction_brl=float(r[17] or 0.0),
                amount_while_listed_ceis_brl=float(r[18] or 0.0),
                rfb_status_timing=str(r[19]) if r[19] is not None else None,
                first_payment_ym=str(r[20]) if r[20] is not None else None,
                last_payment_ym=str(r[21]) if r[21] is not None else None,
            )
            for r in rows
        ]

    rows = manager.query_fetchall(
        f"""
        SELECT
            cnpj, razao_social, uf, total_received_brl, community_id, pagerank,
            distinct_parliamentarians, distinct_states, shortest_path_to_campaign_donor,
            direct_campaign_matches, qsa_campaign_matches, max_cnae_similarity
        FROM features.supplier_network_risk
        {where_sql}
        ORDER BY pagerank DESC, total_received_brl DESC
        LIMIT ?
        """,
        params,
    )
    return [
        SupplierRiskListItem(
            cnpj=str(r[0]),
            razao_social=str(r[1]) if r[1] is not None else None,
            uf=str(r[2]) if r[2] is not None else None,
            total_received_brl=float(r[3] or 0.0),
            community_id=int(r[4]) if r[4] is not None else None,
            pagerank=float(r[5] or 0.0),
            distinct_parliamentarians=int(r[6] or 0),
            distinct_states=int(r[7] or 0),
            shortest_path_to_campaign_donor=int(r[8]) if r[8] is not None else None,
            direct_campaign_matches=int(r[9] or 0),
            qsa_campaign_matches=int(r[10] or 0),
            max_cnae_similarity=float(r[11] or 0.0),
        )
        for r in rows
    ]


def get_supplier_dossier(settings: Settings, cnpj: str) -> SupplierDossier | None:
    """Assemble corporate, multi-CNAE, and campaign-network details for a supplier CNPJ."""
    code = validate_cnpj_code(cnpj)
    has_companies = _has_table(settings, "marts", "dim_companies")
    has_net = _has_table(settings, "features", "supplier_network_risk")
    if not has_companies and not has_net:
        return None

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        comp_row: tuple[Any, ...] | None = None
        if has_companies:
            rows = conn.execute(
                """
                SELECT
                    cnpj, razao_social, uf, municipality_raw, opening_date,
                    share_capital_brl, porte
                FROM marts.dim_companies
                WHERE cnpj = ?
                """,
                [code],
            ).fetchall()
            comp_row = rows[0] if rows else None

        net_row: tuple[Any, ...] | None = None
        if has_net:
            rows = conn.execute(
                """
                SELECT
                    total_received_brl, community_id, pagerank,
                    distinct_parliamentarians, distinct_states,
                    shortest_path_to_campaign_donor, direct_campaign_matches,
                    qsa_campaign_matches, max_cnae_similarity, razao_social, uf
                FROM features.supplier_network_risk
                WHERE cnpj = ?
                """,
                [code],
            ).fetchall()
            net_row = rows[0] if rows else None

        if comp_row is None and net_row is None:
            return None

        cnaes: list[SupplierCNAEItem] = []
        if _has_table(settings, "marts", "dim_company_cnaes"):
            cnae_rows = conn.execute(
                """
                SELECT cnae_code, cnae_description, is_primary
                FROM marts.dim_company_cnaes
                WHERE cnpj = ?
                ORDER BY is_primary DESC, cnae_code ASC
                """,
                [code],
            ).fetchall()
            cnaes = [
                SupplierCNAEItem(
                    cnae_code=str(r[0]),
                    cnae_description=str(r[1]) if r[1] is not None else None,
                    is_primary=bool(r[2]),
                )
                for r in cnae_rows
            ]

        campaign_matches: list[SupplierCampaignLink] = []
        if _has_table(settings, "marts", "fct_supplier_campaign_matches"):
            match_rows = conn.execute(
                """
                SELECT
                    candidate_name_norm, candidate_uf, party, election_year,
                    link_role, counterparty_name_norm, campaign_amount_brl,
                    match_confidence, match_method
                FROM marts.fct_supplier_campaign_matches
                WHERE supplier_cnpj = ?
                ORDER BY campaign_amount_brl DESC
                LIMIT 25
                """,
                [code],
            ).fetchall()
            campaign_matches = [
                SupplierCampaignLink(
                    candidate_name_norm=str(r[0]),
                    candidate_uf=str(r[1]) if r[1] is not None else None,
                    party=str(r[2]) if r[2] is not None else None,
                    election_year=int(r[3]),
                    link_role=str(r[4]),
                    counterparty_name_norm=str(r[5]),
                    campaign_amount_brl=float(r[6] or 0.0),
                    match_confidence=float(r[7]),
                    match_method=str(r[8]),
                )
                for r in match_rows
            ]

        flag_row = None
        if _has_table(settings, "features", "supplier_corporate_flags"):
            f_cols = {
                str(r[0])
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'features' AND table_name = 'supplier_corporate_flags'"
                ).fetchall()
            }
            has_chrono = {
                "rfb_status_date",
                "rfb_status_timing",
                "first_payment_ym",
                "last_payment_ym",
                "sanction_start_date",
                "sanction_first_seen_date",
                "amount_during_sanction_brl",
                "amount_while_listed_ceis_brl",
                "has_pre_payment_shared_partner",
            }.issubset(f_cols)
            ext_cols = (
                """
                rfb_status_date, rfb_status_timing, first_payment_ym, last_payment_ym,
                sanction_start_date, sanction_first_seen_date,
                COALESCE(amount_during_sanction_brl, 0.0),
                COALESCE(amount_while_listed_ceis_brl, 0.0),
                COALESCE(has_pre_payment_shared_partner, FALSE)
                """
                if has_chrono
                else (
                    "CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR), "
                    "CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR), "
                    "0.0, 0.0, FALSE"
                )
            )
            flag_rows = conn.execute(
                f"""
                SELECT
                    rfb_status, rfb_status_reason, red_flags_count, flag_summary_ptbr,
                    has_official_sanction, sanction_registries, worst_sanction_temporal_status,
                    is_critical_rfb_status_flag, is_capital_mismatch_flag,
                    is_young_company_flag, is_shared_partner_flag,
                    is_shared_address_flag, is_shared_phone_flag,
                    is_umbrella_cnae_flag, is_single_parliamentarian_flag,
                    {ext_cols}
                FROM features.supplier_corporate_flags
                WHERE cnpj = ?
                """,
                [code],
            ).fetchall()
            flag_row = flag_rows[0] if flag_rows else None

    osint_mentions = get_entity_osint_mentions(settings, "supplier", code, limit=6)

    return SupplierDossier(
        cnpj=code,
        razao_social=(
            str(comp_row[1])
            if comp_row and comp_row[1] is not None
            else (str(net_row[9]) if net_row and net_row[9] is not None else None)
        ),
        uf=(
            str(comp_row[2])
            if comp_row and comp_row[2] is not None
            else (str(net_row[10]) if net_row and net_row[10] is not None else None)
        ),
        municipality_raw=str(comp_row[3]) if comp_row and comp_row[3] is not None else None,
        opening_date=str(comp_row[4]) if comp_row and comp_row[4] is not None else None,
        share_capital_brl=(
            float(comp_row[5]) if comp_row and comp_row[5] is not None else None
        ),
        porte=str(comp_row[6]) if comp_row and comp_row[6] is not None else None,
        total_received_brl=float(net_row[0] or 0.0) if net_row else 0.0,
        community_id=int(net_row[1]) if net_row and net_row[1] is not None else None,
        pagerank=float(net_row[2]) if net_row and net_row[2] is not None else None,
        distinct_parliamentarians=int(net_row[3] or 0) if net_row else 0,
        distinct_states=int(net_row[4] or 0) if net_row else 0,
        shortest_path_to_campaign_donor=(
            int(net_row[5]) if net_row and net_row[5] is not None else None
        ),
        direct_campaign_matches=int(net_row[6] or 0) if net_row else 0,
        qsa_campaign_matches=int(net_row[7] or 0) if net_row else 0,
        max_cnae_similarity=float(net_row[8]) if net_row and net_row[8] is not None else None,
        cnaes=cnaes,
        campaign_matches=campaign_matches,
        has_official_sanction=bool(flag_row[4]) if flag_row else False,
        rfb_status=str(flag_row[0]) if flag_row and flag_row[0] is not None else None,
        rfb_status_reason=str(flag_row[1]) if flag_row and flag_row[1] is not None else None,
        red_flags_count=int(flag_row[2] or 0) if flag_row else 0,
        flag_summary_ptbr=str(flag_row[3]) if flag_row and flag_row[3] is not None else None,
        sanction_registries=str(flag_row[5]) if flag_row and flag_row[5] is not None else None,
        sanction_temporal_status=str(flag_row[6]) if flag_row and flag_row[6] is not None else None,
        is_critical_rfb_status_flag=bool(flag_row[7]) if flag_row else False,
        is_capital_mismatch_flag=bool(flag_row[8]) if flag_row else False,
        is_young_company_flag=bool(flag_row[9]) if flag_row else False,
        is_shared_partner_flag=bool(flag_row[10]) if flag_row else False,
        is_shared_address_flag=bool(flag_row[11]) if flag_row else False,
        is_shared_phone_flag=bool(flag_row[12]) if flag_row else False,
        is_umbrella_cnae_flag=bool(flag_row[13]) if flag_row else False,
        is_single_parliamentarian_flag=bool(flag_row[14]) if flag_row else False,
        rfb_status_date=str(flag_row[15]) if flag_row and flag_row[15] is not None else None,
        rfb_status_timing=str(flag_row[16]) if flag_row and flag_row[16] is not None else None,
        first_payment_ym=str(flag_row[17]) if flag_row and flag_row[17] is not None else None,
        last_payment_ym=str(flag_row[18]) if flag_row and flag_row[18] is not None else None,
        sanction_start_date=str(flag_row[19]) if flag_row and flag_row[19] is not None else None,
        sanction_first_seen_date=(
            str(flag_row[20]) if flag_row and flag_row[20] is not None else None
        ),
        amount_during_sanction_brl=float(flag_row[21] or 0.0) if flag_row else 0.0,
        amount_while_listed_ceis_brl=float(flag_row[22] or 0.0) if flag_row else 0.0,
        has_pre_payment_shared_partner=bool(flag_row[23]) if flag_row else False,
        osint_mentions=osint_mentions,
    )


def get_causal_event_study(
    settings: Settings,
    *,
    outcome_col: str | None = None,
) -> list[EventStudySeriesRow]:
    """Read TWFE Event-Study DiD series from `features.causal_event_study`."""
    if not _has_table(settings, "features", "causal_event_study"):
        return []
    where_sql, params = _build_where_clause({"outcome_col": outcome_col})
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        f"""
        SELECT
            outcome_col, treatment_col, reference_event_time, event_time,
            estimate, std_error, ci_lower, ci_upper, p_value, n_obs, n_units,
            pre_trend_wald_stat, pre_trend_pvalue, parallel_trends_pass,
            methodological_note
        FROM features.causal_event_study
        {where_sql}
        ORDER BY treatment_col ASC, outcome_col ASC, event_time ASC
        """,
        params,
    )
    return [
        EventStudySeriesRow(
            outcome_col=str(r[0]),
            treatment_col=str(r[1]),
            reference_event_time=int(r[2]),
            event_time=int(r[3]),
            estimate=float(r[4]),
            std_error=float(r[5]),
            ci_lower=float(r[6]),
            ci_upper=float(r[7]),
            p_value=float(r[8]),
            n_obs=int(r[9]),
            n_units=int(r[10]),
            pre_trend_wald_stat=float(r[11]) if r[11] is not None else None,
            pre_trend_pvalue=float(r[12]) if r[12] is not None else None,
            parallel_trends_pass=bool(r[13]) if r[13] is not None else None,
            methodological_note=str(r[14]),
        )
        for r in rows
    ]


def get_causal_cate_summary(
    settings: Settings,
    *,
    outcome_col: str | None = None,
    stratum_col: str | None = None,
) -> list[CATESummaryRow]:
    """Read stratified CATE estimates from `features.causal_cate_summary`."""
    if not _has_table(settings, "features", "causal_cate_summary"):
        return []
    where_sql, params = _build_where_clause(
        {"outcome_col": outcome_col, "stratum_col": stratum_col}
    )
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        f"""
        SELECT
            outcome_col, stratum_col, stratum_value, n_units, n_obs,
            att_estimate, std_error, ci_lower, ci_upper, p_value
        FROM features.causal_cate_summary
        {where_sql}
        ORDER BY outcome_col ASC, stratum_col ASC, stratum_value ASC
        """,
        params,
    )
    return [
        CATESummaryRow(
            outcome_col=str(r[0]),
            stratum_col=str(r[1]),
            stratum_value=str(r[2]),
            n_units=int(r[3]),
            n_obs=int(r[4]),
            att_estimate=float(r[5]),
            std_error=float(r[6]),
            ci_lower=float(r[7]),
            ci_upper=float(r[8]),
            p_value=float(r[9]),
        )
        for r in rows
    ]


def run_counterfactual_simulation_from_duckdb(
    settings: Settings,
    constraints: ReallocationConstraints,
    *,
    limit: int = 50,
) -> ReallocationSimulationResult:
    """Solve parameterized counterfactual reallocation over the DuckDB causal panel."""
    if not _has_table(settings, "marts", "fct_causal_panel"):
        return simulate_counterfactual_reallocation([], constraints)

    manager = DuckDBManager(settings.duckdb_path)
    panel_df = manager.query_polars(
        """
        SELECT
            ibge_code, municipality_name, uf, region, population_reference,
            population_tier, pix_2023_brl, avg_atypicality_score, avg_vagueness_index,
            ideb_anos_iniciais, year
        FROM marts.fct_causal_panel
        WHERE ideb_anos_iniciais IS NOT NULL
            AND pix_2023_brl > 0.0
            AND population_reference IS NOT NULL
        """
    )
    if panel_df.is_empty():
        return simulate_counterfactual_reallocation([], constraints)

    tier_cate_map: dict[str, float] = {}
    if _has_table(settings, "features", "causal_cate_summary"):
        cate_rows = manager.query_fetchall(
            """
            SELECT stratum_value, att_estimate
            FROM features.causal_cate_summary
            WHERE outcome_col = 'ideb_anos_iniciais'
                AND stratum_col = 'population_tier'
            """
        )
        tier_cate_map = {str(r[0]): float(r[1]) for r in cate_rows if r[0] is not None}

    sim_base = (
        panel_df.sort("year", descending=True)
        .unique(subset=["ibge_code"], keep="first")
        .sort("ibge_code")
    )

    candidates: list[ReallocationCandidate] = []
    for row in sim_base.iter_rows(named=True):
        tier = str(row.get("population_tier") or "unknown")
        marginal = max(float(tier_cate_map.get(tier, 0.05)), 0.05)
        raw_atyp = float(row.get("avg_atypicality_score") or 0.0)
        raw_vague = float(row.get("avg_vagueness_index") or 50.0)
        candidates.append(
            ReallocationCandidate(
                ibge_code=str(row["ibge_code"]),
                municipality_name=str(row.get("municipality_name") or row["ibge_code"]),
                uf=str(row.get("uf") or ""),
                region=str(row.get("region") or "Desconhecida"),
                population_reference=max(int(row["population_reference"]), 1),
                baseline_allocation_brl=float(row["pix_2023_brl"]),
                atypicality_score=min(max(raw_atyp, 0.0), 100.0),
                vagueness_index=min(max(raw_vague, 0.0), 100.0),
                baseline_outcome=float(row["ideb_anos_iniciais"]),
                marginal_impact_per_million=marginal,
            )
        )

    result = simulate_counterfactual_reallocation(candidates, constraints)
    top_allocs = sorted(result.allocations, key=lambda r: abs(r.delta_brl), reverse=True)[:limit]
    return result.model_copy(update={"allocations": top_allocs})


def get_latest_quality_report(settings: Settings) -> DataQualityReport:
    """Run read-only validation locally, or read persisted checks in published cloud snapshots."""
    use_snapshot_dq = (
        settings.is_published_snapshot
        or (
            settings.duckdb_path.exists()
            and not _has_table(settings, "raw", "ingestion_audit")
            and _has_table(settings, "marts", "data_quality_checks")
        )
    )
    if use_snapshot_dq and _has_table(settings, "marts", "data_quality_checks"):
        manager = DuckDBManager(settings.duckdb_path)
        rows = manager.query_fetchall(
            """
            SELECT run_at, check_id, layer, name, status, metric_value, threshold, details
            FROM marts.data_quality_checks
            ORDER BY rowid ASC
            """
        )
        if rows:
            checks = [
                QualityCheckResult(
                    check_id=str(r[1]),
                    layer=str(r[2]),
                    name=str(r[3]),
                    status=CheckStatus(str(r[4])),
                    metric_value=float(r[5]) if r[5] is not None else None,
                    threshold=str(r[6]) if r[6] is not None else None,
                    details=str(r[7]),
                )
                for r in rows
            ]
            passed = sum(1 for c in checks if c.status == CheckStatus.PASS)
            warned = sum(1 for c in checks if c.status == CheckStatus.WARN)
            failed = sum(1 for c in checks if c.status == CheckStatus.FAIL)
            overall = (
                CheckStatus.FAIL
                if failed > 0
                else (CheckStatus.WARN if warned > 0 else CheckStatus.PASS)
            )
            return DataQualityReport(
                generated_at=rows[0][0],
                overall_status=overall,
                passed_count=passed,
                warned_count=warned,
                failed_count=failed,
                checks=checks,
            )
    return run_data_quality_checks(settings, persist=False)


def get_causal_rdd_results(
    settings: Settings,
    *,
    outcome_col: str | None = None,
) -> list[RDDResultRow]:
    """Read Close-Elections RDD estimates from `features.causal_rdd_results`."""
    if not _has_table(settings, "features", "causal_rdd_results"):
        return []
    where_sql, params = _build_where_clause({"outcome_col": outcome_col})
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        f"""
        SELECT
            outcome_col, running_variable_col, bandwidth, polynomial_order,
            kernel, n_left, n_right, local_ate, std_error, ci_lower, ci_upper,
            p_value
        FROM features.causal_rdd_results
        {where_sql}
        ORDER BY outcome_col ASC
        """,
        params,
    )
    return [
        RDDResultRow(
            outcome_col=str(r[0]),
            running_variable_col=str(r[1]),
            bandwidth=float(r[2]),
            polynomial_order=int(r[3]),
            kernel=str(r[4]),
            n_left=int(r[5]),
            n_right=int(r[6]),
            local_ate=float(r[7]),
            std_error=float(r[8]),
            ci_lower=float(r[9]),
            ci_upper=float(r[10]),
            p_value=float(r[11]),
        )
        for r in rows
    ]


class HeroFundingSplit(BaseModel):
    """Headline Pix vs. CGU comparison metrics for the dashboard hero duel bar."""

    pix_total_brl: float
    cgu_total_brl: float
    combined_total_brl: float
    pix_share_pct: float
    cgu_share_pct: float
    municipalities_covered: int
    outliers_count: int
    high_priority_count: int
    year_label: str


class HeadlineFindings(BaseModel):
    """Four citizen-readable headline discoveries reacting to year and UF filters."""

    year_label: str = "2020–2025"
    scope_label: str = "Brasil"
    total_tracked_brl: float = 0.0
    municipalities_count: int = 0
    pix_total_brl: float = 0.0
    cgu_total_brl: float = 0.0
    pix_growth_multiple: float | None = None
    workplans_evaluated: int = 0
    vague_workplans_count: int = 0
    vague_workplans_pct: float | None = None
    zero_vote_total_brl: float = 0.0
    zero_vote_authors_count: int = 0
    zero_vote_municipalities_count: int = 0
    outlier_cohorts_count: int = 0
    outlier_municipalities_count: int = 0
    outlier_total_brl: float = 0.0


class PixYearPoint(BaseModel):
    """Annual Transferegov Emendas Pix volume trajectory point."""

    fiscal_year: int
    total_brl: float
    municipalities_count: int


class PixRegionDelta(BaseModel):
    """Macroregion change in Emendas Pix between base and target fiscal years."""

    region: str
    base_brl: float
    target_brl: float
    delta_brl: float
    growth_pct: float | None = None


class PixUFGrowthRow(BaseModel):
    """State-level Emendas Pix growth ranking row."""

    uf: str
    region: str
    base_brl: float
    target_brl: float
    delta_brl: float
    growth_pct: float | None = None


class PixGrowthSummary(BaseModel):
    """Trajectory and geographic shifts of Emendas Pix (`base_year` -> `target_year`)."""

    base_year: int
    target_year: int
    yearly_series: list[PixYearPoint] = Field(default_factory=list)
    regional_deltas: list[PixRegionDelta] = Field(default_factory=list)
    uf_growth: list[PixUFGrowthRow] = Field(default_factory=list)


class SearchEntityResult(BaseModel):
    """Unified quick-search hit across municipalities, suppliers, and parliamentarians."""

    entity_type: Literal["municipality", "supplier", "parliamentarian"]
    entity_id: str
    label: str
    subtitle: str
    uf: str | None = None


def get_hero_funding_split(
    settings: Settings,
    *,
    fiscal_year: int | None = None,
    region: str | None = None,
    uf: str | None = None,
) -> HeroFundingSplit:
    """Compute headline Pix vs. CGU funding split for the dashboard hero bar."""
    year_label = str(fiscal_year) if fiscal_year is not None else "2020–2025"
    if not _has_table(settings, "features", "municipality_year_scored"):
        return HeroFundingSplit(
            pix_total_brl=0.0,
            cgu_total_brl=0.0,
            combined_total_brl=0.0,
            pix_share_pct=0.0,
            cgu_share_pct=0.0,
            municipalities_covered=0,
            outliers_count=0,
            high_priority_count=0,
            year_label=year_label,
        )

    where_sql, params = _build_where_clause(
        {"fiscal_year": fiscal_year, "region": region, "uf": uf}
    )
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        f"""
        SELECT
            COALESCE(
                SUM(CASE WHEN source_system = 'transferegov_pix' THEN amount_brl ELSE 0.0 END),
                0.0
            ),
            COALESCE(
                SUM(CASE WHEN source_system = 'cgu_amendments' THEN amount_brl ELSE 0.0 END),
                0.0
            ),
            COUNT(DISTINCT ibge_code),
            COALESCE(SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN risk_priority = 'high' THEN 1 ELSE 0 END), 0),
            MIN(fiscal_year),
            MAX(fiscal_year)
        FROM features.municipality_year_scored
        {where_sql}
        """,
        params,
    )
    row = rows[0] if rows else (0.0, 0.0, 0, 0, 0, None, None)
    pix_brl = float(row[0] or 0.0)
    cgu_brl = float(row[1] or 0.0)
    combined = pix_brl + cgu_brl
    pix_pct = (100.0 * pix_brl / combined) if combined > 0.0 else 0.0
    cgu_pct = (100.0 - pix_pct) if combined > 0.0 else 0.0
    if fiscal_year is None and row[5] is not None and row[6] is not None:
        year_label = f"{int(row[5])}–{int(row[6])}" if row[5] != row[6] else str(int(row[5]))
    return HeroFundingSplit(
        pix_total_brl=pix_brl,
        cgu_total_brl=cgu_brl,
        combined_total_brl=combined,
        pix_share_pct=round(pix_pct, 2),
        cgu_share_pct=round(cgu_pct, 2),
        municipalities_covered=int(row[2] or 0),
        outliers_count=int(row[3] or 0),
        high_priority_count=int(row[4] or 0),
        year_label=year_label,
    )


def get_headline_findings(
    settings: Settings,
    *,
    fiscal_year: int | None = None,
    uf: str | None = None,
) -> HeadlineFindings:
    """Compute the 4 headline citizen findings across funding, NLP clarity, votes, and outliers."""
    uf_clean = uf.strip().upper() if uf else None
    year_label = str(fiscal_year) if fiscal_year is not None else "2020–2025"
    scope_label = uf_clean or "Brasil"

    if not _has_table(settings, "features", "municipality_year_scored"):
        return HeadlineFindings(year_label=year_label, scope_label=scope_label)

    where_sql, params = _build_where_clause({"fiscal_year": fiscal_year, "uf": uf_clean})
    manager = DuckDBManager(settings.duckdb_path)

    with manager.connect(read_only=True) as conn:
        m_row = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(amount_brl), 0.0),
                COALESCE(
                    SUM(CASE WHEN source_system = 'transferegov_pix' THEN amount_brl ELSE 0.0 END),
                    0.0
                ),
                COALESCE(
                    SUM(CASE WHEN source_system = 'cgu_amendments' THEN amount_brl ELSE 0.0 END),
                    0.0
                ),
                COUNT(DISTINCT ibge_code),
                COALESCE(SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END), 0),
                COUNT(DISTINCT CASE WHEN is_statistical_outlier THEN ibge_code END),
                COALESCE(
                    SUM(CASE WHEN is_statistical_outlier THEN amount_brl ELSE 0.0 END),
                    0.0
                ),
                MIN(fiscal_year),
                MAX(fiscal_year)
            FROM features.municipality_year_scored
            {where_sql}
            """,
            params,
        ).fetchone()

        total_tracked = float(m_row[0] or 0.0) if m_row else 0.0
        pix_brl = float(m_row[1] or 0.0) if m_row else 0.0
        cgu_brl = float(m_row[2] or 0.0) if m_row else 0.0
        munis_count = int(m_row[3] or 0) if m_row else 0
        out_cohorts = int(m_row[4] or 0) if m_row else 0
        out_munis = int(m_row[5] or 0) if m_row else 0
        out_brl = float(m_row[6] or 0.0) if m_row else 0.0
        if fiscal_year is None and m_row and m_row[7] is not None and m_row[8] is not None:
            y0, y1 = int(m_row[7]), int(m_row[8])
            year_label = f"{y0}–{y1}" if y0 != y1 else str(y0)

        pix_growth_mult: float | None = None
        if fiscal_year is None:
            pix_where, pix_params = _build_where_clause(
                {"source_system": "transferegov_pix", "uf": uf_clean}
            )
            pix_years = conn.execute(
                f"""
                SELECT fiscal_year, COALESCE(SUM(amount_brl), 0.0)
                FROM features.municipality_year_scored
                {pix_where}
                GROUP BY fiscal_year
                ORDER BY fiscal_year ASC
                """,
                pix_params,
            ).fetchall()
            if len(pix_years) >= 2 and float(pix_years[0][1] or 0.0) > 0.0:
                pix_growth_mult = round(
                    float(pix_years[-1][1] or 0.0) / float(pix_years[0][1]), 1
                )

        wp_eval = 0
        wp_vague = 0
        wp_vague_pct: float | None = None
        if _has_table(settings, "features", "workplan_nlp_scored"):
            wp_where_base, wp_params = _build_where_clause(
                {"fiscal_year": fiscal_year, "uf": uf_clean}
            )
            placeholder_filter = "NOT COALESCE(is_placeholder_text, FALSE)"
            wp_where = (
                f"{wp_where_base} AND {placeholder_filter}"
                if wp_where_base
                else f"WHERE {placeholder_filter}"
            )
            wp_row = conn.execute(
                f"""
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN vagueness_index >= 50.0 THEN 1 ELSE 0 END), 0)
                FROM features.workplan_nlp_scored
                {wp_where}
                """,
                wp_params,
            ).fetchone()
            if wp_row:
                wp_eval = int(wp_row[0] or 0)
                wp_vague = int(wp_row[1] or 0)
                wp_vague_pct = round(100.0 * wp_vague / wp_eval, 1) if wp_eval > 0 else None

        zv_brl = 0.0
        zv_authors = 0
        zv_munis = 0
        if _has_table(settings, "features", "author_electoral_disconnect"):
            zv_where_base, zv_params = _build_where_clause(
                {"fiscal_year": fiscal_year, "uf": uf_clean}
            )
            zv_guard = (
                "author_type = 'individual' "
                "AND COALESCE(author_matched_tse, FALSE) = TRUE "
                "AND COALESCE(zero_vote_municipality, FALSE) = TRUE"
            )
            zv_where = (
                f"{zv_where_base} AND {zv_guard}"
                if zv_where_base
                else f"WHERE {zv_guard}"
            )
            zv_row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(amount_brl), 0.0),
                    COUNT(DISTINCT author_name_norm),
                    COUNT(DISTINCT ibge_code)
                FROM features.author_electoral_disconnect
                {zv_where}
                """,
                zv_params,
            ).fetchone()
            if zv_row:
                zv_brl = float(zv_row[0] or 0.0)
                zv_authors = int(zv_row[1] or 0)
                zv_munis = int(zv_row[2] or 0)

    return HeadlineFindings(
        year_label=year_label,
        scope_label=scope_label,
        total_tracked_brl=total_tracked,
        municipalities_count=munis_count,
        pix_total_brl=pix_brl,
        cgu_total_brl=cgu_brl,
        pix_growth_multiple=pix_growth_mult,
        workplans_evaluated=wp_eval,
        vague_workplans_count=wp_vague,
        vague_workplans_pct=wp_vague_pct,
        zero_vote_total_brl=zv_brl,
        zero_vote_authors_count=zv_authors,
        zero_vote_municipalities_count=zv_munis,
        outlier_cohorts_count=out_cohorts,
        outlier_municipalities_count=out_munis,
        outlier_total_brl=out_brl,
    )


def get_uf_map_metrics(
    settings: Settings,
    *,
    fiscal_year: int | None = None,
    source_system: str | None = None,
) -> pl.DataFrame:
    """Aggregate municipal risk, funding, NLP, IDEB, and reallocation metrics by UF."""
    has_risk = _has_table(settings, "features", "municipality_risk_profile")
    has_scored = _has_table(settings, "features", "municipality_year_scored")
    if not has_risk and not has_scored:
        return pl.DataFrame()

    source_table = (
        "features.municipality_risk_profile" if has_risk else "features.municipality_year_scored"
    )
    vagueness_expr = "AVG(mean_vagueness_index)" if has_risk else "CAST(NULL AS DOUBLE)"
    where_sql, params = _build_where_clause(
        {"fiscal_year": fiscal_year, "source_system": source_system}
    )

    has_dim = _has_table(settings, "marts", "dim_municipalities")
    has_out = _has_table(settings, "marts", "fct_municipal_outcomes")
    has_sim = _has_table(settings, "features", "counterfactual_reallocation")

    pop_cte = (
        """
        pop_uf AS (
            SELECT uf, SUM(COALESCE(population_reference, 0)) AS population_total
            FROM marts.dim_municipalities
            GROUP BY uf
        ),
        """
        if has_dim
        else """
        pop_uf AS (
            SELECT CAST(NULL AS VARCHAR) AS uf, CAST(NULL AS BIGINT) AS population_total
            WHERE FALSE
        ),
        """
    )
    ideb_cte = (
        """
        ideb_uf AS (
            SELECT
                m.uf,
                AVG(o.ideb_anos_iniciais) AS mean_ideb_2023
            FROM marts.fct_municipal_outcomes AS o
            INNER JOIN marts.dim_municipalities AS m
                ON o.ibge_code = m.ibge_code
            WHERE o.year = 2023 AND o.ideb_anos_iniciais IS NOT NULL
            GROUP BY m.uf
        ),
        """
        if has_out and has_dim
        else """
        ideb_uf AS (
            SELECT CAST(NULL AS VARCHAR) AS uf, CAST(NULL AS DOUBLE) AS mean_ideb_2023
            WHERE FALSE
        ),
        """
    )
    sim_cte = (
        """
        sim_uf AS (
            SELECT uf, SUM(delta_brl) AS reallocation_delta_brl
            FROM features.counterfactual_reallocation
            GROUP BY uf
        ),
        """
        if has_sim
        else """
        sim_uf AS (
            SELECT CAST(NULL AS VARCHAR) AS uf, 0.0 AS reallocation_delta_brl
            WHERE FALSE
        ),
        """
    )

    manager = DuckDBManager(settings.duckdb_path)
    return manager.query_polars(
        f"""
        WITH
        {pop_cte}
        {ideb_cte}
        {sim_cte}
        scored_uf AS (
            SELECT
                uf,
                ANY_VALUE(region) AS region,
                COALESCE(SUM(amount_brl), 0.0) AS total_amount_brl,
                COALESCE(SUM(pix_amount_brl), 0.0) AS pix_amount_brl,
                COALESCE(
                    SUM(CASE WHEN source_system = 'cgu_amendments' THEN amount_brl ELSE 0.0 END),
                    0.0
                ) AS cgu_amount_brl,
                AVG(atypicality_score) AS mean_atypicality_score,
                MAX(atypicality_score) AS max_atypicality_score,
                SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END) AS outliers_count,
                COUNT(DISTINCT ibge_code) AS municipalities_count,
                {vagueness_expr} AS mean_vagueness_index
            FROM {source_table}
            {where_sql}
            GROUP BY uf
        )
        SELECT
            s.uf,
            s.region,
            s.total_amount_brl,
            s.pix_amount_brl,
            s.cgu_amount_brl,
            COALESCE(p.population_total, 0) AS population_total,
            CASE
                WHEN COALESCE(p.population_total, 0) > 0
                THEN s.total_amount_brl / CAST(p.population_total AS DOUBLE)
                ELSE 0.0
            END AS amount_per_capita,
            s.mean_atypicality_score,
            s.max_atypicality_score,
            s.outliers_count,
            s.municipalities_count,
            s.mean_vagueness_index,
            i.mean_ideb_2023,
            COALESCE(sim.reallocation_delta_brl, 0.0) AS reallocation_delta_brl
        FROM scored_uf AS s
        LEFT JOIN pop_uf AS p ON s.uf = p.uf
        LEFT JOIN ideb_uf AS i ON s.uf = i.uf
        LEFT JOIN sim_uf AS sim ON s.uf = sim.uf
        ORDER BY s.total_amount_brl DESC
        """,
        params,
    )


def get_municipality_map_metrics(
    settings: Settings,
    *,
    uf: str,
    fiscal_year: int | None = None,
    source_system: str | None = None,
) -> pl.DataFrame:
    """Return all municipalities inside `uf` with layered choropleth metrics."""
    uf_clean = uf.strip().upper()
    if not _has_table(settings, "marts", "dim_municipalities"):
        return pl.DataFrame()

    has_risk = _has_table(settings, "features", "municipality_risk_profile")
    has_scored = _has_table(settings, "features", "municipality_year_scored")
    has_out = _has_table(settings, "marts", "fct_municipal_outcomes")
    has_sim = _has_table(settings, "features", "counterfactual_reallocation")

    where_clauses = ["uf = ?"]
    params: list[Any] = [uf_clean]
    if fiscal_year is not None:
        where_clauses.append("fiscal_year = ?")
        params.append(int(fiscal_year))
    if source_system is not None:
        where_clauses.append("source_system = ?")
        params.append(source_system)
    where_sql = "WHERE " + " AND ".join(where_clauses)

    if has_risk or has_scored:
        source_table = (
            "features.municipality_risk_profile"
            if has_risk
            else "features.municipality_year_scored"
        )
        vague_col = "AVG(mean_vagueness_index)" if has_risk else "CAST(NULL AS DOUBLE)"
        scored_cte = f"""
        scored_muni AS (
            SELECT
                ibge_code,
                COALESCE(SUM(amount_brl), 0.0) AS amount_brl,
                COALESCE(SUM(pix_amount_brl), 0.0) AS pix_amount_brl,
                MAX(atypicality_score) AS atypicality_score,
                MAX(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END) AS outlier_flag,
                MAX(
                    CASE
                        WHEN risk_priority = 'high' THEN 3
                        WHEN risk_priority = 'medium' THEN 2
                        ELSE 1
                    END
                ) AS prio_rank,
                {vague_col} AS mean_vagueness_index
            FROM {source_table}
            {where_sql}
            GROUP BY ibge_code
        ),
        """
    else:
        params = []
        scored_cte = """
        scored_muni AS (
            SELECT
                CAST(NULL AS VARCHAR) AS ibge_code,
                0.0 AS amount_brl,
                0.0 AS pix_amount_brl,
                0.0 AS atypicality_score,
                0 AS outlier_flag,
                1 AS prio_rank,
                CAST(NULL AS DOUBLE) AS mean_vagueness_index
            WHERE FALSE
        ),
        """

    out_cte = (
        """
        out_muni AS (
            SELECT ibge_code, MAX(ideb_anos_iniciais) AS ideb_2023
            FROM marts.fct_municipal_outcomes
            WHERE year = 2023
            GROUP BY ibge_code
        ),
        """
        if has_out
        else """
        out_muni AS (
            SELECT CAST(NULL AS VARCHAR) AS ibge_code, CAST(NULL AS DOUBLE) AS ideb_2023
            WHERE FALSE
        ),
        """
    )
    sim_cte = (
        """
        sim_muni AS (
            SELECT ibge_code, delta_brl AS reallocation_delta_brl
            FROM features.counterfactual_reallocation
        ),
        """
        if has_sim
        else """
        sim_muni AS (
            SELECT CAST(NULL AS VARCHAR) AS ibge_code, 0.0 AS reallocation_delta_brl
            WHERE FALSE
        ),
        """
    )

    query_params = [*params, uf_clean]
    manager = DuckDBManager(settings.duckdb_path)
    return manager.query_polars(
        f"""
        WITH
        {scored_cte}
        {out_cte}
        {sim_cte}
        SELECT
            m.ibge_code,
            m.municipality_name,
            m.uf,
            m.region,
            m.population_reference AS population,
            m.population_tier,
            COALESCE(s.amount_brl, 0.0) AS amount_brl,
            COALESCE(s.pix_amount_brl, 0.0) AS pix_amount_brl,
            CASE
                WHEN COALESCE(m.population_reference, 0) > 0
                THEN COALESCE(s.amount_brl, 0.0) / CAST(m.population_reference AS DOUBLE)
                ELSE 0.0
            END AS amount_per_capita,
            COALESCE(s.atypicality_score, 0.0) AS atypicality_score,
            CASE
                WHEN COALESCE(s.prio_rank, 1) >= 3 THEN 'high'
                WHEN COALESCE(s.prio_rank, 1) = 2 THEN 'medium'
                ELSE 'low'
            END AS risk_priority,
            COALESCE(s.outlier_flag, 0) = 1 AS is_statistical_outlier,
            s.mean_vagueness_index,
            o.ideb_2023,
            COALESCE(sim.reallocation_delta_brl, 0.0) AS reallocation_delta_brl
        FROM marts.dim_municipalities AS m
        LEFT JOIN scored_muni AS s ON m.ibge_code = s.ibge_code
        LEFT JOIN out_muni AS o ON m.ibge_code = o.ibge_code
        LEFT JOIN sim_muni AS sim ON m.ibge_code = sim.ibge_code
        WHERE m.uf = ?
        ORDER BY atypicality_score DESC, amount_brl DESC
        """,
        query_params,
    )


def get_pix_growth_summary(
    settings: Settings,
    *,
    base_year: int = 2020,
    target_year: int = 2025,
) -> PixGrowthSummary:
    """Compute annual Pix trajectory and regional/state shifts (`base_year` -> `target_year`)."""
    if not _has_table(settings, "features", "municipality_year_scored"):
        return PixGrowthSummary(base_year=base_year, target_year=target_year)

    manager = DuckDBManager(settings.duckdb_path)
    year_rows = manager.query_fetchall(
        """
        SELECT fiscal_year, COALESCE(SUM(amount_brl), 0.0), COUNT(DISTINCT ibge_code)
        FROM features.municipality_year_scored
        WHERE source_system = 'transferegov_pix'
        GROUP BY fiscal_year
        ORDER BY fiscal_year ASC
        """
    )
    if not year_rows:
        return PixGrowthSummary(base_year=base_year, target_year=target_year)

    available_years = [int(r[0]) for r in year_rows]
    resolved_base = base_year if base_year in available_years else available_years[0]
    resolved_target = target_year if target_year in available_years else available_years[-1]

    yearly_series = [
        PixYearPoint(
            fiscal_year=int(r[0]),
            total_brl=float(r[1]),
            municipalities_count=int(r[2]),
        )
        for r in year_rows
    ]

    reg_rows = manager.query_fetchall(
        """
        SELECT
            region,
            COALESCE(SUM(CASE WHEN fiscal_year = ? THEN amount_brl ELSE 0.0 END), 0.0) AS base_b,
            COALESCE(SUM(CASE WHEN fiscal_year = ? THEN amount_brl ELSE 0.0 END), 0.0) AS tgt_b
        FROM features.municipality_year_scored
        WHERE source_system = 'transferegov_pix' AND region IS NOT NULL
        GROUP BY region
        ORDER BY (tgt_b - base_b) DESC
        """,
        [resolved_base, resolved_target],
    )
    regional_deltas = [
        PixRegionDelta(
            region=str(r[0]),
            base_brl=float(r[1]),
            target_brl=float(r[2]),
            delta_brl=float(r[2]) - float(r[1]),
            growth_pct=((float(r[2]) - float(r[1])) / float(r[1]) * 100.0)
            if float(r[1]) > 0.0
            else None,
        )
        for r in reg_rows
    ]

    uf_rows = manager.query_fetchall(
        """
        SELECT
            uf,
            ANY_VALUE(region) AS region,
            COALESCE(SUM(CASE WHEN fiscal_year = ? THEN amount_brl ELSE 0.0 END), 0.0) AS base_b,
            COALESCE(SUM(CASE WHEN fiscal_year = ? THEN amount_brl ELSE 0.0 END), 0.0) AS tgt_b
        FROM features.municipality_year_scored
        WHERE source_system = 'transferegov_pix' AND uf IS NOT NULL
        GROUP BY uf
        ORDER BY (tgt_b - base_b) DESC
        """,
        [resolved_base, resolved_target],
    )
    uf_growth = [
        PixUFGrowthRow(
            uf=str(r[0]),
            region=str(r[1] or ""),
            base_brl=float(r[2]),
            target_brl=float(r[3]),
            delta_brl=float(r[3]) - float(r[2]),
            growth_pct=((float(r[3]) - float(r[2])) / float(r[2]) * 100.0)
            if float(r[2]) > 0.0
            else None,
        )
        for r in uf_rows
    ]

    return PixGrowthSummary(
        base_year=resolved_base,
        target_year=resolved_target,
        yearly_series=yearly_series,
        regional_deltas=regional_deltas,
        uf_growth=uf_growth,
    )


def search_entities(
    settings: Settings,
    query: str,
    *,
    limit: int = 12,
) -> list[SearchEntityResult]:
    """Search municipalities, RFB suppliers, and parliamentarians by name or ID."""
    cleaned = query.strip()
    if len(cleaned) < 2:
        return []

    like_pat = f"%{cleaned}%"
    digits = "".join(ch for ch in cleaned if ch.isdigit())
    per_source = max(4, limit // 2)
    results: list[SearchEntityResult] = []
    manager = DuckDBManager(settings.duckdb_path)

    if _has_table(settings, "marts", "dim_municipalities"):
        muni_rows = manager.query_fetchall(
            """
            SELECT ibge_code, municipality_name, uf, region
            FROM marts.dim_municipalities
            WHERE municipality_name ILIKE ?
                OR municipality_name_norm ILIKE ?
                OR ibge_code = ?
            ORDER BY COALESCE(population_reference, 0) DESC
            LIMIT ?
            """,
            [like_pat, like_pat, digits, per_source],
        )
        for r in muni_rows:
            results.append(
                SearchEntityResult(
                    entity_type="municipality",
                    entity_id=str(r[0]),
                    label=f"{r[1]} ({r[2]})",
                    subtitle=f"Município · IBGE {r[0]} · {r[3]}",
                    uf=str(r[2]),
                )
            )

    if _has_table(settings, "features", "supplier_network_risk"):
        cnpj_pat = f"%{digits}%" if digits else like_pat
        sup_rows = manager.query_fetchall(
            """
            SELECT cnpj, razao_social, uf, pagerank
            FROM features.supplier_network_risk
            WHERE razao_social ILIKE ? OR cnpj LIKE ?
            ORDER BY pagerank DESC
            LIMIT ?
            """,
            [like_pat, cnpj_pat, per_source],
        )
        for r in sup_rows:
            results.append(
                SearchEntityResult(
                    entity_type="supplier",
                    entity_id=str(r[0]),
                    label=f"{r[1] or r[0]}",
                    subtitle=f"Fornecedor · CNPJ {r[0]} · PR {float(r[3] or 0):.4f}",
                    uf=str(r[2]) if r[2] is not None else None,
                )
            )

    if _has_table(settings, "features", "author_electoral_disconnect"):
        parl_rows = manager.query_fetchall(
            """
            SELECT author_name_norm, ANY_VALUE(uf), SUM(amount_brl) AS tot
            FROM features.author_electoral_disconnect
            WHERE author_name_norm ILIKE ?
            GROUP BY author_name_norm
            ORDER BY tot DESC
            LIMIT ?
            """,
            [like_pat, per_source],
        )
        for r in parl_rows:
            results.append(
                SearchEntityResult(
                    entity_type="parliamentarian",
                    entity_id=str(r[0]),
                    label=str(r[0]),
                    subtitle="Autor / Parlamentar (Emendas)",
                    uf=str(r[1]) if r[1] is not None else None,
                )
            )

    return results[:limit]


class MedallionStageStat(BaseModel):
    """Single stage summary along the Medallion data engineering pipeline."""

    stage_key: str
    title: str
    subtitle: str
    tables_count: int = 0
    total_rows: int = 0
    highlight: str = ""


class PipelineFlowLink(BaseModel):
    """Weighted directed edge for the architecture Sankey diagram."""

    source: str
    target: str
    value: float


class PeerDistributionSample(BaseModel):
    """Real cohort distribution used to visually explain MAD stratification & outliers."""

    tier_slug: str = "small_10k_to_50k"
    fiscal_year: int = 2025
    values_per_capita: list[float] = Field(default_factory=list)
    median_per_capita: float = 0.0
    outlier_threshold_per_capita: float | None = None
    outlier_count: int = 0
    total_count: int = 0


class ArchitectureOverview(BaseModel):
    """Live Medallion architecture & model telemetry for the 'Como o projeto funciona' showcase."""

    stages: list[MedallionStageStat] = Field(default_factory=list)
    flow_links: list[PipelineFlowLink] = Field(default_factory=list)
    peer_sample: PeerDistributionSample = Field(default_factory=PeerDistributionSample)
    nlp_clarity_counts: dict[str, int] = Field(default_factory=dict)
    network_stats: dict[str, Any] = Field(default_factory=dict)
    causal_stats: dict[str, Any] = Field(default_factory=dict)
    prescriptive_stats: dict[str, Any] = Field(default_factory=dict)
    total_sources_count: int = 8
    total_raw_files: int = 0
    total_duckdb_tables: int = 0


def get_architecture_overview(settings: Settings) -> ArchitectureOverview:
    """Gather live row/table counts and real model diagnostics across all Medallion layers."""
    raw_files = (
        sum(
            1
            for p in settings.raw_dir.rglob("*")
            if p.is_file() and not p.name.endswith(".sha256")
        )
        if settings.raw_dir.exists()
        else 0
    )
    staging_files = (
        sum(1 for p in settings.staging_dir.rglob("*.parquet"))
        if settings.staging_dir.exists()
        else 0
    )

    if not settings.duckdb_path.exists():
        return ArchitectureOverview(total_raw_files=raw_files)

    schema_tables: dict[str, int] = {"raw": 0, "staging": 0, "marts": 0, "features": 0}
    schema_rows: dict[str, int] = {"raw": 0, "staging": 0, "marts": 0, "features": 0}
    peer_sample = PeerDistributionSample()
    nlp_clarity_counts: dict[str, int] = {}
    network_stats: dict[str, Any] = {}
    causal_stats: dict[str, Any] = {}
    prescriptive_stats: dict[str, Any] = {}

    sup_cov = get_supplier_coverage_summary(settings)

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        tables = conn.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_schema IN ('raw', 'staging', 'marts', 'features')
            """
        ).fetchall()
        for sch, tbl in tables:
            sch_str = str(sch)
            schema_tables[sch_str] = schema_tables.get(sch_str, 0) + 1
            cnt_row = conn.execute(f'SELECT COUNT(*) FROM "{sch_str}"."{tbl}"').fetchone()
            row_cnt = int(cnt_row[0] or 0) if cnt_row else 0
            schema_rows[sch_str] = schema_rows.get(sch_str, 0) + row_cnt

        total_tables_override: int | None = None
        if (
            schema_tables.get("staging", 0) == 0
            and conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='marts' AND table_name='dim_published_metadata'"
            ).fetchone()
            is not None
        ):
            meta = conn.execute(
                """
                SELECT
                    raw_files_count,
                    staging_tables_count,
                    staging_rows_count,
                    marts_tables_count,
                    marts_rows_count,
                    features_tables_count,
                    features_rows_count,
                    total_duckdb_tables
                FROM marts.dim_published_metadata
                LIMIT 1
                """
            ).fetchone()
            if meta:
                raw_files = max(raw_files, int(meta[0] or 0))
                schema_tables["staging"] = int(meta[1] or 0)
                schema_rows["staging"] = int(meta[2] or 0)
                schema_tables["marts"] = max(schema_tables.get("marts", 0), int(meta[3] or 0))
                schema_rows["marts"] = max(schema_rows.get("marts", 0), int(meta[4] or 0))
                schema_tables["features"] = max(schema_tables.get("features", 0), int(meta[5] or 0))
                schema_rows["features"] = max(schema_rows.get("features", 0), int(meta[6] or 0))
                total_tables_override = int(meta[7] or 0)

        if (
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='features' AND table_name='municipality_year_scored'"
            ).fetchone()
            is not None
        ):
            yr_row = conn.execute(
                """
                SELECT fiscal_year, COUNT(*)
                FROM features.municipality_year_scored
                WHERE source_system = 'transferegov_pix'
                    AND population_tier = 'small_10k_to_50k'
                GROUP BY fiscal_year
                ORDER BY
                    CASE
                        WHEN SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END) > 0
                        THEN 1 ELSE 0
                    END DESC,
                    CASE WHEN COUNT(*) >= 50 THEN 1 ELSE 0 END DESC,
                    fiscal_year DESC
                LIMIT 1
                """
            ).fetchone()
            if not yr_row:
                yr_row = conn.execute(
                    """
                    SELECT fiscal_year, COUNT(*)
                    FROM features.municipality_year_scored
                    WHERE source_system = 'transferegov_pix'
                    GROUP BY fiscal_year
                    ORDER BY fiscal_year DESC
                    LIMIT 1
                    """
                ).fetchone()
            if yr_row:
                pick_yr = int(yr_row[0])
                tier_filter = (
                    "small_10k_to_50k"
                    if int(yr_row[1] or 0) >= 50
                    else None
                )
                if tier_filter:
                    dist_rows = conn.execute(
                        """
                        SELECT
                            amount_per_capita, stratum_median, stratum_mad, is_statistical_outlier
                        FROM features.municipality_year_scored
                        WHERE source_system = 'transferegov_pix'
                            AND fiscal_year = ?
                            AND population_tier = ?
                            AND amount_per_capita IS NOT NULL
                        """,
                        [pick_yr, tier_filter],
                    ).fetchall()
                else:
                    dist_rows = conn.execute(
                        """
                        SELECT
                            amount_per_capita, stratum_median, stratum_mad, is_statistical_outlier
                        FROM features.municipality_year_scored
                        WHERE source_system = 'transferegov_pix'
                            AND fiscal_year = ?
                            AND amount_per_capita IS NOT NULL
                        """,
                        [pick_yr],
                    ).fetchall()

                if dist_rows:
                    raw_vals = sorted(float(r[0]) for r in dist_rows if r[0] is not None)
                    p99_idx = min(len(raw_vals) - 1, max(0, int(0.99 * len(raw_vals))))
                    cap_val = max(raw_vals[p99_idx], 1.0)
                    vals_capped = [round(min(v, cap_val), 2) for v in raw_vals]
                    med_log1p = float(dist_rows[0][1]) if dist_rows[0][1] is not None else 0.0
                    mad_log1p = float(dist_rows[0][2]) if dist_rows[0][2] is not None else 0.0
                    med_brl = round(max(math.expm1(med_log1p), 0.0), 2)
                    thresh_brl: float | None = None
                    if mad_log1p > 0.0:
                        thresh_log1p = med_log1p + (3.5 * mad_log1p / 0.67448975)
                        thresh_brl = round(max(math.expm1(thresh_log1p), 0.0), 2)
                    out_cnt = sum(1 for r in dist_rows if bool(r[3]))
                    peer_sample = PeerDistributionSample(
                        tier_slug=tier_filter or "all",
                        fiscal_year=pick_yr,
                        values_per_capita=vals_capped,
                        median_per_capita=med_brl,
                        outlier_threshold_per_capita=thresh_brl,
                        outlier_count=out_cnt,
                        total_count=len(dist_rows),
                    )

        if (
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='features' AND table_name='workplan_nlp_scored'"
            ).fetchone()
            is not None
        ):
            wp_row = conn.execute(
                """
                SELECT
                    SUM(CASE WHEN vagueness_index < 25.0 THEN 1 ELSE 0 END) AS detalhada,
                    SUM(
                        CASE
                            WHEN vagueness_index >= 25.0 AND vagueness_index < 50.0 THEN 1 ELSE 0
                        END
                    ) AS razoavel,
                    SUM(
                        CASE
                            WHEN vagueness_index >= 50.0 AND vagueness_index < 75.0 THEN 1 ELSE 0
                        END
                    ) AS pouco_detalhada,
                    SUM(CASE WHEN vagueness_index >= 75.0 THEN 1 ELSE 0 END) AS muito_generica
                FROM features.workplan_nlp_scored
                WHERE NOT COALESCE(is_placeholder_text, FALSE)
                    AND vagueness_index IS NOT NULL
                """
            ).fetchone()
            if wp_row:
                nlp_clarity_counts = {
                    "Descrição detalhada (0–24)": int(wp_row[0] or 0),
                    "Descrição razoável (25–49)": int(wp_row[1] or 0),
                    "Pouco detalhada (50–74)": int(wp_row[2] or 0),
                    "Muito genérica (75–100)": int(wp_row[3] or 0),
                }

        edges_cnt = 0
        if (
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='features' AND table_name='network_edges'"
            ).fetchone()
            is not None
        ):
            er = conn.execute("SELECT COUNT(*) FROM features.network_edges").fetchone()
            edges_cnt = int(er[0] or 0) if er else 0

        comms_cnt = 0
        camp_links = 0
        if (
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='features' AND table_name='supplier_network_risk'"
            ).fetchone()
            is not None
        ):
            nr = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT community_id),
                    SUM(
                        CASE
                            WHEN (direct_campaign_matches + qsa_campaign_matches) > 0 THEN 1 ELSE 0
                        END
                    )
                FROM features.supplier_network_risk
                """
            ).fetchone()
            if nr:
                comms_cnt = int(nr[0] or 0)
                camp_links = int(nr[1] or 0)

        network_stats = {
            "enriched_cnpjs": sup_cov.enriched_cnpjs_count,
            "coverage_pct": sup_cov.coverage_pct,
            "enriched_brl": sup_cov.enriched_brl,
            "total_private_brl": sup_cov.total_private_brl,
            "edges_count": edges_cnt,
            "communities_count": comms_cnt,
            "suppliers_with_campaign_links": camp_links,
        }

        if (
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='features' AND table_name='causal_event_study'"
            ).fetchone()
            is not None
        ):
            cr = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT outcome_col),
                    MAX(n_units),
                    COUNT(*)
                FROM features.causal_event_study
                """
            ).fetchone()
            rdd_cnt_row = (
                conn.execute("SELECT COUNT(*) FROM features.causal_rdd_results").fetchone()
                if conn.execute(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema='features' AND table_name='causal_rdd_results'"
                ).fetchone()
                is not None
                else (0,)
            )
            causal_stats = {
                "outcomes_count": int(cr[0] or 0) if cr else 0,
                "max_units": int(cr[1] or 0) if cr else 0,
                "event_study_points": int(cr[2] or 0) if cr else 0,
                "rdd_models_count": int(rdd_cnt_row[0] or 0) if rdd_cnt_row else 0,
            }

        if (
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema='features' AND table_name='counterfactual_reallocation'"
            ).fetchone()
            is not None
        ):
            pr = conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(baseline_brl), 0.0)
                FROM features.counterfactual_reallocation
                """
            ).fetchone()
            prescriptive_stats = {
                "simulated_municipalities": int(pr[0] or 0) if pr else 0,
                "baseline_budget_brl": float(pr[1] or 0.0) if pr else 0.0,
            }

    stages = [
        MedallionStageStat(
            stage_key="sources",
            title="Fontes Oficiais",
            subtitle="APIs e downloads abertos do governo",
            tables_count=8,
            total_rows=raw_files,
            highlight="8 órgãos públicos",
        ),
        MedallionStageStat(
            stage_key="raw",
            title="1. Raw (Imutável)",
            subtitle="Arquivos originais com hash SHA-256",
            tables_count=schema_tables.get("raw", 0),
            total_rows=raw_files,
            highlight=f"{raw_files} arquivos auditados",
        ),
        MedallionStageStat(
            stage_key="staging",
            title="2. Staging (Parquet)",
            subtitle="IBGE 7 dígitos, CNPJ 14 dígitos, datas ISO",
            tables_count=max(schema_tables.get("staging", 0), staging_files),
            total_rows=schema_rows.get("staging", 0),
            highlight=f"{schema_rows.get('staging', 0):,} linhas".replace(",", "."),
        ),
        MedallionStageStat(
            stage_key="marts",
            title="3. Marts (DuckDB)",
            subtitle="Fatos financeiros e dimensões integradas",
            tables_count=schema_tables.get("marts", 0),
            total_rows=schema_rows.get("marts", 0),
            highlight=f"{schema_rows.get('marts', 0):,} registros".replace(",", "."),
        ),
        MedallionStageStat(
            stage_key="features",
            title="4. Features & Modelos",
            subtitle="Scores ML, NLP, Grafos, Causal e LP/MILP",
            tables_count=schema_tables.get("features", 0),
            total_rows=schema_rows.get("features", 0),
            highlight=f"{schema_tables.get('features', 0)} tabelas analíticas",
        ),
    ]

    raw_flow = [
        ("Transferegov (Pix)", "Motor 1 · Anomalia & Eleitoral", 25.0),
        ("CGU Portal Transparência", "Motor 1 · Anomalia & Eleitoral", 18.0),
        ("IBGE (População & PIB)", "Motor 1 · Anomalia & Eleitoral", 12.0),
        ("TSE (Votos & Campanhas)", "Motor 1 · Anomalia & Eleitoral", 12.0),
        ("Transferegov (Pix)", "Motor 2 · NLP & Contratos", 16.0),
        ("CGU Portal Transparência", "Motor 2 · NLP & Contratos", 10.0),
        ("PNCP (Licitações)", "Motor 2 · NLP & Contratos", 12.0),
        ("Receita Federal (QSA/CNAE)", "Motor 3 · Grafo Societário", 22.0),
        ("CGU Portal Transparência", "Motor 3 · Grafo Societário", 14.0),
        ("TSE (Votos & Campanhas)", "Motor 3 · Grafo Societário", 14.0),
        ("INEP & DATASUS & IBGE", "Motor 4 · Causal & Prescritivo", 22.0),
        ("TSE (Votos & Campanhas)", "Motor 4 · Causal & Prescritivo", 10.0),
        ("Motor 1 · Anomalia & Eleitoral", "Aba 1 · Para onde vai o dinheiro?", 52.0),
        ("Motor 1 · Anomalia & Eleitoral", "Aba 4 · Onde auditar e realocar?", 15.0),
        ("Motor 2 · NLP & Contratos", "Aba 1 · Para onde vai o dinheiro?", 20.0),
        ("Motor 2 · NLP & Contratos", "Aba 2 · Quem recebe os contratos?", 18.0),
        ("Motor 3 · Grafo Societário", "Aba 2 · Quem recebe os contratos?", 50.0),
        ("Motor 4 · Causal & Prescritivo", "Aba 3 · O dinheiro melhora a cidade?", 18.0),
        ("Motor 4 · Causal & Prescritivo", "Aba 4 · Onde auditar e realocar?", 10.0),
        ("Motor 4 · Causal & Prescritivo", "Aba 5 · Bastidores & Auditoria", 4.0),
    ]
    flow_links = [PipelineFlowLink(source=s, target=t, value=v) for s, t, v in raw_flow]

    return ArchitectureOverview(
        stages=stages,
        flow_links=flow_links,
        peer_sample=peer_sample,
        nlp_clarity_counts=nlp_clarity_counts,
        network_stats=network_stats,
        causal_stats=causal_stats,
        prescriptive_stats=prescriptive_stats,
        total_sources_count=8,
        total_raw_files=raw_files,
        total_duckdb_tables=total_tables_override or sum(schema_tables.values()),
    )


class AuditPresetScenario(BaseModel):
    """Curated MILP audit portfolio scenario computed directly from live DuckDB data."""

    key: str
    title: str
    subtitle: str
    recommended: bool = False
    constraints_summary: str
    plan: AuditPlan


class ReallocationPresetScenario(BaseModel):
    """Curated budget-conserving LP reallocation scenario computed from live DuckDB data."""

    key: str
    title: str
    subtitle: str
    recommended: bool = False
    constraints_summary: str
    result: ReallocationSimulationResult


def get_curated_audit_scenarios(
    settings: Settings,
    *,
    fiscal_year: int | None = None,
) -> list[AuditPresetScenario]:
    """Build 3 ready-to-inspect MILP audit portfolios answering 'Where should we audit first?'."""
    specs = [
        (
            "enxuta",
            "Força-tarefa enxuta",
            "Máxima concentração de risco com uma equipe reduzida em 120 h.",
            False,
            "Até 10 cidades · 120 h · sem piso regional",
            AuditOptimizationConstraints(max_items=10, max_effort_hours=120.0),
            25.0,
        ),
        (
            "nacional",
            "Auditoria nacional equilibrada",
            "Cobertura obrigatória das 5 macrorregiões mantendo foco em alto risco.",
            True,
            "Até 15 cidades · 200 h · mín. 2 por região",
            AuditOptimizationConstraints(
                max_items=15,
                max_effort_hours=200.0,
                min_per_region={
                    "Norte": 2,
                    "Nordeste": 2,
                    "Centro-Oeste": 2,
                    "Sudeste": 2,
                    "Sul": 2,
                },
            ),
            25.0,
        ),
        (
            "ampliada",
            "Operação ampliada",
            "Varredura nacional de maior alcance para múltiplos times de controle.",
            False,
            "Até 30 cidades · 400 h · mín. 3 por região",
            AuditOptimizationConstraints(
                max_items=30,
                max_effort_hours=400.0,
                min_per_region={
                    "Norte": 3,
                    "Nordeste": 3,
                    "Centro-Oeste": 3,
                    "Sudeste": 3,
                    "Sul": 3,
                },
            ),
            20.0,
        ),
    ]

    scenarios: list[AuditPresetScenario] = []
    for key, title, subtitle, recommended, summary, constraints, min_atyp in specs:
        try:
            plan = build_audit_plan_from_duckdb(
                settings,
                constraints=constraints,
                fiscal_year=fiscal_year,
                min_atypicality=min_atyp,
            )
        except ValueError:
            fallback_cons = AuditOptimizationConstraints(
                max_items=constraints.max_items,
                max_effort_hours=constraints.max_effort_hours,
            )
            plan = build_audit_plan_from_duckdb(
                settings,
                constraints=fallback_cons,
                fiscal_year=fiscal_year,
                min_atypicality=0.0,
            )
        scenarios.append(
            AuditPresetScenario(
                key=key,
                title=title,
                subtitle=subtitle,
                recommended=recommended,
                constraints_summary=summary,
                plan=plan,
            )
        )
    return scenarios


def get_curated_reallocation_scenarios(
    settings: Settings,
    *,
    limit: int = 24,
) -> list[ReallocationPresetScenario]:
    """Build 3 budget-conserving LP reallocation proposals across Brazil."""
    specs = [
        (
            "conservador",
            "Ajuste conservador (±10%)",
            "Pequena realocação preservando 90% da base original de cada cidade.",
            False,
            "Teto R$ 3.000/hab · trava de desvio 75",
            ReallocationConstraints(
                reallocation_fraction=0.10,
                max_per_capita_brl=3000.0,
                max_atypicality_recipient=75.0,
            ),
        ),
        (
            "equilibrio",
            "Equilíbrio social (±20%)",
            "Redireciona de cidades atípicas para baixo IDEB e planos detalhados.",
            True,
            "Teto R$ 2.500/hab · trava de desvio 65",
            ReallocationConstraints(
                reallocation_fraction=0.20,
                max_per_capita_brl=2500.0,
                max_atypicality_recipient=65.0,
            ),
        ),
        (
            "carencia",
            "Foco máximo em carência (±35%)",
            "Concentra até 35% do orçamento nos municípios com maior déficit educacional.",
            False,
            "Teto R$ 1.500/hab · trava de desvio 50",
            ReallocationConstraints(
                reallocation_fraction=0.35,
                max_per_capita_brl=1500.0,
                max_atypicality_recipient=50.0,
            ),
        ),
    ]

    scenarios: list[ReallocationPresetScenario] = []
    half = max(1, limit // 2)
    for key, title, subtitle, recommended, summary, constraints in specs:
        full_res = run_counterfactual_simulation_from_duckdb(settings, constraints, limit=5000)
        sorted_desc = sorted(full_res.allocations, key=lambda a: a.delta_brl, reverse=True)
        gainers = [a for a in sorted_desc if a.delta_brl > 1.0][:half]
        losers = list(
            reversed(
                [a for a in reversed(sorted_desc) if a.delta_brl < -1.0][
                    : limit - len(gainers)
                ]
            )
        )
        trimmed = (gainers + losers) or sorted_desc[:limit]
        scenarios.append(
            ReallocationPresetScenario(
                key=key,
                title=title,
                subtitle=subtitle,
                recommended=recommended,
                constraints_summary=summary,
                result=full_res.model_copy(update={"allocations": trimmed}),
            )
        )
    return scenarios


class SanctionedSupplierRow(BaseModel):
    """Single private supplier matched against official federal sanction registries."""

    cnpj: str
    entity_name: str
    registries: str
    worst_temporal_status: str
    total_received_brl: float
    amount_during_sanction_brl: float
    amount_before_sanction_brl: float
    distinct_municipalities: int
    distinct_parliamentarians: int
    in_rfb_graph: bool


class SanctionsOverviewSummary(BaseModel):
    """Headline counts and top suppliers matched against CEIS, TCU Debarred, and MTE."""

    sanctioned_cnpjs_count: int = 0
    total_received_brl: float = 0.0
    amount_during_sanction_brl: float = 0.0
    amount_while_listed_ceis_brl: float = 0.0
    amount_before_sanction_brl: float = 0.0
    ceis_count: int = 0
    tcu_count: int = 0
    mte_count: int = 0
    paid_during_tcu_count: int = 0
    paid_while_listed_ceis_count: int = 0
    critical_rfb_status_count: int = 0
    rfb_paid_after_status_count: int = 0
    rfb_status_after_payment_count: int = 0
    young_companies_count: int = 0
    pre_payment_shared_partner_count: int = 0
    multi_flag_count: int = 0
    top_suppliers: list[SanctionedSupplierRow] = Field(default_factory=list)


class CorporateRedFlagRow(BaseModel):
    """Supplier enriched with the 9 literature-backed corporate red flags."""

    cnpj: str
    razao_social: str | None = None
    uf: str | None = None
    rfb_status: str | None = None
    share_capital_brl: float | None = None
    total_received_brl: float = 0.0
    received_to_capital_ratio: float | None = None
    red_flags_count: int = 0
    flag_summary_ptbr: str = ""


class MunicipalityEfficiencyRow(BaseModel):
    """Municipality positioned in the Pix volume vs. social progress efficiency matrix."""

    ibge_code: str
    municipality_name: str
    uf: str
    region: str
    population_tier: str
    pix_2020_2024_brl: float
    pix_per_capita_2020_2024: float
    pix_peer_percentile: float
    social_progress_z: float | None = None
    efficiency_quadrant: str
    max_atypicality_score: float = 0.0
    sanctioned_suppliers_count: int = 0
    sanctioned_amount_brl: float = 0.0
    delta_ideb_iniciais: float | None = None
    delta_formal_jobs: float | None = None


class EfficiencyQuadrantSummary(BaseModel):
    """Aggregate efficiency breakdown and extreme cases for Tab 3 visual contrast."""

    alta_conversao_count: int = 0
    baixa_conversao_alerta_count: int = 0
    alto_pix_estavel_count: int = 0
    baixa_conversao_sanctioned_cities: int = 0
    scatter_sample: list[MunicipalityEfficiencyRow] = Field(default_factory=list)
    top_alta_conversao: list[MunicipalityEfficiencyRow] = Field(default_factory=list)
    top_baixa_conversao: list[MunicipalityEfficiencyRow] = Field(default_factory=list)


class SpotlightCaseCard(BaseModel):
    """Clickable real-world case card highlighting concrete project findings."""

    case_key: str
    tag: str
    accent: str
    title: str
    metric_highlight: str
    summary_line: str
    entity_type: Literal["municipality", "supplier"]
    entity_id: str
    entity_uf: str | None = None


def get_entity_osint_mentions(
    settings: Settings,
    entity_type: str,
    entity_id: str,
    *,
    limit: int = 6,
) -> list[OSINTMentionRow]:
    """Return filtered OSINT media/control-body mentions for a municipality or CNPJ."""
    if not _has_table(settings, "marts", "fct_osint_media_mentions"):
        return []
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        """
        SELECT
            entity_type, entity_id, entity_label, uf, title,
            source_name, source_domain, published_at, url,
            mention_category, match_confidence
        FROM marts.fct_osint_media_mentions
        WHERE entity_type = ? AND entity_id = ?
        ORDER BY match_confidence DESC, published_at DESC NULLS LAST
        LIMIT ?
        """,
        [entity_type, entity_id, int(limit)],
    )
    return [
        OSINTMentionRow(
            entity_type=str(r[0]),
            entity_id=str(r[1]),
            entity_label=str(r[2]),
            uf=str(r[3]) if r[3] is not None else None,
            title=str(r[4]),
            source_name=str(r[5]),
            source_domain=str(r[6]) if r[6] is not None else None,
            published_at=str(r[7]) if r[7] is not None else None,
            url=str(r[8]),
            mention_category=str(r[9]),
            match_confidence=float(r[10] or 0.0),
        )
        for r in rows
    ]


def get_sanctions_overview(settings: Settings, *, limit: int = 50) -> SanctionsOverviewSummary:
    """Return national sanctions summary and top sanctioned amendment recipients."""
    if not _has_table(settings, "features", "supplier_sanctions_summary"):
        return SanctionsOverviewSummary()

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        s_cols = {
            str(r[0])
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'features' AND table_name = 'supplier_sanctions_summary'"
            ).fetchall()
        }
        ceis_col = (
            "COALESCE(SUM(amount_while_listed_ceis_brl), 0.0)"
            if "amount_while_listed_ceis_brl" in s_cols
            else "0.0"
        )
        ceis_cnt_col = (
            "SUM(CASE WHEN amount_while_listed_ceis_brl > 0.0 THEN 1 ELSE 0 END)"
            if "amount_while_listed_ceis_brl" in s_cols
            else "0"
        )
        agg = conn.execute(
            f"""
            SELECT
                COUNT(*),
                COALESCE(SUM(total_received_brl), 0.0),
                COALESCE(SUM(amount_during_sanction_brl), 0.0),
                {ceis_col},
                COALESCE(SUM(amount_before_sanction_brl), 0.0),
                SUM(CASE WHEN registries LIKE '%CEIS%' THEN 1 ELSE 0 END),
                SUM(CASE WHEN registries LIKE '%TCU%' THEN 1 ELSE 0 END),
                SUM(CASE WHEN registries LIKE '%MTE%' THEN 1 ELSE 0 END),
                SUM(
                    CASE
                        WHEN registries LIKE '%TCU%' AND amount_during_sanction_brl > 0.0
                        THEN 1 ELSE 0
                    END
                ),
                {ceis_cnt_col}
            FROM features.supplier_sanctions_summary
            """
        ).fetchone()
        crit_cnt = 0
        multi_cnt = 0
        rfb_after_pay = 0
        rfb_paid_after = 0
        young_cnt = 0
        pre_qsa_cnt = 0
        if _has_table(settings, "features", "supplier_corporate_flags"):
            cf_cols = {
                str(r[0])
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'features' AND table_name = 'supplier_corporate_flags'"
                ).fetchall()
            }
            rfb_timing_expr = (
                "SUM(CASE WHEN is_critical_rfb_status_flag "
                "AND rfb_status_timing = 'paid_after_rfb_status' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN is_critical_rfb_status_flag "
                "AND rfb_status_timing = 'status_after_last_payment' THEN 1 ELSE 0 END)"
                if "rfb_status_timing" in cf_cols
                else "0, 0"
            )
            pre_qsa_expr = (
                "SUM(CASE WHEN COALESCE(has_pre_payment_shared_partner, FALSE) THEN 1 ELSE 0 END)"
                if "has_pre_payment_shared_partner" in cf_cols
                else "0"
            )
            cf = conn.execute(
                f"""
                SELECT
                    SUM(CASE WHEN is_critical_rfb_status_flag THEN 1 ELSE 0 END),
                    SUM(CASE WHEN red_flags_count >= 2 THEN 1 ELSE 0 END),
                    {rfb_timing_expr},
                    SUM(CASE WHEN is_young_company_flag THEN 1 ELSE 0 END),
                    {pre_qsa_expr}
                FROM features.supplier_corporate_flags
                """
            ).fetchone()
            if cf:
                crit_cnt = int(cf[0] or 0)
                multi_cnt = int(cf[1] or 0)
                rfb_paid_after = int(cf[2] or 0)
                rfb_after_pay = int(cf[3] or 0)
                young_cnt = int(cf[4] or 0)
                pre_qsa_cnt = int(cf[5] or 0)

        ceis_order = (
            "amount_while_listed_ceis_brl DESC,"
            if "amount_while_listed_ceis_brl" in s_cols
            else ""
        )
        top_rows = conn.execute(
            f"""
            SELECT
                cnpj, entity_name, registries, worst_temporal_status,
                total_received_brl, amount_during_sanction_brl, amount_before_sanction_brl,
                distinct_municipalities, distinct_parliamentarians, in_rfb_graph
            FROM features.supplier_sanctions_summary
            ORDER BY amount_during_sanction_brl DESC, {ceis_order} total_received_brl DESC
            LIMIT ?
            """,
            [int(limit)],
        ).fetchall()

    return SanctionsOverviewSummary(
        sanctioned_cnpjs_count=int(agg[0] or 0) if agg else 0,
        total_received_brl=float(agg[1] or 0.0) if agg else 0.0,
        amount_during_sanction_brl=float(agg[2] or 0.0) if agg else 0.0,
        amount_while_listed_ceis_brl=float(agg[3] or 0.0) if agg else 0.0,
        amount_before_sanction_brl=float(agg[4] or 0.0) if agg else 0.0,
        ceis_count=int(agg[5] or 0) if agg else 0,
        tcu_count=int(agg[6] or 0) if agg else 0,
        mte_count=int(agg[7] or 0) if agg else 0,
        paid_during_tcu_count=int(agg[8] or 0) if agg else 0,
        paid_while_listed_ceis_count=int(agg[9] or 0) if agg else 0,
        critical_rfb_status_count=crit_cnt,
        rfb_paid_after_status_count=rfb_paid_after,
        rfb_status_after_payment_count=rfb_after_pay,
        young_companies_count=young_cnt,
        pre_payment_shared_partner_count=pre_qsa_cnt,
        multi_flag_count=multi_cnt,
        top_suppliers=[
            SanctionedSupplierRow(
                cnpj=str(r[0]),
                entity_name=str(r[1] or r[0]),
                registries=str(r[2]),
                worst_temporal_status=str(r[3]),
                total_received_brl=float(r[4] or 0.0),
                amount_during_sanction_brl=float(r[5] or 0.0),
                amount_before_sanction_brl=float(r[6] or 0.0),
                distinct_municipalities=int(r[7] or 0),
                distinct_parliamentarians=int(r[8] or 0),
                in_rfb_graph=bool(r[9]),
            )
            for r in top_rows
        ],
    )


def get_top_corporate_red_flags(
    settings: Settings, *, limit: int = 50
) -> list[CorporateRedFlagRow]:
    """Return private suppliers ranked by convergent literature corporate flags."""
    if not _has_table(settings, "features", "supplier_corporate_flags"):
        return []
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        """
        SELECT
            cnpj, razao_social, uf, rfb_status, share_capital_brl,
            total_received_brl, received_to_capital_ratio, red_flags_count, flag_summary_ptbr
        FROM features.supplier_corporate_flags
        WHERE red_flags_count >= 1
        ORDER BY red_flags_count DESC, total_received_brl DESC
        LIMIT ?
        """,
        [int(limit)],
    )
    return [
        CorporateRedFlagRow(
            cnpj=str(r[0]),
            razao_social=str(r[1]) if r[1] is not None else None,
            uf=str(r[2]) if r[2] is not None else None,
            rfb_status=str(r[3]) if r[3] is not None else None,
            share_capital_brl=float(r[4]) if r[4] is not None else None,
            total_received_brl=float(r[5] or 0.0),
            received_to_capital_ratio=float(r[6]) if r[6] is not None else None,
            red_flags_count=int(r[7] or 0),
            flag_summary_ptbr=str(r[8] or ""),
        )
        for r in rows
    ]


def get_efficiency_matrix_summary(
    settings: Settings, *, limit_per_quadrant: int = 12
) -> EfficiencyQuadrantSummary:
    """Summarize the municipal efficiency quadrants and return scatter + contrast lists."""
    if not _has_table(settings, "features", "municipality_efficiency_matrix"):
        return EfficiencyQuadrantSummary()

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        counts_rows = conn.execute(
            """
            SELECT
                efficiency_quadrant,
                COUNT(*),
                SUM(CASE WHEN sanctioned_suppliers_count > 0 THEN 1 ELSE 0 END)
            FROM features.municipality_efficiency_matrix
            GROUP BY efficiency_quadrant
            """
        ).fetchall()
        q_counts: dict[str, tuple[int, int]] = {
            str(r[0]): (int(r[1] or 0), int(r[2] or 0)) for r in counts_rows
        }

        scatter_rows = conn.execute(
            """
            SELECT
                ibge_code, municipality_name, uf, region, population_tier,
                pix_2020_2024_brl, pix_per_capita_2020_2024, pix_peer_percentile,
                social_progress_z, efficiency_quadrant, max_atypicality_score,
                sanctioned_suppliers_count, sanctioned_amount_brl,
                delta_ideb_iniciais, delta_formal_jobs
            FROM features.municipality_efficiency_matrix
            WHERE social_progress_z IS NOT NULL AND pix_2020_2024_brl > 0
            ORDER BY
                CASE
                    WHEN efficiency_quadrant IN ('alta_conversao', 'baixa_conversao_alerta')
                    THEN 1 ELSE 0
                END DESC,
                pix_2020_2024_brl DESC
            LIMIT 1400
            """
        ).fetchall()

        top_alta = conn.execute(
            """
            SELECT
                ibge_code, municipality_name, uf, region, population_tier,
                pix_2020_2024_brl, pix_per_capita_2020_2024, pix_peer_percentile,
                social_progress_z, efficiency_quadrant, max_atypicality_score,
                sanctioned_suppliers_count, sanctioned_amount_brl,
                delta_ideb_iniciais, delta_formal_jobs
            FROM features.municipality_efficiency_matrix
            WHERE efficiency_quadrant = 'alta_conversao'
            ORDER BY pix_2020_2024_brl DESC
            LIMIT ?
            """,
            [int(limit_per_quadrant)],
        ).fetchall()

        top_baixa = conn.execute(
            """
            SELECT
                ibge_code, municipality_name, uf, region, population_tier,
                pix_2020_2024_brl, pix_per_capita_2020_2024, pix_peer_percentile,
                social_progress_z, efficiency_quadrant, max_atypicality_score,
                sanctioned_suppliers_count, sanctioned_amount_brl,
                delta_ideb_iniciais, delta_formal_jobs
            FROM features.municipality_efficiency_matrix
            WHERE efficiency_quadrant = 'baixa_conversao_alerta'
            ORDER BY
                CASE WHEN sanctioned_suppliers_count > 0 THEN 1 ELSE 0 END DESC,
                sanctioned_amount_brl DESC,
                pix_2020_2024_brl DESC
            LIMIT ?
            """,
            [int(limit_per_quadrant)],
        ).fetchall()

    def _to_row(r: tuple[Any, ...]) -> MunicipalityEfficiencyRow:
        return MunicipalityEfficiencyRow(
            ibge_code=str(r[0]),
            municipality_name=str(r[1]),
            uf=str(r[2]),
            region=str(r[3]),
            population_tier=str(r[4]),
            pix_2020_2024_brl=float(r[5] or 0.0),
            pix_per_capita_2020_2024=float(r[6] or 0.0),
            pix_peer_percentile=float(r[7] or 0.0),
            social_progress_z=float(r[8]) if r[8] is not None else None,
            efficiency_quadrant=str(r[9]),
            max_atypicality_score=float(r[10] or 0.0),
            sanctioned_suppliers_count=int(r[11] or 0),
            sanctioned_amount_brl=float(r[12] or 0.0),
            delta_ideb_iniciais=float(r[13]) if r[13] is not None else None,
            delta_formal_jobs=float(r[14]) if r[14] is not None else None,
        )

    return EfficiencyQuadrantSummary(
        alta_conversao_count=q_counts.get("alta_conversao", (0, 0))[0],
        baixa_conversao_alerta_count=q_counts.get("baixa_conversao_alerta", (0, 0))[0],
        alto_pix_estavel_count=q_counts.get("alto_pix_estavel", (0, 0))[0],
        baixa_conversao_sanctioned_cities=q_counts.get("baixa_conversao_alerta", (0, 0))[1],
        scatter_sample=[_to_row(r) for r in scatter_rows],
        top_alta_conversao=[_to_row(r) for r in top_alta],
        top_baixa_conversao=[_to_row(r) for r in top_baixa],
    )


def _humanize_spotlight_summary(raw_summary: str) -> str:
    """Rewrite internal database flag tokens into crisp newspaper Portuguese for Tab 1."""
    txt = str(raw_summary or "")
    replacements = (
        ("CEIS_CGU, TCU_INIDONEOS", "TCU e Governo Federal"),
        ("TCU_INIDONEOS", "TCU"),
        ("CEIS_CGU", "Governo Federal"),
        ("Pago durante inidoneidade", "Proibida de contratar e paga mesmo assim"),
        ("Pago enquanto listado", "Paga enquanto constava punida"),
        ("RFB INAPTA após repasses (OMISSAO DE DECLARACOES)", "depois ficou irregular na Receita"),
        ("RFB SUSPENSA após repasses (DETERMINACAO JUDICIAL)", "suspensa por decisão judicial"),
        ("Situação RFB INAPTA (OMISSAO DE DECLARACOES)", "Irregular na Receita Federal"),
        (
            "Situação RFB SUSPENSA (DETERMINACAO JUDICIAL)",
            "Suspensa na Receita por decisão judicial",
        ),
        ("ME/EPP guarda-chuva com", "Empresa pequena com"),
        ("CNAEs secundários", "ramos diferentes"),
        ("1 sócio(s) em comum com outras 1 beneficiária(s)", "1 sócio em comum com outra empresa"),
        ("sócio(s) em comum com outras", "sócios em comum com"),
        ("beneficiária(s)", "empresas"),
        ("Dependência de parlamentar único (>= R$ 2 mi)", "Só 1 parlamentar enviou (>= R$ 2 mi)"),
        ("raízes de CNPJ", "outras empresas"),
        ("Empresa aberta há", "Aberta há"),
    )
    for src, dst in replacements:
        txt = txt.replace(src, dst)
    parts = [part.strip() for part in txt.split(" · ") if part.strip()]
    if len(parts) > 2:
        extra = len(parts) - 2
        suffix = f"(+{extra} sinal no dossiê)" if extra == 1 else f"(+{extra} sinais no dossiê)"
        return f"{parts[0]} · {parts[1]} {suffix}"
    return " · ".join(parts)


def get_spotlight_cases(settings: Settings) -> list[SpotlightCaseCard]:
    """Select up to 4 verified real spotlight cases across sanctions, efficiency, and flags."""
    cases: list[SpotlightCaseCard] = []
    used_cnpjs: set[str] = set()
    used_ibges: set[str] = set()

    if _has_table(settings, "features", "supplier_corporate_flags"):
        manager = DuckDBManager(settings.duckdb_path)
        s_rows = manager.query_fetchall(
            """
            SELECT
                cnpj, razao_social, uf, total_received_brl, red_flags_count,
                flag_summary_ptbr, worst_sanction_temporal_status
            FROM features.supplier_corporate_flags
            WHERE has_official_sanction = TRUE
            ORDER BY
                CASE
                    WHEN worst_sanction_temporal_status = 'during_active_sanction' THEN 3
                    WHEN worst_sanction_temporal_status = 'paid_while_listed_in_ceis' THEN 2
                    WHEN is_critical_rfb_status_flag THEN 1
                    ELSE 0
                END DESC,
                red_flags_count DESC,
                total_received_brl DESC
            LIMIT 1
            """
        )
        if s_rows:
            r = s_rows[0]
            cnpj = str(r[0])
            used_cnpjs.add(cnpj)
            brl = float(r[3] or 0.0)
            t_status = str(r[6] or "")
            tag = (
                "Paga Mesmo Punida"
                if t_status in {"during_active_sanction", "paid_while_listed_in_ceis"}
                else "Empresa Punida"
            )
            cases.append(
                SpotlightCaseCard(
                    case_key="spotlight_sanction",
                    tag=tag,
                    accent="#E05A47",
                    title=str(r[1] or cnpj),
                    metric_highlight=f"R$ {brl / 1e6:.1f} mi".replace(".", ","),
                    summary_line=_humanize_spotlight_summary(str(r[5] or "")),
                    entity_type="supplier",
                    entity_id=cnpj,
                    entity_uf=str(r[2]) if r[2] is not None else None,
                )
            )

    if _has_table(settings, "features", "municipality_efficiency_matrix"):
        manager = DuckDBManager(settings.duckdb_path)
        alta_rows = manager.query_fetchall(
            """
            SELECT
                ibge_code, municipality_name, uf, pix_2020_2024_brl,
                social_progress_z, delta_ideb_iniciais, delta_formal_jobs
            FROM features.municipality_efficiency_matrix
            WHERE efficiency_quadrant = 'alta_conversao' AND pix_2020_2024_brl > 0
            ORDER BY
                CASE WHEN pix_2020_2024_brl >= 15000000 THEN 1 ELSE 0 END DESC,
                social_progress_z DESC,
                pix_2020_2024_brl DESC
            LIMIT 1
            """
        )
        if alta_rows:
            r = alta_rows[0]
            ibge = str(r[0])
            used_ibges.add(ibge)
            brl = float(r[3] or 0.0)
            cases.append(
                SpotlightCaseCard(
                    case_key="spotlight_high_eff",
                    tag="Onde o Pix Funcionou",
                    accent="#3DD68C",
                    title=f"{r[1]} ({r[2]})",
                    metric_highlight="Avançou muito mais",
                    summary_line=(
                        f"R$ {brl / 1e6:.1f} mi em Pix · nota social bem acima de cidades parecidas"
                    ).replace(".", ","),
                    entity_type="municipality",
                    entity_id=ibge,
                    entity_uf=str(r[2]),
                )
            )

        baixa_rows = manager.query_fetchall(
            """
            SELECT
                ibge_code, municipality_name, uf, pix_2020_2024_brl,
                social_progress_z, sanctioned_suppliers_count, sanctioned_amount_brl
            FROM features.municipality_efficiency_matrix
            WHERE efficiency_quadrant = 'baixa_conversao_alerta' AND pix_2020_2024_brl > 0
            ORDER BY
                CASE WHEN sanctioned_suppliers_count > 0 THEN 1 ELSE 0 END DESC,
                sanctioned_amount_brl DESC,
                pix_2020_2024_brl DESC
            LIMIT 3
            """
        )
        for r in baixa_rows:
            ibge = str(r[0])
            if ibge in used_ibges:
                continue
            used_ibges.add(ibge)
            brl = float(r[3] or 0.0)
            s_cnt = int(r[5] or 0)
            s_part = (
                " · 1 empresa punida"
                if s_cnt == 1
                else (f" · {s_cnt} empresas punidas" if s_cnt > 1 else "")
            )
            cases.append(
                SpotlightCaseCard(
                    case_key="spotlight_low_eff",
                    tag="Alto Pix · Baixo Avanço",
                    accent="#F59E0B",
                    title=f"{r[1]} ({r[2]})",
                    metric_highlight="Ficou para trás",
                    summary_line=(
                        f"R$ {brl / 1e6:.1f} mi em Pix · abaixo de cidades parecidas{s_part}"
                    ).replace(".", ","),
                    entity_type="municipality",
                    entity_id=ibge,
                    entity_uf=str(r[2]),
                )
            )
            break

    if _has_table(settings, "features", "supplier_corporate_flags"):
        manager = DuckDBManager(settings.duckdb_path)
        flag_rows = manager.query_fetchall(
            """
            SELECT
                cnpj, razao_social, uf, total_received_brl,
                red_flags_count, received_to_capital_ratio, flag_summary_ptbr
            FROM features.supplier_corporate_flags
            WHERE red_flags_count >= 2
            ORDER BY
                red_flags_count DESC,
                COALESCE(received_to_capital_ratio, 0.0) DESC,
                total_received_brl DESC
            LIMIT 5
            """
        )
        for r in flag_rows:
            cnpj = str(r[0])
            if cnpj in used_cnpjs:
                continue
            cases.append(
                SpotlightCaseCard(
                    case_key="spotlight_corp_flags",
                    tag=f"{int(r[4] or 0)} Sinais de Alerta",
                    accent="#A78BFA",
                    title=str(r[1] or cnpj),
                    metric_highlight=f"R$ {float(r[3] or 0.0) / 1e6:.1f} mi".replace(".", ","),
                    summary_line=_humanize_spotlight_summary(str(r[6] or "")),
                    entity_type="supplier",
                    entity_id=cnpj,
                    entity_uf=str(r[2]) if r[2] is not None else None,
                )
            )
            break

    return cases


class TopParliamentarianRow(BaseModel):
    """Ranked individual parliamentarian summary for quick discovery on Tab 1."""

    author_name_norm: str
    display_name: str
    chamber: str | None = None
    party: str | None = None
    uf: str | None = None
    total_brl: float = 0.0
    municipalities_count: int = 0
    zero_vote_brl: float = 0.0


def get_top_parliamentarians(
    settings: Settings,
    *,
    fiscal_year: int | None = None,
    uf: str | None = None,
    limit: int = 6,
) -> list[TopParliamentarianRow]:
    """Return top individual parliamentarians by tracked amendment volume."""
    if not _has_table(settings, "features", "author_electoral_disconnect"):
        return []

    has_dim_parl = _has_table(settings, "marts", "dim_parliamentarians")
    where_parts = ["COALESCE(d.author_type, 'individual') = 'individual'"]
    params: list[Any] = []
    if fiscal_year is not None:
        where_parts.append("d.fiscal_year = ?")
        params.append(int(fiscal_year))
    if uf:
        where_parts.append("UPPER(d.uf) = ?")
        params.append(str(uf).strip().upper())

    where_sql = " AND ".join(where_parts)
    params.append(max(1, int(limit)))

    if has_dim_parl:
        query = f"""
            WITH parl_dim AS (
                SELECT
                    UPPER(TRIM(name_norm)) AS key_norm,
                    ANY_VALUE(COALESCE(name, full_name)) AS display_name,
                    ANY_VALUE(chamber) AS chamber,
                    ANY_VALUE(party) AS party,
                    ANY_VALUE(uf) AS uf
                FROM marts.dim_parliamentarians
                WHERE name_norm IS NOT NULL AND TRIM(name_norm) <> ''
                GROUP BY UPPER(TRIM(name_norm))
            )
            SELECT
                UPPER(TRIM(d.author_name_norm)) AS author_key,
                COALESCE(p.display_name, UPPER(TRIM(d.author_name_norm))) AS display_name,
                p.chamber,
                p.party,
                p.uf,
                COALESCE(SUM(d.amount_brl), 0.0) AS total_brl,
                COUNT(DISTINCT d.ibge_code) AS munis_count,
                COALESCE(
                    SUM(
                        CASE
                            WHEN COALESCE(d.zero_vote_municipality, FALSE)
                            THEN d.amount_brl ELSE 0.0
                        END
                    ),
                    0.0
                ) AS zero_vote_brl
            FROM features.author_electoral_disconnect AS d
            LEFT JOIN parl_dim AS p
                ON UPPER(TRIM(d.author_name_norm)) = p.key_norm
            WHERE {where_sql}
            GROUP BY author_key, display_name, p.chamber, p.party, p.uf
            ORDER BY total_brl DESC
            LIMIT ?
        """
    else:
        query = f"""
            SELECT
                UPPER(TRIM(d.author_name_norm)) AS author_key,
                UPPER(TRIM(d.author_name_norm)) AS display_name,
                NULL AS chamber,
                NULL AS party,
                NULL AS uf,
                COALESCE(SUM(d.amount_brl), 0.0) AS total_brl,
                COUNT(DISTINCT d.ibge_code) AS munis_count,
                COALESCE(
                    SUM(
                        CASE
                            WHEN COALESCE(d.zero_vote_municipality, FALSE)
                            THEN d.amount_brl ELSE 0.0
                        END
                    ),
                    0.0
                ) AS zero_vote_brl
            FROM features.author_electoral_disconnect AS d
            WHERE {where_sql}
            GROUP BY author_key
            ORDER BY total_brl DESC
            LIMIT ?
        """

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        rows = conn.execute(query, params).fetchall()

    results: list[TopParliamentarianRow] = []
    for r in rows:
        key = str(r[0])
        raw_disp = str(r[1] or key)
        disp = raw_disp.title() if raw_disp.isupper() else raw_disp
        results.append(
            TopParliamentarianRow(
                author_name_norm=key,
                display_name=disp,
                chamber=str(r[2]) if r[2] is not None else None,
                party=str(r[3]) if r[3] is not None else None,
                uf=str(r[4]) if r[4] is not None else None,
                total_brl=float(r[5] or 0.0),
                municipalities_count=int(r[6] or 0),
                zero_vote_brl=float(r[7] or 0.0),
            )
        )
    return results


class ParliamentarianCityRow(BaseModel):
    """Municipality funded by a parliamentarian with voting and efficiency context."""

    ibge_code: str
    municipality_name: str
    uf: str
    total_brl: float
    amendment_count: int = 0
    votes: int | None = None
    zero_vote_municipality: bool = False
    efficiency_quadrant: str | None = None


class ParliamentarianSupplierRow(BaseModel):
    """Private supplier linked to a parliamentarian via federal amendment payments."""

    cnpj: str
    razao_social: str | None = None
    uf: str | None = None
    total_brl: float
    has_official_sanction: bool = False
    sanction_registries: str | None = None
    red_flags_count: int = 0


class ParliamentarianDossier(BaseModel):
    """Complete analytical dossier closing the City <-> Supplier <-> Parliamentarian triangle."""

    author_name_norm: str
    display_name: str
    chamber: str | None = None
    party: str | None = None
    uf: str | None = None
    author_type: str = "individual"
    total_sent_brl: float = 0.0
    municipalities_count: int = 0
    zero_vote_brl: float = 0.0
    zero_vote_share_pct: float = 0.0
    zero_vote_cities_count: int = 0
    mean_workplan_vagueness: float | None = None
    sanctioned_suppliers_count: int = 0
    sanctioned_payments_brl: float = 0.0
    top_cities: list[ParliamentarianCityRow] = Field(default_factory=list)
    top_suppliers: list[ParliamentarianSupplierRow] = Field(default_factory=list)
    sanctioned_payments_sample: list[ParliamentarianSupplierRow] = Field(default_factory=list)
    methodological_disclaimer: str = METHODOLOGICAL_DISCLAIMER


class ModelBacktestMetric(BaseModel):
    """Empirical lift metric evaluating how well unsupervised scores concentrate alerts."""

    model_label: str
    target_label: str
    top_bucket_label: str
    top_rate_pct: float
    base_rate_pct: float
    lift_multiple: float
    top_n: int
    base_n: int
    interpretation_ptbr: str


class ModelBacktestSummary(BaseModel):
    """Collection of empirical out-of-label Lift validations for Tab 5."""

    metrics: list[ModelBacktestMetric] = Field(default_factory=list)
    methodological_note: str = (
        "Os modelos de atipicidade e rede são não-supervisionados (não usam sanções no treino). "
        "O Lift compara a taxa de alertas no Top 10% do ranking contra a média de toda a base."
    )


def get_parliamentarian_dossier(
    settings: Settings, author_name_norm: str
) -> ParliamentarianDossier | None:
    """Assemble funding, zero-vote disconnect, cities, suppliers, and sanctions for an author."""
    norm_key = str(author_name_norm or "").strip().upper()
    if not norm_key or not _has_table(settings, "features", "author_electoral_disconnect"):
        return None

    has_dim_parl = _has_table(settings, "marts", "dim_parliamentarians")
    has_eff = _has_table(settings, "features", "municipality_efficiency_matrix")
    has_risk = _has_table(settings, "features", "municipality_risk_profile")
    has_edges = _has_table(settings, "features", "network_edges")
    has_sup_net = _has_table(settings, "features", "supplier_network_risk")
    has_flags = _has_table(settings, "features", "supplier_corporate_flags")
    has_sanc_pay = _has_table(settings, "marts", "fct_sanctioned_amendment_payments")

    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        agg_rows = conn.execute(
            """
            SELECT
                ANY_VALUE(author_type),
                COALESCE(SUM(amount_brl), 0.0),
                COUNT(DISTINCT ibge_code),
                COALESCE(
                    SUM(
                        CASE
                            WHEN COALESCE(zero_vote_municipality, FALSE)
                            THEN amount_brl ELSE 0.0
                        END
                    ),
                    0.0
                ),
                COUNT(DISTINCT CASE WHEN COALESCE(zero_vote_municipality, FALSE) THEN ibge_code END)
            FROM features.author_electoral_disconnect
            WHERE UPPER(TRIM(author_name_norm)) = ?
            """,
            [norm_key],
        ).fetchall()
        if not agg_rows or float(agg_rows[0][1] or 0.0) <= 0.0:
            return None

        author_type = str(agg_rows[0][0] or "individual")
        total_sent = float(agg_rows[0][1] or 0.0)
        munis_count = int(agg_rows[0][2] or 0)
        zv_brl = float(agg_rows[0][3] or 0.0)
        zv_cities = int(agg_rows[0][4] or 0)
        zv_pct = round(100.0 * zv_brl / total_sent, 1) if total_sent > 0.0 else 0.0

        display_name = norm_key.title()
        chamber: str | None = None
        party: str | None = None
        uf: str | None = None
        if has_dim_parl:
            p_rows = conn.execute(
                """
                SELECT name, full_name, chamber, party, uf
                FROM marts.dim_parliamentarians
                WHERE UPPER(TRIM(name_norm)) = ?
                LIMIT 1
                """,
                [norm_key],
            ).fetchall()
            if p_rows:
                display_name = str(p_rows[0][0] or p_rows[0][1] or display_name)
                chamber = str(p_rows[0][2]) if p_rows[0][2] is not None else None
                party = str(p_rows[0][3]) if p_rows[0][3] is not None else None
                uf = str(p_rows[0][4]) if p_rows[0][4] is not None else None

        eff_join = (
            "LEFT JOIN features.municipality_efficiency_matrix AS e ON c.ibge_code = e.ibge_code"
            if has_eff
            else ""
        )
        eff_col = "e.efficiency_quadrant" if has_eff else "CAST(NULL AS VARCHAR)"
        city_rows = conn.execute(
            f"""
            WITH c AS (
                SELECT
                    ibge_code,
                    ANY_VALUE(municipality_name) AS municipality_name,
                    ANY_VALUE(uf) AS uf,
                    COALESCE(SUM(amount_brl), 0.0) AS total_brl,
                    COALESCE(SUM(amendment_count), 0) AS amendment_count,
                    MAX(municipality_votes) AS votes,
                    BOOL_OR(COALESCE(zero_vote_municipality, FALSE)) AS zero_vote
                FROM features.author_electoral_disconnect
                WHERE UPPER(TRIM(author_name_norm)) = ?
                GROUP BY ibge_code
            )
            SELECT
                c.ibge_code, c.municipality_name, c.uf, c.total_brl,
                c.amendment_count, c.votes, c.zero_vote, {eff_col}
            FROM c
            {eff_join}
            ORDER BY c.total_brl DESC
            LIMIT 20
            """,
            [norm_key],
        ).fetchall()
        top_cities = [
            ParliamentarianCityRow(
                ibge_code=str(r[0]),
                municipality_name=str(r[1]),
                uf=str(r[2]),
                total_brl=float(r[3] or 0.0),
                amendment_count=int(r[4] or 0),
                votes=int(r[5]) if r[5] is not None else None,
                zero_vote_municipality=bool(r[6]),
                efficiency_quadrant=str(r[7]) if r[7] is not None else None,
            )
            for r in city_rows
        ]
        if uf is None and top_cities:
            uf = top_cities[0].uf

        mean_vagueness: float | None = None
        if has_risk:
            v_row = conn.execute(
                """
                WITH funded AS (
                    SELECT DISTINCT ibge_code
                    FROM features.author_electoral_disconnect
                    WHERE UPPER(TRIM(author_name_norm)) = ?
                )
                SELECT AVG(r.mean_vagueness_index)
                FROM features.municipality_risk_profile AS r
                INNER JOIN funded AS f ON r.ibge_code = f.ibge_code
                WHERE r.mean_vagueness_index IS NOT NULL
                """,
                [norm_key],
            ).fetchone()
            if v_row and v_row[0] is not None:
                mean_vagueness = round(float(v_row[0]), 1)

        top_suppliers: list[ParliamentarianSupplierRow] = []
        if has_edges and has_sup_net:
            parl_node = f"PARL:{norm_key}"
            flags_join = (
                "LEFT JOIN features.supplier_corporate_flags AS f ON f.cnpj = s.cnpj"
                if has_flags
                else ""
            )
            f_cols = (
                "COALESCE(f.has_official_sanction, FALSE), f.sanction_registries, "
                "COALESCE(f.red_flags_count, 0)"
                if has_flags
                else "FALSE, CAST(NULL AS VARCHAR), 0"
            )
            sup_rows = conn.execute(
                f"""
                SELECT
                    REPLACE(e.target_id, 'CNPJ:', '') AS cnpj,
                    ANY_VALUE(s.razao_social),
                    ANY_VALUE(s.uf),
                    COALESCE(SUM(e.weight_brl), 0.0) AS total_brl,
                    {f_cols}
                FROM features.network_edges AS e
                LEFT JOIN features.supplier_network_risk AS s
                    ON s.cnpj = REPLACE(e.target_id, 'CNPJ:', '')
                {flags_join}
                WHERE e.source_id = ? AND e.target_id LIKE 'CNPJ:%'
                GROUP BY 1, f.has_official_sanction, f.sanction_registries, f.red_flags_count
                ORDER BY total_brl DESC
                LIMIT 15
                """,
                [parl_node],
            ).fetchall()
            top_suppliers = [
                ParliamentarianSupplierRow(
                    cnpj=str(r[0]),
                    razao_social=str(r[1]) if r[1] is not None else None,
                    uf=str(r[2]) if r[2] is not None else None,
                    total_brl=float(r[3] or 0.0),
                    has_official_sanction=bool(r[4]),
                    sanction_registries=str(r[5]) if r[5] is not None else None,
                    red_flags_count=int(r[6] or 0),
                )
                for r in sup_rows
            ]

        sanc_cnt = 0
        sanc_brl = 0.0
        sanc_sample: list[ParliamentarianSupplierRow] = []
        if has_sanc_pay:
            s_agg = conn.execute(
                """
                WITH dedup AS (
                    SELECT
                        cnpj,
                        fiscal_year,
                        ibge_code,
                        MAX(amount_received_brl) AS amt,
                        ANY_VALUE(entity_name) AS name,
                        ANY_VALUE(uf) AS uf,
                        STRING_AGG(DISTINCT registry, ', ') AS regs
                    FROM marts.fct_sanctioned_amendment_payments
                    WHERE UPPER(TRIM(author_name_norm)) = ?
                    GROUP BY cnpj, fiscal_year, ibge_code
                )
                SELECT
                    COUNT(DISTINCT cnpj),
                    COALESCE(SUM(amt), 0.0)
                FROM dedup
                """,
                [norm_key],
            ).fetchone()
            if s_agg:
                sanc_cnt = int(s_agg[0] or 0)
                sanc_brl = float(s_agg[1] or 0.0)

            s_rows = conn.execute(
                """
                WITH dedup AS (
                    SELECT
                        cnpj,
                        fiscal_year,
                        ibge_code,
                        MAX(amount_received_brl) AS amt,
                        ANY_VALUE(entity_name) AS name,
                        ANY_VALUE(uf) AS uf,
                        STRING_AGG(DISTINCT registry, ', ') AS regs
                    FROM marts.fct_sanctioned_amendment_payments
                    WHERE UPPER(TRIM(author_name_norm)) = ?
                    GROUP BY cnpj, fiscal_year, ibge_code
                )
                SELECT
                    cnpj,
                    ANY_VALUE(name),
                    ANY_VALUE(uf),
                    COALESCE(SUM(amt), 0.0) AS total_brl,
                    STRING_AGG(DISTINCT regs, ', ')
                FROM dedup
                GROUP BY cnpj
                ORDER BY total_brl DESC
                LIMIT 10
                """,
                [norm_key],
            ).fetchall()
            sanc_sample = [
                ParliamentarianSupplierRow(
                    cnpj=str(r[0]),
                    razao_social=str(r[1]) if r[1] is not None else None,
                    uf=str(r[2]) if r[2] is not None else None,
                    total_brl=float(r[3] or 0.0),
                    has_official_sanction=True,
                    sanction_registries=str(r[4]) if r[4] is not None else None,
                )
                for r in s_rows
            ]

    return ParliamentarianDossier(
        author_name_norm=norm_key,
        display_name=display_name,
        chamber=chamber,
        party=party,
        uf=uf,
        author_type=author_type,
        total_sent_brl=round(total_sent, 2),
        municipalities_count=munis_count,
        zero_vote_brl=round(zv_brl, 2),
        zero_vote_share_pct=zv_pct,
        zero_vote_cities_count=zv_cities,
        mean_workplan_vagueness=mean_vagueness,
        sanctioned_suppliers_count=sanc_cnt,
        sanctioned_payments_brl=round(sanc_brl, 2),
        top_cities=top_cities,
        top_suppliers=top_suppliers,
        sanctioned_payments_sample=sanc_sample,
    )


def get_model_backtest_lift(settings: Settings) -> ModelBacktestSummary:
    """Compute empirical out-of-label Lift comparing Top 10% risk scores against base rates."""
    metrics: list[ModelBacktestMetric] = []
    manager = DuckDBManager(settings.duckdb_path)

    with manager.connect(read_only=True) as conn:
        if _has_table(settings, "features", "municipality_efficiency_matrix"):
            m_row = conn.execute(
                """
                WITH ranked AS (
                    SELECT
                        max_atypicality_score,
                        CASE WHEN sanctioned_suppliers_count > 0 THEN 1.0 ELSE 0.0 END AS has_sanc,
                        CASE
                            WHEN efficiency_quadrant = 'baixa_conversao_alerta' THEN 1.0 ELSE 0.0
                        END AS is_low_eff,
                        NTILE(10) OVER (ORDER BY max_atypicality_score DESC) AS decile_atyp
                    FROM features.municipality_efficiency_matrix
                    WHERE max_atypicality_score IS NOT NULL
                )
                SELECT
                    COUNT(*) FILTER (WHERE decile_atyp = 1),
                    COUNT(*),
                    AVG(has_sanc) FILTER (WHERE decile_atyp = 1),
                    AVG(has_sanc),
                    AVG(is_low_eff) FILTER (WHERE decile_atyp = 1),
                    AVG(is_low_eff)
                FROM ranked
                """
            ).fetchone()
            if m_row and int(m_row[1] or 0) > 0:
                top_n, base_n = int(m_row[0] or 0), int(m_row[1] or 0)
                s_top = float(m_row[2] or 0.0) * 100.0
                s_base = float(m_row[3] or 0.0) * 100.0
                if s_base > 0.0:
                    lift_s = round(s_top / s_base, 2)
                    metrics.append(
                        ModelBacktestMetric(
                            model_label="Atipicidade Municipal",
                            target_label="Cidades c/ fornecedor punido",
                            top_bucket_label="Top 10% score",
                            top_rate_pct=round(s_top, 1),
                            base_rate_pct=round(s_base, 1),
                            lift_multiple=lift_s,
                            top_n=top_n,
                            base_n=base_n,
                            interpretation_ptbr=(
                                f"O Top 10% concentra {lift_s:.2f}× mais cidades com fornecedores "
                                "sancionados do que uma escolha aleatória."
                            ).replace(".", ","),
                        )
                    )
                l_top = float(m_row[4] or 0.0) * 100.0
                l_base = float(m_row[5] or 0.0) * 100.0
                if l_base > 0.0:
                    lift_l = round(l_top / l_base, 2)
                    metrics.append(
                        ModelBacktestMetric(
                            model_label="Atipicidade Municipal",
                            target_label="Baixa conversão social",
                            top_bucket_label="Top 10% score",
                            top_rate_pct=round(l_top, 1),
                            base_rate_pct=round(l_base, 1),
                            lift_multiple=lift_l,
                            top_n=top_n,
                            base_n=base_n,
                            interpretation_ptbr=(
                                f"O Top 10% concentra {lift_l:.2f}× mais cidades que receberam "
                                "muito Pix sem avançar frente aos pares."
                            ).replace(".", ","),
                        )
                    )

        if _has_table(settings, "features", "supplier_network_risk") and _has_table(
            settings, "features", "supplier_corporate_flags"
        ):
            s_row = conn.execute(
                """
                WITH ranked AS (
                    SELECT
                        s.pagerank,
                        CASE
                            WHEN COALESCE(
                                f.worst_sanction_temporal_status IN (
                                    'during_active_sanction',
                                    'paid_while_listed_in_ceis'
                                ),
                                FALSE
                            )
                            THEN 1.0 ELSE 0.0
                        END AS is_paid_sanc,
                        NTILE(10) OVER (ORDER BY s.pagerank DESC) AS decile_pr
                    FROM features.supplier_network_risk AS s
                    LEFT JOIN features.supplier_corporate_flags AS f ON f.cnpj = s.cnpj
                )
                SELECT
                    COUNT(*) FILTER (WHERE decile_pr = 1),
                    COUNT(*),
                    AVG(is_paid_sanc) FILTER (WHERE decile_pr = 1),
                    AVG(is_paid_sanc)
                FROM ranked
                """
            ).fetchone()
            if s_row and int(s_row[1] or 0) > 0:
                top_n, base_n = int(s_row[0] or 0), int(s_row[1] or 0)
                p_top = float(s_row[2] or 0.0) * 100.0
                p_base = float(s_row[3] or 0.0) * 100.0
                if p_base > 0.0:
                    lift_p = round(p_top / p_base, 2)
                    metrics.append(
                        ModelBacktestMetric(
                            model_label="PageRank (Rede Política)",
                            target_label="Pagas já punidas (TCU/CEIS)",
                            top_bucket_label="Top 10% PageRank",
                            top_rate_pct=round(p_top, 1),
                            base_rate_pct=round(p_base, 1),
                            lift_multiple=lift_p,
                            top_n=top_n,
                            base_n=base_n,
                            interpretation_ptbr=(
                                f"Lift de {lift_p:.2f}× — PageRank mede alcance político "
                                "(inclui grandes multinacionais), complementando os 9 alertas "
                                "cadastrais."
                            ).replace(".", ","),
                        )
                    )

    return ModelBacktestSummary(metrics=metrics)


def get_snapshot_freshness_date(settings: Settings) -> str | None:
    """Return latest snapshot export or validation date formatted as `DD/MM/YYYY`."""
    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        if _has_table(settings, "marts", "dim_published_metadata"):
            row = conn.execute(
                "SELECT MAX(exported_at) FROM marts.dim_published_metadata"
            ).fetchone()
            if row and row[0] is not None:
                dt_val = row[0]
                if hasattr(dt_val, "strftime"):
                    return str(dt_val.strftime("%d/%m/%Y"))
                raw = str(dt_val)[:10]
                if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
                    return f"{raw[8:10]}/{raw[5:7]}/{raw[:4]}"
        if _has_table(settings, "marts", "data_quality_checks"):
            cols = {
                str(r[0])
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'marts' AND table_name = 'data_quality_checks'"
                ).fetchall()
            }
            if "run_at" in cols:
                row = conn.execute(
                    "SELECT MAX(run_at) FROM marts.data_quality_checks"
                ).fetchone()
            elif "checked_at" in cols:
                row = conn.execute(
                    "SELECT MAX(checked_at) FROM marts.data_quality_checks"
                ).fetchone()
            else:
                row = None
            if row and row[0] is not None:
                dt_val = row[0]
                if hasattr(dt_val, "strftime"):
                    return str(dt_val.strftime("%d/%m/%Y"))
                raw = str(dt_val)[:10]
                if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
                    return f"{raw[8:10]}/{raw[5:7]}/{raw[:4]}"
    return None
