"""Unified Wave 1-4 analytical service layer independent of web/UI frameworks."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from radar_emendas.analytics.metrics import _build_where_clause, _has_table
from radar_emendas.config import Settings
from radar_emendas.prescriptive.simulator import (
    ReallocationCandidate,
    ReallocationConstraints,
    ReallocationSimulationResult,
    simulate_counterfactual_reallocation,
)
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.normalization import normalize_cnpj
from radar_emendas.processing.quality import DataQualityReport, run_data_quality_checks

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
    atypicality_score: float
    risk_priority: str
    is_statistical_outlier: bool
    top_contributing_features: str | None = None
    workplans_count: int = 0
    mean_specificity_score: float | None = None
    mean_vagueness_index: float | None = None


class MunicipalityOutcomePoint(BaseModel):
    """Official municipal education/health outcome snapshot for a given year."""

    year: int
    ideb_anos_iniciais: float | None = None
    ideb_anos_finais: float | None = None
    infant_mortality_rate: float | None = None


class MunicipalityReallocationSummary(BaseModel):
    """Baseline vs. counterfactual simulated Pix budget for a municipality."""

    baseline_brl: float
    simulated_brl: float
    delta_brl: float
    expected_outcome_gain: float
    solver_status: str


class MunicipalityDossier(BaseModel):
    """Unified Wave 1-4 analytical dossier for a single Brazilian municipality."""

    ibge_code: str
    municipality_name: str
    uf: str
    region: str
    population_reference: int | None = None
    population_tier: str | None = None
    cohorts: list[MunicipalityCohortRecord] = Field(default_factory=list)
    outcomes: list[MunicipalityOutcomePoint] = Field(default_factory=list)
    reallocation: MunicipalityReallocationSummary | None = None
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
            cohorts.append(
                MunicipalityCohortRecord(
                    source_system=str(r[0]),
                    fiscal_year=int(r[1]),
                    amount_brl=float(r[2]),
                    amount_per_capita=float(r[3]) if r[3] is not None else None,
                    atypicality_score=float(r[4]),
                    risk_priority=str(r[5]),
                    is_statistical_outlier=bool(r[6]),
                    top_contributing_features=str(r[7]) if r[7] is not None else None,
                    workplans_count=int(r[8] or 0),
                    mean_specificity_score=float(r[9]) if r[9] is not None else None,
                    mean_vagueness_index=float(r[10]) if r[10] is not None else None,
                )
            )

        outcomes: list[MunicipalityOutcomePoint] = []
        if _has_table(settings, "marts", "fct_municipal_outcomes"):
            out_rows = conn.execute(
                """
                SELECT year, ideb_anos_iniciais, ideb_anos_finais, infant_mortality_rate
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

    return MunicipalityDossier(
        ibge_code=str(m[0]),
        municipality_name=str(m[1]),
        uf=str(m[2]),
        region=str(m[3]),
        population_reference=int(m[4]) if m[4] is not None else None,
        population_tier=str(m[5]) if m[5] is not None else None,
        cohorts=cohorts,
        outcomes=outcomes,
        reallocation=reallocation,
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
    params.append(int(limit))
    manager = DuckDBManager(settings.duckdb_path)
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
    """Run read-only quality validation without mutating persisted report rows."""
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
