"""FastAPI REST application wrapping decoupled Wave 1-4 analytical services."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from radar_emendas.analytics import (
    CATESummaryRow,
    EventStudySeriesRow,
    MunicipalityDossier,
    ProjectStatus,
    RDDResultRow,
    SupplierDossier,
    SupplierRiskListItem,
    Wave1FilterOptions,
    Wave1Overview,
    build_audit_plan_from_duckdb,
    get_causal_cate_summary,
    get_causal_event_study,
    get_causal_rdd_results,
    get_latest_quality_report,
    get_municipality_dossier,
    get_project_status,
    get_supplier_dossier,
    get_top_atypical_municipalities,
    get_wave1_filter_options,
    get_wave1_overview,
    list_top_network_suppliers,
    run_counterfactual_simulation_from_duckdb,
)
from radar_emendas.config import Settings
from radar_emendas.prescriptive import (
    AuditOptimizationConstraints,
    AuditPlan,
    ReallocationConstraints,
    ReallocationSimulationResult,
)
from radar_emendas.processing.quality import DataQualityReport


class AuditPlanRequest(BaseModel):
    """Request payload for MILP audit portfolio prioritization."""

    constraints: AuditOptimizationConstraints
    source_system: str | None = None
    fiscal_year: int | None = None
    min_atypicality: float = Field(default=20.0, ge=0.0, le=100.0)
    max_candidates: int = Field(default=300, ge=1, le=2000)


class ReallocationRequest(BaseModel):
    """Request payload for counterfactual municipal Pix budget simulation."""

    constraints: ReallocationConstraints = Field(default_factory=ReallocationConstraints)
    limit: int = Field(default=50, ge=1, le=1000)


def get_settings(request: Request) -> Settings:
    """Resolve bound `Settings` instance from application state."""
    return request.app.state.settings  # type: ignore[no-any-return]


SettingsDep = Annotated[Settings, Depends(get_settings)]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI application bound to the provided `Settings`."""
    resolved_settings = settings or Settings()

    api = FastAPI(
        title="Radar Emendas API",
        version="0.1.0",
        description=(
            "Analytical, ML, graph, causal inference, and prescriptive decision API "
            "for Brazilian parliamentary amendments and Emendas Pix."
        ),
    )
    api.state.settings = resolved_settings

    @api.get("/health", response_model=ProjectStatus, tags=["system"])
    def health(cfg: SettingsDep) -> ProjectStatus:
        return get_project_status(cfg)

    @api.get("/api/v1/quality", response_model=DataQualityReport, tags=["quality"])
    def quality_report(cfg: SettingsDep) -> DataQualityReport:
        return get_latest_quality_report(cfg)

    @api.get("/api/v1/wave1/filters", response_model=Wave1FilterOptions, tags=["wave1"])
    def wave1_filters(cfg: SettingsDep) -> Wave1FilterOptions:
        return get_wave1_filter_options(cfg)

    @api.get("/api/v1/wave1/overview", response_model=Wave1Overview, tags=["wave1"])
    def wave1_overview(
        cfg: SettingsDep,
        source_system: str | None = None,
        fiscal_year: int | None = None,
        region: str | None = None,
        uf: str | None = None,
    ) -> Wave1Overview:
        return get_wave1_overview(
            cfg,
            source_system=source_system,
            fiscal_year=fiscal_year,
            region=region,
            uf=uf,
        )

    @api.get(
        "/api/v1/municipalities/top-atypical",
        response_model=list[dict[str, Any]],
        tags=["municipalities"],
    )
    def top_atypical_municipalities(
        cfg: SettingsDep,
        source_system: str | None = None,
        fiscal_year: int | None = None,
        region: str | None = None,
        uf: str | None = None,
        population_tier: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[dict[str, Any]]:
        df = get_top_atypical_municipalities(
            cfg,
            source_system=source_system,
            fiscal_year=fiscal_year,
            region=region,
            uf=uf,
            population_tier=population_tier,
            limit=limit,
        )
        return df.to_dicts()

    @api.get(
        "/api/v1/municipalities/{ibge_code}",
        response_model=MunicipalityDossier,
        tags=["municipalities"],
    )
    def municipality_dossier(ibge_code: str, cfg: SettingsDep) -> MunicipalityDossier:
        try:
            dossier = get_municipality_dossier(cfg, ibge_code)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        if dossier is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Municipality {ibge_code!r} not found.",
            )
        return dossier

    @api.get(
        "/api/v1/suppliers/top-network",
        response_model=list[SupplierRiskListItem],
        tags=["suppliers"],
    )
    def top_network_suppliers(
        cfg: SettingsDep,
        community_id: int | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[SupplierRiskListItem]:
        return list_top_network_suppliers(cfg, limit=limit, community_id=community_id)

    @api.get("/api/v1/suppliers/{cnpj:path}", response_model=SupplierDossier, tags=["suppliers"])
    def supplier_dossier(cnpj: str, cfg: SettingsDep) -> SupplierDossier:
        try:
            dossier = get_supplier_dossier(cfg, cnpj)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        if dossier is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Supplier CNPJ {cnpj!r} not found.",
            )
        return dossier

    @api.get(
        "/api/v1/causal/event-study",
        response_model=list[EventStudySeriesRow],
        tags=["causal"],
    )
    def causal_event_study(
        cfg: SettingsDep,
        outcome_col: str | None = None,
    ) -> list[EventStudySeriesRow]:
        return get_causal_event_study(cfg, outcome_col=outcome_col)

    @api.get(
        "/api/v1/causal/cate",
        response_model=list[CATESummaryRow],
        tags=["causal"],
    )
    def causal_cate(
        cfg: SettingsDep,
        outcome_col: str | None = None,
        stratum_col: str | None = None,
    ) -> list[CATESummaryRow]:
        return get_causal_cate_summary(cfg, outcome_col=outcome_col, stratum_col=stratum_col)

    @api.get(
        "/api/v1/causal/rdd",
        response_model=list[RDDResultRow],
        tags=["causal"],
    )
    def causal_rdd(
        cfg: SettingsDep,
        outcome_col: str | None = None,
    ) -> list[RDDResultRow]:
        return get_causal_rdd_results(cfg, outcome_col=outcome_col)

    @api.post(
        "/api/v1/prescriptive/audit-plan",
        response_model=AuditPlan,
        tags=["prescriptive"],
    )
    def prescriptive_audit_plan(payload: AuditPlanRequest, cfg: SettingsDep) -> AuditPlan:
        try:
            return build_audit_plan_from_duckdb(
                cfg,
                constraints=payload.constraints,
                source_system=payload.source_system,
                fiscal_year=payload.fiscal_year,
                min_atypicality=payload.min_atypicality,
                max_candidates=payload.max_candidates,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @api.post(
        "/api/v1/prescriptive/reallocation",
        response_model=ReallocationSimulationResult,
        tags=["prescriptive"],
    )
    def prescriptive_reallocation(
        payload: ReallocationRequest,
        cfg: SettingsDep,
    ) -> ReallocationSimulationResult:
        try:
            return run_counterfactual_simulation_from_duckdb(
                cfg,
                payload.constraints,
                limit=payload.limit,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    return api


app = create_app()
