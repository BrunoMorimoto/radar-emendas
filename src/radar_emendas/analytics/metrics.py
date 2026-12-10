"""Core analytical service layer independent of presentation frameworks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel

from radar_emendas.config import Settings
from radar_emendas.prescriptive.optimizer import (
    AuditCandidate,
    AuditOptimizationConstraints,
    AuditPlan,
    optimize_audit_portfolio,
)
from radar_emendas.processing.database import DuckDBManager


class ProjectStatus(BaseModel):
    """Health and data-layer inventory summary for the local project."""

    duckdb_exists: bool
    duckdb_path: str
    raw_files_count: int
    staging_files_count: int
    marts_files_count: int
    feature_files_count: int
    schemas: list[str]


class Wave1FilterOptions(BaseModel):
    """Available filter values discovered from scored Wave 1 feature tables."""

    source_systems: list[str]
    fiscal_years: list[int]
    regions: list[str]
    ufs: list[str]
    population_tiers: list[str]


class Wave1Overview(BaseModel):
    """Executive KPI summary for Wave 1 scored municipal cohorts."""

    total_amount_brl: float
    total_pix_brl: float
    municipalities_count: int
    amendments_count: int
    outliers_count: int
    high_priority_count: int


def _count_data_files(directory_path: Path) -> int:
    if not directory_path.exists():
        return 0
    return sum(
        1 for item in directory_path.rglob("*") if item.is_file() and item.name != ".gitkeep"
    )


def _has_table(settings: Settings, schema_name: str, table_name: str) -> bool:
    if not settings.duckdb_path.exists():
        return False
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema_name, table_name],
    )
    return bool(rows)


def _build_where_clause(filters: dict[str, Any]) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for column, value in filters.items():
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def get_project_status(settings: Settings) -> ProjectStatus:
    """Inspect local Medallion layers and DuckDB schema availability."""
    db_exists = settings.duckdb_path.exists()
    schemas: list[str] = []
    raw_cnt = _count_data_files(settings.raw_dir)
    staging_cnt = _count_data_files(settings.staging_dir)
    marts_cnt = _count_data_files(settings.marts_dir)
    feature_cnt = _count_data_files(settings.features_dir)

    if db_exists:
        manager = DuckDBManager(settings.duckdb_path)
        rows = manager.query_fetchall(
            """
            SELECT schema_name
            FROM information_schema.schemata
            WHERE schema_name IN ('raw', 'staging', 'marts', 'features')
            ORDER BY schema_name
            """
        )
        schemas = [row[0] for row in rows]
        if raw_cnt == 0 and _has_table(settings, "marts", "dim_published_metadata"):
            meta_rows = manager.query_fetchall(
                """
                SELECT
                    raw_files_count,
                    staging_tables_count,
                    marts_tables_count,
                    features_tables_count
                FROM marts.dim_published_metadata
                LIMIT 1
                """
            )
            if meta_rows:
                raw_cnt = int(meta_rows[0][0] or 0)
                staging_cnt = max(staging_cnt, int(meta_rows[0][1] or 0))
                marts_cnt = max(marts_cnt, int(meta_rows[0][2] or 0))
                feature_cnt = max(feature_cnt, int(meta_rows[0][3] or 0))

    return ProjectStatus(
        duckdb_exists=db_exists,
        duckdb_path=str(settings.duckdb_path),
        raw_files_count=raw_cnt,
        staging_files_count=staging_cnt,
        marts_files_count=marts_cnt,
        feature_files_count=feature_cnt,
        schemas=schemas,
    )


def get_wave1_filter_options(settings: Settings) -> Wave1FilterOptions:
    """Return distinct filter choices from `features.municipality_year_scored`."""
    if not _has_table(settings, "features", "municipality_year_scored"):
        return Wave1FilterOptions(
            source_systems=[],
            fiscal_years=[],
            regions=[],
            ufs=[],
            population_tiers=[],
        )
    manager = DuckDBManager(settings.duckdb_path)
    with manager.connect(read_only=True) as conn:
        sources = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT source_system FROM features.municipality_year_scored ORDER BY 1"
            ).fetchall()
            if r[0] is not None
        ]
        years = [
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT fiscal_year FROM features.municipality_year_scored ORDER BY 1 DESC"
            ).fetchall()
            if r[0] is not None
        ]
        regions = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT region FROM features.municipality_year_scored ORDER BY 1"
            ).fetchall()
            if r[0]
        ]
        ufs = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT uf FROM features.municipality_year_scored ORDER BY 1"
            ).fetchall()
            if r[0]
        ]
        tiers = [
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT population_tier FROM features.municipality_year_scored ORDER BY 1"
            ).fetchall()
            if r[0]
        ]
    return Wave1FilterOptions(
        source_systems=sources,
        fiscal_years=years,
        regions=regions,
        ufs=ufs,
        population_tiers=tiers,
    )


def get_wave1_overview(
    settings: Settings,
    *,
    source_system: str | None = None,
    fiscal_year: int | None = None,
    region: str | None = None,
    uf: str | None = None,
) -> Wave1Overview:
    """Compute filtered executive KPIs over scored municipal cohorts."""
    if not _has_table(settings, "features", "municipality_year_scored"):
        return Wave1Overview(
            total_amount_brl=0.0,
            total_pix_brl=0.0,
            municipalities_count=0,
            amendments_count=0,
            outliers_count=0,
            high_priority_count=0,
        )

    where_sql, params = _build_where_clause(
        {
            "source_system": source_system,
            "fiscal_year": fiscal_year,
            "region": region,
            "uf": uf,
        }
    )
    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        f"""
        SELECT
            COALESCE(SUM(amount_brl), 0.0),
            COALESCE(SUM(pix_amount_brl), 0.0),
            COUNT(DISTINCT ibge_code),
            COALESCE(SUM(amendment_count), 0),
            COALESCE(SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN risk_priority = 'high' THEN 1 ELSE 0 END), 0)
        FROM features.municipality_year_scored
        {where_sql}
        """,
        params,
    )
    row = rows[0] if rows else (0.0, 0.0, 0, 0, 0, 0)
    return Wave1Overview(
        total_amount_brl=float(row[0]),
        total_pix_brl=float(row[1]),
        municipalities_count=int(row[2]),
        amendments_count=int(row[3]),
        outliers_count=int(row[4]),
        high_priority_count=int(row[5]),
    )


def get_funding_by_uf(
    settings: Settings,
    *,
    source_system: str | None = None,
    fiscal_year: int | None = None,
) -> pl.DataFrame:
    """Aggregate funding and statistical outlier counts by state (UF)."""
    if not _has_table(settings, "features", "municipality_year_scored"):
        return pl.DataFrame()
    where_sql, params = _build_where_clause(
        {"source_system": source_system, "fiscal_year": fiscal_year}
    )
    manager = DuckDBManager(settings.duckdb_path)
    return manager.query_polars(
        f"""
            SELECT
                uf,
                region,
                SUM(amount_brl) AS total_amount_brl,
                SUM(pix_amount_brl) AS total_pix_brl,
                COUNT(DISTINCT ibge_code) AS municipalities_count,
                SUM(CASE WHEN is_statistical_outlier THEN 1 ELSE 0 END) AS outliers_count,
                AVG(atypicality_score) AS mean_atypicality_score
            FROM features.municipality_year_scored
            {where_sql}
            GROUP BY uf, region
            ORDER BY total_amount_brl DESC
            """,
        params,
    )


def get_top_atypical_municipalities(
    settings: Settings,
    *,
    source_system: str | None = None,
    fiscal_year: int | None = None,
    region: str | None = None,
    uf: str | None = None,
    population_tier: str | None = None,
    limit: int = 100,
) -> pl.DataFrame:
    """Query ranked statistically atypical municipalities with peer context and XAI drivers."""
    if not _has_table(settings, "features", "municipality_year_scored"):
        return pl.DataFrame()

    where_sql, params = _build_where_clause(
        {
            "source_system": source_system,
            "fiscal_year": fiscal_year,
            "region": region,
            "uf": uf,
            "population_tier": population_tier,
        }
    )
    params.append(int(limit))
    manager = DuckDBManager(settings.duckdb_path)
    return manager.query_polars(
        f"""
            SELECT
                source_system,
                fiscal_year,
                ibge_code,
                municipality_name,
                uf,
                region,
                population,
                population_tier,
                amount_brl,
                amount_per_capita,
                log1p_amount_per_capita,
                stratum_median,
                modified_z_score,
                iforest_atypicality,
                atypicality_score,
                risk_priority,
                is_statistical_outlier,
                pix_share,
                amendment_count,
                distinct_authors,
                author_hhi,
                zero_vote_amount_share,
                top_contributing_features
            FROM features.municipality_year_scored
            {where_sql}
            ORDER BY atypicality_score DESC, amount_brl DESC
            LIMIT ?
            """,
        params,
    )


def get_top_electoral_disconnect(
    settings: Settings,
    *,
    source_system: str | None = None,
    fiscal_year: int | None = None,
    uf: str | None = None,
    zero_vote_only: bool = False,
    limit: int = 100,
) -> pl.DataFrame:
    """Query author-municipality transfers ranked by electoral disconnect ("Emendas sem Voto")."""
    if not _has_table(settings, "features", "author_electoral_disconnect"):
        return pl.DataFrame()

    where_sql, params = _build_where_clause(
        {
            "source_system": source_system,
            "fiscal_year": fiscal_year,
            "uf": uf,
        }
    )
    if zero_vote_only:
        where_sql = (
            f"{where_sql} AND zero_vote_municipality = TRUE "
            "AND author_type = 'individual' AND author_matched_tse = TRUE"
            if where_sql
            else "WHERE zero_vote_municipality = TRUE "
            "AND author_type = 'individual' AND author_matched_tse = TRUE"
        )
    params.append(int(limit))
    manager = DuckDBManager(settings.duckdb_path)
    return manager.query_polars(
        f"""
            SELECT
                source_system,
                fiscal_year,
                author_name_norm,
                author_type,
                author_matched_tse,
                match_confidence,
                match_method,
                ibge_code,
                municipality_name,
                uf,
                region,
                amount_brl,
                amendment_count,
                municipality_amount_share,
                municipality_votes,
                municipality_vote_share,
                electoral_disconnect_ratio,
                zero_vote_municipality
            FROM features.author_electoral_disconnect
            {where_sql}
            ORDER BY electoral_disconnect_ratio DESC NULLS LAST, amount_brl DESC
            LIMIT ?
            """,
        params,
    )


def build_audit_plan_from_duckdb(
    settings: Settings,
    *,
    constraints: AuditOptimizationConstraints,
    source_system: str | None = None,
    fiscal_year: int | None = None,
    min_atypicality: float = 20.0,
    max_candidates: int = 300,
) -> AuditPlan:
    """Build an optimal MILP audit portfolio directly from scored DuckDB cohorts."""
    if not _has_table(settings, "features", "municipality_year_scored"):
        return optimize_audit_portfolio([], constraints)

    where_sql, params = _build_where_clause(
        {"source_system": source_system, "fiscal_year": fiscal_year}
    )
    extra = "atypicality_score >= ? AND amount_brl > 0"
    where_sql = f"{where_sql} AND {extra}" if where_sql else f"WHERE {extra}"
    params.extend([float(min_atypicality), int(max_candidates)])

    manager = DuckDBManager(settings.duckdb_path)
    rows = manager.query_fetchall(
        f"""
        SELECT
            ibge_code,
            municipality_name,
            uf,
            region,
            fiscal_year,
            atypicality_score,
            amount_brl,
            amendment_count
        FROM features.municipality_year_scored
        {where_sql}
        ORDER BY atypicality_score DESC, amount_brl DESC
        LIMIT ?
        """,
        params,
    )

    candidates = [
        AuditCandidate(
            candidate_id=f"{row[0]}:{row[4]}",
            label=f"{row[1]} ({row[2]}) — {row[4]}",
            region=str(row[3] or "Desconhecida"),
            atypicality_score=float(row[5]),
            amount_brl=float(row[6]),
            audit_effort_hours=round(8.0 + 2.0 * math.log1p(max(int(row[7] or 1), 1)), 2),
        )
        for row in rows
    ]
    return optimize_audit_portfolio(candidates, constraints)
