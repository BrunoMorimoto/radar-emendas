"""Command-line interface for radar-emendas."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import typer

from radar_emendas.analytics.metrics import (
    build_audit_plan_from_duckdb,
    get_project_status,
)
from radar_emendas.config import Settings
from radar_emendas.ingestion import (
    CGUConnector,
    IBGEConnector,
    IngestionArtifact,
    LegislatureConnector,
    OSINTMediaConnector,
    OutcomesConnector,
    PNCPConnector,
    RFBCNPJConnector,
    SanctionsConnector,
    TransferegovConnector,
    TransferegovWorkplansConnector,
    TSECampaignConnector,
    TSEConnector,
    record_ingestion_artifacts,
)
from radar_emendas.ingestion.osint import select_priority_osint_targets
from radar_emendas.logging_config import configure_logging
from radar_emendas.prescriptive.optimizer import AuditOptimizationConstraints
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.marts_wave2 import build_wave2_marts
from radar_emendas.processing.marts_wave3 import build_wave3_marts
from radar_emendas.processing.marts_wave4 import build_wave4_marts
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.staging import run_staging_pipeline
from radar_emendas.processing.staging_wave2 import run_wave2_staging_pipeline
from radar_emendas.processing.staging_wave3 import run_wave3_staging_pipeline
from radar_emendas.processing.staging_wave4 import run_wave4_staging_pipeline

app = typer.Typer(
    name="radar-emendas",
    help="Analytical, ML, causal, and prescriptive CLI for Brazilian parliamentary amendments.",
    no_args_is_help=True,
)
logger = logging.getLogger(__name__)

WAVE1_SOURCES: tuple[str, ...] = ("ibge", "legislature", "transferegov", "cgu", "tse")
WAVE2_SOURCES: tuple[str, ...] = ("transferegov_workplans", "pncp")
WAVE3_SOURCES: tuple[str, ...] = ("rfb", "tse_campaign")
WAVE4_SOURCES: tuple[str, ...] = ("outcomes",)
WAVE5_SOURCES: tuple[str, ...] = ("sanctions", "osint")
VALID_SOURCES: tuple[str, ...] = (
    *WAVE1_SOURCES,
    *WAVE2_SOURCES,
    *WAVE3_SOURCES,
    *WAVE4_SOURCES,
    *WAVE5_SOURCES,
)


def _parse_int_csv(raw_value: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw_value.split(",") if part.strip()]
    parsed: list[int] = []
    for item in items:
        if not item.isdigit():
            raise typer.BadParameter(f"Expected comma-separated integers, got {raw_value!r}.")
        parsed.append(int(item))
    return tuple(sorted(set(parsed)))


def _parse_region_floors(raw_value: str | None) -> dict[str, int]:
    if not raw_value:
        return {}
    floors: dict[str, int] = {}
    for entry in raw_value.split(","):
        cleaned = entry.strip()
        if not cleaned:
            continue
        if "=" not in cleaned:
            raise typer.BadParameter(f"Expected 'Region=Count' entries, got {cleaned!r}.")
        region, count_str = cleaned.split("=", 1)
        if not count_str.strip().isdigit():
            raise typer.BadParameter(f"Invalid integer count in {cleaned!r}.")
        floors[region.strip()] = int(count_str.strip())
    return floors


@app.command("init-db")
def init_db() -> None:
    """Create Medallion directories and initialize DuckDB schemas."""
    settings = Settings()
    configure_logging(settings.log_level)
    settings.ensure_directories()
    manager = DuckDBManager(settings.duckdb_path)
    schemas = manager.initialize()
    typer.echo(f"Initialized DuckDB at {settings.duckdb_path} (schemas: {', '.join(schemas)})")


@app.command("status")
def status() -> None:
    """Show local Medallion data inventory and DuckDB status."""
    settings = Settings()
    configure_logging(settings.log_level)
    project_status = get_project_status(settings)
    typer.echo(project_status.model_dump_json(indent=2))


def _select_priority_pncp_cnpjs(settings: Settings, top_n: int) -> tuple[str, ...]:
    if not settings.duckdb_path.exists():
        return ()
    manager = DuckDBManager(settings.duckdb_path)
    has_scored = bool(
        manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'features' AND table_name = 'municipality_year_scored'"
        )
    )
    has_pix = bool(
        manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'marts' AND table_name = 'fct_emendas_pix'"
        )
    )
    has_muni = bool(
        manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'marts' AND table_name = 'dim_municipalities'"
        )
    )
    if not has_pix:
        return ()
    if has_scored and has_muni:
        rows = manager.query_fetchall(
            """
            SELECT p.beneficiary_cnpj
            FROM marts.fct_emendas_pix AS p
            LEFT JOIN marts.dim_municipalities AS m
                ON p.ibge_code = m.ibge_code
            LEFT JOIN features.municipality_year_scored AS s
                ON p.ibge_code = s.ibge_code
                AND p.fiscal_year = s.fiscal_year
                AND s.source_system = 'transferegov_pix'
            WHERE p.beneficiary_cnpj IS NOT NULL
                AND p.ibge_code IS NOT NULL
            GROUP BY p.beneficiary_cnpj
            ORDER BY
                CASE WHEN MAX(COALESCE(m.population_reference, 0)) >= 20000 THEN 1 ELSE 0 END DESC,
                MAX(COALESCE(s.atypicality_score, 0.0)) DESC,
                SUM(p.amount_total_brl) DESC
            LIMIT ?
            """,
            [int(top_n)],
        )
    elif has_scored:
        rows = manager.query_fetchall(
            """
            SELECT p.beneficiary_cnpj
            FROM marts.fct_emendas_pix AS p
            LEFT JOIN features.municipality_year_scored AS s
                ON p.ibge_code = s.ibge_code
                AND p.fiscal_year = s.fiscal_year
                AND s.source_system = 'transferegov_pix'
            WHERE p.beneficiary_cnpj IS NOT NULL
                AND p.ibge_code IS NOT NULL
            GROUP BY p.beneficiary_cnpj
            ORDER BY MAX(COALESCE(s.atypicality_score, 0.0)) DESC, SUM(p.amount_total_brl) DESC
            LIMIT ?
            """,
            [int(top_n)],
        )
    else:
        rows = manager.query_fetchall(
            """
            SELECT beneficiary_cnpj
            FROM marts.fct_emendas_pix
            WHERE beneficiary_cnpj IS NOT NULL AND ibge_code IS NOT NULL
            GROUP BY beneficiary_cnpj
            ORDER BY SUM(amount_total_brl) DESC
            LIMIT ?
            """,
            [int(top_n)],
        )
    return tuple(str(r[0]) for r in rows if r[0])


def _select_priority_rfb_cnpjs(settings: Settings, top_n: int) -> tuple[str, ...]:
    if not settings.duckdb_path.exists():
        return ()
    manager = DuckDBManager(settings.duckdb_path)
    has_fav = bool(
        manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'marts' AND table_name = 'fct_amendments_favorecidos'"
        )
    )
    if not has_fav:
        return ()
    rows = manager.query_fetchall(
        """
        SELECT favorecido_cnpj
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
        ORDER BY SUM(amount_received_brl) DESC
        LIMIT ?
        """,
        [int(top_n)],
    )
    return tuple(str(r[0]) for r in rows if r[0])


@app.command("ingest")
def ingest(
    source: str = typer.Option(
        "all",
        help="Comma-separated sources, `all` (Wave 1), `wave2`, or `wave3`.",
    ),
    years: str = typer.Option(
        "2023,2024,2025",
        help="Comma-separated fiscal years for Transferegov/CGU API ingestion.",
    ),
    election_years: str = typer.Option(
        "2022",
        help="Comma-separated TSE election years (e.g., `2018,2022`).",
    ),
    cgu_mode: str = typer.Option(
        "bulk",
        help="CGU ingestion mode: `bulk` (ZIP, no API key) or `api` (requires CGU_API_KEY).",
    ),
    pncp_top_n: int = typer.Option(
        10,
        min=1,
        help="Number of top atypical municipal CNPJs to fetch from PNCP.",
    ),
    rfb_top_n: int = typer.Option(
        50,
        min=1,
        help="Number of top private beneficiary CNPJs to enrich via BrasilAPI (RFB).",
    ),
    pncp_mode: str = typer.Option(
        "org",
        help="PNCP ingestion mode: `org` (by CNPJ) or `atualizacao` (window snapshot).",
    ),
    pncp_max_pages: int = typer.Option(
        5,
        min=1,
        help="Max PNCP pages (50 records/page) per query.",
    ),
    pncp_start: str = typer.Option("20240101", help="PNCP start date (YYYYMMDD)."),
    pncp_end: str = typer.Option("20241231", help="PNCP end date (YYYYMMDD)."),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-download raw files even if they already exist locally.",
    ),
) -> None:
    """Download immutable Wave 1/2/3 raw snapshots and log SHA-256 checksums to DuckDB."""
    settings = Settings()
    configure_logging(settings.log_level)
    settings.ensure_directories()

    source_arg = source.strip().lower()
    if source_arg == "all":
        requested = list(WAVE1_SOURCES)
    elif source_arg == "wave2":
        requested = list(WAVE2_SOURCES)
    elif source_arg == "wave3":
        requested = list(WAVE3_SOURCES)
    elif source_arg == "wave4":
        requested = list(WAVE4_SOURCES)
    elif source_arg == "wave5":
        requested = list(WAVE5_SOURCES)
    else:
        requested = [s.strip().lower() for s in source.split(",") if s.strip()]
    unknown = [s for s in requested if s not in VALID_SOURCES]
    if unknown:
        raise typer.BadParameter(f"Unknown source(s): {unknown}. Valid: {VALID_SOURCES}")

    fiscal_years = _parse_int_csv(years)
    tse_years = _parse_int_csv(election_years)

    artifacts: list[IngestionArtifact] = []
    if "ibge" in requested:
        artifacts.extend(
            IBGEConnector(timeout_seconds=settings.http_timeout_seconds).fetch(
                settings.raw_dir, force=force
            )
        )
    if "legislature" in requested:
        artifacts.extend(
            LegislatureConnector(timeout_seconds=settings.http_timeout_seconds).fetch(
                settings.raw_dir, force=force
            )
        )
    if "transferegov" in requested:
        artifacts.extend(
            TransferegovConnector(
                fiscal_years=fiscal_years,
                timeout_seconds=settings.http_timeout_seconds,
            ).fetch(settings.raw_dir, force=force)
        )
    if "cgu" in requested:
        artifacts.extend(
            CGUConnector(
                mode=cgu_mode,
                api_key=settings.cgu_api_key,
                fiscal_years=fiscal_years,
                timeout_seconds=max(settings.http_timeout_seconds, 120.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "tse" in requested:
        artifacts.extend(
            TSEConnector(
                election_years=tse_years,
                timeout_seconds=max(settings.http_timeout_seconds, 300.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "transferegov_workplans" in requested:
        artifacts.extend(
            TransferegovWorkplansConnector(
                timeout_seconds=settings.http_timeout_seconds,
            ).fetch(settings.raw_dir, force=force)
        )
    if "pncp" in requested:
        mode_norm = pncp_mode.strip().lower()
        if mode_norm not in {"org", "atualizacao"}:
            raise typer.BadParameter(
                f"Invalid --pncp-mode {pncp_mode!r}; expected 'org' or 'atualizacao'."
            )
        org_cnpjs = _select_priority_pncp_cnpjs(settings, pncp_top_n) if mode_norm == "org" else ()
        artifacts.extend(
            PNCPConnector(
                org_cnpjs=org_cnpjs,
                mode=mode_norm,
                start_date=pncp_start,
                end_date=pncp_end,
                max_pages_per_org=pncp_max_pages,
                timeout_seconds=max(settings.http_timeout_seconds, 90.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "rfb" in requested:
        target_cnpjs = _select_priority_rfb_cnpjs(settings, rfb_top_n)
        artifacts.extend(
            RFBCNPJConnector(
                cnpjs=target_cnpjs,
                timeout_seconds=min(settings.http_timeout_seconds, 30.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "tse_campaign" in requested:
        artifacts.extend(
            TSECampaignConnector(
                election_years=tse_years,
                timeout_seconds=max(settings.http_timeout_seconds, 300.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "outcomes" in requested:
        artifacts.extend(
            OutcomesConnector(
                timeout_seconds=max(settings.http_timeout_seconds, 60.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "sanctions" in requested:
        artifacts.extend(
            SanctionsConnector(
                timeout_seconds=max(settings.http_timeout_seconds, 120.0),
            ).fetch(settings.raw_dir, force=force)
        )
    if "osint" in requested:
        targets = select_priority_osint_targets(settings)
        artifacts.extend(
            OSINTMediaConnector(
                targets=targets,
                timeout_seconds=min(settings.http_timeout_seconds, 20.0),
            ).fetch(settings.raw_dir, force=force)
        )

    db_manager = DuckDBManager(settings.duckdb_path)
    recorded = record_ingestion_artifacts(db_manager, artifacts)
    summary = {
        "artifacts_recorded": recorded,
        "artifacts": [
            {
                "source_name": item.source_name,
                "local_path": str(item.local_path),
                "fiscal_year": item.fiscal_year,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in artifacts
        ],
    }
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


@app.command("build-marts")
def build_marts(
    years: str = typer.Option(
        "2023,2024,2025",
        help="Comma-separated fiscal years to retain from CGU bulk CSV, or `all`.",
    ),
) -> None:
    """Run Raw -> Staging (Parquet) and Staging -> Marts (DuckDB) pipelines."""
    settings = Settings()
    configure_logging(settings.log_level)
    fiscal_years = None if years.strip().lower() == "all" else _parse_int_csv(years)
    staging_counts = run_staging_pipeline(settings, fiscal_years=fiscal_years)
    mart_counts = build_wave1_marts(settings)
    typer.echo(
        json.dumps(
            {"staging": staging_counts, "marts": mart_counts},
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("score")
def score(
    no_shap: bool = typer.Option(
        False,
        "--no-shap",
        help="Skip SHAP TreeExplainer and use fast robust feature z-score attributions.",
    ),
) -> None:
    """Materialize Wave 1 feature store, electoral disconnect, and atypicality scores."""
    from radar_emendas.features.pipeline import run_wave1_scoring_pipeline

    settings = Settings()
    configure_logging(settings.log_level)
    counts = run_wave1_scoring_pipeline(settings, use_shap=not no_shap)
    typer.echo(json.dumps({"features": counts}, indent=2, ensure_ascii=False))


@app.command("build-wave2")
def build_wave2(
    years: str = typer.Option(
        "2023,2024,2025",
        help="Comma-separated fiscal years to retain from CGU workplans CSV, or `all`.",
    ),
) -> None:
    """Run Wave 2 Staging, DuckDB Marts, and NLP workplan/PNCP scoring pipelines."""
    from radar_emendas.features.pipeline_wave2 import run_wave2_nlp_pipeline

    settings = Settings()
    configure_logging(settings.log_level)
    fiscal_years = None if years.strip().lower() == "all" else _parse_int_csv(years)
    staging_counts = run_wave2_staging_pipeline(settings, fiscal_years=fiscal_years)
    mart_counts = build_wave2_marts(settings)
    nlp_counts = run_wave2_nlp_pipeline(settings)
    typer.echo(
        json.dumps(
            {"staging": staging_counts, "marts": mart_counts, "features": nlp_counts},
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("build-wave3")
def build_wave3() -> None:
    """Run Wave 3 Staging, DuckDB Marts, igraph network metrics, and all-CNAE alignment."""
    from radar_emendas.features.pipeline_wave3 import run_wave3_graph_pipeline

    settings = Settings()
    configure_logging(settings.log_level)
    staging_counts = run_wave3_staging_pipeline(settings)
    mart_counts = build_wave3_marts(settings)
    graph_counts = run_wave3_graph_pipeline(settings)
    typer.echo(
        json.dumps(
            {"staging": staging_counts, "marts": mart_counts, "features": graph_counts},
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("build-wave4")
def build_wave4() -> None:
    """Run Wave 4 Staging, DuckDB Marts, causal inference (DiD/CATE), and simulation."""
    from radar_emendas.features.pipeline_wave4 import run_wave4_causal_pipeline

    settings = Settings()
    configure_logging(settings.log_level)
    staging_counts = run_wave4_staging_pipeline(settings)
    mart_counts = build_wave4_marts(settings)
    causal_counts = run_wave4_causal_pipeline(settings)
    typer.echo(
        json.dumps(
            {"staging": staging_counts, "marts": mart_counts, "features": causal_counts},
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command("build-wave5")
def build_wave5() -> None:
    """Run Wave 5A Sanctions, RFB/QSA Red Flags, and Municipal Efficiency Matrix pipeline."""
    from radar_emendas.features.pipeline_wave5 import run_wave5_investigation_pipeline

    settings = Settings()
    configure_logging(settings.log_level)
    result = run_wave5_investigation_pipeline(settings)
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))


@app.command("optimize-audit")
def optimize_audit(
    source_system: str | None = typer.Option(None, help="Filter by source system."),
    fiscal_year: int | None = typer.Option(None, help="Filter by fiscal year."),
    max_items: int = typer.Option(15, min=1, help="Maximum municipalities to audit."),
    max_hours: float = typer.Option(180.0, min=1.0, help="Maximum audit team effort hours."),
    min_region: str | None = typer.Option(
        None,
        help="Optional regional floors, e.g. `Norte=1,Nordeste=1`.",
    ),
    min_atypicality: float = typer.Option(
        20.0,
        min=0.0,
        max=100.0,
        help="Minimum atypicality score to enter candidate pool.",
    ),
) -> None:
    """Run the MILP prescriptive optimizer over scored DuckDB cohorts."""
    settings = Settings()
    configure_logging(settings.log_level)
    constraints = AuditOptimizationConstraints(
        max_items=max_items,
        max_effort_hours=max_hours,
        min_per_region=_parse_region_floors(min_region),
    )
    plan = build_audit_plan_from_duckdb(
        settings,
        constraints=constraints,
        source_system=source_system,
        fiscal_year=fiscal_year,
        min_atypicality=min_atypicality,
    )
    typer.echo(plan.model_dump_json(indent=2))


@app.command("validate")
def validate(
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit with non-zero code when any data quality check returns FAIL.",
    ),
) -> None:
    """Run input, reconciliation, and output data-quality controls across DuckDB."""
    settings = Settings()
    configure_logging(settings.log_level)
    report = run_data_quality_checks(settings, persist=True)
    typer.echo(report.model_dump_json(indent=2))
    if strict and report.overall_status == CheckStatus.FAIL:
        raise typer.Exit(code=1)


@app.command("api")
def api(
    host: str = typer.Option("127.0.0.1", help="Bind host for the FastAPI service."),
    port: int = typer.Option(8000, min=1, max=65535, help="Bind port for the FastAPI service."),
    reload: bool = typer.Option(
        False,
        "--reload",
        help="Enable auto-reload for local development.",
    ),
) -> None:
    """Launch the FastAPI analytical REST service via Uvicorn."""
    import uvicorn

    settings = Settings()
    configure_logging(settings.log_level)
    logger.info("Starting FastAPI service on %s:%d", host, port)
    uvicorn.run("radar_emendas.api.app:app", host=host, port=port, reload=reload)


@app.command("export-snapshot")
def export_snapshot() -> None:
    """Export compact cloud-ready DuckDB snapshot and GeoJSON cache to `data/published/`."""
    from radar_emendas.processing.snapshot import export_web_snapshot

    settings = Settings()
    configure_logging(settings.log_level)
    summary = export_web_snapshot(settings)
    typer.echo(summary.model_dump_json(indent=2))


@app.command("refresh-web")
def refresh_web() -> None:
    """Refresh volatile public sources (sanctions, OSINT, legislature) on the web snapshot."""
    from radar_emendas.processing.refresh_cloud import refresh_published_snapshot

    settings = Settings()
    configure_logging(settings.log_level)
    summary = refresh_published_snapshot(settings)
    typer.echo(summary.model_dump_json(indent=2))


@app.command("dashboard")
def dashboard() -> None:
    """Launch the local Streamlit investigative dashboard."""
    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    logger.info("Starting Streamlit dashboard from %s", app_path)
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)
