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
from radar_emendas.features.pipeline import run_wave1_scoring_pipeline
from radar_emendas.ingestion import (
    CGUConnector,
    IBGEConnector,
    IngestionArtifact,
    LegislatureConnector,
    TransferegovConnector,
    TSEConnector,
    record_ingestion_artifacts,
)
from radar_emendas.logging_config import configure_logging
from radar_emendas.prescriptive.optimizer import AuditOptimizationConstraints
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.staging import run_staging_pipeline

app = typer.Typer(
    name="radar-emendas",
    help="Analytical, ML, causal, and prescriptive CLI for Brazilian parliamentary amendments.",
    no_args_is_help=True,
)
logger = logging.getLogger(__name__)

VALID_SOURCES: tuple[str, ...] = ("ibge", "legislature", "transferegov", "cgu", "tse")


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


@app.command("ingest")
def ingest(
    source: str = typer.Option(
        "all",
        help="Comma-separated sources (`ibge,legislature,transferegov,cgu,tse`) or `all`.",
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
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-download raw files even if they already exist locally.",
    ),
) -> None:
    """Download immutable Wave 1 raw snapshots and log SHA-256 checksums to DuckDB."""
    settings = Settings()
    configure_logging(settings.log_level)
    settings.ensure_directories()

    requested = (
        list(VALID_SOURCES)
        if source.strip().lower() == "all"
        else [s.strip().lower() for s in source.split(",") if s.strip()]
    )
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
    settings = Settings()
    configure_logging(settings.log_level)
    counts = run_wave1_scoring_pipeline(settings, use_shap=not no_shap)
    typer.echo(json.dumps({"features": counts}, indent=2, ensure_ascii=False))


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


@app.command("dashboard")
def dashboard() -> None:
    """Launch the local Streamlit investigative dashboard."""
    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    logger.info("Starting Streamlit dashboard from %s", app_path)
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)
