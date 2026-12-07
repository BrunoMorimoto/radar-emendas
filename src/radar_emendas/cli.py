"""Command-line interface for radar-emendas."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import typer

from radar_emendas.analytics.metrics import get_project_status
from radar_emendas.config import Settings
from radar_emendas.logging_config import configure_logging
from radar_emendas.processing.database import DuckDBManager

app = typer.Typer(
    name="radar-emendas",
    help="Analytical, ML, causal, and prescriptive CLI for Brazilian parliamentary amendments.",
    no_args_is_help=True,
)
logger = logging.getLogger(__name__)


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


@app.command("dashboard")
def dashboard() -> None:
    """Launch the local Streamlit investigative dashboard."""
    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    logger.info("Starting Streamlit dashboard from %s", app_path)
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)
