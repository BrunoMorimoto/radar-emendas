"""Core analytical service layer independent of presentation frameworks."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from radar_emendas.config import Settings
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


def _count_data_files(directory_path: Path) -> int:
    if not directory_path.exists():
        return 0
    return sum(
        1 for item in directory_path.rglob("*") if item.is_file() and item.name != ".gitkeep"
    )


def get_project_status(settings: Settings) -> ProjectStatus:
    """Inspect local Medallion layers and DuckDB schema availability."""
    db_exists = settings.duckdb_path.exists()
    schemas: list[str] = []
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

    return ProjectStatus(
        duckdb_exists=db_exists,
        duckdb_path=str(settings.duckdb_path),
        raw_files_count=_count_data_files(settings.raw_dir),
        staging_files_count=_count_data_files(settings.staging_dir),
        marts_files_count=_count_data_files(settings.marts_dir),
        feature_files_count=_count_data_files(settings.features_dir),
        schemas=schemas,
    )
