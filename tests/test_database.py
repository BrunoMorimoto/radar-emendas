"""Tests for DuckDB Medallion initialization and project status service."""

from __future__ import annotations

from pathlib import Path

from radar_emendas.analytics.metrics import get_project_status
from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager


def test_duckdb_initialize_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "marts" / "test.duckdb"
    manager = DuckDBManager(db_path)

    schemas_first = manager.initialize()
    schemas_second = manager.initialize()

    assert schemas_first == ["features", "marts", "raw", "staging"]
    assert schemas_second == schemas_first

    tables = manager.query_fetchall(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        ["raw", "ingestion_audit"],
    )
    assert tables == [("ingestion_audit",)]


def test_get_project_status_reports_inventory(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    (settings.raw_dir / "emendas_2024.csv").write_text("id\n1\n", encoding="utf-8")
    (settings.raw_dir / ".gitkeep").write_text("", encoding="utf-8")

    before = get_project_status(settings)
    assert before.duckdb_exists is False
    assert before.raw_files_count == 1
    assert before.schemas == []

    DuckDBManager(settings.duckdb_path).initialize()
    after = get_project_status(settings)
    assert after.duckdb_exists is True
    assert after.schemas == ["features", "marts", "raw", "staging"]
