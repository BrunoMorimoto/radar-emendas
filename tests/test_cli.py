"""Tests for the Typer CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from radar_emendas.cli import app

runner = CliRunner()


def test_cli_init_db_and_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))

    init_result = runner.invoke(app, ["init-db"])
    assert init_result.exit_code == 0
    assert "Initialized DuckDB" in init_result.stdout

    status_result = runner.invoke(app, ["status"])
    assert status_result.exit_code == 0
    payload = json.loads(status_result.stdout)
    assert payload["duckdb_exists"] is True
    assert payload["schemas"] == ["features", "marts", "raw", "staging"]
