"""Tests for runtime configuration and raw-file audit helpers."""

from __future__ import annotations

from pathlib import Path

from radar_emendas.config import Settings
from radar_emendas.ingestion.base import compute_sha256


def test_settings_ensure_directories(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()

    assert settings.raw_dir.is_dir()
    assert settings.staging_dir.is_dir()
    assert settings.marts_dir.is_dir()
    assert settings.features_dir.is_dir()
    assert settings.models_dir.is_dir()
    assert settings.duckdb_path == tmp_path / "data" / "marts" / "radar_emendas.duckdb"


def test_compute_sha256_is_deterministic(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("ibge_code,amount_brl\n3550308,100000.0\n", encoding="utf-8")

    digest_a = compute_sha256(sample)
    digest_b = compute_sha256(sample)

    assert len(digest_a) == 64
    assert digest_a == digest_b
