"""Tests for input, reconciliation, and output data-quality controls."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from radar_emendas.cli import app
from radar_emendas.config import Settings
from radar_emendas.features.pipeline import run_wave1_scoring_pipeline
from radar_emendas.ingestion.base import build_artifact_from_file, record_ingestion_artifacts
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.staging import run_staging_pipeline

runner = CliRunner()


def _seed_quality_fixtures(raw_dir: Path) -> None:
    ibge_dir = raw_dir / "ibge"
    ibge_dir.mkdir(parents=True, exist_ok=True)
    municipalities = [
        {
            "id": 1100001 + idx,
            "nome": f"Cidade Qualidade {idx:02d}",
            "microrregiao": {
                "mesorregiao": {
                    "UF": {
                        "sigla": "RO",
                        "nome": "Rondônia",
                        "regiao": {"nome": "Norte"},
                    }
                }
            },
        }
        for idx in range(16)
    ]
    pop_series = [
        {"localidade": {"id": str(1100001 + idx)}, "serie": {"2022": str(8_000 + idx * 100)}}
        for idx in range(16)
    ]
    (ibge_dir / "municipios.json").write_text(
        json.dumps(municipalities, ensure_ascii=False), encoding="utf-8"
    )
    (ibge_dir / "populacao_censo_2022.json").write_text(
        json.dumps([{"resultados": [{"series": pop_series}]}]), encoding="utf-8"
    )

    tfe_dir = raw_dir / "transferegov"
    tfe_dir.mkdir(parents=True, exist_ok=True)
    benef = [
        json.dumps(
            {
                "id_beneficiario": idx + 1,
                "cnpj_beneficiario": f"042182110001{idx:02d}",
                "nome_beneficiario": f"MUNICIPIO DE CIDADE QUALIDADE {idx:02d}",
                "uf_beneficiario": "RO",
            }
        )
        for idx in range(16)
    ]
    plans = [
        json.dumps(
            {
                "id_plano_acao": 8000 + idx,
                "codigo_plano_acao": f"09032024-{idx:04d}",
                "ano_plano_acao": 2024,
                "ano_emenda_parlamentar_plano_acao": 2024,
                "nome_parlamentar_emenda_plano_acao": "Deputado Alpha",
                "id_beneficiario": idx + 1,
                "valor_custeio_plano_acao": 0.0,
                "valor_investimento_plano_acao": 15_000_000.0 if idx == 15 else 150_000.0,
            }
        )
        for idx in range(16)
    ]
    (tfe_dir / "beneficiarios_especiais.jsonl").write_text("\n".join(benef), encoding="utf-8")
    (tfe_dir / "planos_acao_especiais_2024.jsonl").write_text("\n".join(plans), encoding="utf-8")

    cgu_dir = raw_dir / "cgu"
    cgu_dir.mkdir(parents=True, exist_ok=True)
    cgu_csv = (
        "Ano da Emenda;Código da Emenda;Tipo de Emenda;Código do Autor da Emenda;"
        "Nome do Autor da Emenda;Município;UF;Nome Função;Nome Subfunção;"
        "Valor Empenhado;Valor Liquidado;Valor Pago\n"
        "2024;202410010001;Emenda Individual;1001;DEPUTADO ALPHA;"
        "CIDADE QUALIDADE 00;RO;Saúde;Atenção Básica;300.000,00;100.000,00;100.000,00\n"
    )
    with zipfile.ZipFile(cgu_dir / "emendas_parlamentares_unico.zip", "w") as zf:
        zf.writestr("EmendasParlamentares.csv", cgu_csv.encode("latin-1"))

    tse_dir = raw_dir / "tse"
    tse_dir.mkdir(parents=True, exist_ok=True)
    tse_csv = (
        "ANO_ELEICAO;DS_CARGO;SG_UF;NM_MUNICIPIO;NM_CANDIDATO;NM_URNA_CANDIDATO;"
        "SG_PARTIDO;QT_VOTOS_NOMINAIS_VALIDOS\n"
        "2022;DEPUTADO FEDERAL;RO;CIDADE QUALIDADE 00;DEPUTADO ALPHA;DEPUTADO ALPHA;ABC;10000\n"
    )
    with zipfile.ZipFile(tse_dir / "votacao_candidato_munzona_2022.zip", "w") as zf:
        zf.writestr("votacao_candidato_munzona_2022_RO.csv", tse_csv.encode("latin-1"))


def test_data_quality_passes_and_detects_tampered_raw_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    settings = Settings()
    settings.ensure_directories()
    _seed_quality_fixtures(settings.raw_dir)

    db_manager = DuckDBManager(settings.duckdb_path)
    raw_file = settings.raw_dir / "ibge" / "municipios.json"
    record_ingestion_artifacts(
        db_manager,
        [
            build_artifact_from_file(
                file_path=raw_file,
                source_name="ibge_municipios",
                source_url="https://example.local/municipios.json",
            )
        ],
    )

    run_staging_pipeline(settings, fiscal_years=(2024,))
    build_wave1_marts(settings)
    run_wave1_scoring_pipeline(settings, use_shap=False)

    report = run_data_quality_checks(settings, persist=True)
    assert report.overall_status == CheckStatus.PASS
    assert report.failed_count == 0
    assert report.passed_count >= 10

    cli_ok = runner.invoke(app, ["validate", "--strict"])
    assert cli_ok.exit_code == 0
    payload = json.loads(cli_ok.stdout)
    assert payload["overall_status"] == "PASS"

    raw_file.write_text("[]", encoding="utf-8")
    tampered_report = run_data_quality_checks(settings, persist=True)
    assert tampered_report.overall_status == CheckStatus.FAIL
    sha_check = next(c for c in tampered_report.checks if c.check_id == "raw_sha256_integrity")
    assert sha_check.status == CheckStatus.FAIL

    cli_fail = runner.invoke(app, ["validate", "--strict"])
    assert cli_fail.exit_code == 1
