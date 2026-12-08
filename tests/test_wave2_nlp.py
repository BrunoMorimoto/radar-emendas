"""Tests for Wave 2 connectors, workplan NLP specificity, HDBSCAN price dispersion & E2E."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import polars as pl
import pytest

from radar_emendas.config import Settings
from radar_emendas.features.pipeline_wave2 import run_wave2_nlp_pipeline
from radar_emendas.ingestion import PNCPConnector, TransferegovWorkplansConnector
from radar_emendas.modeling.nlp import (
    classify_policy_theme,
    detect_unit_price_dispersion,
    extract_unit_quantity,
    score_workplan_text,
    score_workplans_dataframe,
)
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.marts_wave2 import build_wave2_marts
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.staging import run_staging_pipeline
from radar_emendas.processing.staging_wave2 import run_wave2_staging_pipeline


def test_nlp_rubric_theme_and_unit_extraction() -> None:
    concrete = (
        "Pavimentação asfáltica de 4,5 km na Estrada Vicinal do Distrito São José, "
        "com aquisição de materiais conforme planilha item 1 no prazo de 12 meses."
    )
    vague = "Fornecimento de materiais para gestão municipal."

    concrete_score = score_workplan_text("A1", concrete, execution_months=12)
    vague_score = score_workplan_text("A2", vague)

    assert concrete_score.specificity_score >= 4.0
    assert concrete_score.generic_phrase_detected is False
    assert concrete_score.inferred_theme == "infraestrutura_pavimentacao"

    assert vague_score.specificity_score <= 1.5
    assert vague_score.generic_phrase_detected is True
    assert vague_score.inferred_theme == "gestao_custeio_generico"

    assert classify_policy_theme("Aquisição de 2 ambulâncias UTI para UBS") == "saude"
    qty, unit = extract_unit_quantity("Pavimentação de 4,5 km de estrada vicinal")
    assert qty == pytest.approx(4.5)
    assert unit == "km"


def test_unit_price_dispersion_flags_outlier_within_cohort() -> None:
    rows = [
        {
            "fiscal_year": 2024,
            "extracted_unit": "veiculo_ambulancia",
            "object_text": f"Aquisição de 1 ambulância tipo A lote {i}",
            "implied_unit_price_brl": 320_000.0 + (i * 10_000.0),
        }
        for i in range(10)
    ]
    rows.append(
        {
            "fiscal_year": 2024,
            "extracted_unit": "veiculo_ambulancia",
            "object_text": "Aquisição de 1 ambulância tipo A muito barata",
            "implied_unit_price_brl": 100.0,
        }
    )
    rows.append(
        {
            "fiscal_year": 2024,
            "extracted_unit": "veiculo_ambulancia",
            "object_text": "Aquisição de 1 ambulância tipo A superfaturada",
            "implied_unit_price_brl": 9_500_000.0,
        }
    )
    df = pl.DataFrame(rows)
    scored = detect_unit_price_dispersion(df, min_cluster_size=5, zscore_threshold=3.5)
    outliers = scored.filter(pl.col("is_unit_price_outlier"))
    assert outliers.height == 1
    assert outliers["implied_unit_price_brl"].to_list() == [9_500_000.0]
    assert outliers["unit_price_tail"].to_list() == ["high"]
    low_row = scored.filter(pl.col("implied_unit_price_brl") == 100.0)
    assert low_row["is_unit_price_outlier"].to_list() == [False]
    assert low_row["unit_price_tail"].to_list() == ["low"]

    # Identical prices must not explode z-scores due to MAD floor
    identical = pl.DataFrame(
        [
            {
                "fiscal_year": 2024,
                "extracted_unit": "km",
                "object_text": "Pavimentação de 1 km",
                "implied_unit_price_brl": 500_000.0,
            }
            for _ in range(6)
        ]
    )
    ident_scored = detect_unit_price_dispersion(identical, min_cluster_size=5)
    assert ident_scored.filter(pl.col("is_unit_price_outlier")).height == 0

    # Placeholder CGU message must be detected separately from generic vague phrases
    ph_df = score_workplans_dataframe(
        pl.DataFrame(
            {
                "workplan_key": ["P1"],
                "object_text": [
                    "Esse Plano de Trabalho possui mais de um executor e objeto. "
                    "Consulte o Transferegov.br para acessar todos."
                ],
                "amount_brl": [100_000.0],
            }
        )
    )
    assert ph_df["is_placeholder_text"].to_list() == [True]
    assert ph_df["generic_phrase_detected"].to_list() == [False]


def test_wave2_connectors_mocked_and_pncp_204(tmp_path: Path) -> None:
    def tfe_handler(request: httpx.Request) -> httpx.Response:
        if "planos-trabalho-especiais" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "data": [{"id_plano_trabalho": 1, "id_plano_acao": 100}],
                    "total_pages": 1,
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [{"id_executor": 10, "id_plano_acao": 100, "objeto_executor": "Teste"}],
                "total_pages": 1,
            },
        )

    tfe_client = httpx.Client(transport=httpx.MockTransport(tfe_handler))
    tfe_artifacts = TransferegovWorkplansConnector(client=tfe_client).fetch(tmp_path)
    assert len(tfe_artifacts) == 2

    def pncp_handler(request: httpx.Request) -> httpx.Response:
        cnpj = request.url.params.get("cnpjOrgao")
        if cnpj == "00000000000191":
            return httpx.Response(204)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "numeroControlePNCP": "123",
                        "objetoContrato": "Aquisição de 2 tratores",
                    }
                ],
                "totalPaginas": 1,
            },
        )

    pncp_client = httpx.Client(transport=httpx.MockTransport(pncp_handler))
    pncp_artifacts = PNCPConnector(
        org_cnpjs=("00000000000191", "11111111000191"),
        client=pncp_client,
    ).fetch(tmp_path)
    assert len(pncp_artifacts) == 2
    assert pncp_artifacts[0].size_bytes == 0
    assert pncp_artifacts[1].size_bytes > 0


def test_pncp_connector_atualizacao_mode(tmp_path: Path) -> None:
    seen_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(request.url)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "numeroControlePNCP": "PNCP-UPD-1",
                        "objetoContrato": "Aquisição de medicamentos básicos",
                    }
                ],
                "totalPaginas": 1,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    artifacts = PNCPConnector(
        mode="atualizacao",
        start_date="20241001",
        end_date="20241001",
        page_size=10,
        max_pages_per_org=2,
        client=client,
    ).fetch(tmp_path)
    assert len(artifacts) == 1
    assert artifacts[0].local_path.name == "contratos_atualizacao_20241001_20241001.jsonl"
    assert artifacts[0].size_bytes > 0
    assert len(seen_urls) == 1
    assert seen_urls[0].path == "/api/consulta/v1/contratos/atualizacao"
    assert "cnpjOrgao" not in seen_urls[0].params


def test_wave2_end_to_end_pipeline_and_quality(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()

    # Minimal IBGE + CGU Workplan + Transferegov Action/Workplan/Executor + PNCP
    ibge_dir = settings.raw_dir / "ibge"
    ibge_dir.mkdir(parents=True, exist_ok=True)
    (ibge_dir / "municipios.json").write_text(
        json.dumps(
            [
                {
                    "id": 1100015,
                    "nome": "Alta Floresta D'Oeste",
                    "microrregiao": {
                        "mesorregiao": {
                            "UF": {"sigla": "RO", "nome": "Rondônia", "regiao": {"nome": "Norte"}}
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    (ibge_dir / "populacao_censo_2022.json").write_text(
        json.dumps(
            [
                {
                    "resultados": [
                        {"series": [{"localidade": {"id": "1100015"}, "serie": {"2022": "21494"}}]}
                    ]
                }
            ]
        ),
        encoding="utf-8",
    )

    tfe_dir = settings.raw_dir / "transferegov"
    tfe_dir.mkdir(parents=True, exist_ok=True)
    (tfe_dir / "beneficiarios_especiais.jsonl").write_text(
        json.dumps(
            {
                "id_beneficiario": 1,
                "cnpj_beneficiario": "04352809000110",
                "nome_beneficiario": "MUNICIPIO DE ALTA FLORESTA D OESTE",
                "uf_beneficiario": "RO",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tfe_dir / "planos_acao_especiais_2024.jsonl").write_text(
        json.dumps(
            {
                "id_plano_acao": 700,
                "codigo_plano_acao": "09032024-000700",
                "ano_plano_acao": 2024,
                "ano_emenda_parlamentar_plano_acao": 2024,
                "nome_parlamentar_emenda_plano_acao": "Autor Teste",
                "id_beneficiario": 1,
                "situacao_plano_acao": "CIENTE",
                "valor_custeio_plano_acao": 0.0,
                "valor_investimento_plano_acao": 500_000.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tfe_dir / "planos_trabalho_especiais.jsonl").write_text(
        json.dumps(
            {
                "id_plano_trabalho": 800,
                "id_plano_acao": 700,
                "situacao_plano_trabalho": "Aprovado",
                "prazo_execucao_meses_plano_trabalho": 12,
                "ind_justificativa_prorrogacao_atraso_pt": "N",
                "ind_justificativa_prorrogacao_paralizacao_pt": "N",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tfe_dir / "executores_especiais.jsonl").write_text(
        json.dumps(
            {
                "id_executor": 900,
                "id_plano_acao": 700,
                "cnpj_executor": "04352809000110",
                "nome_executor": "PREFEITURA MUNICIPAL",
                "objeto_executor": "Aquisição de 2 ambulâncias para UBS sede em 12 meses",
                "vl_custeio_executor": 0.0,
                "vl_investimento_plano_acao": 500_000.0,
                "vl_investimento_executor": 500_000.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cgu_dir = settings.raw_dir / "cgu"
    cgu_dir.mkdir(parents=True, exist_ok=True)
    pt_csv = (
        "Emenda Parlamentar;Autor da Emenda;Programa do Plano de Trabalho;"
        "Situação do Plano de Trabalho;CNPJ do Beneficiário;Beneficiário;"
        "UF do Beneficiário;Plano de Ação;Situação do Plano de Ação;"
        "Detalhamento do Objeto;Valor\n"
        "202410010001;AUTOR TESTE;0903;Aprovado;04352809000110;"
        "MUNICIPIO DE ALTA FLORESTA D OESTE;RO;0903-000700/2024;CIENTE;"
        "Fornecimento de materiais para gestão municipal.;500000,00\n"
    )
    with zipfile.ZipFile(cgu_dir / "emendas_parlamentares_unico.zip", "w") as zf:
        zf.writestr(
            "EmendasParlamentares_PlanodeTrabalhoTransferenciasEspeciais.csv",
            pt_csv.encode("latin-1"),
        )

    pncp_dir = settings.raw_dir / "pncp"
    pncp_dir.mkdir(parents=True, exist_ok=True)
    (pncp_dir / "contratos_04352809000110_20240101_20241231.jsonl").write_text(
        json.dumps(
            {
                "numeroControlePNCP": "PNCP-1",
                "anoContrato": 2024,
                "orgaoEntidade": {"cnpj": "04352809000110", "razaoSocial": "PREFEITURA"},
                "unidadeOrgao": {"ufSigla": "RO", "codigoIbge": "1100015"},
                "niFornecedor": "11724877000141",
                "nomeRazaoSocialFornecedor": "FORNECEDOR A",
                "objetoContrato": "Aquisição de 2 tratores agrícolas de 75cv",
                "valorGlobal": 400_000.0,
                "dataAssinatura": "2024-06-15",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    run_staging_pipeline(settings, fiscal_years=(2024,))
    build_wave1_marts(settings)

    w2_staging = run_wave2_staging_pipeline(settings, fiscal_years=(2024,))
    assert w2_staging["cgu_workplans"] == 1
    assert w2_staging["transferegov_workplans"] == 1
    assert w2_staging["transferegov_executors"] == 1
    assert w2_staging["pncp_contracts"] == 1

    w2_marts = build_wave2_marts(settings)
    assert w2_marts["marts.fct_workplans_unified"] == 2
    assert w2_marts["marts.fct_pncp_contracts"] == 1

    uf_rows = DuckDBManager(settings.duckdb_path).query_fetchall(
        "SELECT DISTINCT uf FROM marts.fct_workplans_unified"
    )
    assert {r[0] for r in uf_rows} == {"RO"}

    w2_feats = run_wave2_nlp_pipeline(settings)
    assert w2_feats["features.workplan_nlp_scored"] == 2
    assert w2_feats["features.municipality_workplan_quality"] == 2
    assert w2_feats["features.pncp_contracts_scored"] == 1

    report = run_data_quality_checks(settings, persist=False)
    checks_by_id = {c.check_id: c for c in report.checks}
    assert checks_by_id["workplan_uf_validity"].status == CheckStatus.PASS
    assert checks_by_id["workplan_text_coverage"].status == CheckStatus.PASS
    assert checks_by_id["workplan_nlp_score_domain"].status == CheckStatus.PASS
    assert checks_by_id["pncp_contracts_loaded"].status == CheckStatus.PASS
