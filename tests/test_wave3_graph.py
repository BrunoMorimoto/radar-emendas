"""Tests for Wave 3 connectors, QSA entity-resolution hygiene, igraph & all-CNAE alignment."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import pytest

from radar_emendas.config import Settings
from radar_emendas.features.pipeline_wave3 import run_wave3_graph_pipeline
from radar_emendas.ingestion import RFBCNPJConnector, TSECampaignConnector
from radar_emendas.modeling.graph import EntityEdge, compute_network_metrics
from radar_emendas.modeling.nlp import compute_cnae_text_alignment
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.marts_wave3 import build_wave3_marts
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.staging import run_staging_pipeline
from radar_emendas.processing.staging_wave3 import (
    extract_cpf_middle6,
    run_wave3_staging_pipeline,
)


def test_extract_cpf_middle6_and_all_cnae_alignment() -> None:
    assert extract_cpf_middle6("***123456**") == "123456"
    assert extract_cpf_middle6("99912345688") == "123456"
    assert extract_cpf_middle6("11724877000141") is None
    assert extract_cpf_middle6(None) is None

    # Primary CNAE is unrelated (padaria), secondary CNAE matches (pavimentacao asfaltica)
    sim = compute_cnae_text_alignment(
        ["Pavimentação asfáltica e drenagem pluvial de vias urbanas"],
        [
            "Fabricação de produtos de padaria e confeitaria",
            "Obras de pavimentação asfáltica e terraplenagem urbana",
        ],
    )
    assert sim > 0.45


def test_igraph_network_metrics_and_shortest_path() -> None:
    edges = [
        EntityEdge(
            source_id="PARL:DEPUTADO A",
            source_type="parliamentarian",
            target_id="CNPJ:11111111000191",
            target_type="supplier_cnpj",
            relation="funded_via_amendment",
            weight_brl=1_500_000.0,
        ),
        EntityEdge(
            source_id="QSA:SOCIO X:123456",
            source_type="partner_qsa",
            target_id="CNPJ:11111111000191",
            target_type="supplier_cnpj",
            relation="qsa_partner_of",
        ),
        EntityEdge(
            source_id="CNPJ:11111111000191",
            source_type="supplier_cnpj",
            target_id="CAMP:SOCIO X",
            target_type="campaign_donor",
            relation="campaign_donor",
            weight_brl=50_000.0,
            match_confidence=0.98,
        ),
        EntityEdge(
            source_id="CAMP:SOCIO X",
            source_type="campaign_donor",
            target_id="PARL:DEPUTADO A",
            target_type="parliamentarian",
            relation="financed_donor",
            weight_brl=50_000.0,
            match_confidence=0.98,
        ),
    ]
    summaries = compute_network_metrics(
        edges,
        entity_states={"CNPJ:11111111000191": {"SP", "MG"}},
    )
    assert len(summaries) == 1
    sup = summaries[0]
    assert sup.entity_id == "CNPJ:11111111000191"
    assert sup.pagerank > 0.0
    assert sup.distinct_parliamentarians == 1
    assert sup.distinct_states == 2
    assert sup.shortest_path_to_campaign_donor == 1


def test_wave3_connectors_mocked_and_idempotent(tmp_path: Path) -> None:
    seen_urls: list[str] = []

    def rfb_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path.endswith("99999999000199"):
            return httpx.Response(404)
        return httpx.Response(
            200,
            json={
                "cnpj": "11724877000141",
                "razao_social": "CONSTRUTORA TESTE LTDA",
                "cnae_fiscal": 4211101,
                "cnae_fiscal_descricao": "Construção de rodovias e ferrovias",
                "cnaes_secundarios": [],
                "qsa": [],
            },
        )

    rfb_client = httpx.Client(transport=httpx.MockTransport(rfb_handler))
    artifacts = RFBCNPJConnector(
        cnpjs=("11724877000141", "99999999000199"),
        delay_seconds=0.0,
        client=rfb_client,
    ).fetch(tmp_path)
    assert len(artifacts) == 1
    assert len(seen_urls) == 2

    # Second call for same CNPJ does not hit HTTP
    RFBCNPJConnector(
        cnpjs=("11724877000141",),
        delay_seconds=0.0,
        client=rfb_client,
    ).fetch(tmp_path)
    assert len(seen_urls) == 2

    # Fallback provider (MinhaReceita) + incremental checkpointing test
    fb_dir = tmp_path / "fallback"
    fb_urls: list[str] = []

    def fb_handler(request: httpx.Request) -> httpx.Response:
        fb_urls.append(str(request.url))
        if "brasilapi.com.br" in request.url.host:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "cnpj": "22222222000191",
                "razao_social": "FALLBACK LTDA",
                "cnae_fiscal": 4711301,
                "cnae_fiscal_descricao": "Comercio varejista",
                "cnaes_secundarios": [],
                "qsa": [],
            },
        )

    fb_client = httpx.Client(transport=httpx.MockTransport(fb_handler))
    fb_arts = RFBCNPJConnector(
        cnpjs=("22222222000191",),
        delay_seconds=0.0,
        checkpoint_every=1,
        use_fallback=True,
        client=fb_client,
    ).fetch(fb_dir)
    assert len(fb_arts) == 1
    assert any("minhareceita.org" in u for u in fb_urls)
    assert (fb_dir / "rfb" / "cnpj_enriched.jsonl").exists()

    def tse_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"PK\x05\x06" + b"\x00" * 18)

    tse_client = httpx.Client(transport=httpx.MockTransport(tse_handler))
    camp_artifacts = TSECampaignConnector(election_years=(2022,), client=tse_client).fetch(tmp_path)
    assert len(camp_artifacts) == 1


def test_wave3_end_to_end_qsa_hygiene_prevents_name_only_false_join(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()

    # 1. Minimal IBGE + CGU PorFavorecido for two suppliers
    ibge_dir = settings.raw_dir / "ibge"
    ibge_dir.mkdir(parents=True, exist_ok=True)
    (ibge_dir / "municipios.json").write_text(
        json.dumps(
            [
                {
                    "id": 3550308,
                    "nome": "São Paulo",
                    "microrregiao": {
                        "mesorregiao": {
                            "UF": {
                                "sigla": "SP",
                                "nome": "São Paulo",
                                "regiao": {"nome": "Sudeste"},
                            }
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
                        {
                            "series": [
                                {"localidade": {"id": "3550308"}, "serie": {"2022": "11451999"}}
                            ]
                        }
                    ]
                }
            ]
        ),
        encoding="utf-8",
    )

    cgu_dir = settings.raw_dir / "cgu"
    cgu_dir.mkdir(parents=True, exist_ok=True)
    fav_csv = (
        "Código da Emenda;Código do Autor da Emenda;Nome do Autor da Emenda;Número da emenda;"
        "Tipo de Emenda;Ano/Mês;Código do Favorecido;Favorecido;Natureza Jurídica;"
        "Tipo Favorecido;UF Favorecido;Município Favorecido;Valor Recebido\n"
        "202410010001;1001;DEPUTADO ALPHA;0001;Emenda Individual;202406;11724877000141;"
        "CONSTRUTORA VERDADEIRA LTDA;Sociedade Empresária Limitada;Pessoa Jurídica;SP;"
        "SAO PAULO;1.500.000,00\n"
        "202410010002;1001;DEPUTADO ALPHA;0002;Emenda Individual;202406;22835988000152;"
        "EMPRESA HOMONIMA LTDA;Sociedade Empresária Limitada;Pessoa Jurídica;SP;"
        "SAO PAULO;800.000,00\n"
    )
    with zipfile.ZipFile(cgu_dir / "emendas_parlamentares_unico.zip", "w") as zf:
        zf.writestr("EmendasParlamentares_PorFavorecido.csv", fav_csv.encode("latin-1"))

    # 2. RFB JSONL:
    # - 11724877000141 has partner JOAO DA SILVA (***123456**) -> matches donor
    # - 22835988000152 has homonym partner JOAO DA SILVA (***999888**) -> MUST NOT match
    rfb_dir = settings.raw_dir / "rfb"
    rfb_dir.mkdir(parents=True, exist_ok=True)
    (rfb_dir / "cnpj_enriched.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "cnpj": "11724877000141",
                        "razao_social": "CONSTRUTORA VERDADEIRA LTDA",
                        "data_inicio_atividade": "2018-01-10",
                        "capital_social": 500000.0,
                        "porte": "DEMAIS",
                        "uf": "SP",
                        "municipio": "SAO PAULO",
                        "cnae_fiscal": 4711301,
                        "cnae_fiscal_descricao": "Comércio varejista de mercadorias",
                        "cnaes_secundarios": [
                            {
                                "codigo": 4211101,
                                "descricao": "Construção de rodovias e pavimentação",
                            }
                        ],
                        "qsa": [
                            {
                                "nome_socio": "JOAO DA SILVA",
                                "cnpj_cpf_do_socio": "***123456**",
                                "qualificacao_socio": "Sócio-Administrador",
                            }
                        ],
                    }
                ),
                json.dumps(
                    {
                        "cnpj": "22835988000152",
                        "razao_social": "EMPRESA HOMONIMA LTDA",
                        "data_inicio_atividade": "2020-05-01",
                        "capital_social": 100000.0,
                        "porte": "ME",
                        "uf": "SP",
                        "municipio": "SAO PAULO",
                        "cnae_fiscal": 6201501,
                        "cnae_fiscal_descricao": "Desenvolvimento de software",
                        "cnaes_secundarios": [],
                        "qsa": [
                            {
                                "nome_socio": "JOAO DA SILVA",
                                "cnpj_cpf_do_socio": "***999888**",
                                "qualificacao_socio": "Sócio-Administrador",
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. TSE Campaign Finance ZIP: donor JOAO DA SILVA (CPF 11112345600) + direct supplier CNPJ
    tse_camp_dir = settings.raw_dir / "tse_campaign"
    tse_camp_dir.mkdir(parents=True, exist_ok=True)
    receitas_csv = (
        "AA_ELEICAO;DS_CARGO;SG_UF;SG_PARTIDO;NM_CANDIDATO;NR_CPF_CNPJ_DOADOR;"
        "NM_DOADOR_RFB;NM_DOADOR;VR_RECEITA\n"
        "2022;DEPUTADO FEDERAL;SP;ABC;DEPUTADO ALPHA;11112345600;#NULO;JOAO DA SILVA;50000,00\n"
        "2022;DEPUTADO FEDERAL;SP;ABC;DEPUTADO ALPHA;-1;#NULO;#NULO;1000,00\n"
    )
    despesas_csv = (
        "ANO_ELEICAO;DS_CARGO;SG_UF;SG_PARTIDO;NM_CANDIDATO;NR_CPF_CNPJ_FORNECEDOR;"
        "NM_FORNECEDOR;VR_DESPESA_CONTRATADA\n"
        "2022;DEPUTADO FEDERAL;SP;ABC;DEPUTADO ALPHA;11724877000141;"
        "CONSTRUTORA VERDADEIRA LTDA;30000,00\n"
    )
    with zipfile.ZipFile(tse_camp_dir / "prestacao_contas_2022.zip", "w") as zf:
        zf.writestr("receitas_candidatos_2022_SP.csv", receitas_csv.encode("latin-1"))
        zf.writestr("despesas_contratadas_candidatos_2022_SP.csv", despesas_csv.encode("latin-1"))

    run_staging_pipeline(settings, fiscal_years=(2024,))
    build_wave1_marts(settings)

    w3_staging = run_wave3_staging_pipeline(settings)
    assert w3_staging["rfb_companies"] == 2
    assert w3_staging["rfb_cnaes"] == 3
    assert w3_staging["rfb_qsa"] == 2
    assert w3_staging["tse_campaign_links"] == 2

    w3_marts = build_wave3_marts(settings)
    assert w3_marts["marts.fct_supplier_campaign_matches"] == 2  # exact_cnpj + masked_cpf_and_name

    matches = DuckDBManager(settings.duckdb_path).query_fetchall(
        "SELECT supplier_cnpj, match_confidence, match_method "
        "FROM marts.fct_supplier_campaign_matches ORDER BY match_confidence DESC"
    )
    assert all(row[0] == "11724877000141" for row in matches)
    assert matches[0][1] == pytest.approx(1.0)
    assert matches[1][1] == pytest.approx(0.98)

    w3_feats = run_wave3_graph_pipeline(settings)
    assert w3_feats["features.network_edges"] > 0
    assert w3_feats["features.supplier_network_risk"] == 2

    report = run_data_quality_checks(settings, persist=False)
    checks_by_id = {c.check_id: c for c in report.checks}
    assert checks_by_id["rfb_cnaes_coverage"].status == CheckStatus.PASS
    assert checks_by_id["network_edges_confidence_domain"].status == CheckStatus.PASS
    assert checks_by_id["supplier_network_risk_domain"].status == CheckStatus.PASS
