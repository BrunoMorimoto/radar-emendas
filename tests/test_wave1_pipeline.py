"""End-to-end Wave 1 tests: normalization, staging, DuckDB marts, ML scoring, analytics & CLI."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from radar_emendas.analytics.metrics import (
    build_audit_plan_from_duckdb,
    get_funding_by_uf,
    get_top_atypical_municipalities,
    get_top_electoral_disconnect,
    get_wave1_filter_options,
    get_wave1_overview,
)
from radar_emendas.cli import app
from radar_emendas.config import Settings
from radar_emendas.features.pipeline import run_wave1_scoring_pipeline
from radar_emendas.prescriptive.optimizer import AuditOptimizationConstraints
from radar_emendas.processing.author_resolution import resolve_authors_to_tse
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.normalization import (
    build_municipality_key,
    classify_author_type,
    normalize_cnpj,
    normalize_ibge_code,
    normalize_text,
    parse_brl_amount,
    strip_honorific_titles,
)
from radar_emendas.processing.staging import run_staging_pipeline

runner = CliRunner()


def test_normalization_edge_cases() -> None:
    assert normalize_text("São José dos Campos - SP!") == "SAO JOSE DOS CAMPOS SP"
    assert build_municipality_key("Prefeitura Municipal de Moji Mirim", "sp") == "SP|MOGI MIRIM"
    assert (
        build_municipality_key("MUNICIPIO DE ALTA FLORESTA D'OESTE", "RO")
        == "RO|ALTA FLORESTA D OESTE"
    )
    assert normalize_cnpj("04.218.211/0001-56") == "04218211000156"
    assert normalize_cnpj("123456") == "00000000123456"
    assert normalize_cnpj("") is None
    assert normalize_ibge_code(3550308) == "3550308"
    assert normalize_ibge_code("123") is None
    assert parse_brl_amount("R$ 1.250.500,75") == pytest.approx(1_250_500.75)
    assert parse_brl_amount("250000.50") == pytest.approx(250_000.50)
    assert parse_brl_amount("-") == 0.0
    assert strip_honorific_titles("DR DANIEL SORANZ") == "DANIEL SORANZ"
    assert strip_honorific_titles("PROF. PAULO FERNANDO") == "PAULO FERNANDO"
    assert classify_author_type("BANCADA DE RORAIMA") == "collective"
    assert classify_author_type("COMISSAO DE SAUDE") == "collective"
    assert classify_author_type("DEPUTADO ALPHA") == "individual"


def test_author_resolution_handles_titles_bridge_and_collectives() -> None:
    tse_df = pl.DataFrame(
        {
            "candidate_name_norm": [
                "CARLOS ALBERTO DA SILVA",
                "MARIA OLIVEIRA SOUZA",
                "MARIA FERREIRA SOUZA",
                "JOAO PEDRO LIMA",
                "JOSE ALBERTO MENDONCA PRIANTE",
            ],
            "ballot_name_norm": [
                "CARLOS SILVA",
                "MARIA SOUZA",
                "MARIA FERREIRA",
                "JOAO LIMA",
                "PRIANTE",
            ],
        }
    )
    parl_df = pl.DataFrame(
        {
            "name": ["LIMA DA SILVA"],
            "full_name": ["JOAO PEDRO LIMA"],
            "name_norm": ["LIMA DA SILVA"],
        }
    )
    resolved = resolve_authors_to_tse(
        [
            "CARLOS SILVA",
            "DR CARLOS SILVA",
            "LIMA DA SILVA",
            "JOSE PRIANTE",
            "MARIA SOUZA",
            "BANCADA DO PARA",
            "AUTOR INEXISTENTE",
        ],
        parl_df,
        tse_df,
    )
    by_author = {row["author_name_norm"]: row for row in resolved.iter_rows(named=True)}

    assert by_author["CARLOS SILVA"]["match_method"] == "exact"
    assert by_author["CARLOS SILVA"]["match_confidence"] == pytest.approx(1.0)
    assert by_author["DR CARLOS SILVA"]["match_method"] == "title_stripped"
    assert by_author["DR CARLOS SILVA"]["matched_tse_name"] == "CARLOS ALBERTO DA SILVA"
    assert by_author["LIMA DA SILVA"]["match_method"] == "parliamentarian_bridge"
    assert by_author["LIMA DA SILVA"]["matched_tse_name"] == "JOAO PEDRO LIMA"
    assert by_author["JOSE PRIANTE"]["match_method"] == "token_subset_unique"
    assert by_author["JOSE PRIANTE"]["match_confidence"] == pytest.approx(0.85)
    assert by_author["JOSE PRIANTE"]["matched_tse_name"] == "JOSE ALBERTO MENDONCA PRIANTE"
    assert by_author["BANCADA DO PARA"]["author_type"] == "collective"
    assert by_author["BANCADA DO PARA"]["author_matched_tse"] is False
    assert by_author["AUTOR INEXISTENTE"]["author_matched_tse"] is False
    assert by_author["AUTOR INEXISTENTE"]["match_method"] == "unmatched"


def _seed_raw_wave1_fixtures(raw_dir: Path) -> None:
    """Create realistic synthetic raw fixtures across all 5 Wave 1 official sources."""
    # 1. IBGE: 18 micro municipalities across North, Northeast, and South
    ibge_dir = raw_dir / "ibge"
    ibge_dir.mkdir(parents=True, exist_ok=True)
    regions = [
        ("11", "RO", "Rondônia", "Norte"),
        ("29", "BA", "Bahia", "Nordeste"),
        ("41", "PR", "Paraná", "Sul"),
    ]
    municipalities = []
    pop_2022_series = []
    pop_2024_series = []
    for idx in range(18):
        uf_code, uf_sigla, uf_name, reg_name = regions[idx % 3]
        ibge_code = f"{uf_code}00{idx:03d}"
        muni_name = f"Cidade Teste {idx:02d}"
        municipalities.append(
            {
                "id": int(ibge_code),
                "nome": muni_name,
                "microrregiao": {
                    "mesorregiao": {
                        "UF": {
                            "sigla": uf_sigla,
                            "nome": uf_name,
                            "regiao": {"nome": reg_name},
                        }
                    }
                },
            }
        )
        pop_val = 7_500 + (idx * 100)
        pop_2022_series.append({"localidade": {"id": ibge_code}, "serie": {"2022": str(pop_val)}})
        pop_2024_series.append(
            {"localidade": {"id": ibge_code}, "serie": {"2024": str(pop_val + 50)}}
        )

    (ibge_dir / "municipios.json").write_text(
        json.dumps(municipalities, ensure_ascii=False), encoding="utf-8"
    )
    (ibge_dir / "populacao_censo_2022.json").write_text(
        json.dumps([{"resultados": [{"series": pop_2022_series}]}]), encoding="utf-8"
    )
    (ibge_dir / "populacao_estimativas.json").write_text(
        json.dumps([{"resultados": [{"series": pop_2024_series}]}]), encoding="utf-8"
    )

    # 2. Legislature: Camara + Senado
    leg_dir = raw_dir / "legislature"
    leg_dir.mkdir(parents=True, exist_ok=True)
    (leg_dir / "camara_deputados.jsonl").write_text(
        json.dumps(
            {
                "id": 1001,
                "nome": "Deputado Alpha",
                "siglaPartido": "ABC",
                "siglaUf": "RO",
                "idLegislatura": 57,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    senado_payload = {
        "ListaParlamentarLegislatura": {
            "Parlamentares": {
                "Parlamentar": [
                    {
                        "IdentificacaoParlamentar": {
                            "CodigoParlamentar": "2001",
                            "NomeParlamentar": "Senador Beta",
                            "NomeCompletoParlamentar": "Senador Beta Completo",
                            "SiglaPartidoParlamentar": "XYZ",
                        },
                        "Mandatos": {
                            "Mandato": [
                                {
                                    "UfParlamentar": "BA",
                                    "PrimeiraLegislaturaDoMandato": {"NumeroLegislatura": "57"},
                                }
                            ]
                        },
                    }
                ]
            }
        }
    }
    (leg_dir / "senado_legislaturas_56_57.json").write_text(
        json.dumps(senado_payload), encoding="utf-8"
    )

    # 3. Transferegov Emendas Pix (17 normal municipalities + 1 extreme statistical outlier)
    tfe_dir = raw_dir / "transferegov"
    tfe_dir.mkdir(parents=True, exist_ok=True)
    benef_lines = []
    plan_lines = []
    for idx in range(18):
        _, uf_sigla, _, _ = regions[idx % 3]
        benef_lines.append(
            json.dumps(
                {
                    "id_beneficiario": idx + 1,
                    "cnpj_beneficiario": f"042182110001{idx:02d}",
                    "nome_beneficiario": f"MUNICIPIO DE CIDADE TESTE {idx:02d}",
                    "uf_beneficiario": uf_sigla,
                }
            )
        )
        # Municipality 17 receives an extreme 45M Pix transfer from an author with 0 votes there
        is_extreme = idx == 17
        amount = 45_000_000.0 if is_extreme else 120_000.0 + (idx * 5_000.0)
        author = "Deputado Alpha" if is_extreme else "Senador Beta"
        plan_lines.append(
            json.dumps(
                {
                    "id_plano_acao": 9000 + idx,
                    "codigo_plano_acao": f"09032024-{idx:04d}",
                    "ano_plano_acao": 2024,
                    "ano_emenda_parlamentar_plano_acao": 2024,
                    "codigo_emenda_parlamentar_formatado_plano_acao": f"2024000{idx}",
                    "codigo_parlamentar_emenda_plano_acao": 1001 if is_extreme else 2001,
                    "nome_parlamentar_emenda_plano_acao": author,
                    "id_beneficiario": idx + 1,
                    "situacao_plano_acao": "CIENTE",
                    "categoria_despesa_plano_acao": "INVESTIMENTO",
                    "valor_custeio_plano_acao": 0.0,
                    "valor_investimento_plano_acao": amount,
                }
            )
        )
    (tfe_dir / "beneficiarios_especiais.jsonl").write_text("\n".join(benef_lines), encoding="utf-8")
    (tfe_dir / "planos_acao_especiais_2024.jsonl").write_text(
        "\n".join(plan_lines), encoding="utf-8"
    )

    # 4. CGU bulk ZIP (1 sample amendment)
    cgu_dir = raw_dir / "cgu"
    cgu_dir.mkdir(parents=True, exist_ok=True)
    cgu_csv = (
        "Ano da Emenda;Código da Emenda;Tipo de Emenda;Código do Autor da Emenda;"
        "Nome do Autor da Emenda;Município;UF;Nome Função;Nome Subfunção;"
        "Valor Empenhado;Valor Liquidado;Valor Pago\n"
        "2024;202410010001;Emenda Individual - Transferências Especiais;1001;"
        "DEPUTADO ALPHA;CIDADE TESTE 00;RO;Saúde;Atenção Básica;500.000,00;250.000,00;250.000,00\n"
    )
    fav_csv = (
        "Código da Emenda;Código do Autor da Emenda;Nome do Autor da Emenda;Número da emenda;"
        "Tipo de Emenda;Ano/Mês;Código do Favorecido;Favorecido;Natureza Jurídica;"
        "Tipo Favorecido;UF Favorecido;Município Favorecido;Valor Recebido\n"
        "202410010001;1001;DEPUTADO ALPHA;0001;Emenda Individual;202406;11724877000141;"
        "EMPRESA TESTE LTDA;Sociedade Empresária Limitada;Pessoa Jurídica;RO;"
        "CIDADE TESTE 00;250.000,00\n"
    )
    with zipfile.ZipFile(cgu_dir / "emendas_parlamentares_unico.zip", "w") as zf:
        zf.writestr("EmendasParlamentares.csv", cgu_csv.encode("latin-1"))
        zf.writestr("EmendasParlamentares_PorFavorecido.csv", fav_csv.encode("latin-1"))

    # 5. TSE municipal votes ZIP (Alpha has votes only in Cidade Teste 00, 0 in 17)
    tse_dir = raw_dir / "tse"
    tse_dir.mkdir(parents=True, exist_ok=True)
    tse_csv = (
        "ANO_ELEICAO;DS_CARGO;SG_UF;NM_MUNICIPIO;NM_CANDIDATO;NM_URNA_CANDIDATO;"
        "SG_PARTIDO;QT_VOTOS_NOMINAIS_VALIDOS\n"
        "2022;DEPUTADO FEDERAL;RO;CIDADE TESTE 00;DEPUTADO ALPHA;DEPUTADO ALPHA;ABC;15000\n"
        "2022;SENADOR;BA;CIDADE TESTE 01;SENADOR BETA COMPLETO;SENADOR BETA;XYZ;22000\n"
        "2022;1º SUPLENTE;BA;CIDADE TESTE 01;SUPLENTE GAMA;SUPLENTE GAMA;XYZ;22000\n"
        "2022;VEREADOR;RO;CIDADE TESTE 00;IGNORAR VEREADOR;IGNORAR;ABC;500\n"
    )
    with zipfile.ZipFile(tse_dir / "votacao_candidato_munzona_2022.zip", "w") as zf:
        zf.writestr("votacao_candidato_munzona_2022_RO.csv", tse_csv.encode("latin-1"))


def test_wave1_end_to_end_pipeline_and_analytics(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    _seed_raw_wave1_fixtures(settings.raw_dir)

    staging_counts = run_staging_pipeline(settings, fiscal_years=(2024,))
    assert staging_counts["ibge_municipalities"] == 18
    assert staging_counts["parliamentarians"] == 2
    assert staging_counts["emendas_pix"] == 18
    assert staging_counts["cgu_amendments"] == 1
    assert staging_counts["cgu_favorecidos"] == 1
    assert staging_counts["tse_votes_municipality"] == 3  # Vereador filtered out, 1o Suplente kept

    mart_counts = build_wave1_marts(settings)
    assert mart_counts["marts.dim_municipalities"] == 18
    assert mart_counts["marts.fct_amendments_favorecidos"] == 1
    assert mart_counts["marts.dim_author_electoral_map"] == 2
    assert mart_counts["marts.fct_municipality_year_funding"] == 19  # 18 Pix + 1 CGU
    assert mart_counts["marts.fct_author_municipality_year"] == 19

    score_counts = run_wave1_scoring_pipeline(settings, use_shap=True)
    assert score_counts["features.municipality_year_scored"] == 19
    assert score_counts["features.author_electoral_disconnect"] == 19

    # Analytics layer verification
    options = get_wave1_filter_options(settings)
    assert sorted(options.source_systems) == ["cgu_amendments", "transferegov_pix"]
    assert options.fiscal_years == [2024]

    overview = get_wave1_overview(settings, source_system="transferegov_pix", fiscal_year=2024)
    assert overview.municipalities_count == 18
    assert overview.outliers_count >= 1

    uf_agg = get_funding_by_uf(settings, source_system="transferegov_pix", fiscal_year=2024)
    assert uf_agg.height == 3

    top_atypical = get_top_atypical_municipalities(
        settings, source_system="transferegov_pix", fiscal_year=2024, limit=5
    )
    top_row = top_atypical.row(0, named=True)
    assert top_row["municipality_name"] == "Cidade Teste 17"
    assert top_row["is_statistical_outlier"] is True
    assert top_row["atypicality_score"] >= 75.0
    assert top_row["zero_vote_amount_share"] == pytest.approx(1.0)
    drivers = json.loads(top_row["top_contributing_features"])
    assert len(drivers) == 3

    # Electoral disconnect ("Emendas sem Voto")
    disconnect = get_top_electoral_disconnect(
        settings,
        source_system="transferegov_pix",
        fiscal_year=2024,
        zero_vote_only=True,
        limit=10,
    )
    assert not disconnect.is_empty()
    assert any(
        row["author_name_norm"] == "DEPUTADO ALPHA"
        and row["municipality_name"] == "Cidade Teste 17"
        for row in disconnect.iter_rows(named=True)
    )

    # Prescriptive MILP over DuckDB
    plan = build_audit_plan_from_duckdb(
        settings,
        constraints=AuditOptimizationConstraints(
            max_items=3,
            max_effort_hours=60.0,
            min_per_region={"Norte": 1, "Sul": 1},
        ),
        source_system="transferegov_pix",
        fiscal_year=2024,
        min_atypicality=0.0,
    )
    assert len(plan.selected) == 3
    selected_regions = {item.region for item in plan.selected}
    assert {"Norte", "Sul"}.issubset(selected_regions)
    assert any("Cidade Teste 17" in item.label for item in plan.selected)


def test_cli_build_marts_score_and_optimize_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    _seed_raw_wave1_fixtures(tmp_path / "data" / "raw")

    marts_res = runner.invoke(app, ["build-marts", "--years", "2024"])
    assert marts_res.exit_code == 0, marts_res.stdout
    marts_payload = json.loads(marts_res.stdout)
    assert marts_payload["marts"]["marts.fct_municipality_year_funding"] == 19

    score_res = runner.invoke(app, ["score", "--no-shap"])
    assert score_res.exit_code == 0, score_res.stdout
    score_payload = json.loads(score_res.stdout)
    assert score_payload["features"]["features.municipality_year_scored"] == 19

    opt_res = runner.invoke(
        app,
        [
            "optimize-audit",
            "--source-system",
            "transferegov_pix",
            "--fiscal-year",
            "2024",
            "--max-items",
            "2",
            "--max-hours",
            "40",
            "--min-atypicality",
            "0",
            "--min-region",
            "Sul=1",
        ],
    )
    assert opt_res.exit_code == 0, opt_res.stdout
    plan_payload = json.loads(opt_res.stdout)
    assert len(plan_payload["selected"]) == 2
