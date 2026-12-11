"""Tests for Wave 5A sanctions, RFB/QSA corporate red flags, and municipal efficiency."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import polars as pl

from radar_emendas.config import Settings
from radar_emendas.features.pipeline_wave5 import run_wave5_investigation_pipeline
from radar_emendas.ingestion.sanctions import SanctionsConnector
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.sanctions_wave5 import classify_temporal_overlap


def _seed_df(db: DuckDBManager, tmp: Path, fq_name: str, df: pl.DataFrame) -> None:
    p = tmp / f"{fq_name.replace('.', '_')}.parquet"
    df.write_parquet(p)
    with db.connect() as conn:
        conn.execute(
            f"CREATE OR REPLACE TABLE {fq_name} AS SELECT * FROM read_parquet(?)",
            [str(p)],
        )


def test_classify_temporal_overlap_states() -> None:
    assert classify_temporal_overlap(2023, 2022, 2025) == "during_active_sanction"
    assert classify_temporal_overlap(2022, 2022, None) == "during_active_sanction"
    assert classify_temporal_overlap(2021, 2023, 2026) == "sanctioned_after_payment"
    assert classify_temporal_overlap(2024, 2018, 2021) == "after_sanction_ended"
    assert classify_temporal_overlap(2023, None, None) == "date_unspecified"


def test_sanctions_connector_downloads_feeds(tmp_path: Path) -> None:
    sample_line = json.dumps({"schema": "Company", "caption": "ACME LTDA", "properties": {}})
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=sample_line + "\n"))
    )
    connector = SanctionsConnector(client=client)
    artifacts = connector.fetch(tmp_path)
    assert len(artifacts) == 3
    assert all(a.local_path.exists() for a in artifacts)


def test_wave5_pipeline_end_to_end(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    sanctions_dir = settings.raw_dir / "sanctions"
    sanctions_dir.mkdir(parents=True, exist_ok=True)
    # 1 company in CEIS active 2022-2025 + 1 Person CPF (must NOT convert to CNPJ)
    ceis_lines = [
        json.dumps(
            {
                "schema": "Company",
                "caption": "EMPRESA SANCIONADA LTDA",
                "properties": {
                    "taxNumber": ["12345678000199"],
                    "sanctions": [
                        {
                            "properties": {
                                "authority": ["CGU"],
                                "programId": ["BR-CEIS"],
                                "reason": ["Inidoneidade"],
                                "startDate": ["2022-05-01"],
                                "endDate": ["2025-12-31"],
                                "sourceUrl": ["https://portaldatransparencia.gov.br/ceis"],
                            }
                        }
                    ],
                },
            }
        ),
        json.dumps(
            {
                "schema": "Person",
                "caption": "FULANO CPF",
                "properties": {"taxNumber": ["12345678901"], "sanctions": []},
            }
        ),
    ]
    (sanctions_dir / "br_ceis_targets.nested.jsonl").write_text(
        "\n".join(ceis_lines) + "\n", encoding="utf-8"
    )
    # Same CNPJ also in TCU with unspecified dates -> must NOT double-count summary BRL
    tcu_lines = [
        json.dumps(
            {
                "schema": "Company",
                "caption": "EMPRESA SANCIONADA LTDA",
                "properties": {
                    "taxNumber": ["12345678000199"],
                    "sanctions": [{"properties": {"authority": ["TCU"], "program": ["Art 46"]}}],
                },
            }
        )
    ]
    (sanctions_dir / "br_tcu_debarred_targets.nested.jsonl").write_text(
        "\n".join(tcu_lines) + "\n", encoding="utf-8"
    )

    _seed_df(
        db,
        scratch,
        "marts.fct_amendments_favorecidos",
        pl.DataFrame(
            [
                {
                    "fiscal_year": 2023,
                    "amendment_code": "A1",
                    "author_name_norm": "DEP X",
                    "favorecido_cnpj": "12345678000199",
                    "favorecido_name": "EMPRESA SANCIONADA LTDA",
                    "legal_nature": "Sociedade Empresária Limitada",
                    "uf": "SP",
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "amount_received_brl": 2_000_000.0,
                },
                {
                    "fiscal_year": 2024,
                    "amendment_code": "A2",
                    "author_name_norm": "DEP Y",
                    "favorecido_cnpj": "99887766000155",
                    "favorecido_name": "EMPRESA RECEM ABERTA SA",
                    "legal_nature": "Sociedade Anônima",
                    "uf": "MG",
                    "ibge_code": "3106200",
                    "municipality_name": "Belo Horizonte",
                    "amount_received_brl": 3_000_000.0,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.supplier_network_risk",
        pl.DataFrame(
            [
                {
                    "cnpj": "12345678000199",
                    "razao_social": "EMPRESA SANCIONADA LTDA",
                    "uf": "SP",
                    "opening_date": "2010-01-10",
                    "share_capital_brl": 10_000.0,
                    "total_received_brl": 2_000_000.0,
                    "distinct_parliamentarians": 3,
                    "pagerank": 0.01,
                    "direct_campaign_matches": 1,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.65,
                },
                {
                    "cnpj": "99887766000155",
                    "razao_social": "EMPRESA RECEM ABERTA SA",
                    "uf": "MG",
                    "opening_date": "2023-06-01",
                    "share_capital_brl": 5_000_000.0,
                    "total_received_brl": 3_000_000.0,
                    "distinct_parliamentarians": 2,
                    "pagerank": 0.005,
                    "direct_campaign_matches": 0,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.18,
                },
            ]
        ),
    )
    # QSA: masked CPF matches across both companies; null CPF with same name must be ignored
    _seed_df(
        db,
        scratch,
        "marts.dim_company_qsa",
        pl.DataFrame(
            [
                {
                    "cnpj": "12345678000199",
                    "partner_name_norm": "SOCIO COMUM",
                    "partner_cpf_middle6": "456789",
                },
                {
                    "cnpj": "99887766000155",
                    "partner_name_norm": "SOCIO COMUM",
                    "partner_cpf_middle6": "456789",
                },
                {
                    "cnpj": "12345678000199",
                    "partner_name_norm": "HOMONIMO SEM CPF",
                    "partner_cpf_middle6": None,
                },
                {
                    "cnpj": "99887766000155",
                    "partner_name_norm": "HOMONIMO SEM CPF",
                    "partner_cpf_middle6": None,
                },
            ]
        ),
    )

    munis = []
    outcomes = []
    risk_rows = []
    for i in range(10):
        code = f"35000{i:02d}"
        ibge = code
        munis.append(
            {
                "ibge_code": ibge,
                "municipality_name": f"Cidade {i}",
                "uf": "SP",
                "region": "Sudeste",
                "population_reference": 20_000,
                "population_tier": "small_10k_to_50k",
            }
        )
        # First city gains strongly in IDEB & GDP & high Pix; last drops strongly & high Pix
        ideb_delta = 1.2 if i == 0 else (-1.2 if i == 9 else 0.05 * (i % 3 - 1))
        gdp_delta = 0.4 if i == 0 else (-0.4 if i == 9 else 0.01)
        outcomes.extend(
            [
                {
                    "ibge_code": ibge,
                    "year": 2019,
                    "ideb_anos_iniciais": 5.0,
                    "infant_mortality_rate": 12.0,
                    "log_gdp_per_capita": 10.0,
                    "formal_jobs_per_1k_pop": 100.0,
                },
                {
                    "ibge_code": ibge,
                    "year": 2023,
                    "ideb_anos_iniciais": 5.0 + ideb_delta,
                    "infant_mortality_rate": 12.0,
                    "log_gdp_per_capita": 10.0 + gdp_delta,
                    "formal_jobs_per_1k_pop": 100.0,
                },
                {
                    "ibge_code": ibge,
                    "year": 2024,
                    "ideb_anos_iniciais": None,
                    "infant_mortality_rate": 12.0,
                    "log_gdp_per_capita": None,
                    "formal_jobs_per_1k_pop": 100.0
                    + (15.0 if i == 0 else (-15.0 if i == 9 else 0.0)),
                },
            ]
        )
        pix_amt = 5_000_000.0 if i in (0, 8, 9) else 200_000.0
        risk_rows.append(
            {
                "ibge_code": ibge,
                "fiscal_year": 2023,
                "pix_amount_brl": pix_amt,
                "amount_brl": pix_amt,
                "atypicality_score": 85.0 if i in (0, 9) else 15.0,
                "is_statistical_outlier": i in (0, 9),
                "mean_vagueness_index": 20.0 if i == 0 else 80.0,
            }
        )
    # Give cidade 9 sanctioned CNPJ payment too
    munis[0]["ibge_code"] = "3550308"
    for o in outcomes:
        if o["ibge_code"] == "3500000":
            o["ibge_code"] = "3550308"
    risk_rows[0]["ibge_code"] = "3550308"

    _seed_df(db, scratch, "marts.dim_municipalities", pl.DataFrame(munis))
    _seed_df(db, scratch, "marts.fct_municipal_outcomes", pl.DataFrame(outcomes))
    _seed_df(db, scratch, "features.municipality_risk_profile", pl.DataFrame(risk_rows))

    result = run_wave5_investigation_pipeline(settings)
    assert result["staging"]["staging.official_sanctions"] == 2
    assert result["features"]["features.supplier_sanctions_summary"] == 1
    assert result["features"]["features.shared_partner_clusters"] == 1
    assert result["features"]["features.supplier_corporate_flags"] == 2
    assert result["features"]["features.municipality_efficiency_matrix"] == 10

    with db.connect(read_only=True) as conn:
        sanc = conn.execute(
            "SELECT total_received_brl, amount_during_sanction_brl, "
            "worst_temporal_status, registries "
            "FROM features.supplier_sanctions_summary"
        ).fetchone()
        assert sanc == (
            2_000_000.0,
            2_000_000.0,
            "during_active_sanction",
            "CEIS_CGU, TCU_INIDONEOS",
        )

        flags = conn.execute(
            "SELECT cnpj, is_capital_mismatch_flag, is_young_company_flag, is_shared_partner_flag, "
            "has_official_sanction FROM features.supplier_corporate_flags ORDER BY cnpj"
        ).fetchall()
        assert flags[0] == ("12345678000199", True, False, True, True)
        assert flags[1] == ("99887766000155", False, True, True, False)

        eff = dict(
            conn.execute(
                "SELECT ibge_code, efficiency_quadrant FROM features.municipality_efficiency_matrix"
            ).fetchall()
        )
        assert eff["3550308"] == "alta_conversao"
        assert eff["3500009"] == "baixa_conversao_alerta"

    report = run_data_quality_checks(settings, persist=False)
    wave5_checks = {
        c.check_id: c.status
        for c in report.checks
        if c.check_id
        in {
            "sanctions_summary_integrity",
            "shared_partner_clusters_hygiene",
            "efficiency_matrix_validity",
        }
    }
    assert wave5_checks == {
        "sanctions_summary_integrity": CheckStatus.PASS,
        "shared_partner_clusters_hygiene": CheckStatus.PASS,
        "efficiency_matrix_validity": CheckStatus.PASS,
    }


def test_wave5b_extended_flags_osint_and_analytics(tmp_path: Path) -> None:
    from radar_emendas.analytics import (
        get_efficiency_matrix_summary,
        get_entity_osint_mentions,
        get_municipality_dossier,
        get_sanctions_overview,
        get_spotlight_cases,
        get_supplier_dossier,
        get_top_corporate_red_flags,
    )
    from radar_emendas.ingestion.osint import OSINTMediaConnector, OSINTMediaTarget
    from radar_emendas.processing.osint_wave5 import build_osint_marts

    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed5b"
    scratch.mkdir(parents=True, exist_ok=True)

    # Seed RFB JSONL with distinct-root address/phone + branch (must not count branch twice),
    # SUSPENSA vs BAIXADA status, and ME umbrella 32 secondary CNAEs.
    rfb_dir = settings.raw_dir / "rfb"
    rfb_dir.mkdir(parents=True, exist_ok=True)
    cnaes_32 = [{"codigo": str(1000 + i), "descricao": "X"} for i in range(32)]
    rfb_records = [
        {
            "cnpj": "11111111000101",
            "descricao_situacao_cadastral": "SUSPENSA",
            "data_situacao_cadastral": "2026-07-09",
            "descricao_motivo_situacao_cadastral": "DETERMINACAO JUDICIAL",
            "porte": "MICRO EMPRESA",
            "cnaes_secundarios": cnaes_32,
            "cep": "01001000",
            "logradouro": "RUA DA AUDITORIA",
            "numero": "100",
            "ddd_telefone_1": "1133334444",
        },
        {
            # Distinct root sharing address & phone -> must trigger flags on both
            "cnpj": "22222222000102",
            "descricao_situacao_cadastral": "BAIXADA",
            "descricao_motivo_situacao_cadastral": "INCORPORACAO",
            "porte": "DEMAIS",
            "cnaes_secundarios": [],
            "cep": "01001000",
            "logradouro": "RUA DA AUDITORIA",
            "numero": "100",
            "ddd_telefone_1": "1133334444",
        },
        {
            # Same root branch 0002 sharing address/phone only with own matrix -> must NOT trigger
            "cnpj": "33333333000103",
            "descricao_situacao_cadastral": "ATIVA",
            "porte": "DEMAIS",
            "cnaes_secundarios": [],
            "cep": "99999000",
            "logradouro": "AV UNICA",
            "numero": "50",
            "ddd_telefone_1": "2199990000",
        },
        {
            "cnpj": "33333333000284",
            "descricao_situacao_cadastral": "ATIVA",
            "porte": "DEMAIS",
            "cnaes_secundarios": [],
            "cep": "99999000",
            "logradouro": "AV UNICA",
            "numero": "50",
            "ddd_telefone_1": "2199990000",
        },
    ]
    (rfb_dir / "cnpj_enriched.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rfb_records) + "\n", encoding="utf-8"
    )

    _seed_df(
        db,
        scratch,
        "marts.dim_companies",
        pl.DataFrame(
            [
                {
                    "cnpj": "11111111000101",
                    "razao_social": "INSTITUTO ALFA AUDIT",
                    "uf": "RJ",
                    "municipality_raw": "RIO DE JANEIRO",
                    "opening_date": "2020-01-01",
                    "share_capital_brl": 10_000.0,
                    "porte": "MICRO EMPRESA",
                    "secondary_cnaes_count": 32,
                },
                {
                    "cnpj": "22222222000102",
                    "razao_social": "EMPRESA BETA SERVICOS",
                    "uf": "RJ",
                    "municipality_raw": "RIO DE JANEIRO",
                    "opening_date": "2018-01-01",
                    "share_capital_brl": 100_000.0,
                    "porte": "DEMAIS",
                    "secondary_cnaes_count": 0,
                },
                {
                    "cnpj": "33333333000103",
                    "razao_social": "EMPRESA GAMA SA",
                    "uf": "SP",
                    "municipality_raw": "SAO PAULO",
                    "opening_date": "2010-01-01",
                    "share_capital_brl": 5_000_000.0,
                    "porte": "DEMAIS",
                    "secondary_cnaes_count": 0,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.supplier_network_risk",
        pl.DataFrame(
            [
                {
                    "cnpj": "11111111000101",
                    "razao_social": "INSTITUTO ALFA AUDIT",
                    "uf": "RJ",
                    "opening_date": "2020-01-01",
                    "share_capital_brl": 10_000.0,
                    "total_received_brl": 5_000_000.0,
                    "distinct_parliamentarians": 1,
                    "distinct_states": 1,
                    "community_id": 1,
                    "pagerank": 0.05,
                    "shortest_path_to_campaign_donor": None,
                    "direct_campaign_matches": 0,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.25,
                },
                {
                    "cnpj": "22222222000102",
                    "razao_social": "EMPRESA BETA SERVICOS",
                    "uf": "RJ",
                    "opening_date": "2018-01-01",
                    "share_capital_brl": 100_000.0,
                    "total_received_brl": 3_000_000.0,
                    "distinct_parliamentarians": 4,
                    "distinct_states": 2,
                    "community_id": 1,
                    "pagerank": 0.03,
                    "shortest_path_to_campaign_donor": 1,
                    "direct_campaign_matches": 1,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.50,
                },
                {
                    "cnpj": "33333333000103",
                    "razao_social": "EMPRESA GAMA SA",
                    "uf": "SP",
                    "opening_date": "2010-01-01",
                    "share_capital_brl": 5_000_000.0,
                    "total_received_brl": 1_500_000.0,
                    "distinct_parliamentarians": 3,
                    "distinct_states": 1,
                    "community_id": 2,
                    "pagerank": 0.01,
                    "shortest_path_to_campaign_donor": None,
                    "direct_campaign_matches": 0,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.70,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "marts.fct_amendments_favorecidos",
        pl.DataFrame(
            [
                {
                    "fiscal_year": 2023,
                    "amendment_code": "A1",
                    "author_name_norm": "DEP ALFA",
                    "favorecido_cnpj": "11111111000101",
                    "favorecido_name": "INSTITUTO ALFA AUDIT",
                    "legal_nature": "Associação Privada",
                    "uf": "RJ",
                    "ibge_code": "3304557",
                    "municipality_name": "Rio de Janeiro",
                    "amount_received_brl": 5_000_000.0,
                }
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "marts.dim_municipalities",
        pl.DataFrame(
            [
                {
                    "ibge_code": f"33000{i:02d}" if i > 0 else "3304557",
                    "municipality_name": "Rio de Janeiro" if i == 0 else f"Cidade {i}",
                    "uf": "RJ",
                    "region": "Sudeste",
                    "population_reference": 50_000,
                    "population_tier": "small_10k_to_50k",
                }
                for i in range(6)
            ]
        ),
    )
    out_rows = []
    risk_rows = []
    for i in range(6):
        code = "3304557" if i == 0 else f"33000{i:02d}"
        out_rows.extend(
            [
                {
                    "ibge_code": code,
                    "year": 2019,
                    "ideb_anos_iniciais": 5.0,
                    "ideb_anos_finais": 5.0,
                    "infant_mortality_rate": 10.0,
                    "log_gdp_per_capita": 10.0,
                    "formal_jobs_per_1k_pop": 50.0,
                },
                {
                    "ibge_code": code,
                    "year": 2023,
                    "ideb_anos_iniciais": 5.8 if i == 1 else (4.1 if i == 0 else 5.0),
                    "ideb_anos_finais": 5.0,
                    "infant_mortality_rate": 10.0,
                    "log_gdp_per_capita": 10.3 if i == 1 else (9.6 if i == 0 else 10.0),
                    "formal_jobs_per_1k_pop": 50.0,
                },
            ]
        )
        risk_rows.append(
            {
                "source_system": "transferegov_pix",
                "ibge_code": code,
                "fiscal_year": 2023,
                "pix_amount_brl": 20_000_000.0 if i in (0, 1) else 500_000.0,
                "amount_brl": 20_000_000.0 if i in (0, 1) else 500_000.0,
                "amount_per_capita": 400.0 if i in (0, 1) else 10.0,
                "stratum_median": 2.4,
                "modified_z_score": 3.8 if i == 0 else 0.1,
                "atypicality_score": 80.0 if i == 0 else 20.0,
                "risk_priority": "high" if i == 0 else "low",
                "is_statistical_outlier": i == 0,
                "top_contributing_features": "[]",
                "workplans_count": 3,
                "mean_specificity_score": 2.0 if i == 0 else 4.0,
                "mean_vagueness_index": 70.0 if i == 0 else 25.0,
            }
        )
    _seed_df(db, scratch, "marts.fct_municipal_outcomes", pl.DataFrame(out_rows))
    _seed_df(db, scratch, "features.municipality_risk_profile", pl.DataFrame(risk_rows))

    # Mock OSINT RSS feed: 1 valid CGU hit + 1 noise item ("homicidio") + 1 untrusted blog
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Auditoria da CGU aponta repasses de emendas ao Instituto Alfa Audit - G1</title>
        <link>https://g1.globo.com/rj/noticia-1</link>
        <pubDate>Thu, 10 Dec 2026 12:00:00 GMT</pubDate>
        <source url="https://g1.globo.com">G1</source>
      </item>
      <item>
        <title>Homicidio na regiao envolve homem perto de Alfa Audit - G1</title>
        <link>https://g1.globo.com/rj/noticia-2</link>
        <pubDate>Thu, 10 Dec 2026 12:00:00 GMT</pubDate>
        <source url="https://g1.globo.com">G1</source>
      </item>
      <item>
        <title>CGU cita Instituto Alfa Audit em nota - Blog Desconhecido</title>
        <link>https://blogaleatorio.example.com/post</link>
        <pubDate>Thu, 10 Dec 2026 12:00:00 GMT</pubDate>
        <source url="https://blogaleatorio.example.com">Blog Aleatorio</source>
      </item>
    </channel></rss>"""
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text=rss_xml))
    )
    OSINTMediaConnector(
        targets=[
            OSINTMediaTarget(
                entity_type="supplier",
                entity_id="11111111000101",
                entity_label="INSTITUTO ALFA AUDIT",
                uf="RJ",
                query_string="INSTITUTO ALFA AUDIT",
            )
        ],
        client=client,
        throttle_seconds=0.0,
    ).fetch(settings.raw_dir, force=True)

    run_wave5_investigation_pipeline(settings)
    osint_counts = build_osint_marts(settings)
    assert osint_counts["marts.fct_osint_media_mentions"] == 1

    with db.connect(read_only=True) as conn:
        row_map = {
            r[0]: r[1:]
            for r in conn.execute(
                """
                SELECT
                    cnpj, is_critical_rfb_status_flag, is_shared_address_flag,
                    is_shared_phone_flag, is_umbrella_cnae_flag, is_single_parliamentarian_flag
                FROM features.supplier_corporate_flags
                """
            ).fetchall()
        }
        # Alfa: SUSPENSA + shared addr + shared phone + 32 CNAEs ME + single parl (>=2M)
        assert row_map["11111111000101"] == (True, True, True, True, True)
        # Beta: BAIXADA (not INAPTA/SUSPENSA) + shared addr + shared phone, 0 CNAEs, 4 parl
        assert row_map["22222222000102"] == (False, True, True, False, False)
        # Gama: ATIVA + shared addr/phone only with own branch 0002 -> False!
        assert row_map["33333333000103"] == (False, False, False, False, False)

    assert len(get_entity_osint_mentions(settings, "supplier", "11111111000101")) == 1
    assert get_sanctions_overview(settings).multi_flag_count >= 1
    assert len(get_top_corporate_red_flags(settings)) >= 2
    eff_sum = get_efficiency_matrix_summary(settings)
    assert eff_sum.alta_conversao_count == 1
    assert eff_sum.baixa_conversao_alerta_count == 1
    spotlights = get_spotlight_cases(settings)
    assert len(spotlights) >= 2

    sup_dos = get_supplier_dossier(settings, "11111111000101")
    assert sup_dos is not None and sup_dos.is_critical_rfb_status_flag
    assert len(sup_dos.osint_mentions) == 1
    muni_dos = get_municipality_dossier(settings, "3304557")
    assert muni_dos is not None and muni_dos.efficiency_quadrant == "baixa_conversao_alerta"


def test_wave5_payment_month_chronology_and_restos_a_pagar(tmp_path: Path) -> None:
    """Verify Restos a Pagar monthly timing, CEIS first_seen bound, and RFB status timing."""
    from radar_emendas.analytics.services import get_sanctions_overview, get_supplier_dossier
    from radar_emendas.features.corporate_flags import build_supplier_corporate_flags
    from radar_emendas.processing.sanctions_wave5 import (
        build_sanctions_marts,
        build_sanctions_staging,
    )

    assert (
        classify_temporal_overlap(
            2021,
            2022,
            2025,
            payment_ym="202304",
            start_date="2022-11-01",
            end_date="2027-11-01",
        )
        == "during_active_sanction"
    )
    assert (
        classify_temporal_overlap(
            2021,
            None,
            None,
            payment_ym="202606",
            first_seen_date="2025-10-01",
            last_seen_date="2026-12-01",
            registry="CEIS_CGU",
        )
        == "paid_while_listed_in_ceis"
    )

    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    sanctions_dir = settings.raw_dir / "sanctions"
    sanctions_dir.mkdir(parents=True, exist_ok=True)
    # 1) TCU firm sanctioned in 2022-11, paid in 202304 under 2021 Restos a Pagar -> during!
    tcu_lines = [
        json.dumps(
            {
                "schema": "Company",
                "caption": "HORUS TESTE LTDA",
                "first_seen": "2026-08-01T00:00:00",
                "last_seen": "2026-12-10T00:00:00",
                "properties": {
                    "taxNumber": ["44444444000101"],
                    "sanctions": [
                        {
                            "properties": {
                                "authority": ["TCU"],
                                "startDate": ["2022-11-01"],
                                "endDate": ["2027-11-01"],
                            }
                        }
                    ],
                },
            }
        )
    ]
    (sanctions_dir / "br_tcu_debarred_targets.nested.jsonl").write_text(
        "\n".join(tcu_lines) + "\n", encoding="utf-8"
    )
    # 2) CEIS firm without startDate but first_seen=2025-02, paid in 202606 -> paid_while_listed!
    ceis_lines = [
        json.dumps(
            {
                "schema": "Company",
                "caption": "CEIS ATIVA LTDA",
                "first_seen": "2025-02-01T00:00:00",
                "last_seen": "2026-12-10T00:00:00",
                "properties": {
                    "taxNumber": ["55555555000102"],
                    "sanctions": [{"properties": {"authority": ["CGU"], "programId": ["BR-CEIS"]}}],
                },
            }
        )
    ]
    (sanctions_dir / "br_ceis_targets.nested.jsonl").write_text(
        "\n".join(ceis_lines) + "\n", encoding="utf-8"
    )

    rfb_dir = settings.raw_dir / "rfb"
    rfb_dir.mkdir(parents=True, exist_ok=True)
    (rfb_dir / "cnpj_enriched.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "cnpj": "44444444000101",
                        "descricao_situacao_cadastral": "INAPTA",
                        "data_situacao_cadastral": "2024-06-01",
                        "descricao_motivo_situacao_cadastral": "OMISSAO",
                        "porte": "MICRO EMPRESA",
                    }
                ),
                json.dumps(
                    {
                        "cnpj": "55555555000102",
                        "descricao_situacao_cadastral": "INAPTA",
                        "data_situacao_cadastral": "2026-01-10",
                        "descricao_motivo_situacao_cadastral": "OMISSAO",
                        "porte": "EMPRESA DE PEQUENO PORTE",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _seed_df(
        db,
        scratch,
        "marts.fct_amendments_favorecidos",
        pl.DataFrame(
            [
                {
                    "fiscal_year": 2021,
                    "payment_year_month": "202304",
                    "author_name_norm": "DEP A",
                    "favorecido_cnpj": "44444444000101",
                    "favorecido_name": "HORUS TESTE LTDA",
                    "legal_nature": "Sociedade Empresária Limitada",
                    "uf": "SP",
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "amount_received_brl": 1_500_000.0,
                },
                {
                    "fiscal_year": 2025,
                    "payment_year_month": "202606",
                    "author_name_norm": "DEP B",
                    "favorecido_cnpj": "55555555000102",
                    "favorecido_name": "CEIS ATIVA LTDA",
                    "legal_nature": "Sociedade Empresária Limitada",
                    "uf": "RJ",
                    "ibge_code": "3304557",
                    "municipality_name": "Rio de Janeiro",
                    "amount_received_brl": 2_000_000.0,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.supplier_network_risk",
        pl.DataFrame(
            [
                {
                    "cnpj": "44444444000101",
                    "razao_social": "HORUS TESTE LTDA",
                    "uf": "SP",
                    "opening_date": "2022-05-01",
                    "share_capital_brl": 1_000_000.0,
                    "total_received_brl": 1_500_000.0,
                    "community_id": 1,
                    "distinct_parliamentarians": 1,
                    "distinct_states": 1,
                    "shortest_path_to_campaign_donor": None,
                    "pagerank": 0.01,
                    "direct_campaign_matches": 0,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.5,
                },
                {
                    "cnpj": "55555555000102",
                    "razao_social": "CEIS ATIVA LTDA",
                    "uf": "RJ",
                    "opening_date": "2015-01-01",
                    "share_capital_brl": 5_000_000.0,
                    "total_received_brl": 2_000_000.0,
                    "community_id": 1,
                    "distinct_parliamentarians": 2,
                    "distinct_states": 1,
                    "shortest_path_to_campaign_donor": None,
                    "pagerank": 0.02,
                    "direct_campaign_matches": 0,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.5,
                },
            ]
        ),
    )

    build_sanctions_staging(settings)
    build_sanctions_marts(settings)
    build_supplier_corporate_flags(settings)

    ov = get_sanctions_overview(settings)
    assert ov.paid_during_tcu_count == 1
    assert ov.paid_while_listed_ceis_count == 1
    assert ov.amount_during_sanction_brl == 1_500_000.0
    assert ov.amount_while_listed_ceis_brl == 2_000_000.0
    assert ov.rfb_paid_after_status_count == 1
    assert ov.rfb_status_after_payment_count == 1

    horus_dos = get_supplier_dossier(settings, "44444444000101")
    assert horus_dos is not None
    assert horus_dos.sanction_temporal_status == "during_active_sanction"
    assert horus_dos.rfb_status_timing == "status_after_last_payment"
    assert horus_dos.is_young_company_flag  # 2022-05 -> 2023-04 <= 730 days

    ceis_dos = get_supplier_dossier(settings, "55555555000102")
    assert ceis_dos is not None
    assert ceis_dos.sanction_temporal_status == "paid_while_listed_in_ceis"
    assert ceis_dos.rfb_status_timing == "paid_after_rfb_status"
