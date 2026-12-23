"""Tests for senior upgrades: parliamentarian dossier, model lift, and cloud refresh."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from radar_emendas.analytics import (
    get_model_backtest_lift,
    get_parliamentarian_dossier,
    get_snapshot_freshness_date,
    get_top_parliamentarians,
)
from radar_emendas.analytics.services import _humanize_spotlight_summary
from radar_emendas.config import Settings
from radar_emendas.ingestion.legislature import LegislatureConnector
from radar_emendas.ingestion.osint import OSINTMediaConnector, OSINTMediaTarget
from radar_emendas.ingestion.sanctions import SanctionsConnector
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.refresh_cloud import refresh_published_snapshot


def _seed_df(db: DuckDBManager, tmp: Path, fq_name: str, df: pl.DataFrame) -> None:
    p = tmp / f"{fq_name.replace('.', '_')}.parquet"
    df.write_parquet(p)
    schema = fq_name.split(".")[0]
    with db.connect() as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        conn.execute(
            f"CREATE OR REPLACE TABLE {fq_name} AS SELECT * FROM read_parquet(?)",
            [str(p)],
        )


def test_parliamentarian_dossier_and_model_lift(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    _seed_df(
        db,
        scratch,
        "marts.dim_parliamentarians",
        pl.DataFrame(
            [
                {
                    "parliamentarian_id": "CAMARA:1",
                    "source_id": "1",
                    "chamber": "CAMARA",
                    "name": "Dep. Teste Alpha",
                    "full_name": "Teste Alpha Silva",
                    "name_norm": "TESTE ALPHA",
                    "party": "XYZ",
                    "uf": "SP",
                    "legislatures": "57",
                }
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.author_electoral_disconnect",
        pl.DataFrame(
            [
                {
                    "source_system": "transferegov_pix",
                    "fiscal_year": 2024,
                    "author_name_norm": "TESTE ALPHA",
                    "author_type": "individual",
                    "author_matched_tse": True,
                    "match_confidence": 1.0,
                    "match_method": "exact",
                    "matched_tse_name": "TESTE ALPHA",
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "uf": "SP",
                    "region": "Sudeste",
                    "amount_brl": 3_000_000.0,
                    "amendment_count": 2,
                    "municipality_amount_share": 0.6,
                    "municipality_votes": 15000,
                    "municipality_vote_share": 0.1,
                    "electoral_disconnect_ratio": 1.0,
                    "zero_vote_municipality": False,
                },
                {
                    "source_system": "transferegov_pix",
                    "fiscal_year": 2024,
                    "author_name_norm": "TESTE ALPHA",
                    "author_type": "individual",
                    "author_matched_tse": True,
                    "match_confidence": 1.0,
                    "match_method": "exact",
                    "matched_tse_name": "TESTE ALPHA",
                    "ibge_code": "3500105",
                    "municipality_name": "Adamantina",
                    "uf": "SP",
                    "region": "Sudeste",
                    "amount_brl": 2_000_000.0,
                    "amendment_count": 1,
                    "municipality_amount_share": 0.4,
                    "municipality_votes": 0,
                    "municipality_vote_share": 0.0,
                    "electoral_disconnect_ratio": 10.0,
                    "zero_vote_municipality": True,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.network_edges",
        pl.DataFrame(
            [
                {
                    "source_id": "PARL:TESTE ALPHA",
                    "source_type": "parliamentarian",
                    "target_id": "CNPJ:11111111000101",
                    "target_type": "supplier_cnpj",
                    "relation": "funded_via_amendment",
                    "weight_brl": 1_200_000.0,
                    "match_confidence": 1.0,
                }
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
                    "cnpj": f"{i:08d}000101" if i > 1 else "11111111000101",
                    "razao_social": f"EMPRESA {i}",
                    "uf": "SP",
                    "total_received_brl": 1_200_000.0,
                    "pagerank": 1.0 if i == 1 else 0.01,
                }
                for i in range(1, 11)
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.supplier_corporate_flags",
        pl.DataFrame(
            [
                {
                    "cnpj": f"{i:08d}000101" if i > 1 else "11111111000101",
                    "has_official_sanction": i == 1,
                    "sanction_registries": "TCU_INIDONEOS" if i == 1 else None,
                    "worst_sanction_temporal_status": (
                        "during_active_sanction" if i == 1 else None
                    ),
                    "red_flags_count": 3 if i == 1 else 0,
                }
                for i in range(1, 11)
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "marts.fct_sanctioned_amendment_payments",
        pl.DataFrame(
            [
                {
                    "cnpj": "11111111000101",
                    "entity_name": "EMPRESA 1",
                    "registry": "CEIS_CGU",
                    "fiscal_year": 2024,
                    "ibge_code": "3550308",
                    "uf": "SP",
                    "author_name_norm": "TESTE ALPHA",
                    "amount_received_brl": 1_200_000.0,
                },
                {
                    "cnpj": "11111111000101",
                    "entity_name": "EMPRESA 1",
                    "registry": "TCU_INIDONEOS",
                    "fiscal_year": 2024,
                    "ibge_code": "3550308",
                    "uf": "SP",
                    "author_name_norm": "TESTE ALPHA",
                    "amount_received_brl": 1_200_000.0,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "features.municipality_efficiency_matrix",
        pl.DataFrame(
            [
                {
                    "ibge_code": f"35000{i:02d}",
                    "max_atypicality_score": 95.0 if i == 0 else 10.0,
                    "sanctioned_suppliers_count": 2 if i == 0 else 0,
                    "efficiency_quadrant": (
                        "baixa_conversao_alerta" if i == 0 else "baixo_medio_pix"
                    ),
                }
                for i in range(10)
            ]
        ),
    )

    dos = get_parliamentarian_dossier(settings, "TESTE ALPHA")
    assert dos is not None
    assert dos.display_name == "Dep. Teste Alpha"
    assert dos.chamber == "CAMARA"
    assert dos.party == "XYZ"
    assert dos.total_sent_brl == 5_000_000.0
    assert dos.zero_vote_brl == 2_000_000.0
    assert dos.zero_vote_share_pct == 40.0
    assert dos.zero_vote_cities_count == 1
    assert dos.sanctioned_suppliers_count == 1
    # Must NOT double-count CEIS + TCU rows for the same payment
    assert dos.sanctioned_payments_brl == 1_200_000.0
    assert len(dos.top_cities) == 2
    assert len(dos.top_suppliers) == 1

    lift = get_model_backtest_lift(settings)
    assert len(lift.metrics) == 3
    # Top 10% (1/10) captures the ONLY sanctioned city (100% vs 10% -> 10.0x lift)
    assert lift.metrics[0].lift_multiple == 10.0


def test_refresh_published_snapshot_atomic_update(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    snap_path = settings.published_duckdb_path
    db = DuckDBManager(snap_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    _seed_df(
        db,
        scratch,
        "marts.dim_municipalities",
        pl.DataFrame([{"ibge_code": "3550308", "municipality_name": "São Paulo", "uf": "SP"}]),
    )
    _seed_df(
        db,
        scratch,
        "features.supplier_corporate_flags",
        pl.DataFrame(
            [
                {
                    "cnpj": "12345678000199",
                    "razao_social": "ALFA TESTE LTDA",
                    "uf": "SP",
                    "has_official_sanction": False,
                    "sanction_registries": None,
                    "sanction_first_seen_date": None,
                    "red_flags_count": 1,
                }
            ],
            schema_overrides={
                "sanction_registries": pl.String,
                "sanction_first_seen_date": pl.String,
            },
        ),
    )
    with db.connect() as conn:
        conn.execute(
            """
            CREATE OR REPLACE TABLE marts.dim_published_metadata (
                exported_at TIMESTAMPTZ NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO marts.dim_published_metadata VALUES ('2026-01-01T00:00:00Z')"
        )

    sanc_line = json.dumps(
        {
            "schema": "Company",
            "caption": "ALFA TESTE LTDA",
            "first_seen": "2026-12-01T00:00:00",
            "last_seen": "2026-12-22T00:00:00",
            "properties": {
                "taxNumber": ["12345678000199"],
                "sanctions": [{"properties": {"authority": ["CGU"], "programId": ["BR-CEIS"]}}],
            },
        }
    )
    sanc_conn = SanctionsConnector(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=sanc_line + "\n"))
        )
    )
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><item>
      <title>CGU audita emendas pagas a Alfa Teste - G1</title>
      <link>https://g1.globo.com/sp/noticia-1</link>
      <pubDate>Tue, 22 Dec 2026 12:00:00 GMT</pubDate>
      <source url="https://g1.globo.com">G1</source>
    </item></channel></rss>"""
    osint_conn = OSINTMediaConnector(
        targets=[
            OSINTMediaTarget(
                entity_type="supplier",
                entity_id="12345678000199",
                entity_label="ALFA TESTE LTDA",
                uf="SP",
                query_string="ALFA TESTE",
            )
        ],
        client=httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=rss_xml))
        ),
        throttle_seconds=0.0,
    )

    def _leg_handler(req: httpx.Request) -> httpx.Response:
        if "camara.leg.br" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "dados": [
                        {
                            "id": 99,
                            "nome": "Dep. Novo",
                            "siglaPartido": "ABC",
                            "siglaUf": "SP",
                            "idLegislatura": 57,
                        }
                    ],
                    "links": [],
                },
            )
        return httpx.Response(
            200,
            json={"ListaParlamentarEmExercicio": {"Parlamentares": {"Parlamentar": []}}},
        )

    leg_conn = LegislatureConnector(
        client=httpx.Client(transport=httpx.MockTransport(_leg_handler))
    )

    summary = refresh_published_snapshot(
        settings,
        sanctions_connector=sanc_conn,
        osint_connector=osint_conn,
        legislature_connector=leg_conn,
    )
    assert summary.newly_flagged_suppliers_count == 1
    assert summary.osint_mentions_count == 1
    assert summary.parliamentarians_count == 1
    assert set(summary.sources_updated) == {
        "sanctions_opensanctions_br",
        "osint_google_news_rss",
        "legislature_camara_senado",
    }

    with DuckDBManager(snap_path).connect(read_only=True) as conn:
        row = conn.execute(
            "SELECT has_official_sanction, red_flags_count "
            "FROM features.supplier_corporate_flags WHERE cnpj='12345678000199'"
        ).fetchone()
        assert row == (True, 2)
        osint_count = conn.execute(
            "SELECT COUNT(*) FROM marts.fct_osint_media_mentions"
        ).fetchone()[0]
        assert osint_count == 1
        assert conn.execute("SELECT COUNT(*) FROM marts.dim_parliamentarians").fetchone()[0] == 1

    fresh = get_snapshot_freshness_date(settings)
    assert fresh is not None and len(fresh) == 10 and "/" in fresh


def test_apptest_parliamentarian_dossier_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    app_file = Path(__file__).resolve().parents[1] / "src/radar_emendas/dashboard/app.py"
    at = AppTest.from_file(app_file, default_timeout=30)
    at.session_state["_initialized_qp"] = True
    at.session_state["active_tab"] = "Para onde vai o dinheiro?"
    at.session_state["selected_author"] = "OTTO ALENCAR"
    at.run()
    assert not at.exception


def test_humanize_spotlight_summary_caps_clauses() -> None:
    raw = (
        "Empresa aberta há 632 dias · "
        "1 sócio(s) em comum com outras 1 beneficiária(s) · "
        "CEIS_CGU · "
        "Dependência de parlamentar único (>= R$ 2 mi)"
    )
    out = _humanize_spotlight_summary(raw)
    assert out.startswith("Aberta há 632 dias · 1 sócio em comum com outra empresa")
    assert "(+2 sinais no dossiê)" in out
    assert "CEIS_CGU" not in out


def test_get_top_parliamentarians_filters_and_enriches(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    _seed_df(
        db,
        scratch,
        "features.author_electoral_disconnect",
        pl.DataFrame(
            [
                {
                    "author_name_norm": "OTTO ALENCAR",
                    "author_type": "individual",
                    "fiscal_year": 2023,
                    "uf": "BA",
                    "ibge_code": "2927408",
                    "amount_brl": 10_000_000.0,
                    "zero_vote_municipality": False,
                },
                {
                    "author_name_norm": "MARIA TESTE",
                    "author_type": "individual",
                    "fiscal_year": 2023,
                    "uf": "SP",
                    "ibge_code": "3550308",
                    "amount_brl": 25_000_000.0,
                    "zero_vote_municipality": True,
                },
                {
                    "author_name_norm": "BANCADA BA",
                    "author_type": "collective",
                    "fiscal_year": 2023,
                    "uf": "BA",
                    "ibge_code": "2927408",
                    "amount_brl": 99_000_000.0,
                    "zero_vote_municipality": False,
                },
            ]
        ),
    )
    _seed_df(
        db,
        scratch,
        "marts.dim_parliamentarians",
        pl.DataFrame(
            [
                {
                    "name_norm": "OTTO ALENCAR",
                    "name": "Otto Alencar",
                    "full_name": "Otto Roberto Mendonça de Alencar",
                    "chamber": "Senado Federal",
                    "party": "PSD",
                    "uf": "BA",
                }
            ]
        ),
    )

    all_top = get_top_parliamentarians(settings, limit=5)
    assert [r.author_name_norm for r in all_top] == ["MARIA TESTE", "OTTO ALENCAR"]
    assert all_top[0].zero_vote_brl == 25_000_000.0
    assert all_top[1].display_name == "Otto Alencar"
    assert all_top[1].party == "PSD"
    assert all_top[1].chamber == "Senado Federal"

    ba_only = get_top_parliamentarians(settings, uf="BA", limit=5)
    assert [r.author_name_norm for r in ba_only] == ["OTTO ALENCAR"]
