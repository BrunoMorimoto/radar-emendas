"""Offline unit tests for Wave 1 public-data connectors and SHA-256 audit logging."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from radar_emendas.ingestion import (
    CGUConnector,
    IBGEConnector,
    LegislatureConnector,
    TransferegovConnector,
    TSEConnector,
    record_ingestion_artifacts,
)
from radar_emendas.processing.database import DuckDBManager


def _make_zip_bytes(entries: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content.encode("latin-1"))
    return buf.getvalue()


def test_ibge_connector_fetches_and_skips_existing(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "localidades/municipios" in str(request.url):
            return httpx.Response(200, json=[{"id": 3550308, "nome": "São Paulo"}])
        return httpx.Response(200, json=[{"id": "93", "resultados": []}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = IBGEConnector(estimate_years=(2024,), client=client)

    artifacts_first = connector.fetch(tmp_path)
    assert len(artifacts_first) == 3
    assert len(calls) == 3
    assert all(len(a.sha256) == 64 and a.size_bytes > 0 for a in artifacts_first)

    # Idempotency: second call without force skips HTTP downloads
    artifacts_second = connector.fetch(tmp_path, force=False)
    assert len(artifacts_second) == 3
    assert len(calls) == 3


def test_legislature_connector_paginates_camara_and_fetches_senado(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "camara.leg.br" in url:
            page = int(request.url.params.get("pagina", "1"))
            if page == 1:
                return httpx.Response(
                    200,
                    json={
                        "dados": [{"id": 1, "nome": "Deputado A", "idLegislatura": 57}],
                        "links": [{"rel": "next", "href": "https://example/next"}],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "dados": [{"id": 2, "nome": "Deputado B", "idLegislatura": 57}],
                    "links": [],
                },
            )
        return httpx.Response(
            200,
            json={"ListaParlamentarLegislatura": {"Parlamentares": {"Parlamentar": []}}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = LegislatureConnector(legislatures=(57,), client=client)
    artifacts = connector.fetch(tmp_path)

    assert len(artifacts) == 2
    camara_lines = (tmp_path / "legislature" / "camara_deputados.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(camara_lines) == 2


def test_transferegov_connector_paginates_beneficiaries_and_plans(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        page = int(request.url.params.get("pagina", "1"))
        if "beneficiarios-especiais" in url:
            return httpx.Response(
                200,
                json={
                    "data": [{"id_beneficiario": 10, "nome_beneficiario": "MUNICIPIO DE TESTE"}],
                    "total_pages": 1,
                },
            )
        if page == 1:
            return httpx.Response(
                200,
                json={"data": [{"id_plano_acao": 100, "ano_plano_acao": 2024}], "total_pages": 2},
            )
        return httpx.Response(
            200,
            json={"data": [{"id_plano_acao": 101, "ano_plano_acao": 2024}], "total_pages": 2},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    connector = TransferegovConnector(fiscal_years=(2024,), page_size=1, client=client)
    artifacts = connector.fetch(tmp_path)

    assert len(artifacts) == 2
    plans_path = tmp_path / "transferegov" / "planos_acao_especiais_2024.jsonl"
    records = [json.loads(line) for line in plans_path.read_text(encoding="utf-8").splitlines()]
    assert [r["id_plano_acao"] for r in records] == [100, 101]


def test_cgu_and_tse_connectors_and_audit_persistence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CGU_API_KEY"):
        CGUConnector(mode="api", api_key=None)

    zip_bytes = _make_zip_bytes({"sample.csv": "A;B\n1;2\n"})

    def handler(request: httpx.Request) -> httpx.Response:
        if "api-de-dados/emendas" in str(request.url):
            assert request.headers.get("chave-api-dados") == "secret-token"
            page = int(request.url.params.get("pagina", "1"))
            return httpx.Response(200, json=[{"id": 1}] if page == 1 else [])
        return httpx.Response(200, content=zip_bytes)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cgu_bulk = CGUConnector(mode="bulk", client=client).fetch(tmp_path)
    cgu_api = CGUConnector(
        mode="api",
        api_key=SecretStr("secret-token"),
        fiscal_years=(2024,),
        client=client,
    ).fetch(tmp_path)
    tse_artifacts = TSEConnector(election_years=(2022,), client=client).fetch(tmp_path)

    all_artifacts = [*cgu_bulk, *cgu_api, *tse_artifacts]
    assert len(all_artifacts) == 3

    db_manager = DuckDBManager(tmp_path / "marts" / "test.duckdb")
    inserted = record_ingestion_artifacts(db_manager, all_artifacts)
    assert inserted == 3

    rows = db_manager.query_fetchall("SELECT COUNT(*) FROM raw.ingestion_audit")
    assert rows == [(3,)]
