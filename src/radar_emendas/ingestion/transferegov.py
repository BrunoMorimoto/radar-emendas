"""Transferegov.br Special Transfers (Emendas Pix) open-data API connector."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    build_artifact_from_file,
    create_http_client,
    request_with_retry,
    write_jsonl_artifact,
)

logger = logging.getLogger(__name__)

TRANSFEREGOV_BASE_URL = "https://api-publica.transferegov.gestao.gov.br/especiais"
PLANOS_ACAO_ENDPOINT = f"{TRANSFEREGOV_BASE_URL}/planos-acao-especiais"
BENEFICIARIOS_ENDPOINT = f"{TRANSFEREGOV_BASE_URL}/beneficiarios-especiais"
PLANOS_TRABALHO_ENDPOINT = f"{TRANSFEREGOV_BASE_URL}/planos-trabalho-especiais"
EXECUTORES_ENDPOINT = f"{TRANSFEREGOV_BASE_URL}/executores-especiais"


def _paginate_transferegov(
    client: httpx.Client,
    endpoint: str,
    *,
    page_size: int,
    max_pages: int | None,
    extra_params: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    page = 1
    base_params = extra_params or {}
    while True:
        params = {
            **base_params,
            "pagina": page,
            "tamanho_da_pagina": page_size,
        }
        response = request_with_retry(client, "GET", endpoint, params=params)
        payload = response.json()
        rows = payload.get("data", []) if isinstance(payload, dict) else payload
        if not rows:
            break
        yield from rows
        total_pages = payload.get("total_pages") if isinstance(payload, dict) else None
        if total_pages is not None and page >= int(total_pages):
            break
        if len(rows) < page_size:
            break
        if max_pages is not None and page >= max_pages:
            logger.info("Reached configured max_pages=%d for %s", max_pages, endpoint)
            break
        page += 1


class TransferegovConnector(BaseConnector):
    """Paginated connector for Transferegov Special Transfers (Emendas Pix)."""

    source_name = "transferegov"

    def __init__(
        self,
        *,
        fiscal_years: tuple[int, ...] = (2023, 2024, 2025),
        page_size: int = 200,
        timeout_seconds: float = 60.0,
        max_pages: int | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.fiscal_years = fiscal_years
        self.page_size = min(max(page_size, 1), 200)
        self.timeout_seconds = timeout_seconds
        self.max_pages = max_pages
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download Special Transfers beneficiaries and action plans per fiscal year."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        years = (fiscal_year,) if fiscal_year is not None else tuple(sorted(set(self.fiscal_years)))

        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            artifacts: list[IngestionArtifact] = []

            benef_path = target_dir / "beneficiarios_especiais.jsonl"
            if benef_path.exists() and benef_path.stat().st_size > 0 and not force:
                logger.info("Skipping existing raw artifact: %s", benef_path)
                artifacts.append(
                    build_artifact_from_file(
                        file_path=benef_path,
                        source_name="transferegov_beneficiarios",
                        source_url=BENEFICIARIOS_ENDPOINT,
                    )
                )
            else:
                artifacts.append(
                    write_jsonl_artifact(
                        _paginate_transferegov(
                            client,
                            BENEFICIARIOS_ENDPOINT,
                            page_size=self.page_size,
                            max_pages=self.max_pages,
                        ),
                        dest_path=benef_path,
                        source_name="transferegov_beneficiarios",
                        source_url=BENEFICIARIOS_ENDPOINT,
                    )
                )

            for year in years:
                year_path = target_dir / f"planos_acao_especiais_{year}.jsonl"
                if year_path.exists() and year_path.stat().st_size > 0 and not force:
                    logger.info("Skipping existing raw artifact: %s", year_path)
                    artifacts.append(
                        build_artifact_from_file(
                            file_path=year_path,
                            source_name="transferegov_planos_acao",
                            source_url=f"{PLANOS_ACAO_ENDPOINT}?ano_plano_acao={year}",
                            fiscal_year=year,
                        )
                    )
                    continue
                artifacts.append(
                    write_jsonl_artifact(
                        _paginate_transferegov(
                            client,
                            PLANOS_ACAO_ENDPOINT,
                            page_size=self.page_size,
                            max_pages=self.max_pages,
                            extra_params={"ano_plano_acao": year},
                        ),
                        dest_path=year_path,
                        source_name="transferegov_planos_acao",
                        source_url=f"{PLANOS_ACAO_ENDPOINT}?ano_plano_acao={year}",
                        fiscal_year=year,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()


class TransferegovWorkplansConnector(BaseConnector):
    """Paginated connector for Transferegov workplans and executors (Wave 2)."""

    source_name = "transferegov_workplans"

    def __init__(
        self,
        *,
        page_size: int = 200,
        timeout_seconds: float = 60.0,
        max_pages: int | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.page_size = min(max(page_size, 1), 200)
        self.timeout_seconds = timeout_seconds
        self.max_pages = max_pages
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download `/planos-trabalho-especiais` and `/executores-especiais` snapshots."""
        target_dir = output_dir / "transferegov"
        target_dir.mkdir(parents=True, exist_ok=True)
        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            specs = (
                (
                    "transferegov_planos_trabalho",
                    PLANOS_TRABALHO_ENDPOINT,
                    target_dir / "planos_trabalho_especiais.jsonl",
                ),
                (
                    "transferegov_executores",
                    EXECUTORES_ENDPOINT,
                    target_dir / "executores_especiais.jsonl",
                ),
            )
            artifacts: list[IngestionArtifact] = []
            for artifact_source, endpoint, dest_path in specs:
                if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
                    logger.info("Skipping existing raw artifact: %s", dest_path)
                    artifacts.append(
                        build_artifact_from_file(
                            file_path=dest_path,
                            source_name=artifact_source,
                            source_url=endpoint,
                            fiscal_year=fiscal_year,
                        )
                    )
                    continue
                artifacts.append(
                    write_jsonl_artifact(
                        _paginate_transferegov(
                            client,
                            endpoint,
                            page_size=self.page_size,
                            max_pages=self.max_pages,
                        ),
                        dest_path=dest_path,
                        source_name=artifact_source,
                        source_url=endpoint,
                        fiscal_year=fiscal_year,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()
