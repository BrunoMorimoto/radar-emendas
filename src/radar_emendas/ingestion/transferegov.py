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
                        self._paginate(client, BENEFICIARIOS_ENDPOINT, extra_params={}),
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
                        self._paginate(
                            client,
                            PLANOS_ACAO_ENDPOINT,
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

    def _paginate(
        self,
        client: httpx.Client,
        endpoint: str,
        *,
        extra_params: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        page = 1
        while True:
            params = {
                **extra_params,
                "pagina": page,
                "tamanho_da_pagina": self.page_size,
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
            if len(rows) < self.page_size:
                break
            if self.max_pages is not None and page >= self.max_pages:
                logger.info("Reached configured max_pages=%d for %s", self.max_pages, endpoint)
                break
            page += 1
