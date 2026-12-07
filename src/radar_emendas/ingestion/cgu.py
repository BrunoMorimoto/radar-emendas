"""Portal da Transparencia (CGU) parliamentary amendments connector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    build_artifact_from_file,
    create_http_client,
    download_file_streaming,
    request_with_retry,
    write_jsonl_artifact,
)

logger = logging.getLogger(__name__)

CGU_BULK_EMENDAS_URL = (
    "https://portaldatransparencia.gov.br/download-de-dados/emendas-parlamentares/UNICO"
)
CGU_API_EMENDAS_URL = "https://api.portaldatransparencia.gov.br/api-de-dados/emendas"


class CGUConnector(BaseConnector):
    """Downloads consolidated parliamentary amendments from Portal da Transparencia (CGU).

    Defaults to the official bulk ZIP snapshot (no API key required). Optionally supports
    the authenticated REST API when `api_key` is provided and `mode='api'`.
    """

    source_name = "cgu"

    def __init__(
        self,
        *,
        mode: str = "bulk",
        api_key: SecretStr | None = None,
        fiscal_years: tuple[int, ...] = (2023, 2024, 2025),
        timeout_seconds: float = 120.0,
        max_api_pages: int | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if mode not in {"bulk", "api"}:
            raise ValueError(f"Unsupported CGU ingestion mode: {mode!r}")
        if mode == "api" and api_key is None:
            raise ValueError("CGU_API_KEY is required when using mode='api'.")
        self.mode = mode
        self.api_key = api_key
        self.fiscal_years = fiscal_years
        self.timeout_seconds = timeout_seconds
        self.max_api_pages = max_api_pages
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download CGU parliamentary amendments bulk ZIP or paginated REST records."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        own_client = self._client is None

        if self.mode == "bulk":
            client = self._client or create_http_client(
                timeout_seconds=self.timeout_seconds,
                headers={"Accept": "*/*"},
            )
            try:
                return [
                    download_file_streaming(
                        client,
                        url=CGU_BULK_EMENDAS_URL,
                        dest_path=target_dir / "emendas_parlamentares_unico.zip",
                        source_name="cgu_emendas_bulk",
                        fiscal_year=fiscal_year,
                        force=force,
                    )
                ]
            finally:
                if own_client:
                    client.close()

        assert self.api_key is not None
        client = self._client or create_http_client(
            timeout_seconds=self.timeout_seconds,
            headers={"chave-api-dados": self.api_key.get_secret_value()},
        )
        years = (fiscal_year,) if fiscal_year is not None else tuple(sorted(set(self.fiscal_years)))
        try:
            artifacts: list[IngestionArtifact] = []
            for year in years:
                dest_path = target_dir / f"cgu_emendas_api_{year}.jsonl"
                if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
                    logger.info("Skipping existing raw artifact: %s", dest_path)
                    artifacts.append(
                        build_artifact_from_file(
                            file_path=dest_path,
                            source_name="cgu_emendas_api",
                            source_url=f"{CGU_API_EMENDAS_URL}?ano={year}",
                            fiscal_year=year,
                        )
                    )
                    continue
                rows = self._fetch_api_year(client, year)
                artifacts.append(
                    write_jsonl_artifact(
                        rows,
                        dest_path=dest_path,
                        source_name="cgu_emendas_api",
                        source_url=f"{CGU_API_EMENDAS_URL}?ano={year}",
                        fiscal_year=year,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()

    def _fetch_api_year(self, client: httpx.Client, year: int) -> list[dict[str, Any]]:
        assert self.api_key is not None
        auth_headers = {"chave-api-dados": self.api_key.get_secret_value()}
        rows: list[dict[str, Any]] = []
        page = 1
        while True:
            response = request_with_retry(
                client,
                "GET",
                CGU_API_EMENDAS_URL,
                params={"ano": year, "pagina": page},
                headers=auth_headers,
            )
            batch = response.json()
            if not batch:
                break
            rows.extend(batch)
            if self.max_api_pages is not None and page >= self.max_api_pages:
                break
            page += 1
        return rows
