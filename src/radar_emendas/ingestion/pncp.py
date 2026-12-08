"""Portal Nacional de Contratacoes Publicas (PNCP) contracts connector."""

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
from radar_emendas.processing.normalization import normalize_cnpj

logger = logging.getLogger(__name__)

PNCP_CONTRATOS_ENDPOINT = "https://pncp.gov.br/api/consulta/v1/contratos"
PNCP_ATUALIZACAO_ENDPOINT = "https://pncp.gov.br/api/consulta/v1/contratos/atualizacao"
_VALID_PNCP_MODES = frozenset({"org", "atualizacao"})


class PNCPConnector(BaseConnector):
    """Fetches public contracts from PNCP by target CNPJ or update window snapshot."""

    source_name = "pncp"

    def __init__(
        self,
        *,
        org_cnpjs: tuple[str, ...] = (),
        mode: str = "org",
        start_date: str = "20240101",
        end_date: str = "20241231",
        page_size: int = 50,
        max_pages_per_org: int = 5,
        timeout_seconds: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        if mode not in _VALID_PNCP_MODES:
            raise ValueError(f"Unsupported PNCP mode {mode!r}; expected 'org' or 'atualizacao'.")
        normalized = [c for c in (normalize_cnpj(item) for item in org_cnpjs) if c is not None]
        self.org_cnpjs = tuple(dict.fromkeys(normalized))
        self.mode = mode
        self.start_date = start_date
        self.end_date = end_date
        self.page_size = min(max(page_size, 10), 50)
        self.max_pages_per_org = max(max_pages_per_org, 1)
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download PNCP contracts for the configured mode (`org` or `atualizacao`)."""
        if self.mode == "org" and not self.org_cnpjs:
            logger.warning("PNCPConnector called with empty org_cnpjs; returning no artifacts.")
            return []

        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        inferred_year = (
            fiscal_year
            if fiscal_year is not None
            else (int(self.start_date[:4]) if self.start_date[:4].isdigit() else None)
        )

        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            if self.mode == "atualizacao":
                dest_path = (
                    target_dir / f"contratos_atualizacao_{self.start_date}_{self.end_date}.jsonl"
                )
                source_url = (
                    f"{PNCP_ATUALIZACAO_ENDPOINT}"
                    f"?dataInicial={self.start_date}&dataFinal={self.end_date}"
                )
                base_params = {"dataInicial": self.start_date, "dataFinal": self.end_date}
                return [
                    self._fetch_or_write(
                        client,
                        PNCP_ATUALIZACAO_ENDPOINT,
                        base_params,
                        dest_path=dest_path,
                        source_url=source_url,
                        fiscal_year=inferred_year,
                        force=force,
                    )
                ]

            artifacts: list[IngestionArtifact] = []
            for cnpj in self.org_cnpjs:
                dest_path = target_dir / f"contratos_{cnpj}_{self.start_date}_{self.end_date}.jsonl"
                source_url = (
                    f"{PNCP_CONTRATOS_ENDPOINT}?cnpjOrgao={cnpj}"
                    f"&dataInicial={self.start_date}&dataFinal={self.end_date}"
                )
                base_params = {
                    "cnpjOrgao": cnpj,
                    "dataInicial": self.start_date,
                    "dataFinal": self.end_date,
                }
                artifacts.append(
                    self._fetch_or_write(
                        client,
                        PNCP_CONTRATOS_ENDPOINT,
                        base_params,
                        dest_path=dest_path,
                        source_url=source_url,
                        fiscal_year=inferred_year,
                        force=force,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()

    def _fetch_or_write(
        self,
        client: httpx.Client,
        endpoint: str,
        base_params: dict[str, Any],
        *,
        dest_path: Path,
        source_url: str,
        fiscal_year: int | None,
        force: bool,
    ) -> IngestionArtifact:
        if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
            logger.info("Skipping existing raw artifact: %s", dest_path)
            return build_artifact_from_file(
                file_path=dest_path,
                source_name="pncp_contratos",
                source_url=source_url,
                fiscal_year=fiscal_year,
            )
        return write_jsonl_artifact(
            self._paginate_endpoint(client, endpoint, base_params),
            dest_path=dest_path,
            source_name="pncp_contratos",
            source_url=source_url,
            fiscal_year=fiscal_year,
        )

    def _paginate_org(self, client: httpx.Client, cnpj: str) -> Iterator[dict[str, Any]]:
        yield from self._paginate_endpoint(
            client,
            PNCP_CONTRATOS_ENDPOINT,
            {
                "cnpjOrgao": cnpj,
                "dataInicial": self.start_date,
                "dataFinal": self.end_date,
            },
        )

    def _paginate_endpoint(
        self,
        client: httpx.Client,
        endpoint: str,
        base_params: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        for page in range(1, self.max_pages_per_org + 1):
            params = {
                **base_params,
                "pagina": page,
                "tamanhoPagina": self.page_size,
            }
            response = request_with_retry(client, "GET", endpoint, params=params)
            if response.status_code == 204 or not response.content:
                break
            payload = response.json()
            rows = payload.get("data", []) if isinstance(payload, dict) else payload
            if not rows:
                break
            yield from rows
            total_pages = payload.get("totalPaginas") if isinstance(payload, dict) else None
            if total_pages is not None and page >= int(total_pages):
                break
            if len(rows) < self.page_size:
                break
