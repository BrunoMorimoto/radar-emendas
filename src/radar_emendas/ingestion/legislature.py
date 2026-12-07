"""Camara dos Deputados and Senado Federal open-data connectors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx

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

CAMARA_DEPUTADOS_URL = "https://dadosabertos.camara.leg.br/api/v2/deputados"
SENADO_LEGISLATURA_URL_TEMPLATE = (
    "https://legis.senado.leg.br/dadosabertos/senador/lista/legislatura/{start}/{end}"
)


class LegislatureConnector(BaseConnector):
    """Fetches federal deputies (Camara) and senators (Senado) for target legislatures."""

    source_name = "legislature"

    def __init__(
        self,
        *,
        legislatures: tuple[int, ...] = (56, 57),
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.legislatures = legislatures
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Fetch paginated deputies list and Senate legislature registry."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            artifacts: list[IngestionArtifact] = []
            camara_path = target_dir / "camara_deputados.jsonl"
            if camara_path.exists() and camara_path.stat().st_size > 0 and not force:
                logger.info("Skipping existing raw artifact: %s", camara_path)
                artifacts.append(
                    build_artifact_from_file(
                        file_path=camara_path,
                        source_name="camara_deputados",
                        source_url=CAMARA_DEPUTADOS_URL,
                        fiscal_year=fiscal_year,
                    )
                )
            else:
                deputies = self._fetch_camara_deputies(client)
                artifacts.append(
                    write_jsonl_artifact(
                        deputies,
                        dest_path=camara_path,
                        source_name="camara_deputados",
                        source_url=CAMARA_DEPUTADOS_URL,
                        fiscal_year=fiscal_year,
                    )
                )

            leg_start = min(self.legislatures)
            leg_end = max(self.legislatures)
            senado_url = SENADO_LEGISLATURA_URL_TEMPLATE.format(start=leg_start, end=leg_end)
            artifacts.append(
                download_file_streaming(
                    client,
                    url=senado_url,
                    dest_path=target_dir / f"senado_legislaturas_{leg_start}_{leg_end}.json",
                    source_name="senado_parlamentares",
                    fiscal_year=fiscal_year,
                    force=force,
                )
            )
            return artifacts
        finally:
            if own_client:
                client.close()

    def _fetch_camara_deputies(self, client: httpx.Client) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for legislature_id in sorted(set(self.legislatures)):
            page = 1
            while True:
                response = request_with_retry(
                    client,
                    "GET",
                    CAMARA_DEPUTADOS_URL,
                    params={"idLegislatura": legislature_id, "itens": 100, "pagina": page},
                )
                payload = response.json()
                batch = payload.get("dados", [])
                if not batch:
                    break
                records.extend(batch)
                links = payload.get("links", [])
                has_next = any(link.get("rel") == "next" for link in links)
                if not has_next:
                    break
                page += 1
        return records
