"""Receita Federal (RFB) CNPJ/QSA/CNAE enrichment connector via BrasilAPI."""

from __future__ import annotations

import json
import logging
import time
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

BRASILAPI_CNPJ_URL_TEMPLATE = "https://brasilapi.com.br/api/cnpj/v1/{cnpj}"


class RFBCNPJConnector(BaseConnector):
    """Enriches target CNPJs with RFB registration, QSA partners, and all CNAEs."""

    source_name = "rfb"

    def __init__(
        self,
        *,
        cnpjs: tuple[str, ...] = (),
        delay_seconds: float = 0.35,
        timeout_seconds: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        normalized = [c for c in (normalize_cnpj(item) for item in cnpjs) if c is not None]
        self.cnpjs = tuple(dict.fromkeys(normalized))
        self.delay_seconds = max(delay_seconds, 0.0)
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Fetch RFB CNPJ metadata idempotently and append new CNPJs to JSONL."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / "cnpj_enriched.jsonl"
        source_url = BRASILAPI_CNPJ_URL_TEMPLATE.format(cnpj="batch")

        existing_records: dict[str, dict[str, Any]] = {}
        if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
            with dest_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rec = json.loads(stripped)
                    cnpj_val = normalize_cnpj(rec.get("cnpj"))
                    if cnpj_val:
                        existing_records[cnpj_val] = rec

        missing = [cnpj for cnpj in self.cnpjs if cnpj not in existing_records]
        if not missing:
            if dest_path.exists() and dest_path.stat().st_size > 0:
                logger.info("All %d RFB CNPJs already cached in %s.", len(self.cnpjs), dest_path)
                return [
                    build_artifact_from_file(
                        file_path=dest_path,
                        source_name="rfb_cnpj_qsa",
                        source_url=source_url,
                        fiscal_year=fiscal_year,
                    )
                ]
            return []

        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            for idx, cnpj in enumerate(missing):
                url = BRASILAPI_CNPJ_URL_TEMPLATE.format(cnpj=cnpj)
                try:
                    response = request_with_retry(client, "GET", url)
                    payload = response.json()
                    if isinstance(payload, dict):
                        payload.setdefault("cnpj", cnpj)
                        existing_records[cnpj] = payload
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 404:
                        logger.warning("CNPJ %s not found in BrasilAPI (404); skipping.", cnpj)
                    else:
                        raise
                if self.delay_seconds > 0 and idx < len(missing) - 1:
                    time.sleep(self.delay_seconds)
        finally:
            if own_client:
                client.close()

        ordered = [existing_records[key] for key in sorted(existing_records)]
        return [
            write_jsonl_artifact(
                ordered,
                dest_path=dest_path,
                source_name="rfb_cnpj_qsa",
                source_url=source_url,
                fiscal_year=fiscal_year,
            )
        ]
