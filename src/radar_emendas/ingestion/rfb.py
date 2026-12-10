"""Receita Federal (RFB) CNPJ/QSA/CNAE enrichment connector via BrasilAPI & MinhaReceita."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    build_artifact_from_file,
    create_http_client,
    write_jsonl_artifact,
)
from radar_emendas.processing.normalization import normalize_cnpj

logger = logging.getLogger(__name__)

BRASILAPI_CNPJ_URL_TEMPLATE = "https://brasilapi.com.br/api/cnpj/v1/{cnpj}"
MINHARECEITA_CNPJ_URL_TEMPLATE = "https://minhareceita.org/{cnpj}"


def _write_jsonl_checkpoint(dest_path: Path, records: dict[str, dict[str, Any]]) -> None:
    """Atomically persist incremental RFB enrichment progress to JSONL."""
    tmp_path = dest_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for key in sorted(records):
            handle.write(json.dumps(records[key], ensure_ascii=False) + "\n")
    tmp_path.replace(dest_path)


class RFBCNPJConnector(BaseConnector):
    """Enriches target CNPJs with RFB registration, QSA partners, and all CNAEs."""

    source_name = "rfb"

    def __init__(
        self,
        *,
        cnpjs: tuple[str, ...] = (),
        delay_seconds: float = 0.45,
        timeout_seconds: float = 20.0,
        checkpoint_every: int = 25,
        max_workers: int = 1,
        use_fallback: bool | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        normalized = [c for c in (normalize_cnpj(item) for item in cnpjs) if c is not None]
        self.cnpjs = tuple(dict.fromkeys(normalized))
        self.delay_seconds = max(delay_seconds, 0.0)
        self.timeout_seconds = timeout_seconds
        self.checkpoint_every = max(1, checkpoint_every)
        self.max_workers = 1 if client is not None else max(1, max_workers)
        self.use_fallback = (client is None) if use_fallback is None else bool(use_fallback)
        self._client = client

    def _provider_urls(self, cnpj: str, provider_index: int) -> tuple[str, ...]:
        brasilapi = BRASILAPI_CNPJ_URL_TEMPLATE.format(cnpj=cnpj)
        if not self.use_fallback:
            return (brasilapi,)
        minhareceita = MINHARECEITA_CNPJ_URL_TEMPLATE.format(cnpj=cnpj)
        if provider_index % 2 == 0:
            return (brasilapi, minhareceita)
        return (minhareceita, brasilapi)

    def _fetch_single_cnpj(
        self,
        client: httpx.Client,
        cnpj: str,
        provider_index: int,
    ) -> dict[str, Any] | None:
        """Fetch one CNPJ with polite backoff and multi-provider fallback."""
        for url in self._provider_urls(cnpj, provider_index):
            for attempt in range(1, 4):
                try:
                    response = client.get(url)
                    if response.status_code == 200:
                        payload = response.json()
                        if isinstance(payload, dict):
                            payload["cnpj"] = cnpj
                            return payload
                        break
                    if response.status_code in {400, 404}:
                        break
                    if response.status_code in {429, 500, 502, 503, 504}:
                        if attempt < 3:
                            wait_s = (8.0 * attempt) if self._client is None else (0.1 * attempt)
                            logger.info(
                                "RFB HTTP %s on %s; cooling down %.1fs (attempt %d/3).",
                                response.status_code,
                                cnpj,
                                wait_s,
                                attempt,
                            )
                            time.sleep(wait_s)
                            continue
                        break
                    response.raise_for_status()
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    if attempt < 3:
                        time.sleep(1.0 * attempt)
                        continue
                    logger.warning("RFB request failed for %s (%s): %s", cnpj, url, exc)
                    break
        logger.warning("CNPJ %s unavailable across RFB providers; skipping.", cnpj)
        return None

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Fetch RFB CNPJ metadata idempotently with incremental checkpointing."""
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

        logger.info(
            "Fetching %d missing RFB CNPJs (cached=%d, workers=%d, fallback=%s)...",
            len(missing),
            len(existing_records),
            self.max_workers,
            self.use_fallback,
        )

        if self._client is not None or self.max_workers == 1:
            own_client = self._client is None
            client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
            fetched_since_ckpt = 0
            try:
                for idx, cnpj in enumerate(missing):
                    payload = self._fetch_single_cnpj(client, cnpj, idx)
                    if payload is not None:
                        existing_records[cnpj] = payload
                        fetched_since_ckpt += 1
                        if fetched_since_ckpt >= self.checkpoint_every:
                            _write_jsonl_checkpoint(dest_path, existing_records)
                            fetched_since_ckpt = 0
                    if (idx + 1) % 100 == 0:
                        logger.info(
                            "RFB progress: %d/%d checked (%d enriched total).",
                            idx + 1,
                            len(missing),
                            len(existing_records),
                        )
                    if self.delay_seconds > 0 and idx < len(missing) - 1:
                        time.sleep(self.delay_seconds)
            finally:
                if own_client:
                    client.close()
        else:
            lock = threading.Lock()
            thread_local = threading.local()
            clients_to_close: list[httpx.Client] = []

            def _worker(task: tuple[int, str]) -> tuple[str, dict[str, Any] | None]:
                idx, cnpj = task
                worker_client = getattr(thread_local, "client", None)
                if worker_client is None:
                    worker_client = create_http_client(timeout_seconds=self.timeout_seconds)
                    thread_local.client = worker_client
                    with lock:
                        clients_to_close.append(worker_client)
                payload = self._fetch_single_cnpj(worker_client, cnpj, idx)
                if self.delay_seconds > 0:
                    time.sleep(self.delay_seconds)
                return cnpj, payload

            fetched_since_ckpt = 0
            completed = 0
            try:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futures = [
                        pool.submit(_worker, (idx, cnpj)) for idx, cnpj in enumerate(missing)
                    ]
                    for fut in as_completed(futures):
                        cnpj, payload = fut.result()
                        completed += 1
                        if payload is not None:
                            with lock:
                                existing_records[cnpj] = payload
                                fetched_since_ckpt += 1
                                if fetched_since_ckpt >= self.checkpoint_every:
                                    _write_jsonl_checkpoint(dest_path, existing_records)
                                    fetched_since_ckpt = 0
                        if completed % 100 == 0:
                            logger.info(
                                "RFB batch progress: %d/%d checked (%d enriched total).",
                                completed,
                                len(missing),
                                len(existing_records),
                            )
            finally:
                for wc in clients_to_close:
                    wc.close()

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
