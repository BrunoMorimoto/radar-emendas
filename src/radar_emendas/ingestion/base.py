"""Base ingestion contracts, HTTP streaming helpers, and SHA-256 audit logging."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = "radar-emendas/0.1 (+https://github.com/BrunoMorimoto/radar-emendas)"


class IngestionArtifact(BaseModel):
    """Immutable audit record for a raw downloaded public dataset."""

    source_name: str
    source_url: str
    local_path: Path
    fiscal_year: int | None = None
    sha256: str
    size_bytes: int = Field(ge=0)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file for raw-layer auditability."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_http_client(
    *,
    timeout_seconds: float = 60.0,
    headers: Mapping[str, str] | None = None,
) -> httpx.Client:
    """Create a configured synchronous HTTPX client with sensible defaults."""
    merged_headers: dict[str, str] = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "application/json",
    }
    if headers:
        merged_headers.update(headers)
    return httpx.Client(
        timeout=httpx.Timeout(timeout_seconds, connect=20.0),
        follow_redirects=True,
        headers=merged_headers,
    )


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    max_attempts: int = 3,
    backoff_seconds: float = 1.5,
) -> httpx.Response:
    """Execute an HTTP request with exponential backoff for transient errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.request(method, url, params=params, headers=headers)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                sleep_for = backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient HTTP %s for %s (attempt %d/%d); retrying in %.1fs",
                    response.status_code,
                    url,
                    attempt,
                    max_attempts,
                    sleep_for,
                )
                time.sleep(sleep_for)
                continue
            response.raise_for_status()
            return response
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise
            sleep_for = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Network error for %s (attempt %d/%d): %s; retrying in %.1fs",
                url,
                attempt,
                max_attempts,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed request to {url}")


def build_artifact_from_file(
    *,
    file_path: Path,
    source_name: str,
    source_url: str,
    fiscal_year: int | None = None,
) -> IngestionArtifact:
    """Create an `IngestionArtifact` from an existing immutable local raw file."""
    return IngestionArtifact(
        source_name=source_name,
        source_url=source_url,
        local_path=file_path,
        fiscal_year=fiscal_year,
        sha256=compute_sha256(file_path),
        size_bytes=file_path.stat().st_size,
    )


def download_file_streaming(
    client: httpx.Client,
    *,
    url: str,
    dest_path: Path,
    source_name: str,
    fiscal_year: int | None = None,
    params: Mapping[str, Any] | None = None,
    force: bool = False,
    max_attempts: int = 3,
) -> IngestionArtifact:
    """Download a binary or text file via atomic streaming write (`.part` -> final)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        logger.info("Skipping existing raw artifact: %s", dest_path)
        return build_artifact_from_file(
            file_path=dest_path,
            source_name=source_name,
            source_url=url,
            fiscal_year=fiscal_year,
        )

    part_path = dest_path.with_suffix(f"{dest_path.suffix}.part")
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with client.stream("GET", url, params=params) as response:
                response.raise_for_status()
                digest = hashlib.sha256()
                total_bytes = 0
                with part_path.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        handle.write(chunk)
                        digest.update(chunk)
                        total_bytes += len(chunk)
            part_path.replace(dest_path)
            logger.info("Downloaded %s (%d bytes)", dest_path.name, total_bytes)
            return IngestionArtifact(
                source_name=source_name,
                source_url=url,
                local_path=dest_path,
                fiscal_year=fiscal_year,
                sha256=digest.hexdigest(),
                size_bytes=total_bytes,
            )
        except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            if attempt == max_attempts:
                raise
            sleep_for = 1.5 * (2 ** (attempt - 1))
            logger.warning(
                "Download error for %s (attempt %d/%d): %s; retrying in %.1fs",
                url,
                attempt,
                max_attempts,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Unable to download {url}")


def write_jsonl_artifact(
    records: Iterable[Mapping[str, Any]],
    *,
    dest_path: Path,
    source_name: str,
    source_url: str,
    fiscal_year: int | None = None,
) -> IngestionArtifact:
    """Persist structured JSON records as immutable NDJSON/JSONL with SHA-256."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(f"{dest_path.suffix}.part")
    digest = hashlib.sha256()
    total_bytes = 0
    row_count = 0
    with part_path.open("wb") as handle:
        for record in records:
            line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
            handle.write(line)
            digest.update(line)
            total_bytes += len(line)
            row_count += 1
    part_path.replace(dest_path)
    logger.info("Wrote %d records to %s (%d bytes)", row_count, dest_path.name, total_bytes)
    return IngestionArtifact(
        source_name=source_name,
        source_url=source_url,
        local_path=dest_path,
        fiscal_year=fiscal_year,
        sha256=digest.hexdigest(),
        size_bytes=total_bytes,
    )


def record_ingestion_artifacts(
    db_manager: DuckDBManager,
    artifacts: Iterable[IngestionArtifact],
) -> int:
    """Insert raw-artifact audit metadata into `raw.ingestion_audit` using parameterized SQL."""
    artifact_list = list(artifacts)
    if not artifact_list:
        return 0
    db_manager.initialize()
    insert_sql = """
        INSERT INTO raw.ingestion_audit (
            source_name,
            source_url,
            local_path,
            fiscal_year,
            sha256,
            size_bytes,
            fetched_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """
    with db_manager.connect() as conn:
        for item in artifact_list:
            conn.execute(
                insert_sql,
                [
                    item.source_name,
                    item.source_url,
                    str(item.local_path),
                    item.fiscal_year,
                    item.sha256,
                    item.size_bytes,
                    item.fetched_at,
                ],
            )
    return len(artifact_list)


class BaseConnector(ABC):
    """Abstract connector for official Brazilian open-data sources."""

    source_name: str

    @abstractmethod
    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download raw source files into `output_dir` and return audit artifacts."""
