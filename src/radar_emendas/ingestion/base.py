"""Base ingestion contracts with audit metadata and checksum verification."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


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


class BaseConnector(ABC):
    """Abstract connector for official Brazilian open-data sources."""

    source_name: str

    @abstractmethod
    def fetch(self, output_dir: Path, fiscal_year: int | None = None) -> list[IngestionArtifact]:
        """Download raw source files into `output_dir` and return audit artifacts."""
