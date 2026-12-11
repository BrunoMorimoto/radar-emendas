"""OpenSanctions official Brazilian sanctions connector (CGU CEIS, TCU Debarred, MTE Lista Suja)."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    create_http_client,
    download_file_streaming,
)

logger = logging.getLogger(__name__)

SANCTIONS_DATASETS: dict[str, tuple[str, str, str]] = {
    "br_ceis": (
        "opensanctions_br_ceis",
        "https://data.opensanctions.org/datasets/latest/br_ceis/targets.nested.json",
        "br_ceis_targets.nested.jsonl",
    ),
    "br_tcu_debarred": (
        "opensanctions_br_tcu_debarred",
        "https://data.opensanctions.org/datasets/latest/br_tcu_debarred/targets.nested.json",
        "br_tcu_debarred_targets.nested.jsonl",
    ),
    "br_slavery": (
        "opensanctions_br_slavery",
        "https://data.opensanctions.org/datasets/latest/br_slavery/targets.nested.json",
        "br_slavery_targets.nested.jsonl",
    ),
}


class SanctionsConnector(BaseConnector):
    """Download public FollowTheMoney JSONL mirrors of Brazilian federal sanction registries."""

    source_name = "sanctions"

    def __init__(
        self,
        *,
        datasets: tuple[str, ...] = ("br_ceis", "br_tcu_debarred", "br_slavery"),
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        invalid = [d for d in datasets if d not in SANCTIONS_DATASETS]
        if invalid:
            raise ValueError(f"Unsupported sanctions dataset(s): {invalid!r}")
        self.datasets = datasets
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Stream OpenSanctions BR sanctions JSONL snapshots to `data/raw/sanctions/`."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        own_client = self._client is None
        client = self._client or create_http_client(
            timeout_seconds=self.timeout_seconds,
            headers={"Accept": "application/json, text/plain, */*"},
        )
        artifacts: list[IngestionArtifact] = []
        try:
            for key in self.datasets:
                src_name, url, filename = SANCTIONS_DATASETS[key]
                artifacts.append(
                    download_file_streaming(
                        client,
                        url=url,
                        dest_path=target_dir / filename,
                        source_name=src_name,
                        fiscal_year=fiscal_year,
                        force=force,
                    )
                )
        finally:
            if own_client:
                client.close()
        return artifacts
