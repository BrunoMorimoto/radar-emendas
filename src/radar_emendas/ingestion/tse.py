"""TSE open-data connector for municipal candidate vote totals."""

from __future__ import annotations

from pathlib import Path

import httpx

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    create_http_client,
    download_file_streaming,
)

TSE_VOTACAO_MUNZONA_URL_TEMPLATE = (
    "https://cdn.tse.jus.br/estatistica/sead/odsele/votacao_candidato_munzona/"
    "votacao_candidato_munzona_{year}.zip"
)


class TSEConnector(BaseConnector):
    """Downloads TSE candidate vote totals by municipality and electoral zone."""

    source_name = "tse"

    def __init__(
        self,
        *,
        election_years: tuple[int, ...] = (2022,),
        timeout_seconds: float = 300.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.election_years = election_years
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download TSE `votacao_candidato_munzona_{year}.zip` archives."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        years = (
            (fiscal_year,)
            if fiscal_year is not None
            else tuple(sorted(set(self.election_years)))
        )

        own_client = self._client is None
        client = self._client or create_http_client(
            timeout_seconds=self.timeout_seconds,
            headers={"Accept": "*/*"},
        )
        try:
            artifacts: list[IngestionArtifact] = []
            for year in years:
                url = TSE_VOTACAO_MUNZONA_URL_TEMPLATE.format(year=year)
                artifacts.append(
                    download_file_streaming(
                        client,
                        url=url,
                        dest_path=target_dir / f"votacao_candidato_munzona_{year}.zip",
                        source_name="tse_votacao_munzona",
                        fiscal_year=year,
                        force=force,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()
