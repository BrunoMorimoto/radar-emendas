"""TSE open-data connector for electoral campaign finance (donors and suppliers)."""

from __future__ import annotations

from pathlib import Path

import httpx

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    create_http_client,
    download_file_streaming,
)

TSE_CAMPAIGN_URL_TEMPLATE = (
    "https://cdn.tse.jus.br/estatistica/sead/odsele/prestacao_contas/"
    "prestacao_de_contas_eleitorais_candidatos_{year}.zip"
)


class TSECampaignConnector(BaseConnector):
    """Downloads TSE candidate campaign finance archives (revenues & expenses)."""

    source_name = "tse_campaign"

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
        """Download `prestacao_de_contas_eleitorais_candidatos_{year}.zip` archives."""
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
                url = TSE_CAMPAIGN_URL_TEMPLATE.format(year=year)
                artifacts.append(
                    download_file_streaming(
                        client,
                        url=url,
                        dest_path=target_dir / f"prestacao_contas_{year}.zip",
                        source_name="tse_prestacao_contas",
                        fiscal_year=year,
                        force=force,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()
