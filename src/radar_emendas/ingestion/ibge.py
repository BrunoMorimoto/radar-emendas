"""IBGE open-data connector for Brazilian municipalities and official populations."""

from __future__ import annotations

from pathlib import Path

import httpx

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    create_http_client,
    download_file_streaming,
)

IBGE_MUNICIPALITIES_URL = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
IBGE_CENSUS_2022_POP_URL = (
    "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93"
    "?localidades=N6[all]"
)
IBGE_POP_ESTIMATES_URL_TEMPLATE = (
    "https://servicodados.ibge.gov.br/api/v3/agregados/6579/periodos/{periods}/variaveis/9324"
    "?localidades=N6[all]"
)


class IBGEConnector(BaseConnector):
    """Downloads municipality registry and Census/estimated population series from IBGE."""

    source_name = "ibge"

    def __init__(
        self,
        *,
        timeout_seconds: float = 60.0,
        estimate_years: tuple[int, ...] = (2021, 2024, 2025),
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.estimate_years = estimate_years
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Fetch IBGE localities, 2022 Census population, and annual population estimates."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            artifacts = [
                download_file_streaming(
                    client,
                    url=IBGE_MUNICIPALITIES_URL,
                    dest_path=target_dir / "municipios.json",
                    source_name="ibge_municipios",
                    fiscal_year=fiscal_year,
                    force=force,
                ),
                download_file_streaming(
                    client,
                    url=IBGE_CENSUS_2022_POP_URL,
                    dest_path=target_dir / "populacao_censo_2022.json",
                    source_name="ibge_populacao_censo_2022",
                    fiscal_year=2022,
                    force=force,
                ),
            ]
            if self.estimate_years:
                periods = "|".join(str(year) for year in sorted(set(self.estimate_years)))
                est_url = IBGE_POP_ESTIMATES_URL_TEMPLATE.format(periods=periods)
                artifacts.append(
                    download_file_streaming(
                        client,
                        url=est_url,
                        dest_path=target_dir / "populacao_estimativas.json",
                        source_name="ibge_populacao_estimativas",
                        fiscal_year=max(self.estimate_years),
                        force=force,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()
