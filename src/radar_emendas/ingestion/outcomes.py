"""Official municipal social outcomes connector (INEP IDEB and DATASUS via IBGE Pesquisas)."""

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

logger = logging.getLogger(__name__)

IBGE_PESQUISAS_BASE_URL = "https://servicodados.ibge.gov.br/api/v1/pesquisas"

BRAZIL_UF_CODES: tuple[str, ...] = (
    "11", "12", "13", "14", "15", "16", "17",
    "21", "22", "23", "24", "25", "26", "27", "28", "29",
    "31", "32", "33", "35",
    "41", "42", "43",
    "50", "51", "52", "53",
)

IDEB_RESEARCH_ID = 40
IDEB_INDICATORS: dict[int, str] = {
    78187: "ideb_anos_iniciais",
    78192: "ideb_anos_finais",
}

DATASUS_RESEARCH_ID = 39
DATASUS_INDICATORS: dict[int, str] = {
    30279: "infant_mortality_rate",
}

_MISSING_TOKENS = frozenset({"", "-", "...", "..", "X", "N/D", "NA"})


class OutcomesConnector(BaseConnector):
    """Downloads official municipal IDEB (INEP) and infant mortality (DATASUS) series."""

    source_name = "outcomes"

    def __init__(
        self,
        *,
        uf_codes: tuple[str, ...] = BRAZIL_UF_CODES,
        ideb_years: tuple[int, ...] = (2017, 2019, 2021, 2023),
        datasus_years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022),
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.uf_codes = tuple(dict.fromkeys(str(u).strip() for u in uf_codes if str(u).strip()))
        self.ideb_years = tuple(sorted(set(ideb_years)))
        self.datasus_years = tuple(sorted(set(datasus_years)))
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download IDEB and DATASUS municipal outcomes into `data/raw/outcomes/`."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)

        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            ideb_years_pipe = "|".join(str(y) for y in self.ideb_years)
            datasus_years_pipe = "|".join(str(y) for y in self.datasus_years)

            specs = [
                (
                    "outcomes_ideb",
                    target_dir / "ideb_municipios.jsonl",
                    IDEB_RESEARCH_ID,
                    ideb_years_pipe,
                    IDEB_INDICATORS,
                    fiscal_year or (max(self.ideb_years) if self.ideb_years else None),
                ),
                (
                    "outcomes_datasus",
                    target_dir / "datasus_infant_mortality.jsonl",
                    DATASUS_RESEARCH_ID,
                    datasus_years_pipe,
                    DATASUS_INDICATORS,
                    fiscal_year or (max(self.datasus_years) if self.datasus_years else None),
                ),
            ]

            artifacts: list[IngestionArtifact] = []
            for src_name, dest_path, research_id, years_pipe, indicators, fy in specs:
                ind_pipe = "|".join(str(k) for k in indicators)
                source_url = (
                    f"{IBGE_PESQUISAS_BASE_URL}/{research_id}/periodos/{years_pipe}"
                    f"/indicadores/{ind_pipe}/resultados/{{uf}}xxxx"
                )
                if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
                    logger.info("Skipping existing raw artifact: %s", dest_path)
                    artifacts.append(
                        build_artifact_from_file(
                            file_path=dest_path,
                            source_name=src_name,
                            source_url=source_url,
                            fiscal_year=fy,
                        )
                    )
                    continue
                artifacts.append(
                    write_jsonl_artifact(
                        self._iter_research_records(client, research_id, years_pipe, indicators),
                        dest_path=dest_path,
                        source_name=src_name,
                        source_url=source_url,
                        fiscal_year=fy,
                    )
                )
            return artifacts
        finally:
            if own_client:
                client.close()

    def _iter_research_records(
        self,
        client: httpx.Client,
        research_id: int,
        years_pipe: str,
        indicators: dict[int, str],
    ) -> Iterator[dict[str, Any]]:
        ind_pipe = "|".join(str(k) for k in indicators)
        for uf in self.uf_codes:
            url = (
                f"{IBGE_PESQUISAS_BASE_URL}/{research_id}/periodos/{years_pipe}"
                f"/indicadores/{ind_pipe}/resultados/{uf}xxxx"
            )
            response = request_with_retry(client, "GET", url)
            if response.status_code == 204 or not response.content:
                continue
            payload = response.json()
            if not isinstance(payload, list):
                continue
            for block in payload:
                ind_id = block.get("id")
                if ind_id not in indicators:
                    continue
                ind_name = indicators[int(ind_id)]
                for entry in block.get("res") or []:
                    loc = str(entry.get("localidade") or "").strip()
                    if len(loc) < 6 or not loc[:6].isdigit():
                        continue
                    series = entry.get("res") or {}
                    if not isinstance(series, dict):
                        continue
                    for year_str, val_raw in series.items():
                        if not str(year_str).isdigit() or val_raw is None:
                            continue
                        val_clean = str(val_raw).strip()
                        if val_clean.upper() in _MISSING_TOKENS:
                            continue
                        yield {
                            "ibge_code6": loc[:6],
                            "indicator": ind_name,
                            "year": int(year_str),
                            "value_raw": val_clean,
                        }
