"""Official municipal social, economic, labor, and IDHM outcomes connector (IBGE Pesquisas)."""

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

GDP_RESEARCH_ID = 38
GDP_INDICATORS: dict[int, str] = {
    47001: "gdp_per_capita_brl",
}

CEMPRE_RESEARCH_ID = 19
CEMPRE_LEGACY_INDICATORS: dict[int, str] = {
    29764: "formal_jobs_count",
    29765: "avg_monthly_wage_sm",
}
CEMPRE_CURRENT_INDICATORS: dict[int, str] = {
    143536: "formal_jobs_count",
    143558: "avg_monthly_wage_sm",
}

IDHM_RESEARCH_ID = 10111
IDHM_INDICATORS: dict[int, str] = {
    329756: "idhm_2010",
}

_MISSING_TOKENS = frozenset({"", "-", "...", "..", "X", "N/D", "NA"})


class OutcomesConnector(BaseConnector):
    """Downloads official municipal IDEB, DATASUS, GDP per capita, CEMPRE, and IDHM series."""

    source_name = "outcomes"

    def __init__(
        self,
        *,
        uf_codes: tuple[str, ...] = BRAZIL_UF_CODES,
        ideb_years: tuple[int, ...] = (2017, 2019, 2021, 2023),
        datasus_years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024),
        gdp_years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023),
        cempre_legacy_years: tuple[int, ...] = (2018, 2019, 2020, 2021),
        cempre_current_years: tuple[int, ...] = (2022, 2023, 2024),
        idhm_years: tuple[int, ...] = (2010,),
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.uf_codes = tuple(dict.fromkeys(str(u).strip() for u in uf_codes if str(u).strip()))
        self.ideb_years = tuple(sorted(set(ideb_years)))
        self.datasus_years = tuple(sorted(set(datasus_years)))
        self.gdp_years = tuple(sorted(set(gdp_years)))
        self.cempre_legacy_years = tuple(sorted(set(cempre_legacy_years)))
        self.cempre_current_years = tuple(sorted(set(cempre_current_years)))
        self.idhm_years = tuple(sorted(set(idhm_years)))
        self.timeout_seconds = timeout_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Download municipal outcomes and IDHM baseline into `data/raw/outcomes/`."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)

        own_client = self._client is None
        client = self._client or create_http_client(timeout_seconds=self.timeout_seconds)
        try:
            ideb_years_pipe = "|".join(str(y) for y in self.ideb_years)
            datasus_years_pipe = "|".join(str(y) for y in self.datasus_years)
            gdp_years_pipe = "|".join(str(y) for y in self.gdp_years)
            cempre_legacy_pipe = "|".join(str(y) for y in self.cempre_legacy_years)
            cempre_current_pipe = "|".join(str(y) for y in self.cempre_current_years)
            idhm_years_pipe = "|".join(str(y) for y in self.idhm_years)

            specs: list[
                tuple[str, Path, int, int | None, list[tuple[str, dict[int, str]]]]
            ] = [
                (
                    "outcomes_ideb",
                    target_dir / "ideb_municipios.jsonl",
                    IDEB_RESEARCH_ID,
                    fiscal_year or (max(self.ideb_years) if self.ideb_years else None),
                    [(ideb_years_pipe, IDEB_INDICATORS)],
                ),
                (
                    "outcomes_datasus",
                    target_dir / "datasus_infant_mortality.jsonl",
                    DATASUS_RESEARCH_ID,
                    fiscal_year or (max(self.datasus_years) if self.datasus_years else None),
                    [(datasus_years_pipe, DATASUS_INDICATORS)],
                ),
                (
                    "outcomes_gdp",
                    target_dir / "ibge_gdp_per_capita.jsonl",
                    GDP_RESEARCH_ID,
                    fiscal_year or (max(self.gdp_years) if self.gdp_years else None),
                    [(gdp_years_pipe, GDP_INDICATORS)],
                ),
                (
                    "outcomes_cempre",
                    target_dir / "ibge_cempre_labor.jsonl",
                    CEMPRE_RESEARCH_ID,
                    fiscal_year
                    or (max(self.cempre_current_years) if self.cempre_current_years else None),
                    [
                        (cempre_legacy_pipe, CEMPRE_LEGACY_INDICATORS),
                        (cempre_current_pipe, CEMPRE_CURRENT_INDICATORS),
                    ],
                ),
                (
                    "outcomes_idhm",
                    target_dir / "ibge_idhm_2010.jsonl",
                    IDHM_RESEARCH_ID,
                    max(self.idhm_years) if self.idhm_years else 2010,
                    [(idhm_years_pipe, IDHM_INDICATORS)],
                ),
            ]

            artifacts: list[IngestionArtifact] = []
            for src_name, dest_path, research_id, fy, queries in specs:
                first_years, first_inds = queries[0]
                ind_pipe = "|".join(str(k) for k in first_inds)
                source_url = (
                    f"{IBGE_PESQUISAS_BASE_URL}/{research_id}/periodos/{first_years}"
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

                def _combined_iter(
                    r_id: int = research_id,
                    q_list: list[tuple[str, dict[int, str]]] = queries,
                ) -> Iterator[dict[str, Any]]:
                    for y_pipe, inds in q_list:
                        if y_pipe:
                            yield from self._iter_research_records(client, r_id, y_pipe, inds)

                artifacts.append(
                    write_jsonl_artifact(
                        _combined_iter(),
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
                ind_id_raw = block.get("id")
                try:
                    ind_id = int(ind_id_raw)
                except (TypeError, ValueError):
                    continue
                if ind_id not in indicators:
                    continue
                ind_name = indicators[ind_id]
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
