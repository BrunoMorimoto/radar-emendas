"""OSINT media and control-body clipping connector via Google News RSS (pt-BR)."""

from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from radar_emendas.config import Settings
from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    create_http_client,
    request_with_retry,
    write_jsonl_artifact,
)
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.normalization import normalize_text

logger = logging.getLogger(__name__)

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
_LEGAL_SUFFIX_RE = re.compile(
    r"\b(LTDA|S A|SA|EIRELI|ME|EPP|SS|SCP|SPE|FILIAL|COMERCIO|SERVICOS|CONSTRUCOES|"
    r"EMPREENDIMENTOS|INDUSTRIA|DISTRIBUIDORA)\b"
)


class OSINTMediaTarget(BaseModel):
    """Single prioritized entity (municipality or private supplier) for OSINT RSS lookup."""

    entity_type: str
    entity_id: str
    entity_label: str
    uf: str | None = None
    query_string: str


def _clean_company_search_phrase(name: str) -> str:
    cleaned = _LEGAL_SUFFIX_RE.sub(" ", normalize_text(name))
    tokens = [tok for tok in cleaned.split() if len(tok) >= 2]
    if len(tokens) < 2:
        tokens = [tok for tok in normalize_text(name).split() if len(tok) >= 2]
    return " ".join(tokens[:4])


def select_priority_osint_targets(
    settings: Settings,
    *,
    max_suppliers: int = 16,
    max_municipalities: int = 16,
) -> list[OSINTMediaTarget]:
    """Select top prioritized suppliers and municipalities quantitatively from DuckDB."""
    if not settings.duckdb_path.exists():
        return []
    db_manager = DuckDBManager(settings.duckdb_path)
    targets: list[OSINTMediaTarget] = []

    has_flags = bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema='features' AND table_name='supplier_corporate_flags'"
        )
    )
    if has_flags:
        sup_rows = db_manager.query_fetchall(
            """
            SELECT cnpj, razao_social, uf
            FROM features.supplier_corporate_flags
            WHERE razao_social IS NOT NULL
                AND (has_official_sanction OR is_critical_rfb_status_flag OR red_flags_count >= 2)
            ORDER BY
                CASE WHEN has_official_sanction THEN 1 ELSE 0 END DESC,
                CASE WHEN is_critical_rfb_status_flag THEN 1 ELSE 0 END DESC,
                red_flags_count DESC,
                total_received_brl DESC
            LIMIT ?
            """,
            [int(max_suppliers)],
        )
        for cnpj, razao, uf in sup_rows:
            phrase = _clean_company_search_phrase(str(razao))
            if len(phrase) < 4:
                continue
            q = (
                f'"{phrase}" ("CGU" OR "TCU" OR "PF" OR "MPF" OR '
                '"operação" OR "emenda" OR "licitação" OR "fraude")'
            )
            targets.append(
                OSINTMediaTarget(
                    entity_type="supplier",
                    entity_id=str(cnpj),
                    entity_label=str(razao),
                    uf=str(uf) if uf is not None else None,
                    query_string=q,
                )
            )

    has_eff = bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema='features' AND table_name='municipality_efficiency_matrix'"
        )
    )
    if has_eff:
        muni_rows = db_manager.query_fetchall(
            """
            SELECT ibge_code, municipality_name, uf
            FROM features.municipality_efficiency_matrix
            WHERE efficiency_quadrant = 'baixa_conversao_alerta'
                OR is_any_outlier = TRUE
                OR sanctioned_suppliers_count > 0
            ORDER BY
                CASE
                    WHEN efficiency_quadrant = 'baixa_conversao_alerta'
                         AND sanctioned_suppliers_count > 0
                    THEN 1 ELSE 0
                END DESC,
                CASE WHEN is_any_outlier THEN 1 ELSE 0 END DESC,
                max_atypicality_score DESC,
                pix_2020_2024_brl DESC
            LIMIT ?
            """,
            [int(max_municipalities)],
        )
        for ibge, name, uf in muni_rows:
            q = (
                f'"{name}" "{uf}" ("emenda pix" OR "emendas" OR "Polícia Federal" '
                'OR "CGU" OR "TCU" OR "MPF" OR "operação")'
            )
            targets.append(
                OSINTMediaTarget(
                    entity_type="municipality",
                    entity_id=str(ibge),
                    entity_label=str(name),
                    uf=str(uf) if uf is not None else None,
                    query_string=q,
                )
            )

    return targets


def parse_google_news_rss(
    xml_text: str,
    target: OSINTMediaTarget,
    *,
    max_items: int = 8,
) -> list[dict[str, Any]]:
    """Parse Google News RSS XML response into normalized raw clipping records."""
    records: list[dict[str, Any]] = []
    if not xml_text.strip():
        return records
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return records

    for item in root.findall("./channel/item")[:max_items]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None else ""
        source_url = source_el.attrib.get("url", "").strip() if source_el is not None else ""
        if not title or not link:
            continue
        records.append(
            {
                "entity_type": target.entity_type,
                "entity_id": target.entity_id,
                "entity_label": target.entity_label,
                "uf": target.uf,
                "query_string": target.query_string,
                "title": title,
                "url": link,
                "published_raw": pub_date,
                "source_name": source_name,
                "source_domain": source_url,
            }
        )
    return records


class OSINTMediaConnector(BaseConnector):
    """Fetch public news & control-body RSS mentions for prioritized Wave 5 entities."""

    source_name = "osint"

    def __init__(
        self,
        *,
        targets: list[OSINTMediaTarget] | None = None,
        timeout_seconds: float = 20.0,
        throttle_seconds: float = 0.25,
        client: httpx.Client | None = None,
    ) -> None:
        self.targets = targets or []
        self.timeout_seconds = timeout_seconds
        self.throttle_seconds = throttle_seconds
        self._client = client

    def fetch(
        self,
        output_dir: Path,
        fiscal_year: int | None = None,
        *,
        force: bool = False,
    ) -> list[IngestionArtifact]:
        """Query Google News RSS for each prioritized target and save raw JSONL."""
        target_dir = output_dir / self.source_name
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_path = target_dir / "media_clipping.jsonl"
        if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
            from radar_emendas.ingestion.base import build_artifact_from_file

            return [
                build_artifact_from_file(
                    file_path=dest_path,
                    source_name="osint_google_news_rss",
                    source_url=GOOGLE_NEWS_RSS_URL,
                    fiscal_year=fiscal_year,
                )
            ]

        own_client = self._client is None
        client = self._client or create_http_client(
            timeout_seconds=self.timeout_seconds,
            headers={"Accept": "application/rss+xml, application/xml, text/xml"},
        )
        all_rows: list[dict[str, Any]] = []
        try:
            for idx, tgt in enumerate(self.targets):
                if own_client and idx > 0 and self.throttle_seconds > 0:
                    time.sleep(self.throttle_seconds)
                try:
                    resp = request_with_retry(
                        client,
                        "GET",
                        GOOGLE_NEWS_RSS_URL,
                        params={
                            "q": tgt.query_string,
                            "hl": "pt-BR",
                            "gl": "BR",
                            "ceid": "BR:pt-419",
                        },
                        max_attempts=2,
                    )
                    all_rows.extend(parse_google_news_rss(resp.text, tgt))
                except (httpx.HTTPError, OSError) as exc:
                    logger.warning("OSINT RSS query failed for %s: %s", tgt.entity_id, exc)
        finally:
            if own_client:
                client.close()

        artifact = write_jsonl_artifact(
            records=all_rows,
            dest_path=dest_path,
            source_name="osint_google_news_rss",
            source_url=GOOGLE_NEWS_RSS_URL,
            fiscal_year=fiscal_year,
        )
        logger.info(
            "Collected %d raw OSINT media rows across %d targets.",
            len(all_rows),
            len(self.targets),
        )
        return [artifact]
