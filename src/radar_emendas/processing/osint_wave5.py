"""Wave 5B OSINT media clipping filter, anti-homonym scoring, and DuckDB mart."""

from __future__ import annotations

import json
import logging
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.normalization import normalize_text

logger = logging.getLogger(__name__)

_TRUSTED_OUTLET_TOKENS: tuple[str, ...] = (
    "G1",
    "GLOBO",
    "FOLHA",
    "ESTADAO",
    "UOL",
    "METROPOLES",
    "PODER360",
    "AGENCIA BRASIL",
    "AGENCIA PUBLICA",
    "CNN",
    "BBC",
    "VALOR",
    "VEJA",
    "CORREIO BRAZILIENSE",
    "INTERCEPT",
    "GOV BR",
    "JOTA",
    "CONJUR",
    "BAND",
    "R7",
    "TERRA",
    "GAUCHA",
    "GZH",
    "GAZETA",
    "O TEMPO",
    "ESTADO DE MINAS",
    "CAMPO GRANDE NEWS",
    "MIDIAMAX",
    "O POPULAR",
    "CBN",
    "EXAME",
    "CARTA CAPITAL",
    "MIGALHAS",
    "PIAUI",
    "RECORD",
    "SBT",
    "CORREIO",
    "DIARIO",
    "JORNAL",
    "NEWS",
    "TCU",
    "CGU",
    "MPF",
    "STF",
    "EBC",
)

_CONTEXT_KEYWORDS: tuple[str, ...] = (
    "EMENDA",
    "EMENDAS",
    "PIX",
    "CGU",
    "TCU",
    "POLICIA FEDERAL",
    "MPF",
    "STF",
    "LICITACAO",
    "INIDONEA",
    "IRREGULARIDADE",
    "DESVIO",
    "FRAUDE",
    "AUDITORIA",
    "SUPERFATURAMENTO",
    "IMPROBIDADE",
    "CORRUPCAO",
    "LAVAGEM",
    "INQUERITO",
    "DEVOLUCAO",
)

_EXCLUDE_NOISE_KEYWORDS: tuple[str, ...] = (
    "TRAFICO DE DROGAS",
    "HOMICIDIO",
    "AMPLIA OPERACAO",
    "CLORO",
    "CAMPEONATO",
    "FUTEBOL",
)

_IGNORE_ENTITY_WORDS: frozenset[str] = frozenset(
    {
        "LTDA",
        "EIRELI",
        "CONSORCIO",
        "INSTITUTO",
        "ASSOCIACAO",
        "CENTRO",
        "EMPRESA",
        "COMERCIO",
        "SERVICOS",
        "CONSTRUCOES",
        "DISTRIBUIDORA",
        "INDUSTRIA",
        "DE",
        "DA",
        "DO",
        "DAS",
        "DOS",
        "E",
        "SA",
    }
)

_OSINT_SCHEMA: dict[str, pl.DataType] = {
    "entity_type": pl.String,
    "entity_id": pl.String,
    "entity_label": pl.String,
    "uf": pl.String,
    "title": pl.String,
    "source_name": pl.String,
    "source_domain": pl.String,
    "published_at": pl.String,
    "url": pl.String,
    "mention_category": pl.String,
    "match_confidence": pl.Float64,
}


def _is_trusted_outlet(source_name: str, source_domain: str) -> bool:
    hay = normalize_text(f"{source_name} {source_domain}")
    return any(tok in hay for tok in _TRUSTED_OUTLET_TOKENS)


def _classify_mention_category(title_norm: str) -> str:
    if any(k in title_norm for k in ("POLICIA FEDERAL", " PF ", "OPERACAO", "DEFLAGRA", "MANDADO")):
        return "Operação PF / Policial"
    if any(k in title_norm for k in ("CGU", "TCU", "AUDITORIA", "INIDONEA")):
        return "Auditoria CGU / TCU"
    if any(
        k in title_norm
        for k in ("STF", "MPF", "MINISTERIO PUBLICO", "INQUERITO", "JUSTICA", "IMPROBIDADE")
    ):
        return "Inquérito STF / MPF / Justiça"
    if any(k in title_norm for k in ("LICITACAO", "CONTRATO", "CONSORCIO", "SUPERFATURAMENTO")):
        return "Contratos / Licitações"
    return "Gestão de Emendas"


def _compute_osint_confidence(
    entity_label: str,
    uf: str | None,
    title: str,
    source_name: str,
    source_domain: str,
) -> float | None:
    title_norm = f" {normalize_text(title)} "
    if any(noise in title_norm for noise in _EXCLUDE_NOISE_KEYWORDS):
        return None
    if not any(kw in title_norm for kw in _CONTEXT_KEYWORDS):
        return None
    if not _is_trusted_outlet(source_name, source_domain):
        return None

    label_norm = normalize_text(entity_label)
    sig_tokens = [
        t for t in label_norm.split() if len(t) >= 3 and t not in _IGNORE_ENTITY_WORDS
    ]
    if not sig_tokens:
        sig_tokens = [t for t in label_norm.split() if len(t) >= 3]
    if not sig_tokens:
        return None

    hits = sum(1 for t in sig_tokens if f" {t} " in title_norm or t in title_norm)
    required_hits = 1 if len(sig_tokens) == 1 else min(2, len(sig_tokens))
    if hits < required_hits:
        return None

    conf = 0.65
    if hits == len(sig_tokens):
        conf += 0.15
    elif hits >= 2:
        conf += 0.10
    if uf and f" {normalize_text(uf)} " in title_norm:
        conf += 0.05
    if any(k in title_norm for k in ("CGU", "TCU", "POLICIA FEDERAL", "MPF", "STF", "EMENDA")):
        conf += 0.08
    return round(min(0.95, conf), 2)


def _to_iso_date(raw_date: str) -> str:
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return raw_date[:10]


def build_osint_marts(settings: Settings) -> dict[str, int]:
    """Filter raw OSINT RSS items and persist `marts.fct_osint_media_mentions`."""
    settings.ensure_directories()
    raw_path = settings.raw_dir / "osint" / "media_clipping.jsonl"
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_titles: set[tuple[str, str, str]] = set()

    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                e_type = str(rec.get("entity_type") or "")
                e_id = str(rec.get("entity_id") or "")
                e_label = str(rec.get("entity_label") or "")
                uf = rec.get("uf")
                title = str(rec.get("title") or "").strip()
                url = str(rec.get("url") or "").strip()
                src_name = str(rec.get("source_name") or "").strip()
                src_domain = str(rec.get("source_domain") or "").strip()
                if not (e_type and e_id and title and url.startswith("http")):
                    continue

                title_key = (e_type, e_id, normalize_text(title)[:80])
                if title_key in seen_titles:
                    continue

                conf = _compute_osint_confidence(e_label, uf, title, src_name, src_domain)
                if conf is None:
                    continue
                seen_titles.add(title_key)

                # Strip outlet suffix ` - Outlet` from Google News headline when present
                clean_title = title.rsplit(" - ", 1)[0].strip() if " - " in title else title
                pub_iso = _to_iso_date(str(rec.get("published_raw") or ""))
                category = _classify_mention_category(f" {normalize_text(clean_title)} ")

                grouped.setdefault((e_type, e_id), []).append(
                    {
                        "entity_type": e_type,
                        "entity_id": e_id,
                        "entity_label": e_label,
                        "uf": str(uf) if uf is not None else None,
                        "title": clean_title[:280],
                        "source_name": src_name or "Imprensa",
                        "source_domain": src_domain or None,
                        "published_at": pub_iso or None,
                        "url": url,
                        "mention_category": category,
                        "match_confidence": conf,
                    }
                )

    final_rows: list[dict[str, Any]] = []
    for items in grouped.values():
        items.sort(
            key=lambda r: (float(r["match_confidence"]), str(r["published_at"] or "")),
            reverse=True,
        )
        final_rows.extend(items[:5])

    df = (
        pl.DataFrame(final_rows, schema=_OSINT_SCHEMA)
        if final_rows
        else pl.DataFrame(schema=_OSINT_SCHEMA)
    )
    parquet_path: Path = settings.marts_dir / "fct_osint_media_mentions.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet_path)

    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()
    with db_manager.connect() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
        conn.execute(
            "CREATE OR REPLACE TABLE marts.fct_osint_media_mentions "
            "AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )

    logger.info("Materialized %d verified OSINT media mentions into DuckDB.", df.height)
    return {"marts.fct_osint_media_mentions": df.height}
