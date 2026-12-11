"""Wave 5A Raw-to-Staging and DuckDB Marts pipeline for official Brazilian sanctions."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.normalization import normalize_text

logger = logging.getLogger(__name__)

_DIGITS_RE = re.compile(r"\D+")

_FILE_TO_REGISTRY: dict[str, str] = {
    "br_ceis_targets.nested.jsonl": "CEIS_CGU",
    "br_tcu_debarred_targets.nested.jsonl": "TCU_INIDONEOS",
    "br_slavery_targets.nested.jsonl": "MTE_LISTA_SUJA",
}

_TEMPORAL_PRIORITY: dict[str, int] = {
    "during_active_sanction": 5,
    "paid_while_listed_in_ceis": 4,
    "sanctioned_after_payment": 3,
    "after_sanction_ended": 2,
    "date_unspecified": 1,
}

_STAGING_SCHEMA: dict[str, pl.DataType] = {
    "cnpj": pl.String,
    "registry": pl.String,
    "entity_name": pl.String,
    "entity_name_norm": pl.String,
    "entity_schema": pl.String,
    "authority": pl.String,
    "sanction_program": pl.String,
    "sanction_reason": pl.String,
    "start_date": pl.String,
    "end_date": pl.String,
    "start_year": pl.Int64,
    "end_year": pl.Int64,
    "first_seen_date": pl.String,
    "last_seen_date": pl.String,
    "source_url": pl.String,
}

_PAYMENTS_SCHEMA: dict[str, pl.DataType] = {
    "cnpj": pl.String,
    "entity_name": pl.String,
    "registry": pl.String,
    "fiscal_year": pl.Int64,
    "payment_year_month": pl.String,
    "ibge_code": pl.String,
    "municipality_name": pl.String,
    "uf": pl.String,
    "author_name_norm": pl.String,
    "amount_received_brl": pl.Float64,
    "temporal_status": pl.String,
    "authority": pl.String,
    "sanction_reason": pl.String,
    "start_date": pl.String,
    "end_date": pl.String,
    "first_seen_date": pl.String,
    "last_seen_date": pl.String,
    "source_url": pl.String,
}

_SUMMARY_SCHEMA: dict[str, pl.DataType] = {
    "cnpj": pl.String,
    "entity_name": pl.String,
    "registries": pl.String,
    "sanctions_count": pl.Int64,
    "authorities": pl.String,
    "earliest_start_date": pl.String,
    "latest_end_date": pl.String,
    "earliest_first_seen_date": pl.String,
    "latest_last_seen_date": pl.String,
    "sample_reason": pl.String,
    "source_url": pl.String,
    "total_received_brl": pl.Float64,
    "amount_during_sanction_brl": pl.Float64,
    "amount_while_listed_ceis_brl": pl.Float64,
    "amount_before_sanction_brl": pl.Float64,
    "amount_after_sanction_brl": pl.Float64,
    "amount_unspecified_period_brl": pl.Float64,
    "worst_temporal_status": pl.String,
    "distinct_municipalities": pl.Int64,
    "distinct_parliamentarians": pl.Int64,
    "first_payment_year": pl.Int64,
    "last_payment_year": pl.Int64,
    "first_payment_ym": pl.String,
    "last_payment_ym": pl.String,
    "in_rfb_graph": pl.Boolean,
}


def _extract_valid_cnpj(raw_id: Any, entity_schema: str) -> str | None:
    """Extract 14-digit CNPJ strictly, rejecting 11-digit CPFs and `Person` schemas."""
    if raw_id is None or entity_schema == "Person":
        return None
    digits = _DIGITS_RE.sub("", str(raw_id))
    if 12 <= len(digits) <= 14:
        return digits.zfill(14)
    return None


def _parse_year_prefix(raw_date: Any) -> tuple[str | None, int | None]:
    if not raw_date:
        return None, None
    txt = str(raw_date).strip()[:10]
    if len(txt) >= 4 and txt[:4].isdigit():
        return txt, int(txt[:4])
    return None, None


def _to_ym(raw_date: Any) -> str | None:
    """Extract normalized 6-digit `YYYYMM` from `YYYY-MM-DD`, `YYYY-MM`, or `YYYYMM`."""
    if not raw_date:
        return None
    digits = _DIGITS_RE.sub("", str(raw_date).strip())
    if len(digits) >= 6:
        return digits[:6]
    return None


def classify_temporal_overlap(
    fiscal_year: int,
    start_year: int | None,
    end_year: int | None,
    *,
    payment_ym: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    first_seen_date: str | None = None,
    last_seen_date: str | None = None,
    registry: str | None = None,
) -> str:
    """Classify payment timing relative to an administrative sanction's active interval.

    Prefers actual monthly `payment_ym` (`YYYYMM`) over budget `fiscal_year` when available,
    so Restos a Pagar paid years later are never misclassified as pre-sanction. When official
    `startDate`/`endDate` are absent (e.g. CEIS mirror), uses `(first_seen, last_seen)`
    as a conservative proof bound (`paid_while_listed_in_ceis`).
    """
    pay_ym = _to_ym(payment_ym)
    if pay_ym is not None:
        start_ym = _to_ym(start_date) or (
            f"{int(start_year)}01" if start_year is not None else None
        )
        end_ym = _to_ym(end_date) or (f"{int(end_year)}12" if end_year is not None else None)
        if start_ym is not None or end_ym is not None:
            if start_ym is not None and pay_ym < start_ym:
                return "sanctioned_after_payment"
            if end_ym is not None and pay_ym > end_ym:
                return "after_sanction_ended"
            return "during_active_sanction"
        fs_ym = _to_ym(first_seen_date)
        ls_ym = _to_ym(last_seen_date)
        if (
            fs_ym is not None
            and ls_ym is not None
            and registry in (None, "CEIS_CGU")
            and fs_ym < pay_ym <= ls_ym
        ):
            return "paid_while_listed_in_ceis"
        return "date_unspecified"

    if start_year is None and end_year is None:
        return "date_unspecified"
    if start_year is not None and fiscal_year < start_year:
        return "sanctioned_after_payment"
    if end_year is not None and fiscal_year > end_year:
        return "after_sanction_ended"
    return "during_active_sanction"


def _write_table(
    db_manager: DuckDBManager,
    df: pl.DataFrame,
    *,
    schema_name: str,
    table_name: str,
    parquet_path: Path,
) -> int:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet_path)
    with db_manager.connect() as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema_name}")
        conn.execute(
            f"CREATE OR REPLACE TABLE {schema_name}.{table_name} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )
    return df.height


def build_sanctions_staging(settings: Settings) -> dict[str, int]:
    """Parse OpenSanctions BR JSONL feeds into `staging.official_sanctions`."""
    settings.ensure_directories()
    raw_sanctions_dir = settings.raw_dir / "sanctions"
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    if raw_sanctions_dir.exists():
        for file_path in sorted(raw_sanctions_dir.glob("*.jsonl")):
            registry = _FILE_TO_REGISTRY.get(file_path.name)
            if registry is None:
                continue
            with file_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    schema_type = str(obj.get("schema") or "")
                    props = obj.get("properties") or {}
                    candidate_ids = list(props.get("taxNumber") or []) + list(
                        props.get("registrationNumber") or []
                    )
                    cnpjs = sorted(
                        {
                            c
                            for raw in candidate_ids
                            if (c := _extract_valid_cnpj(raw, schema_type)) is not None
                        }
                    )
                    if not cnpjs:
                        continue

                    names = props.get("name") or []
                    entity_name = str(obj.get("caption") or (names[0] if names else "")).strip()
                    entity_name_norm = normalize_text(entity_name)
                    first_seen_date, _ = _parse_year_prefix(obj.get("first_seen"))
                    last_seen_date, _ = _parse_year_prefix(obj.get("last_seen"))
                    sanctions = props.get("sanctions") or []

                    sanction_items = sanctions if sanctions else [{}]
                    for sanc in sanction_items:
                        s_props = sanc.get("properties") or {}
                        auth_list = [str(a).strip() for a in (s_props.get("authority") or []) if a]
                        prog_list = [
                            str(p).strip()
                            for p in (s_props.get("program") or s_props.get("programId") or [])
                            if p
                        ]
                        reason_list = [
                            str(r).strip()
                            for r in (s_props.get("reason") or s_props.get("description") or [])
                            if r
                        ]
                        authority = ", ".join(dict.fromkeys(auth_list))[:200] or None
                        program = ", ".join(dict.fromkeys(prog_list))[:200] or None
                        reason = "; ".join(dict.fromkeys(reason_list))[:600] or None
                        start_vals = s_props.get("startDate") or []
                        end_vals = s_props.get("endDate") or []
                        start_date, start_year = _parse_year_prefix(
                            start_vals[0] if start_vals else None
                        )
                        end_date, end_year = _parse_year_prefix(
                            end_vals[0] if end_vals else None
                        )
                        url_vals = s_props.get("sourceUrl") or s_props.get("programUrl") or []
                        source_url = str(url_vals[0]).strip()[:300] if url_vals else None

                        for cnpj in cnpjs:
                            dedup_key = (
                                cnpj,
                                registry,
                                start_date or "",
                                end_date or "",
                                authority or "",
                            )
                            if dedup_key in seen:
                                continue
                            seen.add(dedup_key)
                            rows.append(
                                {
                                    "cnpj": cnpj,
                                    "registry": registry,
                                    "entity_name": entity_name or None,
                                    "entity_name_norm": entity_name_norm or None,
                                    "entity_schema": schema_type or None,
                                    "authority": authority,
                                    "sanction_program": program,
                                    "sanction_reason": reason,
                                    "start_date": start_date,
                                    "end_date": end_date,
                                    "start_year": start_year,
                                    "end_year": end_year,
                                    "first_seen_date": first_seen_date,
                                    "last_seen_date": last_seen_date,
                                    "source_url": source_url,
                                }
                            )

    df = (
        pl.DataFrame(rows, schema=_STAGING_SCHEMA)
        if rows
        else pl.DataFrame(schema=_STAGING_SCHEMA)
    )
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()
    cnt = _write_table(
        db_manager,
        df,
        schema_name="staging",
        table_name="official_sanctions",
        parquet_path=settings.staging_dir / "official_sanctions.parquet",
    )
    logger.info("Staged %d official corporate sanction records.", cnt)
    return {"staging.official_sanctions": cnt}


def build_sanctions_marts(settings: Settings) -> dict[str, int]:
    """Cross sanctioned CNPJs with private amendment payments and classify temporal overlap."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    has_sanc = bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'staging' AND table_name = 'official_sanctions'"
        )
    )
    has_fav = bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'marts' AND table_name = 'fct_amendments_favorecidos'"
        )
    )
    if not has_sanc or not has_fav:
        logger.warning("Missing official_sanctions or fct_amendments_favorecidos; skipping marts.")
        return {}

    sanc_cols = {
        str(r[0])
        for r in db_manager.query_fetchall(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'staging' AND table_name = 'official_sanctions'"
        )
    }
    has_seen_cols = {"first_seen_date", "last_seen_date"}.issubset(sanc_cols)
    seen_select = (
        "first_seen_date, last_seen_date"
        if has_seen_cols
        else "CAST(NULL AS VARCHAR) AS first_seen_date, CAST(NULL AS VARCHAR) AS last_seen_date"
    )
    sanc_rows = db_manager.query_fetchall(
        f"""
        SELECT
            cnpj, registry, entity_name, authority, sanction_reason,
            start_date, end_date, start_year, end_year, source_url, {seen_select}
        FROM staging.official_sanctions
        WHERE cnpj IS NOT NULL
        """
    )
    sanc_by_cnpj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sanc_rows:
        sanc_by_cnpj[str(r[0])].append(
            {
                "registry": str(r[1]),
                "entity_name": r[2],
                "authority": r[3],
                "sanction_reason": r[4],
                "start_date": r[5],
                "end_date": r[6],
                "start_year": int(r[7]) if r[7] is not None else None,
                "end_year": int(r[8]) if r[8] is not None else None,
                "source_url": r[9],
                "first_seen_date": r[10],
                "last_seen_date": r[11],
            }
        )

    rfb_cnpjs: set[str] = set()
    has_net = bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = 'features' AND table_name = 'supplier_network_risk'"
        )
    )
    if has_net:
        rfb_cnpjs = {
            str(r[0])
            for r in db_manager.query_fetchall(
                "SELECT cnpj FROM features.supplier_network_risk WHERE cnpj IS NOT NULL"
            )
        }

    fav_cols = {
        str(r[0])
        for r in db_manager.query_fetchall(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'marts' AND table_name = 'fct_amendments_favorecidos'"
        )
    }
    has_pay_ym = "payment_year_month" in fav_cols
    pay_ym_expr = "payment_year_month" if has_pay_ym else "CAST(NULL AS VARCHAR)"

    matched_cnpjs = sorted(sanc_by_cnpj.keys())
    if matched_cnpjs:
        fav_rows = db_manager.query_fetchall(
            f"""
            SELECT
                favorecido_cnpj,
                ANY_VALUE(favorecido_name) AS fav_name,
                fiscal_year,
                {pay_ym_expr} AS payment_year_month,
                ibge_code,
                ANY_VALUE(municipality_name) AS municipality_name,
                ANY_VALUE(uf) AS uf,
                COALESCE(author_name_norm, 'SEM INFORMACAO') AS author_name_norm,
                SUM(amount_received_brl) AS amount_brl
            FROM marts.fct_amendments_favorecidos
            WHERE favorecido_cnpj IS NOT NULL
                AND amount_received_brl > 0
                AND (
                    legal_nature IS NULL
                    OR (
                        legal_nature NOT LIKE '%Público%'
                        AND legal_nature NOT LIKE '%Autarquia%'
                        AND legal_nature NOT IN (
                            'Município',
                            'Estado ou Distrito Federal',
                            'Sociedade de Economia Mista',
                            'Empresa Pública'
                        )
                    )
                )
            GROUP BY favorecido_cnpj, fiscal_year, {pay_ym_expr}, ibge_code, author_name_norm
            """
        )
    else:
        fav_rows = []

    payment_detail_rows: list[dict[str, Any]] = []
    agg_by_cnpj: dict[str, dict[str, Any]] = {}

    for (
        cnpj_raw,
        fav_name,
        fy_raw,
        pay_ym_raw,
        ibge_raw,
        muni_name,
        uf,
        author_norm,
        amt_raw,
    ) in fav_rows:
        cnpj = str(cnpj_raw)
        if cnpj not in sanc_by_cnpj:
            continue
        fy = int(fy_raw)
        pay_ym = _to_ym(pay_ym_raw)
        amt = float(amt_raw or 0.0)
        sanc_list = sanc_by_cnpj[cnpj]

        # Pick worst status across ALL registries for summary financial totals (no double count)
        by_registry: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
        all_statuses: list[tuple[int, str, dict[str, Any]]] = []
        for s_item in sanc_list:
            t_status = classify_temporal_overlap(
                fy,
                s_item["start_year"],
                s_item["end_year"],
                payment_ym=pay_ym,
                start_date=s_item["start_date"],
                end_date=s_item["end_date"],
                first_seen_date=s_item["first_seen_date"],
                last_seen_date=s_item["last_seen_date"],
                registry=s_item["registry"],
            )
            prio = _TEMPORAL_PRIORITY[t_status]
            all_statuses.append((prio, t_status, s_item))
            by_registry[s_item["registry"]].append((prio, t_status, s_item))

        for reg, items in by_registry.items():
            items.sort(key=lambda x: x[0], reverse=True)
            _, best_reg_status, best_s = items[0]
            payment_detail_rows.append(
                {
                    "cnpj": cnpj,
                    "entity_name": best_s["entity_name"] or fav_name,
                    "registry": reg,
                    "fiscal_year": fy,
                    "payment_year_month": pay_ym,
                    "ibge_code": str(ibge_raw) if ibge_raw is not None else None,
                    "municipality_name": str(muni_name) if muni_name is not None else None,
                    "uf": str(uf) if uf is not None else None,
                    "author_name_norm": str(author_norm),
                    "amount_received_brl": amt,
                    "temporal_status": best_reg_status,
                    "authority": best_s["authority"],
                    "sanction_reason": best_s["sanction_reason"],
                    "start_date": best_s["start_date"],
                    "end_date": best_s["end_date"],
                    "first_seen_date": best_s["first_seen_date"],
                    "last_seen_date": best_s["last_seen_date"],
                    "source_url": best_s["source_url"],
                }
            )

        all_statuses.sort(key=lambda x: x[0], reverse=True)
        _, worst_status, top_s = all_statuses[0]
        entry = agg_by_cnpj.setdefault(
            cnpj,
            {
                "entity_name": top_s["entity_name"] or fav_name,
                "registries": sorted({s["registry"] for s in sanc_list}),
                "sanctions_count": len(sanc_list),
                "authorities": sorted({s["authority"] for s in sanc_list if s["authority"]}),
                "start_dates": [s["start_date"] for s in sanc_list if s["start_date"]],
                "end_dates": [s["end_date"] for s in sanc_list if s["end_date"]],
                "first_seen_dates": [
                    s["first_seen_date"] for s in sanc_list if s["first_seen_date"]
                ],
                "last_seen_dates": [s["last_seen_date"] for s in sanc_list if s["last_seen_date"]],
                "reasons": [s["sanction_reason"] for s in sanc_list if s["sanction_reason"]],
                "urls": [s["source_url"] for s in sanc_list if s["source_url"]],
                "total_received_brl": 0.0,
                "during_brl": 0.0,
                "ceis_listed_brl": 0.0,
                "before_brl": 0.0,
                "after_brl": 0.0,
                "unspec_brl": 0.0,
                "worst_prio": 0,
                "worst_status": "date_unspecified",
                "munis": set(),
                "authors": set(),
                "years": [],
                "yms": [],
            },
        )
        entry["total_received_brl"] += amt
        if worst_status == "during_active_sanction":
            entry["during_brl"] += amt
        elif worst_status == "paid_while_listed_in_ceis":
            entry["ceis_listed_brl"] += amt
        elif worst_status == "sanctioned_after_payment":
            entry["before_brl"] += amt
        elif worst_status == "after_sanction_ended":
            entry["after_brl"] += amt
        else:
            entry["unspec_brl"] += amt
        if _TEMPORAL_PRIORITY[worst_status] > entry["worst_prio"]:
            entry["worst_prio"] = _TEMPORAL_PRIORITY[worst_status]
            entry["worst_status"] = worst_status
        if ibge_raw:
            entry["munis"].add(str(ibge_raw))
        if author_norm and str(author_norm) != "SEM INFORMACAO":
            entry["authors"].add(str(author_norm))
        entry["years"].append(fy)
        if pay_ym is not None:
            entry["yms"].append(pay_ym)

    summary_rows: list[dict[str, Any]] = []
    for cnpj, entry in sorted(
        agg_by_cnpj.items(), key=lambda kv: kv[1]["total_received_brl"], reverse=True
    ):
        summary_rows.append(
            {
                "cnpj": cnpj,
                "entity_name": entry["entity_name"],
                "registries": ", ".join(entry["registries"]),
                "sanctions_count": entry["sanctions_count"],
                "authorities": "; ".join(entry["authorities"])[:300] or None,
                "earliest_start_date": min(entry["start_dates"]) if entry["start_dates"] else None,
                "latest_end_date": max(entry["end_dates"]) if entry["end_dates"] else None,
                "earliest_first_seen_date": (
                    min(entry["first_seen_dates"]) if entry["first_seen_dates"] else None
                ),
                "latest_last_seen_date": (
                    max(entry["last_seen_dates"]) if entry["last_seen_dates"] else None
                ),
                "sample_reason": entry["reasons"][0][:400] if entry["reasons"] else None,
                "source_url": entry["urls"][0] if entry["urls"] else None,
                "total_received_brl": round(entry["total_received_brl"], 2),
                "amount_during_sanction_brl": round(entry["during_brl"], 2),
                "amount_while_listed_ceis_brl": round(entry["ceis_listed_brl"], 2),
                "amount_before_sanction_brl": round(entry["before_brl"], 2),
                "amount_after_sanction_brl": round(entry["after_brl"], 2),
                "amount_unspecified_period_brl": round(entry["unspec_brl"], 2),
                "worst_temporal_status": entry["worst_status"],
                "distinct_municipalities": len(entry["munis"]),
                "distinct_parliamentarians": len(entry["authors"]),
                "first_payment_year": min(entry["years"]),
                "last_payment_year": max(entry["years"]),
                "first_payment_ym": min(entry["yms"]) if entry["yms"] else None,
                "last_payment_ym": max(entry["yms"]) if entry["yms"] else None,
                "in_rfb_graph": cnpj in rfb_cnpjs,
            }
        )

    pay_df = (
        pl.DataFrame(payment_detail_rows, schema=_PAYMENTS_SCHEMA)
        if payment_detail_rows
        else pl.DataFrame(schema=_PAYMENTS_SCHEMA)
    )
    sum_df = (
        pl.DataFrame(summary_rows, schema=_SUMMARY_SCHEMA)
        if summary_rows
        else pl.DataFrame(schema=_SUMMARY_SCHEMA)
    )

    p_cnt = _write_table(
        db_manager,
        pay_df,
        schema_name="marts",
        table_name="fct_sanctioned_amendment_payments",
        parquet_path=settings.marts_dir / "fct_sanctioned_amendment_payments.parquet",
    )
    s_cnt = _write_table(
        db_manager,
        sum_df,
        schema_name="features",
        table_name="supplier_sanctions_summary",
        parquet_path=settings.features_dir / "supplier_sanctions_summary.parquet",
    )
    logger.info(
        "Built sanctions marts: %d payment rows across %d unique sanctioned CNPJs.",
        p_cnt,
        s_cnt,
    )
    return {
        "marts.fct_sanctioned_amendment_payments": p_cnt,
        "features.supplier_sanctions_summary": s_cnt,
    }
