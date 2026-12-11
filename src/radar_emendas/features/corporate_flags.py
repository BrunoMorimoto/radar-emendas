"""Wave 5A corporate red flags: capital mismatch, young CNPJ age, and shared QSA partners."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.normalization import normalize_cnpj, normalize_text

logger = logging.getLogger(__name__)
_DIGITS_RE = re.compile(r"\D+")

_CLUSTERS_SCHEMA: dict[str, pl.DataType] = {
    "partner_key": pl.String,
    "partner_name_norm": pl.String,
    "partner_cpf_middle6": pl.String,
    "match_confidence": pl.Float64,
    "cnpjs_count": pl.Int64,
    "cnpjs_list": pl.String,
    "companies_list": pl.String,
    "combined_received_brl": pl.Float64,
    "distinct_parliamentarians_max": pl.Int64,
    "campaign_linked_cnpjs_count": pl.Int64,
}

_FLAGS_SCHEMA: dict[str, pl.DataType] = {
    "cnpj": pl.String,
    "razao_social": pl.String,
    "uf": pl.String,
    "porte": pl.String,
    "rfb_status": pl.String,
    "rfb_status_date": pl.String,
    "rfb_status_reason": pl.String,
    "opening_date": pl.String,
    "first_payment_year": pl.Int64,
    "first_payment_ym": pl.String,
    "last_payment_ym": pl.String,
    "company_age_at_first_payment_days": pl.Int64,
    "rfb_status_timing": pl.String,
    "share_capital_brl": pl.Float64,
    "secondary_cnaes_count": pl.Int64,
    "total_received_brl": pl.Float64,
    "received_to_capital_ratio": pl.Float64,
    "shared_partners_count": pl.Int64,
    "shared_peer_cnpjs_count": pl.Int64,
    "has_pre_payment_shared_partner": pl.Boolean,
    "shared_address_roots_count": pl.Int64,
    "shared_phone_roots_count": pl.Int64,
    "has_official_sanction": pl.Boolean,
    "sanction_registries": pl.String,
    "worst_sanction_temporal_status": pl.String,
    "sanction_start_date": pl.String,
    "sanction_first_seen_date": pl.String,
    "amount_during_sanction_brl": pl.Float64,
    "amount_while_listed_ceis_brl": pl.Float64,
    "has_campaign_link": pl.Boolean,
    "is_young_company_flag": pl.Boolean,
    "is_capital_mismatch_flag": pl.Boolean,
    "is_shared_partner_flag": pl.Boolean,
    "is_critical_rfb_status_flag": pl.Boolean,
    "is_shared_address_flag": pl.Boolean,
    "is_shared_phone_flag": pl.Boolean,
    "is_umbrella_cnae_flag": pl.Boolean,
    "is_single_parliamentarian_flag": pl.Boolean,
    "red_flags_count": pl.Int64,
    "flag_summary_ptbr": pl.String,
    "distinct_parliamentarians": pl.Int64,
    "pagerank": pl.Float64,
}


def _table_exists(db_manager: DuckDBManager, schema_name: str, table_name: str) -> bool:
    return bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = ? AND table_name = ?",
            [schema_name, table_name],
        )
    )


def _write_feature_table(
    db_manager: DuckDBManager,
    df: pl.DataFrame,
    *,
    table_name: str,
    parquet_path: Path,
) -> int:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet_path)
    with db_manager.connect() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS features")
        conn.execute(
            f"CREATE OR REPLACE TABLE features.{table_name} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )
    return df.height


def _to_ym(raw_date: Any) -> str | None:
    if not raw_date:
        return None
    digits = _DIGITS_RE.sub("", str(raw_date).strip())
    if len(digits) >= 6:
        return digits[:6]
    return None


def _age_days_at_first_payment(
    opening_date_str: str | None,
    first_ym: str | None,
    first_year: int | None,
) -> int | None:
    if not opening_date_str:
        return None
    try:
        opened = date.fromisoformat(str(opening_date_str).strip()[:10])
    except ValueError:
        return None
    if first_ym and len(first_ym) == 6 and first_ym.isdigit():
        yr, mo = int(first_ym[:4]), int(first_ym[4:6])
        if 1 <= mo <= 12:
            return max((date(yr, mo, 1) - opened).days, 0)
    if first_year is None:
        return None
    return max((date(int(first_year), 12, 31) - opened).days, 0)


def _format_ptbr_compact_brl(val: float) -> str:
    if val >= 1e9:
        return f"R$ {val / 1e9:.2f} bi".replace(".", ",")
    if val >= 1e6:
        return f"R$ {val / 1e6:.1f} mi".replace(".", ",")
    if val >= 1e3:
        return f"R$ {val / 1e3:.0f} mil"
    return f"R$ {val:.0f}"


def _load_extended_rfb_attributes(
    raw_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], set[str]], dict[str, set[str]]]:
    """Load cadastral status, address, and phone attributes from raw RFB JSONL snapshot."""
    rfb_path = raw_dir / "rfb" / "cnpj_enriched.jsonl"
    attrs_by_cnpj: dict[str, dict[str, Any]] = {}
    addr_to_roots: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    phone_to_roots: dict[str, set[str]] = defaultdict(set)

    if not rfb_path.exists():
        return attrs_by_cnpj, addr_to_roots, phone_to_roots

    with rfb_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            cnpj = normalize_cnpj(rec.get("cnpj"))
            if not cnpj:
                continue
            root = cnpj[:8]
            rfb_status = str(rec.get("descricao_situacao_cadastral") or "").strip().upper() or None
            rfb_status_date = str(rec.get("data_situacao_cadastral") or "").strip()[:10] or None
            rfb_status_reason = (
                str(rec.get("descricao_motivo_situacao_cadastral") or "").strip()[:200] or None
            )
            porte = normalize_text(rec.get("porte")) or None
            sec_cnaes_cnt = len(rec.get("cnaes_secundarios") or [])

            cep = _DIGITS_RE.sub("", str(rec.get("cep") or ""))
            logradouro = normalize_text(rec.get("logradouro"))
            numero = normalize_text(rec.get("numero"))
            addr_key: tuple[str, str, str] | None = None
            if len(cep) >= 5 and logradouro and numero not in ("", "S N", "SN", "0"):
                addr_key = (cep, logradouro, numero)
                addr_to_roots[addr_key].add(root)

            phone_digits = _DIGITS_RE.sub("", str(rec.get("ddd_telefone_1") or ""))
            phone_key: str | None = None
            if len(phone_digits) >= 8 and len(set(phone_digits)) > 1:
                phone_key = phone_digits
                phone_to_roots[phone_key].add(root)

            attrs_by_cnpj[cnpj] = {
                "rfb_status": rfb_status,
                "rfb_status_date": rfb_status_date,
                "rfb_status_reason": rfb_status_reason,
                "porte": porte,
                "secondary_cnaes_count": sec_cnaes_cnt,
                "addr_key": addr_key,
                "phone_key": phone_key,
            }

    return attrs_by_cnpj, addr_to_roots, phone_to_roots


def build_supplier_corporate_flags(settings: Settings) -> dict[str, int]:
    """Compute RFB/QSA corporate atypicality signals and shared masked-CPF partner clusters."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    if not _table_exists(db_manager, "features", "supplier_network_risk"):
        logger.warning("features.supplier_network_risk not found; skipping corporate flags.")
        return {}

    net_rows = db_manager.query_fetchall(
        """
        SELECT
            cnpj,
            razao_social,
            uf,
            opening_date,
            share_capital_brl,
            total_received_brl,
            distinct_parliamentarians,
            pagerank,
            direct_campaign_matches,
            qsa_campaign_matches
        FROM features.supplier_network_risk
        WHERE cnpj IS NOT NULL
        """
    )

    dim_comp_map: dict[str, tuple[str | None, int]] = {}
    if _table_exists(db_manager, "marts", "dim_companies"):
        for r in db_manager.query_fetchall(
            "SELECT cnpj, porte, COALESCE(secondary_cnaes_count, 0) FROM marts.dim_companies"
        ):
            dim_comp_map[str(r[0])] = (
                normalize_text(r[1]) if r[1] is not None else None,
                int(r[2] or 0),
            )

    ext_rfb, addr_to_roots, phone_to_roots = _load_extended_rfb_attributes(settings.raw_dir)

    first_year_by_cnpj: dict[str, int] = {}
    first_ym_by_cnpj: dict[str, str | None] = {}
    last_ym_by_cnpj: dict[str, str | None] = {}
    if _table_exists(db_manager, "marts", "fct_amendments_favorecidos"):
        fav_cols = {
            str(r[0])
            for r in db_manager.query_fetchall(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'marts' AND table_name = 'fct_amendments_favorecidos'"
            )
        }
        has_pay_ym = "payment_year_month" in fav_cols
        ym_select = (
            "MIN(payment_year_month), MAX(payment_year_month)"
            if has_pay_ym
            else "CAST(NULL AS VARCHAR), CAST(NULL AS VARCHAR)"
        )
        fy_rows = db_manager.query_fetchall(
            f"""
            SELECT favorecido_cnpj, MIN(fiscal_year), {ym_select}
            FROM marts.fct_amendments_favorecidos
            WHERE favorecido_cnpj IS NOT NULL AND fiscal_year IS NOT NULL
            GROUP BY favorecido_cnpj
            """
        )
        for r in fy_rows:
            c_str = str(r[0])
            if r[1] is not None:
                first_year_by_cnpj[c_str] = int(r[1])
            first_ym_by_cnpj[c_str] = _to_ym(r[2])
            last_ym_by_cnpj[c_str] = _to_ym(r[3])

    sanction_by_cnpj: dict[str, tuple[Any, ...]] = {}
    if _table_exists(db_manager, "features", "supplier_sanctions_summary"):
        sum_cols = {
            str(r[0])
            for r in db_manager.query_fetchall(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'features' AND table_name = 'supplier_sanctions_summary'"
            )
        }
        has_ext_sanc = {
            "earliest_start_date",
            "earliest_first_seen_date",
            "amount_during_sanction_brl",
            "amount_while_listed_ceis_brl",
        }.issubset(sum_cols)
        ext_select = (
            "earliest_start_date, earliest_first_seen_date, "
            "amount_during_sanction_brl, amount_while_listed_ceis_brl"
            if has_ext_sanc
            else (
                "earliest_start_date, CAST(NULL AS VARCHAR), "
                "amount_during_sanction_brl, 0.0"
            )
        )
        s_rows = db_manager.query_fetchall(
            f"""
            SELECT cnpj, registries, worst_temporal_status, {ext_select}
            FROM features.supplier_sanctions_summary
            """
        )
        for r in s_rows:
            if r[0]:
                sanction_by_cnpj[str(r[0])] = (
                    str(r[1]),
                    str(r[2]),
                    str(r[3]) if r[3] is not None else None,
                    str(r[4]) if r[4] is not None else None,
                    float(r[5] or 0.0),
                    float(r[6] or 0.0),
                )

    supplier_meta: dict[str, dict[str, Any]] = {}
    for (
        cnpj,
        razao,
        uf,
        opening_date,
        cap_brl,
        total_brl,
        distinct_parl,
        pagerank,
        direct_camp,
        qsa_camp,
    ) in net_rows:
        supplier_meta[str(cnpj)] = {
            "cnpj": str(cnpj),
            "razao_social": str(razao) if razao is not None else None,
            "uf": str(uf) if uf is not None else None,
            "opening_date": str(opening_date) if opening_date is not None else None,
            "share_capital_brl": float(cap_brl) if cap_brl is not None else None,
            "total_received_brl": float(total_brl or 0.0),
            "distinct_parliamentarians": int(distinct_parl or 0),
            "pagerank": float(pagerank or 0.0),
            "has_campaign_link": (int(direct_camp or 0) + int(qsa_camp or 0)) > 0,
        }

    # Shared QSA partners strictly by `(partner_cpf_middle6, partner_name_norm)` (conf=0.98)
    partner_to_cnpjs: dict[tuple[str, str], set[str]] = defaultdict(set)
    partner_entry_by_edge: dict[tuple[str, str, str], str] = {}
    if _table_exists(db_manager, "marts", "dim_company_qsa"):
        qsa_cols = {
            str(r[0])
            for r in db_manager.query_fetchall(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'marts' AND table_name = 'dim_company_qsa'"
            )
        }
        entry_expr = "entry_date" if "entry_date" in qsa_cols else "CAST(NULL AS VARCHAR)"
        qsa_rows = db_manager.query_fetchall(
            f"""
            SELECT DISTINCT cnpj, partner_cpf_middle6, partner_name_norm, {entry_expr}
            FROM marts.dim_company_qsa
            WHERE partner_cpf_middle6 IS NOT NULL
                AND LENGTH(TRIM(partner_cpf_middle6)) = 6
                AND partner_name_norm IS NOT NULL
                AND LENGTH(TRIM(partner_name_norm)) > 0
            """
        )
        for cnpj, mid6, p_name, entry_raw in qsa_rows:
            c_str = str(cnpj)
            if c_str in supplier_meta:
                key_p = (str(mid6).strip(), str(p_name).strip())
                partner_to_cnpjs[key_p].add(c_str)
                eym = _to_ym(entry_raw)
                if eym is not None:
                    ekey = (c_str, key_p[0], key_p[1])
                    if ekey not in partner_entry_by_edge or eym < partner_entry_by_edge[ekey]:
                        partner_entry_by_edge[ekey] = eym

    cluster_rows: list[dict[str, Any]] = []
    shared_partners_by_cnpj: dict[str, set[tuple[str, str]]] = defaultdict(set)
    shared_peers_by_cnpj: dict[str, set[str]] = defaultdict(set)

    for (mid6, p_name), cnpj_set in partner_to_cnpjs.items():
        if len(cnpj_set) < 2:
            continue
        sorted_cnpjs = sorted(cnpj_set)
        for c in sorted_cnpjs:
            shared_partners_by_cnpj[c].add((mid6, p_name))
            for peer in sorted_cnpjs:
                if peer != c:
                    shared_peers_by_cnpj[c].add(peer)

        companies_names = [
            supplier_meta[c]["razao_social"] or c for c in sorted_cnpjs[:6]
        ]
        combined_brl = sum(supplier_meta[c]["total_received_brl"] for c in sorted_cnpjs)
        max_parl = max(supplier_meta[c]["distinct_parliamentarians"] for c in sorted_cnpjs)
        camp_cnt = sum(1 for c in sorted_cnpjs if supplier_meta[c]["has_campaign_link"])
        cluster_rows.append(
            {
                "partner_key": f"{mid6}:{p_name}",
                "partner_name_norm": p_name,
                "partner_cpf_middle6": mid6,
                "match_confidence": 0.98,
                "cnpjs_count": len(sorted_cnpjs),
                "cnpjs_list": ", ".join(sorted_cnpjs[:15]),
                "companies_list": " | ".join(companies_names)[:400],
                "combined_received_brl": round(combined_brl, 2),
                "distinct_parliamentarians_max": max_parl,
                "campaign_linked_cnpjs_count": camp_cnt,
            }
        )

    cluster_rows.sort(key=lambda r: (r["cnpjs_count"], r["combined_received_brl"]), reverse=True)

    flag_rows: list[dict[str, Any]] = []
    for cnpj, meta in supplier_meta.items():
        first_yr = first_year_by_cnpj.get(cnpj)
        first_ym = first_ym_by_cnpj.get(cnpj)
        last_ym = last_ym_by_cnpj.get(cnpj)
        age_at_first = _age_days_at_first_payment(meta["opening_date"], first_ym, first_yr)
        cap = meta["share_capital_brl"]
        tot = meta["total_received_brl"]
        ratio = (tot / cap) if (cap is not None and cap >= 1.0) else None

        ext = ext_rfb.get(cnpj, {})
        dim_porte, dim_sec_cnt = dim_comp_map.get(cnpj, (None, 0))
        rfb_status = ext.get("rfb_status")
        rfb_status_date = ext.get("rfb_status_date")
        rfb_status_reason = ext.get("rfb_status_reason")
        porte = ext.get("porte") or dim_porte
        sec_cnaes_cnt = int(ext.get("secondary_cnaes_count", dim_sec_cnt) or 0)

        addr_key = ext.get("addr_key")
        addr_roots_cnt = len(addr_to_roots[addr_key]) if addr_key in addr_to_roots else 1
        phone_key = ext.get("phone_key")
        phone_roots_cnt = len(phone_to_roots[phone_key]) if phone_key in phone_to_roots else 1

        is_young = age_at_first is not None and age_at_first <= 730
        is_cap_mismatch = ratio is not None and ratio >= 50.0 and tot >= 1_000_000.0
        shared_p_set = shared_partners_by_cnpj.get(cnpj, set())
        shared_p_cnt = len(shared_p_set)
        shared_peer_cnt = len(shared_peers_by_cnpj.get(cnpj, set()))
        is_shared = shared_peer_cnt >= 1
        has_pre_pay_partner = False
        if is_shared and first_ym:
            for mid6, p_name in shared_p_set:
                eym = partner_entry_by_edge.get((cnpj, mid6, p_name))
                if eym is not None and eym <= first_ym:
                    has_pre_pay_partner = True
                    break

        is_crit_status = rfb_status in {"INAPTA", "SUSPENSA"}
        rfb_timing: str | None = None
        if is_crit_status:
            status_ym = _to_ym(rfb_status_date)
            if status_ym and last_ym:
                if last_ym > status_ym:
                    rfb_timing = "paid_after_rfb_status"
                elif last_ym == status_ym:
                    rfb_timing = "paid_same_month_as_status"
                else:
                    rfb_timing = "status_after_last_payment"

        is_shared_addr = addr_roots_cnt >= 2
        is_shared_phone = phone_roots_cnt >= 2
        is_umbrella = (
            sec_cnaes_cnt >= 30
            and porte in {"MICRO EMPRESA", "EMPRESA DE PEQUENO PORTE"}
        )
        is_single_parl = meta["distinct_parliamentarians"] == 1 and tot >= 2_000_000.0

        sanc_info = sanction_by_cnpj.get(cnpj)
        has_sanc = sanc_info is not None
        sanc_regs = sanc_info[0] if sanc_info else None
        sanc_worst = sanc_info[1] if sanc_info else None
        sanc_start = sanc_info[2] if sanc_info else None
        sanc_first_seen = sanc_info[3] if sanc_info else None
        sanc_during_brl = sanc_info[4] if sanc_info else 0.0
        sanc_ceis_listed_brl = sanc_info[5] if sanc_info else 0.0
        has_camp = bool(meta["has_campaign_link"])

        flags_total = (
            int(has_sanc)
            + int(is_crit_status)
            + int(is_young)
            + int(is_cap_mismatch)
            + int(is_shared)
            + int(is_shared_addr)
            + int(is_shared_phone)
            + int(is_umbrella)
            + int(is_single_parl)
            + int(has_camp)
        )

        notes: list[str] = []
        if has_sanc and sanc_regs:
            if sanc_worst == "during_active_sanction":
                notes.append(f"Pago durante inidoneidade ({sanc_regs})")
            elif sanc_worst == "paid_while_listed_in_ceis":
                notes.append(f"Pago enquanto listado ({sanc_regs})")
            elif sanc_worst == "sanctioned_after_payment":
                notes.append(f"Sanção posterior aos repasses ({sanc_regs})")
            else:
                notes.append(f"Sanção oficial ({sanc_regs})")
        if is_crit_status and rfb_status:
            reason_suffix = f" ({rfb_status_reason})" if rfb_status_reason else ""
            if rfb_timing == "paid_after_rfb_status":
                notes.append(f"Pago após RFB {rfb_status}{reason_suffix}")
            elif rfb_timing == "status_after_last_payment":
                notes.append(f"RFB {rfb_status} após repasses{reason_suffix}")
            else:
                notes.append(f"Situação RFB {rfb_status}{reason_suffix}")
        if is_cap_mismatch and ratio is not None and cap is not None:
            notes.append(
                f"Recebeu {ratio:,.0f}× o capital social ({_format_ptbr_compact_brl(cap)})"
                .replace(",", ".")
            )
        if is_young and age_at_first is not None:
            notes.append(f"Empresa aberta há {age_at_first} dias no 1º repasse")
        if is_shared:
            notes.append(
                f"{shared_p_cnt} sócio(s) em comum com outras {shared_peer_cnt} beneficiária(s)"
            )
        if is_shared_addr:
            notes.append(f"Endereço dividido com {addr_roots_cnt} raízes de CNPJ")
        if is_shared_phone:
            notes.append(f"Telefone dividido com {phone_roots_cnt} raízes de CNPJ")
        if is_umbrella:
            notes.append(f"ME/EPP guarda-chuva com {sec_cnaes_cnt} CNAEs secundários")
        if is_single_parl:
            notes.append("Dependência de parlamentar único (>= R$ 2 mi)")
        if has_camp:
            notes.append("Vínculo em campanha TSE 2022")

        flag_rows.append(
            {
                "cnpj": cnpj,
                "razao_social": meta["razao_social"],
                "uf": meta["uf"],
                "porte": porte,
                "rfb_status": rfb_status,
                "rfb_status_date": rfb_status_date,
                "rfb_status_reason": rfb_status_reason,
                "opening_date": meta["opening_date"],
                "first_payment_year": first_yr,
                "first_payment_ym": first_ym,
                "last_payment_ym": last_ym,
                "company_age_at_first_payment_days": age_at_first,
                "rfb_status_timing": rfb_timing,
                "share_capital_brl": cap,
                "secondary_cnaes_count": sec_cnaes_cnt,
                "total_received_brl": round(tot, 2),
                "received_to_capital_ratio": round(ratio, 2) if ratio is not None else None,
                "shared_partners_count": shared_p_cnt,
                "shared_peer_cnpjs_count": shared_peer_cnt,
                "has_pre_payment_shared_partner": has_pre_pay_partner,
                "shared_address_roots_count": addr_roots_cnt,
                "shared_phone_roots_count": phone_roots_cnt,
                "has_official_sanction": has_sanc,
                "sanction_registries": sanc_regs,
                "worst_sanction_temporal_status": sanc_worst,
                "sanction_start_date": sanc_start,
                "sanction_first_seen_date": sanc_first_seen,
                "amount_during_sanction_brl": round(sanc_during_brl, 2),
                "amount_while_listed_ceis_brl": round(sanc_ceis_listed_brl, 2),
                "has_campaign_link": has_camp,
                "is_young_company_flag": is_young,
                "is_capital_mismatch_flag": is_cap_mismatch,
                "is_shared_partner_flag": is_shared,
                "is_critical_rfb_status_flag": is_crit_status,
                "is_shared_address_flag": is_shared_addr,
                "is_shared_phone_flag": is_shared_phone,
                "is_umbrella_cnae_flag": is_umbrella,
                "is_single_parliamentarian_flag": is_single_parl,
                "red_flags_count": flags_total,
                "flag_summary_ptbr": " · ".join(notes) if notes else "Sem alerta cadastral crítico",
                "distinct_parliamentarians": meta["distinct_parliamentarians"],
                "pagerank": round(meta["pagerank"], 6),
            }
        )

    flag_rows.sort(key=lambda r: (r["red_flags_count"], r["total_received_brl"]), reverse=True)

    clusters_df = (
        pl.DataFrame(cluster_rows, schema=_CLUSTERS_SCHEMA)
        if cluster_rows
        else pl.DataFrame(schema=_CLUSTERS_SCHEMA)
    )
    flags_df = (
        pl.DataFrame(flag_rows, schema=_FLAGS_SCHEMA)
        if flag_rows
        else pl.DataFrame(schema=_FLAGS_SCHEMA)
    )

    c_cnt = _write_feature_table(
        db_manager,
        clusters_df,
        table_name="shared_partner_clusters",
        parquet_path=settings.features_dir / "shared_partner_clusters.parquet",
    )
    f_cnt = _write_feature_table(
        db_manager,
        flags_df,
        table_name="supplier_corporate_flags",
        parquet_path=settings.features_dir / "supplier_corporate_flags.parquet",
    )
    logger.info(
        "Built corporate red flags: %d suppliers evaluated, %d shared masked-CPF QSA clusters.",
        f_cnt,
        c_cnt,
    )
    return {
        "features.shared_partner_clusters": c_cnt,
        "features.supplier_corporate_flags": f_cnt,
    }
