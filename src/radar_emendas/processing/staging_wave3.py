"""Wave 3 Raw-to-Staging ETL pipelines (RFB CNPJ/QSA/CNAEs and TSE campaign finance)."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.normalization import (
    normalize_cnpj,
    normalize_text,
    parse_brl_amount,
)
from radar_emendas.processing.staging import _TARGET_TSE_OFFICES

logger = logging.getLogger(__name__)

_MASKED_CPF_RE = re.compile(r"^\*+(\d{6})\*+$")
_DIGITS_RE = re.compile(r"\D+")


def extract_cpf_middle6(value: str | None) -> str | None:
    """Extract the 6 unmasked middle digits from a masked RFB CPF or full 11-digit CPF.

    Receita Federal QSA masks partner CPFs as `***123456**`; TSE campaign finance stores
    full 11-digit CPFs (`00012345600`). Extracting the middle 6 digits enables safe
    probabilistic matching when paired with normalized partner name.
    """
    if not value:
        return None
    text = str(value).strip()
    masked = _MASKED_CPF_RE.match(text)
    if masked:
        return masked.group(1)
    digits = _DIGITS_RE.sub("", text)
    if len(digits) == 11:
        return digits[3:9]
    return None


def stage_rfb_cnpj(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize RFB CNPJ JSONL into company, all-CNAEs, and QSA Parquet tables."""
    jsonl_path = raw_dir / "rfb" / "cnpj_enriched.jsonl"
    if not jsonl_path.exists():
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    companies: list[dict[str, Any]] = []
    cnaes: list[dict[str, Any]] = []
    qsa_rows: list[dict[str, Any]] = []

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            cnpj = normalize_cnpj(rec.get("cnpj"))
            if not cnpj:
                continue

            primary_code = str(rec.get("cnae_fiscal") or "").strip() or None
            primary_desc = str(rec.get("cnae_fiscal_descricao") or "").strip() or None
            secondary_list = rec.get("cnaes_secundarios") or []

            companies.append(
                {
                    "cnpj": cnpj,
                    "razao_social": str(rec.get("razao_social") or "").strip() or None,
                    "opening_date": str(rec.get("data_inicio_atividade") or "").strip() or None,
                    "share_capital_brl": parse_brl_amount(rec.get("capital_social")),
                    "porte": str(rec.get("porte") or "").strip() or None,
                    "uf": str(rec.get("uf") or "").strip().upper() or None,
                    "municipality_raw": str(rec.get("municipio") or "").strip() or None,
                    "primary_cnae_code": primary_code,
                    "primary_cnae_desc": primary_desc,
                    "secondary_cnaes_count": len(secondary_list),
                }
            )

            if primary_code or primary_desc:
                cnaes.append(
                    {
                        "cnpj": cnpj,
                        "cnae_code": primary_code or "",
                        "cnae_description": primary_desc or "",
                        "is_primary": True,
                    }
                )
            for sec in secondary_list:
                if not isinstance(sec, dict):
                    continue
                sec_code = str(sec.get("codigo") or "").strip()
                sec_desc = str(sec.get("descricao") or "").strip()
                if sec_code or sec_desc:
                    cnaes.append(
                        {
                            "cnpj": cnpj,
                            "cnae_code": sec_code,
                            "cnae_description": sec_desc,
                            "is_primary": False,
                        }
                    )

            for partner in rec.get("qsa") or []:
                if not isinstance(partner, dict):
                    continue
                partner_name = str(partner.get("nome_socio") or "").strip()
                doc_raw = str(partner.get("cnpj_cpf_do_socio") or "").strip()
                digits = _DIGITS_RE.sub("", doc_raw)
                partner_cnpj = (
                    normalize_cnpj(digits) if len(digits) == 14 and "*" not in doc_raw else None
                )
                qsa_rows.append(
                    {
                        "cnpj": cnpj,
                        "partner_name": partner_name or None,
                        "partner_name_norm": normalize_text(partner_name) or None,
                        "partner_doc_raw": doc_raw or None,
                        "partner_cpf_middle6": extract_cpf_middle6(doc_raw),
                        "partner_cnpj": partner_cnpj,
                        "qualification": str(partner.get("qualificacao_socio") or "").strip()
                        or None,
                        "entry_date": str(partner.get("data_entrada_sociedade") or "").strip()
                        or None,
                    }
                )

    comp_df = pl.DataFrame(
        companies,
        schema={
            "cnpj": pl.String,
            "razao_social": pl.String,
            "opening_date": pl.String,
            "share_capital_brl": pl.Float64,
            "porte": pl.String,
            "uf": pl.String,
            "municipality_raw": pl.String,
            "primary_cnae_code": pl.String,
            "primary_cnae_desc": pl.String,
            "secondary_cnaes_count": pl.Int32,
        },
    )
    cnae_df = pl.DataFrame(
        cnaes,
        schema={
            "cnpj": pl.String,
            "cnae_code": pl.String,
            "cnae_description": pl.String,
            "is_primary": pl.Boolean,
        },
    )
    qsa_df = pl.DataFrame(
        qsa_rows,
        schema={
            "cnpj": pl.String,
            "partner_name": pl.String,
            "partner_name_norm": pl.String,
            "partner_doc_raw": pl.String,
            "partner_cpf_middle6": pl.String,
            "partner_cnpj": pl.String,
            "qualification": pl.String,
            "entry_date": pl.String,
        },
    )

    comp_df.write_parquet(staging_dir / "rfb_companies.parquet")
    cnae_df.write_parquet(staging_dir / "rfb_cnaes.parquet")
    qsa_df.write_parquet(staging_dir / "rfb_qsa.parquet")
    logger.info(
        "Staged RFB enrichment: %d companies, %d CNAEs, %d QSA partners.",
        comp_df.height,
        cnae_df.height,
        qsa_df.height,
    )
    return {
        "rfb_companies": comp_df.height,
        "rfb_cnaes": cnae_df.height,
        "rfb_qsa": qsa_df.height,
    }


def _classify_tse_campaign_member(filename: str) -> str | None:
    lower = filename.lower()
    if not lower.endswith(".csv"):
        return None
    if lower.endswith("_brasil.csv") or "_zz.csv" in lower:
        return None
    if "receitas_candidatos_" in lower and "doador_originario" not in lower:
        return "donor"
    if "despesas_contratadas_candidatos_" in lower:
        return "supplier"
    return None


def stage_tse_campaign(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Aggregate TSE campaign revenues (donors) and expenses (suppliers) into Parquet."""
    tse_dir = raw_dir / "tse_campaign"
    zip_files = sorted(tse_dir.glob("prestacao_contas_*.zip")) if tse_dir.exists() else []
    if not zip_files:
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    # Key: (year, role, cand_norm, uf, party, cnpj, cpf_mid6, counterparty_norm)
    totals: dict[tuple[int, str, str, str, str, str | None, str | None, str], list[Any]] = (
        defaultdict(lambda: [0.0, 0])
    )

    for zip_path in zip_files:
        with zipfile.ZipFile(zip_path, "r") as archive:
            for member in archive.namelist():
                role = _classify_tse_campaign_member(member)
                if role is None:
                    continue
                with archive.open(member, "r") as raw_stream:
                    text_stream = io.TextIOWrapper(raw_stream, encoding="latin-1", errors="replace")
                    reader = csv.DictReader(text_stream, delimiter=";")
                    for rec in reader:
                        office = normalize_text(rec.get("DS_CARGO"))
                        if office not in _TARGET_TSE_OFFICES:
                            continue
                        year_raw = rec.get("AA_ELEICAO") or rec.get("ANO_ELEICAO") or ""
                        year_str = str(year_raw).strip()
                        if not year_str.isdigit():
                            continue
                        cand_norm = normalize_text(rec.get("NM_CANDIDATO"))
                        if not cand_norm:
                            continue
                        uf = str(rec.get("SG_UF") or "").strip().upper()
                        party = str(rec.get("SG_PARTIDO") or "").strip().upper()

                        if role == "donor":
                            doc_raw = str(rec.get("NR_CPF_CNPJ_DOADOR") or "").strip()
                            name_candidates = (rec.get("NM_DOADOR_RFB"), rec.get("NM_DOADOR"))
                            amount = parse_brl_amount(rec.get("VR_RECEITA"))
                        else:
                            doc_raw = str(rec.get("NR_CPF_CNPJ_FORNECEDOR") or "").strip()
                            name_candidates = (
                                rec.get("NM_FORNECEDOR_RFB"),
                                rec.get("NM_FORNECEDOR"),
                            )
                            amount = parse_brl_amount(rec.get("VR_DESPESA_CONTRATADA"))

                        cp_name = next(
                            (
                                cand
                                for raw_name in name_candidates
                                if (cand := normalize_text(raw_name))
                                not in {"", "NULO", "NE", "NAO DIVULGAVEL"}
                            ),
                            "",
                        )
                        if amount <= 0.0 or not cp_name:
                            continue
                        digits = _DIGITS_RE.sub("", doc_raw)
                        cp_cnpj = normalize_cnpj(digits) if len(digits) == 14 else None
                        cp_mid6 = extract_cpf_middle6(digits) if len(digits) == 11 else None
                        if cp_cnpj is None and cp_mid6 is None:
                            continue

                        key = (
                            int(year_str),
                            role,
                            cand_norm,
                            uf,
                            party,
                            cp_cnpj,
                            cp_mid6,
                            cp_name,
                        )
                        bucket = totals[key]
                        bucket[0] += amount
                        bucket[1] += 1

    rows: list[dict[str, Any]] = [
        {
            "election_year": key[0],
            "link_role": key[1],
            "candidate_name_norm": key[2],
            "candidate_uf": key[3] or None,
            "party": key[4] or None,
            "counterparty_cnpj": key[5],
            "counterparty_cpf_middle6": key[6],
            "counterparty_name_norm": key[7],
            "total_amount_brl": round(vals[0], 2),
            "tx_count": int(vals[1]),
        }
        for key, vals in totals.items()
    ]

    df = pl.DataFrame(
        rows,
        schema={
            "election_year": pl.Int32,
            "link_role": pl.String,
            "candidate_name_norm": pl.String,
            "candidate_uf": pl.String,
            "party": pl.String,
            "counterparty_cnpj": pl.String,
            "counterparty_cpf_middle6": pl.String,
            "counterparty_name_norm": pl.String,
            "total_amount_brl": pl.Float64,
            "tx_count": pl.Int32,
        },
    )
    df.write_parquet(staging_dir / "tse_campaign_links.parquet")
    logger.info("Staged %d TSE campaign finance links.", df.height)
    return {"tse_campaign_links": df.height}


def run_wave3_staging_pipeline(settings: Settings) -> dict[str, int]:
    """Run all available Wave 3 raw-to-staging transformations."""
    settings.ensure_directories()
    counts: dict[str, int] = {}
    counts.update(stage_rfb_cnpj(settings.raw_dir, settings.staging_dir))
    counts.update(stage_tse_campaign(settings.raw_dir, settings.staging_dir))
    return counts
