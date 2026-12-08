"""Wave 2 Raw-to-Staging ETL pipelines (workplans, executors, and PNCP contracts)."""

from __future__ import annotations

import csv
import io
import json
import logging
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.normalization import (
    build_municipality_key,
    normalize_cnpj,
    normalize_ibge_code,
    normalize_text,
    parse_brl_amount,
)
from radar_emendas.processing.staging import _find_csv_column, _load_municipality_lookup

logger = logging.getLogger(__name__)


def _read_jsonl(file_path: Path) -> Iterable[dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def _as_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().upper() in {"S", "SIM", "TRUE", "1", "Y", "YES"}


def stage_cgu_workplans(
    raw_dir: Path,
    staging_dir: Path,
    *,
    fiscal_years: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Normalize CGU Special Transfers workplans CSV into Parquet."""
    zip_path = raw_dir / "cgu" / "emendas_parlamentares_unico.zip"
    if not zip_path.exists():
        return {}

    key_to_ibge, _ = _load_municipality_lookup(staging_dir)
    year_filter = set(fiscal_years) if fiscal_years else None
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        pt_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith("planodetrabalhotransferenciasespeciais.csv")
        ]
        if not pt_members:
            return {}

        staging_dir.mkdir(parents=True, exist_ok=True)
        for member in pt_members:
            with archive.open(member, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="latin-1", errors="replace")
                reader = csv.DictReader(text_stream, delimiter=";")
                if not reader.fieldnames:
                    continue
                norm_headers = {normalize_text(col): col for col in reader.fieldnames}
                col_code = _find_csv_column(norm_headers, ("EMENDA PARLAMENTAR",))
                col_author = _find_csv_column(norm_headers, ("AUTOR DA EMENDA",))
                col_wp_status = _find_csv_column(
                    norm_headers, ("SITUACAO DO PLANO DE TRABALHO",)
                )
                col_cnpj = _find_csv_column(norm_headers, ("CNPJ DO BENEFICIARIO",))
                col_benef = _find_csv_column(norm_headers, ("BENEFICIARIO",))
                col_uf = _find_csv_column(norm_headers, ("UF DO BENEFICIARIO", "UF"))
                col_plan = _find_csv_column(norm_headers, ("PLANO DE ACAO",))
                col_plan_status = _find_csv_column(norm_headers, ("SITUACAO DO PLANO DE ACAO",))
                col_obj = _find_csv_column(norm_headers, ("DETALHAMENTO DO OBJETO",))
                col_val = _find_csv_column(norm_headers, ("VALOR",))

                for rec in reader:
                    code_val = str(rec.get(col_code, "")).strip() if col_code else ""
                    plan_val = str(rec.get(col_plan, "")).strip() if col_plan else ""
                    year_str = code_val[:4] if len(code_val) >= 4 and code_val[:4].isdigit() else ""
                    if not year_str and "/" in plan_val:
                        tail = plan_val.split("/")[-1].strip()
                        if tail.isdigit() and len(tail) == 4:
                            year_str = tail
                    year = int(year_str) if year_str else None
                    if year_filter is not None and (year is None or year not in year_filter):
                        continue

                    uf_raw = str(rec.get(col_uf, "")).strip().upper() if col_uf else ""
                    uf = uf_raw if len(uf_raw) == 2 else None
                    benef_name = str(rec.get(col_benef, "")).strip() if col_benef else ""
                    muni_key = build_municipality_key(benef_name, uf) if benef_name and uf else None
                    ibge_code = key_to_ibge.get(muni_key) if muni_key else None
                    author_name = str(rec.get(col_author, "")).strip() if col_author else ""

                    rows.append(
                        {
                            "fiscal_year": year,
                            "amendment_code": code_val or None,
                            "author_name": author_name or None,
                            "author_name_norm": normalize_text(author_name) or None,
                            "plan_code": plan_val or None,
                            "plan_status": (
                                str(rec.get(col_plan_status, "")).strip()
                                if col_plan_status
                                else None
                            )
                            or None,
                            "workplan_status": (
                                str(rec.get(col_wp_status, "")).strip() if col_wp_status else None
                            )
                            or None,
                            "beneficiary_cnpj": normalize_cnpj(rec.get(col_cnpj))
                            if col_cnpj
                            else None,
                            "beneficiary_name": benef_name or None,
                            "uf": uf,
                            "ibge_code": ibge_code,
                            "object_text": (
                                str(rec.get(col_obj, "")).strip() if col_obj else None
                            )
                            or None,
                            "amount_brl": parse_brl_amount(rec.get(col_val) if col_val else 0.0),
                        }
                    )

    df = pl.DataFrame(
        rows,
        schema={
            "fiscal_year": pl.Int32,
            "amendment_code": pl.String,
            "author_name": pl.String,
            "author_name_norm": pl.String,
            "plan_code": pl.String,
            "plan_status": pl.String,
            "workplan_status": pl.String,
            "beneficiary_cnpj": pl.String,
            "beneficiary_name": pl.String,
            "uf": pl.String,
            "ibge_code": pl.String,
            "object_text": pl.String,
            "amount_brl": pl.Float64,
        },
    )
    df.write_parquet(staging_dir / "cgu_workplans.parquet")
    logger.info("Staged %d CGU Emendas Pix workplan records.", df.height)
    return {"cgu_workplans": df.height}


def stage_transferegov_workplans(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize Transferegov workplans and executors JSONL into Parquet."""
    tfe_raw = raw_dir / "transferegov"
    if not tfe_raw.exists():
        return {}
    staging_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    wp_path = tfe_raw / "planos_trabalho_especiais.jsonl"
    if wp_path.exists():
        wp_rows: list[dict[str, Any]] = []
        for rec in _read_jsonl(wp_path):
            months_raw = rec.get("prazo_execucao_meses_plano_trabalho")
            try:
                months_val = int(months_raw) if months_raw is not None else None
            except (TypeError, ValueError):
                months_val = None
            wp_rows.append(
                {
                    "workplan_id": str(rec.get("id_plano_trabalho") or ""),
                    "plan_id": str(rec.get("id_plano_acao") or "") or None,
                    "workplan_status": str(rec.get("situacao_plano_trabalho") or "") or None,
                    "start_date": str(rec.get("data_inicio_execucao_plano_trabalho") or "") or None,
                    "end_date": str(rec.get("data_fim_execucao_plano_trabalho") or "") or None,
                    "execution_months": months_val,
                    "has_delay_justification": _as_bool_flag(
                        rec.get("ind_justificativa_prorrogacao_atraso_pt")
                    ),
                    "has_paralysis_justification": _as_bool_flag(
                        rec.get("ind_justificativa_prorrogacao_paralizacao_pt")
                    ),
                    "paralysis_justification_text": (
                        str(rec.get("justificativa_prorrogacao_paralizacao_pt") or "") or None
                    ),
                }
            )
        wp_df = pl.DataFrame(
            wp_rows,
            schema={
                "workplan_id": pl.String,
                "plan_id": pl.String,
                "workplan_status": pl.String,
                "start_date": pl.String,
                "end_date": pl.String,
                "execution_months": pl.Int32,
                "has_delay_justification": pl.Boolean,
                "has_paralysis_justification": pl.Boolean,
                "paralysis_justification_text": pl.String,
            },
        )
        wp_df.write_parquet(staging_dir / "transferegov_workplans.parquet")
        counts["transferegov_workplans"] = wp_df.height
        logger.info("Staged %d Transferegov workplans.", wp_df.height)

    exec_path = tfe_raw / "executores_especiais.jsonl"
    if exec_path.exists():
        ex_rows: list[dict[str, Any]] = []
        for rec in _read_jsonl(exec_path):
            custeio = parse_brl_amount(rec.get("vl_custeio_executor"))
            investimento = parse_brl_amount(rec.get("vl_investimento_executor"))
            ex_rows.append(
                {
                    "executor_id": str(rec.get("id_executor") or ""),
                    "plan_id": str(rec.get("id_plano_acao") or "") or None,
                    "executor_cnpj": normalize_cnpj(rec.get("cnpj_executor")),
                    "executor_name": str(rec.get("nome_executor") or "").strip() or None,
                    "object_text": str(rec.get("objeto_executor") or "").strip() or None,
                    "amount_custeio_brl": custeio,
                    "amount_investimento_brl": investimento,
                    "amount_total_brl": custeio + investimento,
                }
            )
        ex_df = pl.DataFrame(
            ex_rows,
            schema={
                "executor_id": pl.String,
                "plan_id": pl.String,
                "executor_cnpj": pl.String,
                "executor_name": pl.String,
                "object_text": pl.String,
                "amount_custeio_brl": pl.Float64,
                "amount_investimento_brl": pl.Float64,
                "amount_total_brl": pl.Float64,
            },
        )
        ex_df.write_parquet(staging_dir / "transferegov_executors.parquet")
        counts["transferegov_executors"] = ex_df.height
        logger.info("Staged %d Transferegov executors.", ex_df.height)

    return counts


def _nested_get(record: Mapping[str, Any], *keys: str) -> Any:
    current: Any = record
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def stage_pncp_contracts(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize PNCP JSONL contract snapshots into Parquet."""
    pncp_raw = raw_dir / "pncp"
    jsonl_files = sorted(pncp_raw.glob("contratos_*.jsonl")) if pncp_raw.exists() else []
    if not jsonl_files:
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    key_to_ibge, _ = _load_municipality_lookup(staging_dir)
    rows: list[dict[str, Any]] = []

    for file_path in jsonl_files:
        for rec in _read_jsonl(file_path):
            org_cnpj = normalize_cnpj(
                _nested_get(rec, "orgaoEntidade", "cnpj") or rec.get("cnpjOrgao")
            )
            org_name = str(
                _nested_get(rec, "orgaoEntidade", "razaoSocial") or ""
            ).strip() or None
            uf = str(_nested_get(rec, "unidadeOrgao", "ufSigla") or "").strip().upper() or None
            muni_name = str(_nested_get(rec, "unidadeOrgao", "municipioNome") or "").strip()
            ibge_code = normalize_ibge_code(_nested_get(rec, "unidadeOrgao", "codigoIbge"))
            if not ibge_code and muni_name and uf:
                muni_key = build_municipality_key(muni_name, uf)
                if muni_key:
                    ibge_code = key_to_ibge.get(muni_key)

            supplier_doc = str(rec.get("niFornecedor") or "").strip() or None
            supplier_cnpj = (
                normalize_cnpj(supplier_doc)
                if supplier_doc and len("".join(ch for ch in supplier_doc if ch.isdigit())) == 14
                else None
            )
            year_raw = rec.get("anoContrato")
            signed_date = str(rec.get("dataAssinatura") or "").strip() or None
            if year_raw is None and signed_date and len(signed_date) >= 4:
                year_raw = signed_date[:4]
            try:
                fiscal_year = int(year_raw) if year_raw is not None else None
            except (TypeError, ValueError):
                fiscal_year = None

            value_raw = rec.get("valorGlobal")
            if value_raw is None:
                value_raw = rec.get("valorInicial")
            contract_value = parse_brl_amount(value_raw)
            contract_id = str(
                rec.get("numeroControlePNCP") or rec.get("sequencialContrato") or ""
            ).strip()
            modality = str(_nested_get(rec, "modalidade", "nome") or rec.get("tipoContrato") or "")

            rows.append(
                {
                    "contract_id": contract_id,
                    "fiscal_year": fiscal_year,
                    "org_cnpj": org_cnpj,
                    "org_name": org_name,
                    "uf": uf,
                    "ibge_code": ibge_code,
                    "supplier_doc": supplier_doc,
                    "supplier_cnpj": supplier_cnpj,
                    "supplier_name": str(rec.get("nomeRazaoSocialFornecedor") or "").strip()
                    or None,
                    "object_text": str(rec.get("objetoContrato") or "").strip() or None,
                    "contract_value_brl": contract_value,
                    "signed_date": signed_date,
                    "modality": modality or None,
                }
            )

    df = pl.DataFrame(
        rows,
        schema={
            "contract_id": pl.String,
            "fiscal_year": pl.Int32,
            "org_cnpj": pl.String,
            "org_name": pl.String,
            "uf": pl.String,
            "ibge_code": pl.String,
            "supplier_doc": pl.String,
            "supplier_cnpj": pl.String,
            "supplier_name": pl.String,
            "object_text": pl.String,
            "contract_value_brl": pl.Float64,
            "signed_date": pl.String,
            "modality": pl.String,
        },
    )
    df.write_parquet(staging_dir / "pncp_contracts.parquet")
    logger.info("Staged %d PNCP contract records.", df.height)
    return {"pncp_contracts": df.height}


def run_wave2_staging_pipeline(
    settings: Settings,
    *,
    fiscal_years: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Run all available Wave 2 raw-to-staging transformations."""
    settings.ensure_directories()
    counts: dict[str, int] = {}
    counts.update(
        stage_cgu_workplans(settings.raw_dir, settings.staging_dir, fiscal_years=fiscal_years)
    )
    counts.update(stage_transferegov_workplans(settings.raw_dir, settings.staging_dir))
    counts.update(stage_pncp_contracts(settings.raw_dir, settings.staging_dir))
    return counts
