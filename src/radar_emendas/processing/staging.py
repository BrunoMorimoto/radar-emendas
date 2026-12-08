"""Raw-to-Staging ETL pipelines producing clean, typed Parquet datasets via Polars."""

from __future__ import annotations

import csv
import io
import json
import logging
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.normalization import (
    build_municipality_key,
    clean_municipality_name,
    normalize_cnpj,
    normalize_ibge_code,
    normalize_text,
    parse_brl_amount,
)

logger = logging.getLogger(__name__)

_TARGET_TSE_OFFICES: frozenset[str] = frozenset(
    {
        "DEPUTADO FEDERAL",
        "SENADOR",
        "1O SUPLENTE",
        "2O SUPLENTE",
        "1 SUPLENTE",
        "2 SUPLENTE",
    }
)


def _first_present(record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def _read_jsonl(file_path: Path) -> Iterable[dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def _parse_ibge_population_series(json_path: Path) -> list[dict[str, Any]]:
    """Parse IBGE v3 Agregados payload into `(ibge_code, year, population)` rows."""
    if not json_path.exists():
        return []
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for variable_block in payload:
        for resultado in variable_block.get("resultados", []):
            for serie_entry in resultado.get("series", []):
                localidade = serie_entry.get("localidade", {})
                ibge_code = normalize_ibge_code(localidade.get("id"))
                if not ibge_code:
                    continue
                for year_str, pop_val in serie_entry.get("serie", {}).items():
                    if not str(year_str).isdigit():
                        continue
                    try:
                        pop_int = int(float(str(pop_val).replace(",", ".")))
                    except (TypeError, ValueError):
                        continue
                    if pop_int > 0:
                        rows.append(
                            {
                                "ibge_code": ibge_code,
                                "year": int(year_str),
                                "population": pop_int,
                            }
                        )
    return rows


def stage_ibge(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Transform IBGE localities and population series into clean Parquet tables."""
    ibge_raw = raw_dir / "ibge"
    localities_path = ibge_raw / "municipios.json"
    if not localities_path.exists():
        logger.warning("IBGE raw localities not found at %s; skipping IBGE stage.", localities_path)
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    raw_municipalities = json.loads(localities_path.read_text(encoding="utf-8"))

    pop_rows = _parse_ibge_population_series(ibge_raw / "populacao_censo_2022.json")
    pop_rows.extend(_parse_ibge_population_series(ibge_raw / "populacao_estimativas.json"))

    pop_by_ibge_year: dict[tuple[str, int], int] = {}
    for row in pop_rows:
        pop_by_ibge_year[(row["ibge_code"], row["year"])] = row["population"]

    annual_records = [
        {"ibge_code": code, "year": year, "population": population}
        for (code, year), population in sorted(pop_by_ibge_year.items())
    ]
    annual_df = pl.DataFrame(
        annual_records,
        schema={"ibge_code": pl.String, "year": pl.Int32, "population": pl.Int64},
    )
    annual_path = staging_dir / "ibge_population_annual.parquet"
    annual_df.write_parquet(annual_path)

    latest_pop: dict[str, tuple[int, int]] = {}
    pop_2022_map: dict[str, int] = {}
    for code, year, pop in (
        (r["ibge_code"], r["year"], r["population"]) for r in annual_records
    ):
        if year == 2022:
            pop_2022_map[code] = pop
        prev = latest_pop.get(code)
        if prev is None or year > prev[0]:
            latest_pop[code] = (year, pop)

    muni_records: list[dict[str, Any]] = []
    for item in raw_municipalities:
        ibge_code = normalize_ibge_code(item.get("id"))
        if not ibge_code:
            continue
        uf_obj = (
            item.get("microrregiao", {}).get("mesorregiao", {}).get("UF", {})
            if isinstance(item.get("microrregiao"), dict)
            else {}
        )
        if not uf_obj:
            uf_obj = (
                item.get("regiao-imediata", {})
                .get("regiao-intermediaria", {})
                .get("UF", {})
                if isinstance(item.get("regiao-imediata"), dict)
                else {}
            )
        uf = str(uf_obj.get("sigla", "")).upper()
        uf_name = str(uf_obj.get("nome", ""))
        region = str(uf_obj.get("regiao", {}).get("nome", ""))
        name = str(item.get("nome", ""))
        latest_year, latest_value = latest_pop.get(ibge_code, (None, None))
        muni_records.append(
            {
                "ibge_code": ibge_code,
                "municipality_name": name,
                "municipality_name_norm": clean_municipality_name(name, uf),
                "uf": uf,
                "uf_name": uf_name,
                "region": region,
                "municipality_key": build_municipality_key(name, uf),
                "population_2022": pop_2022_map.get(ibge_code),
                "population_latest": latest_value,
                "population_latest_year": latest_year,
            }
        )

    muni_df = pl.DataFrame(
        muni_records,
        schema={
            "ibge_code": pl.String,
            "municipality_name": pl.String,
            "municipality_name_norm": pl.String,
            "uf": pl.String,
            "uf_name": pl.String,
            "region": pl.String,
            "municipality_key": pl.String,
            "population_2022": pl.Int64,
            "population_latest": pl.Int64,
            "population_latest_year": pl.Int32,
        },
    )
    muni_df.write_parquet(staging_dir / "ibge_municipalities.parquet")
    logger.info(
        "Staged %d IBGE municipalities and %d annual population rows.",
        muni_df.height,
        annual_df.height,
    )
    return {
        "ibge_municipalities": muni_df.height,
        "ibge_population_annual": annual_df.height,
    }


def stage_legislature(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize Camara dos Deputados and Senado Federal registries into one Parquet."""
    leg_raw = raw_dir / "legislature"
    if not leg_raw.exists():
        return {}
    staging_dir.mkdir(parents=True, exist_ok=True)

    by_key: dict[tuple[str, str], dict[str, Any]] = {}

    camara_path = leg_raw / "camara_deputados.jsonl"
    if camara_path.exists():
        for rec in _read_jsonl(camara_path):
            parl_id = str(rec.get("id", "")).strip()
            if not parl_id:
                continue
            key = ("CAMARA", parl_id)
            legislature_num = rec.get("idLegislatura")
            existing = by_key.get(key)
            if existing is None:
                name = str(rec.get("nome", "")).strip()
                by_key[key] = {
                    "parliamentarian_id": f"CAMARA:{parl_id}",
                    "source_id": parl_id,
                    "chamber": "CAMARA",
                    "name": name,
                    "full_name": name,
                    "name_norm": normalize_text(name),
                    "party": str(rec.get("siglaPartido") or "").upper() or None,
                    "uf": str(rec.get("siglaUf") or "").upper() or None,
                    "legislatures": {int(legislature_num)} if legislature_num else set(),
                }
            else:
                if legislature_num:
                    existing["legislatures"].add(int(legislature_num))
                if rec.get("siglaPartido"):
                    existing["party"] = str(rec["siglaPartido"]).upper()
                if rec.get("siglaUf"):
                    existing["uf"] = str(rec["siglaUf"]).upper()

    for senado_file in sorted(leg_raw.glob("senado_legislaturas_*.json")):
        payload = json.loads(senado_file.read_text(encoding="utf-8"))
        parls = (
            payload.get("ListaParlamentarLegislatura", {})
            .get("Parlamentares", {})
            .get("Parlamentar", [])
        )
        if isinstance(parls, dict):
            parls = [parls]
        for rec in parls:
            ident = rec.get("IdentificacaoParlamentar", {})
            parl_id = str(ident.get("CodigoParlamentar", "")).strip()
            if not parl_id:
                continue
            mandatos = rec.get("Mandatos", {}).get("Mandato", [])
            if isinstance(mandatos, dict):
                mandatos = [mandatos]
            uf: str | None = None
            legs: set[int] = set()
            for mandato in mandatos:
                if mandato.get("UfParlamentar"):
                    uf = str(mandato["UfParlamentar"]).upper()
                for leg_field in ("PrimeiraLegislaturaDoMandato", "SegundaLegislaturaDoMandato"):
                    leg_num = mandato.get(leg_field, {}).get("NumeroLegislatura")
                    if leg_num and str(leg_num).isdigit():
                        legs.add(int(leg_num))
            name = str(ident.get("NomeParlamentar", "")).strip()
            full_name = str(ident.get("NomeCompletoParlamentar") or name).strip()
            key = ("SENADO", parl_id)
            by_key[key] = {
                "parliamentarian_id": f"SENADO:{parl_id}",
                "source_id": parl_id,
                "chamber": "SENADO",
                "name": name,
                "full_name": full_name,
                "name_norm": normalize_text(name),
                "party": str(ident.get("SiglaPartidoParlamentar") or "").upper() or None,
                "uf": uf or str(ident.get("UfParlamentar") or "").upper() or None,
                "legislatures": legs,
            }

    if not by_key:
        return {}

    records = [
        {
            **row,
            "legislatures": ",".join(str(x) for x in sorted(row["legislatures"])),
        }
        for row in by_key.values()
    ]
    df = pl.DataFrame(
        records,
        schema={
            "parliamentarian_id": pl.String,
            "source_id": pl.String,
            "chamber": pl.String,
            "name": pl.String,
            "full_name": pl.String,
            "name_norm": pl.String,
            "party": pl.String,
            "uf": pl.String,
            "legislatures": pl.String,
        },
    )
    df.write_parquet(staging_dir / "parliamentarians.parquet")
    logger.info("Staged %d federal parliamentarians.", df.height)
    return {"parliamentarians": df.height}


def _load_municipality_lookup(
    staging_dir: Path,
) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Return `(municipality_key -> ibge_code, ibge_code -> (uf, municipality_name))`."""
    muni_path = staging_dir / "ibge_municipalities.parquet"
    if not muni_path.exists():
        return {}, {}
    df = pl.read_parquet(
        muni_path,
        columns=["ibge_code", "municipality_key", "uf", "municipality_name"],
    )
    key_to_ibge: dict[str, str] = {}
    ibge_to_meta: dict[str, tuple[str, str]] = {}
    for row in df.iter_rows(named=True):
        code = row["ibge_code"]
        ibge_to_meta[code] = (row["uf"], row["municipality_name"])
        if row["municipality_key"]:
            key_to_ibge[row["municipality_key"]] = code
    return key_to_ibge, ibge_to_meta


def stage_transferegov(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize Transferegov Special Transfers (Emendas Pix) into Parquet."""
    tfe_raw = raw_dir / "transferegov"
    plan_files = sorted(tfe_raw.glob("planos_acao_especiais_*.jsonl"))
    if not plan_files:
        return {}
    staging_dir.mkdir(parents=True, exist_ok=True)
    key_to_ibge, _ = _load_municipality_lookup(staging_dir)

    beneficiaries: dict[str, dict[str, Any]] = {}
    benef_path = tfe_raw / "beneficiarios_especiais.jsonl"
    if benef_path.exists():
        for rec in _read_jsonl(benef_path):
            bid = _first_present(rec, ("id_beneficiario", "id"))
            if bid is not None:
                beneficiaries[str(bid)] = rec

    rows: list[dict[str, Any]] = []
    for plan_file in plan_files:
        for rec in _read_jsonl(plan_file):
            bid = rec.get("id_beneficiario")
            benef = beneficiaries.get(str(bid), {}) if bid is not None else {}

            beneficiary_cnpj = normalize_cnpj(
                _first_present(
                    rec,
                    ("cnpj_beneficiario_plano_acao", "cnpj_beneficiario"),
                )
                or _first_present(
                    benef,
                    ("cnpj_beneficiario", "numero_cnpj", "cnpj", "codigo_cnpj"),
                )
            )
            beneficiary_name = str(
                _first_present(
                    rec,
                    ("nome_beneficiario_plano_acao", "nome_beneficiario"),
                )
                or _first_present(
                    benef,
                    ("nome_beneficiario", "nome", "razao_social"),
                )
                or ""
            ).strip()
            uf = str(
                _first_present(
                    rec,
                    ("uf_beneficiario_plano_acao", "uf_beneficiario"),
                )
                or _first_present(
                    benef,
                    ("uf_beneficiario", "uf", "sigla_uf"),
                )
                or ""
            ).upper() or None

            ibge_code = normalize_ibge_code(
                _first_present(rec, ("codigo_ibge", "codigo_municipio_ibge"))
                or _first_present(
                    benef,
                    ("codigo_ibge", "codigo_municipio_ibge", "codigo_municipio"),
                )
            )
            if not ibge_code and beneficiary_name and uf:
                muni_key = build_municipality_key(beneficiary_name, uf)
                if muni_key:
                    ibge_code = key_to_ibge.get(muni_key)

            custeio = parse_brl_amount(rec.get("valor_custeio_plano_acao"))
            investimento = parse_brl_amount(rec.get("valor_investimento_plano_acao"))
            fiscal_year = rec.get("ano_emenda_parlamentar_plano_acao") or rec.get("ano_plano_acao")
            author_name = str(rec.get("nome_parlamentar_emenda_plano_acao") or "").strip()

            rows.append(
                {
                    "plan_id": str(rec.get("id_plano_acao") or ""),
                    "plan_code": str(rec.get("codigo_plano_acao") or ""),
                    "fiscal_year": int(fiscal_year) if fiscal_year else None,
                    "plan_year": int(rec["ano_plano_acao"]) if rec.get("ano_plano_acao") else None,
                    "amendment_code": str(
                        rec.get("codigo_emenda_parlamentar_formatado_plano_acao")
                        or rec.get("numero_emenda_parlamentar_plano_acao")
                        or ""
                    ),
                    "author_code": (
                        str(rec.get("codigo_parlamentar_emenda_plano_acao") or "") or None
                    ),
                    "author_name": author_name or None,
                    "author_name_norm": normalize_text(author_name) or None,
                    "beneficiary_id": str(bid) if bid is not None else None,
                    "beneficiary_cnpj": beneficiary_cnpj,
                    "beneficiary_name": beneficiary_name or None,
                    "beneficiary_uf": uf,
                    "ibge_code": ibge_code,
                    "status": str(rec.get("situacao_plano_acao") or "") or None,
                    "expense_category": str(rec.get("categoria_despesa_plano_acao") or "") or None,
                    "policy_area": str(
                        rec.get("codigo_descricao_areas_politicas_publicas_plano_acao") or ""
                    )
                    or None,
                    "object_name": str(rec.get("nome_objeto") or "") or None,
                    "object_detail": str(rec.get("detalhamento_objeto") or "") or None,
                    "acceptance_date": str(rec.get("data_aceite_plano_acao") or "") or None,
                    "amount_custeio_brl": custeio,
                    "amount_investimento_brl": investimento,
                    "amount_total_brl": custeio + investimento,
                }
            )

    df = pl.DataFrame(
        rows,
        schema={
            "plan_id": pl.String,
            "plan_code": pl.String,
            "fiscal_year": pl.Int32,
            "plan_year": pl.Int32,
            "amendment_code": pl.String,
            "author_code": pl.String,
            "author_name": pl.String,
            "author_name_norm": pl.String,
            "beneficiary_id": pl.String,
            "beneficiary_cnpj": pl.String,
            "beneficiary_name": pl.String,
            "beneficiary_uf": pl.String,
            "ibge_code": pl.String,
            "status": pl.String,
            "expense_category": pl.String,
            "policy_area": pl.String,
            "object_name": pl.String,
            "object_detail": pl.String,
            "acceptance_date": pl.String,
            "amount_custeio_brl": pl.Float64,
            "amount_investimento_brl": pl.Float64,
            "amount_total_brl": pl.Float64,
        },
    )
    df.write_parquet(staging_dir / "emendas_pix.parquet")
    logger.info("Staged %d Transferegov Emendas Pix action plans.", df.height)
    return {"emendas_pix": df.height}


def _find_csv_column(headers: Mapping[str, str], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in headers:
            return headers[candidate]
    return None


def stage_cgu(
    raw_dir: Path,
    staging_dir: Path,
    *,
    fiscal_years: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Normalize Portal da Transparencia (CGU) parliamentary amendments into Parquet."""
    cgu_raw = raw_dir / "cgu"
    zip_path = cgu_raw / "emendas_parlamentares_unico.zip"
    if not zip_path.exists():
        return {}
    staging_dir.mkdir(parents=True, exist_ok=True)
    key_to_ibge, _ = _load_municipality_lookup(staging_dir)
    year_filter = set(fiscal_years) if fiscal_years else None

    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
            and "documento" not in name.lower()
            and "favorecido" not in name.lower()
            and "convenio" not in name.lower()
        ]
        if not csv_members:
            csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]

        for member in csv_members:
            with archive.open(member, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="latin-1", errors="replace")
                reader = csv.DictReader(text_stream, delimiter=";")
                if not reader.fieldnames:
                    continue
                norm_headers = {normalize_text(col): col for col in reader.fieldnames}
                col_year = _find_csv_column(norm_headers, ("ANO DA EMENDA", "ANO"))
                col_code = _find_csv_column(norm_headers, ("CODIGO DA EMENDA", "CODIGO EMENDA"))
                col_type = _find_csv_column(norm_headers, ("TIPO DE EMENDA", "TIPO EMENDA"))
                col_author_code = _find_csv_column(
                    norm_headers, ("CODIGO DO AUTOR DA EMENDA", "CODIGO AUTOR")
                )
                col_author = _find_csv_column(norm_headers, ("NOME DO AUTOR DA EMENDA", "AUTOR"))
                col_muni = _find_csv_column(
                    norm_headers,
                    ("MUNICIPIO", "LOCALIDADE DE APLICACAO DO RECURSO"),
                )
                col_ibge = _find_csv_column(
                    norm_headers, ("CODIGO MUNICIPIO IBGE", "CODIGO IBGE MUNICIPIO", "IBGE")
                )
                col_uf = _find_csv_column(norm_headers, ("UF", "ESTADO"))
                col_function = _find_csv_column(norm_headers, ("NOME FUNCAO", "FUNCAO"))
                col_subfunction = _find_csv_column(norm_headers, ("NOME SUBFUNCAO", "SUBFUNCAO"))
                col_committed = _find_csv_column(norm_headers, ("VALOR EMPENHADO",))
                col_liquidated = _find_csv_column(norm_headers, ("VALOR LIQUIDADO",))
                col_paid = _find_csv_column(norm_headers, ("VALOR PAGO",))

                for rec in reader:
                    year_raw = str(rec.get(col_year, "")).strip() if col_year else ""
                    if not year_raw.isdigit():
                        continue
                    year = int(year_raw)
                    if year_filter is not None and year not in year_filter:
                        continue

                    author_name = str(rec.get(col_author, "")).strip() if col_author else ""
                    amendment_type = str(rec.get(col_type, "")).strip() if col_type else ""
                    uf_raw = str(rec.get(col_uf, "")).strip().upper() if col_uf else ""
                    uf = uf_raw if len(uf_raw) == 2 else None
                    muni_raw = str(rec.get(col_muni, "")).strip() if col_muni else ""
                    ibge_code = normalize_ibge_code(rec.get(col_ibge)) if col_ibge else None
                    if not ibge_code and muni_raw and uf:
                        muni_key = build_municipality_key(muni_raw, uf)
                        if muni_key:
                            ibge_code = key_to_ibge.get(muni_key)

                    type_norm = normalize_text(amendment_type)
                    is_pix = "ESPECIAL" in type_norm or "PIX" in type_norm
                    code_val = str(rec.get(col_code, "")).strip() if col_code else ""
                    auth_code_val = (
                        str(rec.get(col_author_code, "")).strip() if col_author_code else ""
                    )
                    func_val = str(rec.get(col_function, "")).strip() if col_function else ""
                    subfunc_val = (
                        str(rec.get(col_subfunction, "")).strip() if col_subfunction else ""
                    )
                    rows.append(
                        {
                            "fiscal_year": year,
                            "amendment_code": code_val,
                            "amendment_type": amendment_type or None,
                            "is_emenda_pix": is_pix,
                            "author_code": auth_code_val or None,
                            "author_name": author_name or None,
                            "author_name_norm": normalize_text(author_name) or None,
                            "municipality_raw": muni_raw or None,
                            "uf": uf,
                            "ibge_code": ibge_code,
                            "budget_function": func_val or None,
                            "budget_subfunction": subfunc_val or None,
                            "amount_committed_brl": parse_brl_amount(
                                rec.get(col_committed) if col_committed else 0.0
                            ),
                            "amount_liquidated_brl": parse_brl_amount(
                                rec.get(col_liquidated) if col_liquidated else 0.0
                            ),
                            "amount_paid_brl": parse_brl_amount(
                                rec.get(col_paid) if col_paid else 0.0
                            ),
                        }
                    )

    df = pl.DataFrame(
        rows,
        schema={
            "fiscal_year": pl.Int32,
            "amendment_code": pl.String,
            "amendment_type": pl.String,
            "is_emenda_pix": pl.Boolean,
            "author_code": pl.String,
            "author_name": pl.String,
            "author_name_norm": pl.String,
            "municipality_raw": pl.String,
            "uf": pl.String,
            "ibge_code": pl.String,
            "budget_function": pl.String,
            "budget_subfunction": pl.String,
            "amount_committed_brl": pl.Float64,
            "amount_liquidated_brl": pl.Float64,
            "amount_paid_brl": pl.Float64,
        },
    )
    df.write_parquet(staging_dir / "cgu_amendments.parquet")
    logger.info("Staged %d CGU parliamentary amendment records.", df.height)
    return {"cgu_amendments": df.height}


def stage_tse(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Aggregate TSE municipal votes for Federal Deputies and Senators into Parquet."""
    tse_raw = raw_dir / "tse"
    zip_files = sorted(tse_raw.glob("votacao_candidato_munzona_*.zip"))
    if not zip_files:
        return {}
    staging_dir.mkdir(parents=True, exist_ok=True)
    key_to_ibge, _ = _load_municipality_lookup(staging_dir)

    # Accumulator keyed by (election_year, office, uf, muni_key, cand_name_norm, ballot_norm, party)
    totals: dict[tuple[int, str, str, str, str, str, str], int] = defaultdict(int)
    matched_keys = 0
    total_keys = 0

    for zip_path in zip_files:
        with zipfile.ZipFile(zip_path, "r") as archive:
            csv_members = [
                name
                for name in archive.namelist()
                if name.lower().endswith(".csv")
                and not name.upper().endswith("_BRASIL.CSV")
                and not name.upper().endswith("_ZZ.CSV")
            ]
            if not csv_members:
                csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]

            for member in csv_members:
                with archive.open(member, "r") as raw_stream:
                    text_stream = io.TextIOWrapper(raw_stream, encoding="latin-1", errors="replace")
                    reader = csv.DictReader(text_stream, delimiter=";")
                    for rec in reader:
                        office = normalize_text(rec.get("DS_CARGO"))
                        if office not in _TARGET_TSE_OFFICES:
                            continue
                        year_str = str(rec.get("ANO_ELEICAO", "")).strip()
                        if not year_str.isdigit():
                            continue
                        uf = str(rec.get("SG_UF", "")).strip().upper()
                        muni_name = rec.get("NM_MUNICIPIO")
                        muni_key = build_municipality_key(muni_name, uf)
                        if not muni_key:
                            continue
                        votes_raw = rec.get("QT_VOTOS_NOMINAIS_VALIDOS") or rec.get(
                            "QT_VOTOS_NOMINAIS"
                        )
                        try:
                            votes = int(votes_raw or 0)
                        except ValueError:
                            votes = 0
                        if votes <= 0:
                            continue
                        cand_name = normalize_text(rec.get("NM_CANDIDATO"))
                        ballot_name = normalize_text(rec.get("NM_URNA_CANDIDATO")) or cand_name
                        party = str(rec.get("SG_PARTIDO", "")).strip().upper()
                        totals[
                            (int(year_str), office, uf, muni_key, cand_name, ballot_name, party)
                        ] += votes

    rows: list[dict[str, Any]] = []
    for (year, office, uf, muni_key, cand_name, ballot_name, party), votes in totals.items():
        ibge_code = key_to_ibge.get(muni_key)
        total_keys += 1
        if ibge_code:
            matched_keys += 1
        rows.append(
            {
                "election_year": year,
                "office": office,
                "uf": uf,
                "municipality_key": muni_key,
                "ibge_code": ibge_code,
                "candidate_name_norm": cand_name,
                "ballot_name_norm": ballot_name,
                "party": party,
                "valid_votes": votes,
            }
        )

    df = pl.DataFrame(
        rows,
        schema={
            "election_year": pl.Int32,
            "office": pl.String,
            "uf": pl.String,
            "municipality_key": pl.String,
            "ibge_code": pl.String,
            "candidate_name_norm": pl.String,
            "ballot_name_norm": pl.String,
            "party": pl.String,
            "valid_votes": pl.Int64,
        },
    )
    df.write_parquet(staging_dir / "tse_votes_municipality.parquet")
    match_pct = (100.0 * matched_keys / total_keys) if total_keys else 0.0
    logger.info(
        "Staged %d TSE candidate-municipality vote rows (IBGE match rate: %.2f%%).",
        df.height,
        match_pct,
    )
    return {"tse_votes_municipality": df.height}


def stage_cgu_favorecidos(
    raw_dir: Path,
    staging_dir: Path,
    *,
    fiscal_years: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Normalize CGU `EmendasParlamentares_PorFavorecido.csv` into Parquet."""
    zip_path = raw_dir / "cgu" / "emendas_parlamentares_unico.zip"
    if not zip_path.exists():
        return {}

    key_to_ibge, _ = _load_municipality_lookup(staging_dir)
    year_filter = set(fiscal_years) if fiscal_years else None
    rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        fav_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith("porfavorecido.csv")
        ]
        if not fav_members:
            return {}

        staging_dir.mkdir(parents=True, exist_ok=True)
        for member in fav_members:
            with archive.open(member, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="latin-1", errors="replace")
                reader = csv.DictReader(text_stream, delimiter=";")
                if not reader.fieldnames:
                    continue
                norm_headers = {normalize_text(col): col for col in reader.fieldnames}
                col_code = _find_csv_column(norm_headers, ("CODIGO DA EMENDA",))
                col_author_code = _find_csv_column(norm_headers, ("CODIGO DO AUTOR DA EMENDA",))
                col_author = _find_csv_column(norm_headers, ("NOME DO AUTOR DA EMENDA",))
                col_type = _find_csv_column(norm_headers, ("TIPO DE EMENDA",))
                col_ym = _find_csv_column(norm_headers, ("ANO MES",))
                col_doc = _find_csv_column(norm_headers, ("CODIGO DO FAVORECIDO",))
                col_fav = _find_csv_column(norm_headers, ("FAVORECIDO",))
                col_nat = _find_csv_column(norm_headers, ("NATUREZA JURIDICA",))
                col_fav_type = _find_csv_column(norm_headers, ("TIPO FAVORECIDO",))
                col_uf = _find_csv_column(norm_headers, ("UF FAVORECIDO", "UF"))
                col_muni = _find_csv_column(norm_headers, ("MUNICIPIO FAVORECIDO", "MUNICIPIO"))
                col_val = _find_csv_column(norm_headers, ("VALOR RECEBIDO",))

                for rec in reader:
                    code_val = str(rec.get(col_code, "")).strip() if col_code else ""
                    ym_val = str(rec.get(col_ym, "")).strip() if col_ym else ""
                    year_prefix = (
                        code_val[:4] if len(code_val) >= 4 and code_val[:4].isdigit() else ""
                    )
                    if not year_prefix and len(ym_val) >= 4 and ym_val[:4].isdigit():
                        year_prefix = ym_val[:4]
                    if not year_prefix:
                        continue
                    year = int(year_prefix)
                    if year_filter is not None and year not in year_filter:
                        continue

                    uf_raw = str(rec.get(col_uf, "")).strip().upper() if col_uf else ""
                    uf = uf_raw if len(uf_raw) == 2 else None
                    muni_raw = str(rec.get(col_muni, "")).strip() if col_muni else ""
                    muni_key = build_municipality_key(muni_raw, uf) if muni_raw and uf else None
                    ibge_code = key_to_ibge.get(muni_key) if muni_key else None

                    fav_type = str(rec.get(col_fav_type, "")).strip() if col_fav_type else ""
                    doc_raw = str(rec.get(col_doc, "")).strip() if col_doc else ""
                    fav_cnpj = (
                        normalize_cnpj(doc_raw)
                        if normalize_text(fav_type) == "PESSOA JURIDICA"
                        else None
                    )
                    author_name = str(rec.get(col_author, "")).strip() if col_author else ""
                    auth_code_val = (
                        str(rec.get(col_author_code, "")).strip() if col_author_code else ""
                    )
                    amend_type_val = str(rec.get(col_type, "")).strip() if col_type else ""
                    fav_name_val = str(rec.get(col_fav, "")).strip() if col_fav else ""

                    rows.append(
                        {
                            "fiscal_year": year,
                            "amendment_code": code_val,
                            "amendment_type": amend_type_val or None,
                            "author_code": auth_code_val or None,
                            "author_name": author_name or None,
                            "author_name_norm": normalize_text(author_name) or None,
                            "payment_year_month": ym_val or None,
                            "favorecido_doc": doc_raw or None,
                            "favorecido_cnpj": fav_cnpj,
                            "favorecido_name": fav_name_val or None,
                            "legal_nature": str(rec.get(col_nat, "")).strip() if col_nat else None,
                            "favorecido_type": fav_type or None,
                            "uf": uf,
                            "municipality_raw": muni_raw or None,
                            "ibge_code": ibge_code,
                            "amount_received_brl": parse_brl_amount(
                                rec.get(col_val) if col_val else 0.0
                            ),
                        }
                    )

    df = pl.DataFrame(
        rows,
        schema={
            "fiscal_year": pl.Int32,
            "amendment_code": pl.String,
            "amendment_type": pl.String,
            "author_code": pl.String,
            "author_name": pl.String,
            "author_name_norm": pl.String,
            "payment_year_month": pl.String,
            "favorecido_doc": pl.String,
            "favorecido_cnpj": pl.String,
            "favorecido_name": pl.String,
            "legal_nature": pl.String,
            "favorecido_type": pl.String,
            "uf": pl.String,
            "municipality_raw": pl.String,
            "ibge_code": pl.String,
            "amount_received_brl": pl.Float64,
        },
    )
    df.write_parquet(staging_dir / "cgu_favorecidos.parquet")
    logger.info("Staged %d CGU PorFavorecido payment records.", df.height)
    return {"cgu_favorecidos": df.height}


def run_staging_pipeline(
    settings: Settings,
    *,
    fiscal_years: tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Run all available Wave 1 raw-to-staging transformations in dependency order."""
    settings.ensure_directories()
    counts: dict[str, int] = {}
    counts.update(stage_ibge(settings.raw_dir, settings.staging_dir))
    counts.update(stage_legislature(settings.raw_dir, settings.staging_dir))
    counts.update(stage_transferegov(settings.raw_dir, settings.staging_dir))
    counts.update(stage_cgu(settings.raw_dir, settings.staging_dir, fiscal_years=fiscal_years))
    counts.update(
        stage_cgu_favorecidos(settings.raw_dir, settings.staging_dir, fiscal_years=fiscal_years)
    )
    counts.update(stage_tse(settings.raw_dir, settings.staging_dir))
    return counts
