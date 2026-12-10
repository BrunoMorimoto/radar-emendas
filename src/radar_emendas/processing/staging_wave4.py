"""Wave 4 Raw-to-Staging ETL pipeline for outcomes and municipal mayoral elections."""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.normalization import build_municipality_key, normalize_text

logger = logging.getLogger(__name__)

_VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "ideb_anos_iniciais": (0.0, 10.0),
    "ideb_anos_finais": (0.0, 10.0),
    "infant_mortality_rate": (0.0, 500.0),
    "gdp_per_capita_brl": (0.0, 2_000_000.0),
    "formal_jobs_count": (0.0, 20_000_000.0),
    "avg_monthly_wage_sm": (0.0, 50.0),
    "idhm_2010": (0.0, 1.0),
}


def _classify_idhm_tier(idhm_val: float) -> str:
    if idhm_val >= 0.80:
        return "very_high"
    if idhm_val >= 0.70:
        return "high"
    if idhm_val >= 0.60:
        return "medium"
    return "low"


def _parse_outcome_float(raw_value: Any, bounds: tuple[float, float]) -> float | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip().replace(",", ".")
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    low, high = bounds
    if parsed < low or parsed > high:
        return None
    return parsed


def _load_prefix6_to_ibge7(staging_dir: Path) -> dict[str, str]:
    ibge_path = staging_dir / "ibge_municipalities.parquet"
    if not ibge_path.exists():
        return {}
    df = pl.read_parquet(ibge_path, columns=["ibge_code"])
    mapping: dict[str, str] = {}
    for code in df["ibge_code"].drop_nulls().to_list():
        code_str = str(code).strip()
        if len(code_str) == 7 and code_str.isdigit():
            mapping[code_str[:6]] = code_str
    return mapping


def stage_municipal_outcomes(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize raw IBGE/INEP/DATASUS/CEMPRE JSONL outcomes into `(ibge_code, year)` Parquet."""
    outcomes_raw = raw_dir / "outcomes"
    sources = (
        outcomes_raw / "ideb_municipios.jsonl",
        outcomes_raw / "datasus_infant_mortality.jsonl",
        outcomes_raw / "ibge_gdp_per_capita.jsonl",
        outcomes_raw / "ibge_cempre_labor.jsonl",
    )
    existing_files = [path for path in sources if path.exists()]
    if not existing_files:
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    prefix6_map = _load_prefix6_to_ibge7(staging_dir)
    if not prefix6_map:
        logger.warning(
            "ibge_municipalities.parquet missing; cannot resolve 6-digit outcome codes."
        )
        return {}

    panel_indicators = {
        "ideb_anos_iniciais",
        "ideb_anos_finais",
        "infant_mortality_rate",
        "gdp_per_capita_brl",
        "formal_jobs_count",
        "avg_monthly_wage_sm",
    }
    aggregated: dict[tuple[str, int], dict[str, Any]] = {}
    for file_path in existing_files:
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line_clean = line.strip()
                if not line_clean:
                    continue
                rec = json.loads(line_clean)
                indicator = str(rec.get("indicator") or "").strip()
                if indicator not in panel_indicators:
                    continue
                loc6 = str(rec.get("ibge_code6") or "").strip()[:6]
                ibge_code = prefix6_map.get(loc6)
                if not ibge_code:
                    continue
                year_raw = rec.get("year")
                try:
                    year_int = int(year_raw)
                except (TypeError, ValueError):
                    continue
                val = _parse_outcome_float(rec.get("value_raw"), _VALUE_BOUNDS[indicator])
                if val is None:
                    continue

                key = (ibge_code, year_int)
                row = aggregated.setdefault(
                    key,
                    {
                        "ibge_code": ibge_code,
                        "year": year_int,
                        "ideb_anos_iniciais": None,
                        "ideb_anos_finais": None,
                        "infant_mortality_rate": None,
                        "gdp_per_capita_brl": None,
                        "formal_jobs_count": None,
                        "avg_monthly_wage_sm": None,
                    },
                )
                row[indicator] = val

    df = pl.DataFrame(
        list(aggregated.values()),
        schema={
            "ibge_code": pl.String,
            "year": pl.Int32,
            "ideb_anos_iniciais": pl.Float64,
            "ideb_anos_finais": pl.Float64,
            "infant_mortality_rate": pl.Float64,
            "gdp_per_capita_brl": pl.Float64,
            "formal_jobs_count": pl.Float64,
            "avg_monthly_wage_sm": pl.Float64,
        },
    ).sort(["ibge_code", "year"])

    out_path = staging_dir / "municipal_outcomes.parquet"
    df.write_parquet(out_path)
    logger.info("Staged %d municipality-year outcome records to %s.", df.height, out_path)
    return {"municipal_outcomes": df.height}


def stage_municipality_idhm(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Normalize static PNUD/IBGE 2010 IDHM baseline separately from longitudinal outcomes."""
    idhm_path = raw_dir / "outcomes" / "ibge_idhm_2010.jsonl"
    if not idhm_path.exists():
        return {}

    prefix6_map = _load_prefix6_to_ibge7(staging_dir)
    if not prefix6_map:
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    by_ibge: dict[str, dict[str, Any]] = {}
    with idhm_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line_clean = line.strip()
            if not line_clean:
                continue
            rec = json.loads(line_clean)
            if str(rec.get("indicator") or "").strip() != "idhm_2010":
                continue
            loc6 = str(rec.get("ibge_code6") or "").strip()[:6]
            ibge_code = prefix6_map.get(loc6)
            if not ibge_code:
                continue
            val = _parse_outcome_float(rec.get("value_raw"), _VALUE_BOUNDS["idhm_2010"])
            if val is None:
                continue
            by_ibge[ibge_code] = {
                "ibge_code": ibge_code,
                "idhm_2010": val,
                "idhm_tier": _classify_idhm_tier(val),
            }

    if not by_ibge:
        return {}

    df = pl.DataFrame(
        list(by_ibge.values()),
        schema={
            "ibge_code": pl.String,
            "idhm_2010": pl.Float64,
            "idhm_tier": pl.String,
        },
    ).sort("ibge_code")
    out_path = staging_dir / "municipality_idhm.parquet"
    df.write_parquet(out_path)
    logger.info("Staged %d static IDHM 2010 baseline records to %s.", df.height, out_path)
    return {"municipality_idhm": df.height}


def _load_key_to_ibge7(staging_dir: Path) -> dict[str, str]:
    ibge_path = staging_dir / "ibge_municipalities.parquet"
    if not ibge_path.exists():
        return {}
    df = pl.read_parquet(ibge_path)
    mapping: dict[str, str] = {}
    for row in df.iter_rows(named=True):
        code = str(row.get("ibge_code") or "").strip()
        if len(code) != 7 or not code.isdigit():
            continue
        m_key = row.get("municipality_key") or build_municipality_key(
            row.get("municipality_name"), row.get("uf")
        )
        if m_key:
            mapping[str(m_key)] = code
    return mapping


def stage_tse_mayoral_elections(raw_dir: Path, staging_dir: Path) -> dict[str, int]:
    """Aggregate TSE municipal mayoral (`PREFEITO`) votes to election margins per municipality."""
    tse_raw = raw_dir / "tse"
    zip_files = sorted(tse_raw.glob("votacao_candidato_munzona_*.zip")) if tse_raw.exists() else []
    if not zip_files:
        return {}

    key_to_ibge = _load_key_to_ibge7(staging_dir)
    if not key_to_ibge:
        logger.warning("ibge_municipalities.parquet missing; cannot map TSE mayoral results.")
        return {}

    staging_dir.mkdir(parents=True, exist_ok=True)
    # (election_year, ibge_code) -> turno -> (cand_norm, party) -> votes
    vote_tree: dict[tuple[int, str], dict[int, dict[tuple[str, str], int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )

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
                csv_members = [
                    name for name in archive.namelist() if name.lower().endswith(".csv")
                ]

            for member in csv_members:
                with archive.open(member, "r") as raw_stream:
                    text_stream = io.TextIOWrapper(
                        raw_stream, encoding="latin-1", errors="replace"
                    )
                    reader = csv.DictReader(text_stream, delimiter=";")
                    for rec in reader:
                        if normalize_text(rec.get("DS_CARGO")) != "PREFEITO":
                            continue
                        year_str = str(rec.get("ANO_ELEICAO") or "").strip()
                        if not year_str.isdigit():
                            continue
                        uf = str(rec.get("SG_UF") or "").strip().upper()
                        muni_key = build_municipality_key(rec.get("NM_MUNICIPIO"), uf)
                        if not muni_key:
                            continue
                        ibge_code = key_to_ibge.get(muni_key)
                        if not ibge_code:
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
                        turno_str = str(rec.get("NR_TURNO") or "1").strip()
                        turno = int(turno_str) if turno_str.isdigit() else 1
                        cand_name = normalize_text(rec.get("NM_CANDIDATO"))
                        party = str(rec.get("SG_PARTIDO") or "").strip().upper()
                        if not cand_name or not party:
                            continue
                        vote_tree[(int(year_str), ibge_code)][turno][(cand_name, party)] += votes

    rows: list[dict[str, Any]] = []
    for (year, ibge_code), rounds in sorted(vote_tree.items()):
        final_round = max(rounds.keys())
        cand_totals = rounds[final_round]
        if len(cand_totals) < 2:
            continue
        ranked = sorted(
            ((votes, party, cand) for (cand, party), votes in cand_totals.items()),
            reverse=True,
        )
        total_votes = sum(item[0] for item in ranked)
        if total_votes <= 0:
            continue
        winner_votes, winner_party, _ = ranked[0]
        runner_up_votes, runner_up_party, _ = ranked[1]
        rows.append(
            {
                "election_year": year,
                "ibge_code": ibge_code,
                "winner_party": winner_party,
                "runner_up_party": runner_up_party,
                "winner_votes": int(winner_votes),
                "runner_up_votes": int(runner_up_votes),
                "total_votes": int(total_votes),
                "vote_margin_abs": float(winner_votes - runner_up_votes) / float(total_votes),
            }
        )

    if not rows:
        return {}

    df = pl.DataFrame(
        rows,
        schema={
            "election_year": pl.Int32,
            "ibge_code": pl.String,
            "winner_party": pl.String,
            "runner_up_party": pl.String,
            "winner_votes": pl.Int64,
            "runner_up_votes": pl.Int64,
            "total_votes": pl.Int64,
            "vote_margin_abs": pl.Float64,
        },
    ).sort(["election_year", "ibge_code"])
    out_path = staging_dir / "tse_mayoral_elections.parquet"
    df.write_parquet(out_path)
    logger.info("Staged %d TSE mayoral election records to %s.", df.height, out_path)
    return {"tse_mayoral_elections": df.height}


def run_wave4_staging_pipeline(settings: Settings) -> dict[str, int]:
    """Run Wave 4 Raw-to-Staging ETL pipeline for outcomes, IDHM baseline, and elections."""
    settings.ensure_directories()
    counts: dict[str, int] = {}
    counts.update(stage_municipal_outcomes(settings.raw_dir, settings.staging_dir))
    counts.update(stage_municipality_idhm(settings.raw_dir, settings.staging_dir))
    counts.update(stage_tse_mayoral_elections(settings.raw_dir, settings.staging_dir))
    return counts
