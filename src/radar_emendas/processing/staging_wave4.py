"""Wave 4 Raw-to-Staging ETL pipeline for official municipal social outcomes."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import polars as pl

from radar_emendas.config import Settings

logger = logging.getLogger(__name__)

_VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "ideb_anos_iniciais": (0.0, 10.0),
    "ideb_anos_finais": (0.0, 10.0),
    "infant_mortality_rate": (0.0, 500.0),
}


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
    """Normalize raw IBGE/INEP/DATASUS JSONL outcomes into `(ibge_code, year)` Parquet."""
    outcomes_raw = raw_dir / "outcomes"
    sources = (
        outcomes_raw / "ideb_municipios.jsonl",
        outcomes_raw / "datasus_infant_mortality.jsonl",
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

    aggregated: dict[tuple[str, int], dict[str, Any]] = {}
    for file_path in existing_files:
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line_clean = line.strip()
                if not line_clean:
                    continue
                rec = json.loads(line_clean)
                indicator = str(rec.get("indicator") or "").strip()
                if indicator not in _VALUE_BOUNDS:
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
        },
    ).sort(["ibge_code", "year"])

    out_path = staging_dir / "municipal_outcomes.parquet"
    df.write_parquet(out_path)
    logger.info("Staged %d municipality-year outcome records to %s.", df.height, out_path)
    return {"municipal_outcomes": df.height}


def run_wave4_staging_pipeline(settings: Settings) -> dict[str, int]:
    """Run Wave 4 Raw-to-Staging ETL pipeline for municipal outcomes."""
    settings.ensure_directories()
    return stage_municipal_outcomes(settings.raw_dir, settings.staging_dir)
