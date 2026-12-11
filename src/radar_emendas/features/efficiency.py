"""Wave 5A peer-stratified municipal efficiency matrix (Pix volume vs. real social progress)."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any

import numpy as np
import polars as pl

from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)

_EFFICIENCY_SCHEMA: dict[str, pl.DataType] = {
    "ibge_code": pl.String,
    "municipality_name": pl.String,
    "uf": pl.String,
    "region": pl.String,
    "population_reference": pl.Int64,
    "population_tier": pl.String,
    "idhm_2010": pl.Float64,
    "idhm_tier": pl.String,
    "pix_2020_2024_brl": pl.Float64,
    "pix_per_capita_2020_2024": pl.Float64,
    "pix_peer_percentile": pl.Float64,
    "total_tracked_brl": pl.Float64,
    "max_atypicality_score": pl.Float64,
    "is_any_outlier": pl.Boolean,
    "mean_vagueness_index": pl.Float64,
    "zero_vote_brl": pl.Float64,
    "sanctioned_suppliers_count": pl.Int64,
    "sanctioned_amount_brl": pl.Float64,
    "delta_ideb_iniciais": pl.Float64,
    "delta_infant_mortality_improved": pl.Float64,
    "delta_log_gdp_pc": pl.Float64,
    "delta_formal_jobs": pl.Float64,
    "deltas_available_count": pl.Int64,
    "social_progress_z": pl.Float64,
    "social_progress_percentile": pl.Float64,
    "efficiency_quadrant": pl.String,
}


def _table_exists(db_manager: DuckDBManager, schema_name: str, table_name: str) -> bool:
    return bool(
        db_manager.query_fetchall(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = ? AND table_name = ?",
            [schema_name, table_name],
        )
    )


def _compute_stratified_zscores(
    values_by_id: dict[str, float],
    strata_by_id: dict[str, tuple[str, str]],
) -> dict[str, float]:
    """Compute clipped [-3, +3] robust MAD Z-scores stratified by `(pop_tier, idhm_tier)`."""
    if not values_by_id:
        return {}

    fine_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    tier_groups: dict[str, list[str]] = defaultdict(list)
    for key in values_by_id:
        pop_tier, idhm_tier = strata_by_id.get(key, ("unknown", "unknown"))
        fine_groups[(pop_tier, idhm_tier)].append(key)
        tier_groups[pop_tier].append(key)

    all_vals = np.array(list(values_by_id.values()), dtype=float)
    z_out: dict[str, float] = {}

    for key, val in values_by_id.items():
        pop_tier, idhm_tier = strata_by_id.get(key, ("unknown", "unknown"))
        peer_keys = fine_groups[(pop_tier, idhm_tier)]
        if len(peer_keys) < 15:
            peer_keys = tier_groups[pop_tier]
        arr = (
            np.array([values_by_id[k] for k in peer_keys], dtype=float)
            if len(peer_keys) >= 5
            else all_vals
        )
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        if mad > 1e-9:
            z = 0.67448975 * (val - med) / mad
        else:
            std = float(np.std(arr))
            z = (val - med) / std if std > 1e-9 else 0.0
        z_out[key] = float(max(-3.0, min(3.0, z)))
    return z_out


def _compute_percentiles(
    values_by_id: dict[str, float],
    tier_by_id: dict[str, str],
) -> dict[str, float]:
    """Compute within-tier percentile ranks in `[0.0, 100.0]`."""
    groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for k, v in values_by_id.items():
        groups[tier_by_id.get(k, "unknown")].append((k, v))

    pct_out: dict[str, float] = {}
    for entries in groups.values():
        sorted_entries = sorted(entries, key=lambda kv: kv[1])
        n = len(sorted_entries)
        if n == 1:
            pct_out[sorted_entries[0][0]] = 50.0
            continue
        for idx, (k, _) in enumerate(sorted_entries):
            pct_out[k] = round(100.0 * idx / (n - 1), 2)
    return pct_out


def _pick_pair_delta(
    series: dict[int, float],
    *,
    preferred_pre: tuple[int, ...],
    preferred_post: tuple[int, ...],
    invert: bool = False,
) -> float | None:
    pre_val: float | None = None
    for yr in preferred_pre:
        if yr in series:
            pre_val = series[yr]
            break
    post_val: float | None = None
    for yr in preferred_post:
        if yr in series:
            post_val = series[yr]
            break
    if pre_val is None or post_val is None:
        return None
    diff = post_val - pre_val
    return -diff if invert else diff


def build_municipality_efficiency_matrix(settings: Settings) -> dict[str, int]:
    """Build `features.municipality_efficiency_matrix` contrasting Pix intensity vs. social gain."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    if not _table_exists(db_manager, "marts", "dim_municipalities") or not _table_exists(
        db_manager, "marts", "fct_municipal_outcomes"
    ):
        logger.warning("Missing dim_municipalities or fct_municipal_outcomes; skipping efficiency.")
        return {}

    muni_rows = db_manager.query_fetchall(
        """
        SELECT ibge_code, municipality_name, uf, region, population_reference, population_tier
        FROM marts.dim_municipalities
        WHERE ibge_code IS NOT NULL
        """
    )
    idhm_map: dict[str, tuple[float | None, str]] = {}
    if _table_exists(db_manager, "marts", "dim_municipality_idhm"):
        for r in db_manager.query_fetchall(
            "SELECT ibge_code, idhm_2010, idhm_tier FROM marts.dim_municipality_idhm"
        ):
            idhm_map[str(r[0])] = (
                float(r[1]) if r[1] is not None else None,
                str(r[2] or "unknown"),
            )

    out_rows = db_manager.query_fetchall(
        """
        SELECT
            ibge_code,
            year,
            ideb_anos_iniciais,
            infant_mortality_rate,
            log_gdp_per_capita,
            formal_jobs_per_1k_pop
        FROM marts.fct_municipal_outcomes
        WHERE ibge_code IS NOT NULL AND year IS NOT NULL
        """
    )
    series_by_muni: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for ibge, yr_raw, ideb, mort, log_gdp, jobs in out_rows:
        code = str(ibge)
        yr = int(yr_raw)
        if ideb is not None and math.isfinite(float(ideb)):
            series_by_muni[code]["ideb"][yr] = float(ideb)
        if mort is not None and math.isfinite(float(mort)):
            series_by_muni[code]["mort"][yr] = float(mort)
        if log_gdp is not None and math.isfinite(float(log_gdp)):
            series_by_muni[code]["gdp"][yr] = float(log_gdp)
        if jobs is not None and math.isfinite(float(jobs)):
            series_by_muni[code]["jobs"][yr] = float(jobs)

    # Pix + atypicality metrics per municipality
    funding_map: dict[str, dict[str, Any]] = {}
    risk_tbl = (
        "features.municipality_risk_profile"
        if _table_exists(db_manager, "features", "municipality_risk_profile")
        else (
            "features.municipality_year_scored"
            if _table_exists(db_manager, "features", "municipality_year_scored")
            else None
        )
    )
    if risk_tbl:
        vague_expr = (
            "AVG(mean_vagueness_index)"
            if risk_tbl.endswith("municipality_risk_profile")
            else "CAST(NULL AS DOUBLE)"
        )
        f_rows = db_manager.query_fetchall(
            f"""
            SELECT
                ibge_code,
                COALESCE(
                    SUM(
                        CASE
                            WHEN fiscal_year BETWEEN 2020 AND 2024
                            THEN pix_amount_brl ELSE 0.0
                        END
                    ),
                    0.0,
                ),
                COALESCE(SUM(amount_brl), 0.0),
                MAX(atypicality_score),
                BOOL_OR(COALESCE(is_statistical_outlier, FALSE)),
                {vague_expr}
            FROM {risk_tbl}
            WHERE ibge_code IS NOT NULL
            GROUP BY ibge_code
            """
        )
        for ibge, pix_brl, tot_brl, max_atyp, any_out, avg_vague in f_rows:
            funding_map[str(ibge)] = {
                "pix_2020_2024_brl": float(pix_brl or 0.0),
                "total_tracked_brl": float(tot_brl or 0.0),
                "max_atypicality_score": float(max_atyp or 0.0),
                "is_any_outlier": bool(any_out),
                "mean_vagueness_index": float(avg_vague) if avg_vague is not None else None,
            }

    zero_vote_map: dict[str, float] = {}
    if _table_exists(db_manager, "features", "author_electoral_disconnect"):
        zv_rows = db_manager.query_fetchall(
            """
            SELECT ibge_code, COALESCE(SUM(amount_brl), 0.0)
            FROM features.author_electoral_disconnect
            WHERE author_type = 'individual'
                AND COALESCE(author_matched_tse, FALSE) = TRUE
                AND COALESCE(zero_vote_municipality, FALSE) = TRUE
                AND ibge_code IS NOT NULL
            GROUP BY ibge_code
            """
        )
        zero_vote_map = {str(r[0]): float(r[1] or 0.0) for r in zv_rows}

    sanctioned_muni_map: dict[str, tuple[int, float]] = {}
    if _table_exists(db_manager, "marts", "fct_sanctioned_amendment_payments"):
        sm_rows = db_manager.query_fetchall(
            """
            WITH dedup AS (
                SELECT DISTINCT
                    ibge_code,
                    cnpj,
                    fiscal_year,
                    author_name_norm,
                    amount_received_brl
                FROM marts.fct_sanctioned_amendment_payments
                WHERE ibge_code IS NOT NULL
            )
            SELECT
                ibge_code,
                COUNT(DISTINCT cnpj),
                COALESCE(SUM(amount_received_brl), 0.0)
            FROM dedup
            GROUP BY ibge_code
            """
        )
        sanctioned_muni_map = {
            str(r[0]): (int(r[1] or 0), float(r[2] or 0.0)) for r in sm_rows
        }

    # Compute raw deltas per municipality
    strata_by_id: dict[str, tuple[str, str]] = {}
    tier_by_id: dict[str, str] = {}
    pix_pc_by_id: dict[str, float] = {}
    deltas_ideb: dict[str, float] = {}
    deltas_mort: dict[str, float] = {}
    deltas_gdp: dict[str, float] = {}
    deltas_jobs: dict[str, float] = {}

    muni_meta: list[dict[str, Any]] = []
    for ibge_raw, name, uf, region, pop_raw, pop_tier in muni_rows:
        code = str(ibge_raw)
        pop = int(pop_raw) if pop_raw is not None and int(pop_raw) > 0 else 1
        p_tier = str(pop_tier or "unknown")
        idhm_val, idhm_tier = idhm_map.get(code, (None, "unknown"))
        strata_by_id[code] = (p_tier, idhm_tier)
        tier_by_id[code] = p_tier

        f_info = funding_map.get(code, {})
        pix_brl = float(f_info.get("pix_2020_2024_brl", 0.0))
        pix_pc = pix_brl / pop
        pix_pc_by_id[code] = pix_pc

        s_map = series_by_muni.get(code, {})
        d_ideb = _pick_pair_delta(
            s_map.get("ideb", {}),
            preferred_pre=(2019, 2017, 2020),
            preferred_post=(2023, 2022, 2021),
        )
        d_mort = _pick_pair_delta(
            s_map.get("mort", {}),
            preferred_pre=(2019, 2018, 2020),
            preferred_post=(2024, 2023, 2022),
            invert=True,
        )
        d_gdp = _pick_pair_delta(
            s_map.get("gdp", {}),
            preferred_pre=(2019, 2018, 2020),
            preferred_post=(2023, 2022),
        )
        d_jobs = _pick_pair_delta(
            s_map.get("jobs", {}),
            preferred_pre=(2019, 2018, 2020),
            preferred_post=(2024, 2023, 2022),
        )

        if d_ideb is not None:
            deltas_ideb[code] = d_ideb
        if d_mort is not None:
            deltas_mort[code] = d_mort
        if d_gdp is not None:
            deltas_gdp[code] = d_gdp
        if d_jobs is not None:
            deltas_jobs[code] = d_jobs

        muni_meta.append(
            {
                "ibge_code": code,
                "municipality_name": str(name),
                "uf": str(uf),
                "region": str(region),
                "population_reference": pop,
                "population_tier": p_tier,
                "idhm_2010": idhm_val,
                "idhm_tier": idhm_tier,
                "pix_2020_2024_brl": round(pix_brl, 2),
                "pix_per_capita_2020_2024": round(pix_pc, 2),
                "total_tracked_brl": round(float(f_info.get("total_tracked_brl", 0.0)), 2),
                "max_atypicality_score": round(float(f_info.get("max_atypicality_score", 0.0)), 2),
                "is_any_outlier": bool(f_info.get("is_any_outlier", False)),
                "mean_vagueness_index": (
                    round(float(f_info["mean_vagueness_index"]), 2)
                    if f_info.get("mean_vagueness_index") is not None
                    else None
                ),
                "zero_vote_brl": round(zero_vote_map.get(code, 0.0), 2),
                "sanctioned_suppliers_count": sanctioned_muni_map.get(code, (0, 0.0))[0],
                "sanctioned_amount_brl": round(sanctioned_muni_map.get(code, (0, 0.0))[1], 2),
                "delta_ideb_iniciais": round(d_ideb, 4) if d_ideb is not None else None,
                "delta_infant_mortality_improved": round(d_mort, 4) if d_mort is not None else None,
                "delta_log_gdp_pc": round(d_gdp, 4) if d_gdp is not None else None,
                "delta_formal_jobs": round(d_jobs, 4) if d_jobs is not None else None,
            }
        )

    z_ideb = _compute_stratified_zscores(deltas_ideb, strata_by_id)
    z_mort = _compute_stratified_zscores(deltas_mort, strata_by_id)
    z_gdp = _compute_stratified_zscores(deltas_gdp, strata_by_id)
    z_jobs = _compute_stratified_zscores(deltas_jobs, strata_by_id)

    pix_pct_by_id = _compute_percentiles(pix_pc_by_id, tier_by_id)
    social_z_by_id: dict[str, float] = {}
    deltas_cnt_by_id: dict[str, int] = {}

    for row in muni_meta:
        code = row["ibge_code"]
        zs = [z_map[code] for z_map in (z_ideb, z_mort, z_gdp, z_jobs) if code in z_map]
        deltas_cnt_by_id[code] = len(zs)
        if len(zs) >= 2:
            social_z_by_id[code] = round(float(sum(zs) / len(zs)), 4)

    social_pct_by_id = _compute_percentiles(social_z_by_id, tier_by_id)

    final_rows: list[dict[str, Any]] = []
    for row in muni_meta:
        code = row["ibge_code"]
        pix_pct = pix_pct_by_id.get(code, 0.0)
        soc_z = social_z_by_id.get(code)
        soc_pct = social_pct_by_id.get(code)
        if soc_z is None or deltas_cnt_by_id.get(code, 0) < 2:
            quad = "sem_dados_suficientes"
        elif pix_pct >= 70.0 and soc_z >= 0.5:
            quad = "alta_conversao"
        elif pix_pct >= 70.0 and soc_z <= -0.5:
            quad = "baixa_conversao_alerta"
        elif pix_pct >= 70.0:
            quad = "alto_pix_estavel"
        else:
            quad = "baixo_medio_pix"

        row["pix_peer_percentile"] = pix_pct
        row["deltas_available_count"] = deltas_cnt_by_id.get(code, 0)
        row["social_progress_z"] = soc_z
        row["social_progress_percentile"] = soc_pct
        row["efficiency_quadrant"] = quad
        final_rows.append(row)

    df = (
        pl.DataFrame(final_rows, schema=_EFFICIENCY_SCHEMA)
        if final_rows
        else pl.DataFrame(schema=_EFFICIENCY_SCHEMA)
    )
    parquet_path = settings.features_dir / "municipality_efficiency_matrix.parquet"
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(parquet_path)
    with db_manager.connect() as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS features")
        conn.execute(
            "CREATE OR REPLACE TABLE features.municipality_efficiency_matrix "
            "AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )

    logger.info("Built municipal efficiency matrix: %d municipalities evaluated.", df.height)
    return {"features.municipality_efficiency_matrix": df.height}
