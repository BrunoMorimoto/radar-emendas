"""Wave 4 causal inference and counterfactual reallocation feature pipeline."""

from __future__ import annotations

import logging

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.modeling.causal import (
    CloseElectionRDDSpec,
    estimate_close_election_rdd,
    estimate_event_study_did,
    estimate_stratified_cate,
)
from radar_emendas.prescriptive.simulator import (
    SIMULATION_DISCLAIMER,
    ReallocationCandidate,
    ReallocationConstraints,
    simulate_counterfactual_reallocation,
)
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


def _table_exists(db_manager: DuckDBManager, schema_name: str, table_name: str) -> bool:
    rows = db_manager.query_fetchall(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema_name, table_name],
    )
    return bool(rows)


def _write_feature_table(
    db_manager: DuckDBManager,
    df: pl.DataFrame,
    *,
    table_name: str,
    parquet_path: object,
) -> int:
    df.write_parquet(parquet_path)  # type: ignore[arg-type]
    with db_manager.connect() as conn:
        conn.execute(
            f"CREATE OR REPLACE TABLE features.{table_name} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )
    return df.height


def run_wave4_causal_pipeline(settings: Settings) -> dict[str, int]:
    """Run Event-Study DiD, CATE by tier/region, and counterfactual reallocation simulator."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()
    counts: dict[str, int] = {}

    if not _table_exists(db_manager, "marts", "fct_causal_panel"):
        logger.warning("marts.fct_causal_panel not found; skipping Wave 4 causal pipeline.")
        return counts

    panel_df = db_manager.query_polars("SELECT * FROM marts.fct_causal_panel")
    if panel_df.is_empty():
        return counts

    event_rows: list[dict[str, object]] = []
    cate_rows: list[dict[str, object]] = []
    tier_cate_map: dict[str, float] = {}

    all_outcomes: tuple[str, ...] = (
        "ideb_anos_iniciais",
        "ideb_anos_finais",
        "infant_mortality_rate",
        "log_gdp_per_capita",
        "formal_jobs_per_1k_pop",
        "avg_monthly_wage_sm",
    )
    available_outcomes = tuple(c for c in all_outcomes if c in panel_df.columns)

    di_configs: list[tuple[str, int, tuple[str, ...]]] = [
        ("high_pix_exposure", 2023, available_outcomes),
    ]
    if (
        "high_pix_2021_exposure" in panel_df.columns
        and panel_df["high_pix_2021_exposure"].drop_nulls().n_unique() >= 2
    ):
        di_configs.append(
            (
                "high_pix_2021_exposure",
                2021,
                available_outcomes,
            )
        )

    use_2021_for_cate = any(cfg[0] == "high_pix_2021_exposure" for cfg in di_configs)
    cate_treat_col = "high_pix_2021_exposure" if use_2021_for_cate else "high_pix_exposure"
    cate_treat_year = 2021 if use_2021_for_cate else 2023
    cate_strata = ("population_tier", "region", "idhm_tier")

    for treat_col, treat_year, outcome_cols in di_configs:
        for outcome_col in outcome_cols:
            es_res = estimate_event_study_did(
                panel_df,
                outcome_col=outcome_col,
                treatment_col=treat_col,
                unit_col="ibge_code",
                time_col="year",
                treatment_year=treat_year,
                reference_period=-1,
            )
            for pt in es_res.points:
                event_rows.append(
                    {
                        "outcome_col": es_res.outcome_col,
                        "treatment_col": es_res.treatment_col,
                        "reference_event_time": es_res.reference_event_time,
                        "event_time": pt.event_time,
                        "estimate": pt.estimate,
                        "std_error": pt.std_error,
                        "ci_lower": pt.ci_lower,
                        "ci_upper": pt.ci_upper,
                        "p_value": pt.p_value,
                        "n_obs": pt.n_obs,
                        "n_units": es_res.n_units,
                        "pre_trend_wald_stat": es_res.pre_trend_wald_stat,
                        "pre_trend_pvalue": es_res.pre_trend_pvalue,
                        "parallel_trends_pass": es_res.parallel_trends_pass,
                        "methodological_note": es_res.methodological_note,
                    }
                )

            if treat_col != cate_treat_col:
                continue
            for stratum_col in cate_strata:
                cates = estimate_stratified_cate(
                    panel_df,
                    outcome_col=outcome_col,
                    treatment_col=cate_treat_col,
                    stratum_col=stratum_col,
                    unit_col="ibge_code",
                    time_col="year",
                    treatment_year=cate_treat_year,
                )
                for item in cates:
                    if outcome_col == "ideb_anos_iniciais" and stratum_col == "population_tier":
                        tier_cate_map[item.stratum_value] = item.att_estimate
                    cate_rows.append(
                        {
                            "outcome_col": outcome_col,
                            "stratum_col": item.stratum_col,
                            "stratum_value": item.stratum_value,
                            "n_units": item.n_units,
                            "n_obs": item.n_obs,
                            "att_estimate": item.att_estimate,
                            "std_error": item.std_error,
                            "ci_lower": item.ci_lower,
                            "ci_upper": item.ci_upper,
                            "p_value": item.p_value,
                        }
                    )

    es_df = pl.DataFrame(
        event_rows,
        schema={
            "outcome_col": pl.String,
            "treatment_col": pl.String,
            "reference_event_time": pl.Int32,
            "event_time": pl.Int32,
            "estimate": pl.Float64,
            "std_error": pl.Float64,
            "ci_lower": pl.Float64,
            "ci_upper": pl.Float64,
            "p_value": pl.Float64,
            "n_obs": pl.Int32,
            "n_units": pl.Int32,
            "pre_trend_wald_stat": pl.Float64,
            "pre_trend_pvalue": pl.Float64,
            "parallel_trends_pass": pl.Boolean,
            "methodological_note": pl.String,
        },
    )
    counts["features.causal_event_study"] = _write_feature_table(
        db_manager,
        es_df,
        table_name="causal_event_study",
        parquet_path=settings.features_dir / "causal_event_study.parquet",
    )

    cate_df = pl.DataFrame(
        cate_rows,
        schema={
            "outcome_col": pl.String,
            "stratum_col": pl.String,
            "stratum_value": pl.String,
            "n_units": pl.Int32,
            "n_obs": pl.Int32,
            "att_estimate": pl.Float64,
            "std_error": pl.Float64,
            "ci_lower": pl.Float64,
            "ci_upper": pl.Float64,
            "p_value": pl.Float64,
        },
    )
    counts["features.causal_cate_summary"] = _write_feature_table(
        db_manager,
        cate_df,
        table_name="causal_cate_summary",
        parquet_path=settings.features_dir / "causal_cate_summary.parquet",
    )

    sim_base = (
        panel_df.filter(
            pl.col("ideb_anos_iniciais").is_not_null()
            & (pl.col("pix_2023_brl") > 0.0)
            & pl.col("population_reference").is_not_null()
        )
        .sort("year", descending=True)
        .unique(subset=["ibge_code"], keep="first")
    )

    candidates: list[ReallocationCandidate] = []
    for row in sim_base.iter_rows(named=True):
        tier = str(row.get("population_tier") or "unknown")
        marginal = max(float(tier_cate_map.get(tier, 0.05)), 0.05)
        raw_atyp = float(row.get("avg_atypicality_score") or 0.0)
        raw_vague = float(row.get("avg_vagueness_index") or 50.0)
        candidates.append(
            ReallocationCandidate(
                ibge_code=str(row["ibge_code"]),
                municipality_name=str(row.get("municipality_name") or row["ibge_code"]),
                uf=str(row.get("uf") or ""),
                region=str(row.get("region") or "Desconhecida"),
                population_reference=max(int(row["population_reference"]), 1),
                baseline_allocation_brl=float(row["pix_2023_brl"]),
                atypicality_score=min(max(raw_atyp, 0.0), 100.0),
                vagueness_index=min(max(raw_vague, 0.0), 100.0),
                baseline_outcome=float(row["ideb_anos_iniciais"]),
                marginal_impact_per_million=marginal,
            )
        )

    sim_result = simulate_counterfactual_reallocation(candidates, ReallocationConstraints())
    sim_rows = [
        {
            "ibge_code": alloc.ibge_code,
            "municipality_name": alloc.municipality_name,
            "uf": alloc.uf,
            "region": alloc.region,
            "baseline_brl": alloc.baseline_brl,
            "simulated_brl": alloc.simulated_brl,
            "delta_brl": alloc.delta_brl,
            "expected_outcome_gain": alloc.expected_outcome_gain,
            "total_budget_brl": sim_result.total_budget_brl,
            "reallocated_budget_brl": sim_result.reallocated_budget_brl,
            "expected_net_gain": sim_result.expected_net_gain,
            "solver_status": sim_result.solver_status,
            "disclaimer": SIMULATION_DISCLAIMER,
        }
        for alloc in sim_result.allocations
    ]
    sim_df = pl.DataFrame(
        sim_rows,
        schema={
            "ibge_code": pl.String,
            "municipality_name": pl.String,
            "uf": pl.String,
            "region": pl.String,
            "baseline_brl": pl.Float64,
            "simulated_brl": pl.Float64,
            "delta_brl": pl.Float64,
            "expected_outcome_gain": pl.Float64,
            "total_budget_brl": pl.Float64,
            "reallocated_budget_brl": pl.Float64,
            "expected_net_gain": pl.Float64,
            "solver_status": pl.String,
            "disclaimer": pl.String,
        },
    )
    counts["features.counterfactual_reallocation"] = _write_feature_table(
        db_manager,
        sim_df,
        table_name="counterfactual_reallocation",
        parquet_path=settings.features_dir / "counterfactual_reallocation.parquet",
    )

    if _table_exists(db_manager, "marts", "fct_rdd_municipal_panel"):
        rdd_df = db_manager.query_polars("SELECT * FROM marts.fct_rdd_municipal_panel")
        rdd_rows: list[dict[str, object]] = []
        rdd_outcomes = (
            "ideb_anos_iniciais_2023",
            "ideb_anos_finais_2023",
            "infant_mortality_2022",
            "infant_mortality_2023",
            "log_gdp_per_capita_2023",
            "formal_jobs_per_1k_2023",
            "avg_monthly_wage_sm_2023",
            "log_pix_post_per_capita",
        )
        for out_col in rdd_outcomes:
            if out_col not in rdd_df.columns:
                continue
            try:
                rdd_res = estimate_close_election_rdd(
                    rdd_df,
                    CloseElectionRDDSpec(
                        outcome_col=out_col,
                        running_variable_col="allied_mayor_vote_margin",
                        bandwidth=0.10,
                        polynomial_order=1,
                    ),
                )
            except ValueError:
                continue
            rdd_rows.append(
                {
                    "outcome_col": rdd_res.outcome_col,
                    "running_variable_col": rdd_res.running_variable_col,
                    "bandwidth": rdd_res.bandwidth,
                    "polynomial_order": rdd_res.polynomial_order,
                    "kernel": rdd_res.kernel,
                    "n_left": rdd_res.n_left,
                    "n_right": rdd_res.n_right,
                    "local_ate": rdd_res.local_ate,
                    "std_error": rdd_res.std_error,
                    "ci_lower": rdd_res.ci_lower,
                    "ci_upper": rdd_res.ci_upper,
                    "p_value": rdd_res.p_value,
                }
            )
        if rdd_rows:
            rdd_feat_df = pl.DataFrame(
                rdd_rows,
                schema={
                    "outcome_col": pl.String,
                    "running_variable_col": pl.String,
                    "bandwidth": pl.Float64,
                    "polynomial_order": pl.Int32,
                    "kernel": pl.String,
                    "n_left": pl.Int32,
                    "n_right": pl.Int32,
                    "local_ate": pl.Float64,
                    "std_error": pl.Float64,
                    "ci_lower": pl.Float64,
                    "ci_upper": pl.Float64,
                    "p_value": pl.Float64,
                },
            )
            counts["features.causal_rdd_results"] = _write_feature_table(
                db_manager,
                rdd_feat_df,
                table_name="causal_rdd_results",
                parquet_path=settings.features_dir / "causal_rdd_results.parquet",
            )

    logger.info("Materialized Wave 4 causal feature tables: %s", counts)
    return counts
