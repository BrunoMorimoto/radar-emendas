"""Tests for the unified Wave 1-4 analytical services and FastAPI REST endpoints."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from radar_emendas.api.app import create_app
from radar_emendas.config import Settings
from radar_emendas.processing.database import DuckDBManager


def _write_table(db: DuckDBManager, tmp_dir: Path, fq_name: str, df: pl.DataFrame) -> None:
    parquet_path = tmp_dir / f"{fq_name.replace('.', '_')}.parquet"
    df.write_parquet(parquet_path)
    with db.connect() as conn:
        conn.execute(
            f"CREATE OR REPLACE TABLE {fq_name} AS SELECT * FROM read_parquet(?)",
            [str(parquet_path)],
        )


@pytest.fixture()
def seeded_settings(tmp_path: Path) -> Settings:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    _write_table(
        db,
        scratch,
        "marts.dim_municipalities",
        pl.DataFrame(
            [
                {
                    "ibge_code": "1100015",
                    "municipality_name": "Alta Floresta D'Oeste",
                    "uf": "RO",
                    "region": "Norte",
                    "population_reference": 21494,
                    "population_tier": "small_10k_to_50k",
                },
                {
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "uf": "SP",
                    "region": "Sudeste",
                    "population_reference": 11451999,
                    "population_tier": "metropolis_over_500k",
                },
            ]
        ),
    )

    scored_df = pl.DataFrame(
        [
            {
                "source_system": "transferegov_pix",
                "fiscal_year": 2023,
                "ibge_code": "1100015",
                "municipality_name": "Alta Floresta D'Oeste",
                "uf": "RO",
                "region": "Norte",
                "population": 21494,
                "amount_brl": 3_000_000.0,
                "pix_amount_brl": 3_000_000.0,
                "pix_share": 1.0,
                "amendment_count": 4,
                "distinct_authors": 2,
                "author_hhi": 0.5,
                "population_tier": "small_10k_to_50k",
                "amount_per_capita": 139.57,
                "log1p_amount_per_capita": 4.95,
                "log1p_amount_brl": 14.91,
                "log1p_amendment_count": 1.61,
                "zero_vote_amount_share": 0.25,
                "log1p_weighted_electoral_disconnect": 0.5,
                "stratum_median": 3.0,
                "stratum_mad": 0.5,
                "modified_z_score": 2.6,
                "is_statistical_outlier": False,
                "iforest_atypicality": 42.0,
                "top_contributing_features": "amount_per_capita,zero_vote_amount_share",
                "atypicality_score": 52.0,
                "risk_priority": "medium",
            },
            {
                "source_system": "transferegov_pix",
                "fiscal_year": 2023,
                "ibge_code": "3550308",
                "municipality_name": "São Paulo",
                "uf": "SP",
                "region": "Sudeste",
                "population": 11451999,
                "amount_brl": 8_000_000.0,
                "pix_amount_brl": 8_000_000.0,
                "pix_share": 1.0,
                "amendment_count": 10,
                "distinct_authors": 5,
                "author_hhi": 0.2,
                "population_tier": "metropolis_over_500k",
                "amount_per_capita": 0.70,
                "log1p_amount_per_capita": 0.53,
                "log1p_amount_brl": 15.89,
                "log1p_amendment_count": 2.40,
                "zero_vote_amount_share": 0.0,
                "log1p_weighted_electoral_disconnect": 0.0,
                "stratum_median": 0.5,
                "stratum_mad": 0.2,
                "modified_z_score": 0.2,
                "is_statistical_outlier": False,
                "iforest_atypicality": 15.0,
                "top_contributing_features": "amount_per_capita",
                "atypicality_score": 18.0,
                "risk_priority": "low",
            },
        ]
    )
    _write_table(db, scratch, "features.municipality_year_scored", scored_df)
    _write_table(
        db,
        scratch,
        "features.municipality_risk_profile",
        scored_df.with_columns(
            pl.lit(3).alias("workplans_count"),
            pl.lit(3.5).alias("mean_specificity_score"),
            pl.lit(40.0).alias("mean_vagueness_index"),
        ),
    )

    _write_table(
        db,
        scratch,
        "marts.dim_companies",
        pl.DataFrame(
            [
                {
                    "cnpj": "11724877000141",
                    "razao_social": "CONSTRUTORA EXEMPLO LTDA",
                    "uf": "RO",
                    "municipality_raw": "PORTO VELHO",
                    "opening_date": "2010-05-01",
                    "share_capital_brl": 500_000.0,
                    "porte": "ME",
                }
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "marts.dim_company_cnaes",
        pl.DataFrame(
            [
                {
                    "cnpj": "11724877000141",
                    "cnae_code": "4120400",
                    "cnae_description": "Construcao de edificios",
                    "is_primary": True,
                },
                {
                    "cnpj": "11724877000141",
                    "cnae_code": "4211101",
                    "cnae_description": "Construcao de rodovias e ferrovias",
                    "is_primary": False,
                },
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "features.supplier_network_risk",
        pl.DataFrame(
            [
                {
                    "cnpj": "11724877000141",
                    "razao_social": "CONSTRUTORA EXEMPLO LTDA",
                    "uf": "RO",
                    "total_received_brl": 1_250_000.0,
                    "community_id": 2,
                    "pagerank": 0.045,
                    "distinct_parliamentarians": 4,
                    "distinct_states": 2,
                    "shortest_path_to_campaign_donor": 1,
                    "direct_campaign_matches": 1,
                    "qsa_campaign_matches": 1,
                    "max_cnae_similarity": 0.62,
                }
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "marts.fct_supplier_campaign_matches",
        pl.DataFrame(
            [
                {
                    "supplier_cnpj": "11724877000141",
                    "candidate_name_norm": "CANDIDATO ALPHA",
                    "candidate_uf": "RO",
                    "party": "MDB",
                    "election_year": 2022,
                    "link_role": "donor",
                    "counterparty_name_norm": "SOCIO TESTE",
                    "campaign_amount_brl": 40_000.0,
                    "match_confidence": 0.98,
                    "match_method": "masked_cpf_and_name",
                }
            ]
        ),
    )

    _write_table(
        db,
        scratch,
        "marts.fct_municipal_outcomes",
        pl.DataFrame(
            [
                {
                    "ibge_code": "1100015",
                    "year": 2021,
                    "ideb_anos_iniciais": 5.1,
                    "ideb_anos_finais": 4.5,
                    "infant_mortality_rate": 11.2,
                },
                {
                    "ibge_code": "1100015",
                    "year": 2023,
                    "ideb_anos_iniciais": 5.3,
                    "ideb_anos_finais": 4.7,
                    "infant_mortality_rate": None,
                },
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "marts.fct_causal_panel",
        pl.DataFrame(
            [
                {
                    "ibge_code": "1100015",
                    "municipality_name": "Alta Floresta D'Oeste",
                    "uf": "RO",
                    "region": "Norte",
                    "population_reference": 21494,
                    "population_tier": "small_10k_to_50k",
                    "pix_2023_brl": 3_000_000.0,
                    "avg_atypicality_score": 52.0,
                    "avg_vagueness_index": 40.0,
                    "ideb_anos_iniciais": 5.3,
                    "year": 2023,
                },
                {
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "uf": "SP",
                    "region": "Sudeste",
                    "population_reference": 11451999,
                    "population_tier": "metropolis_over_500k",
                    "pix_2023_brl": 8_000_000.0,
                    "avg_atypicality_score": 18.0,
                    "avg_vagueness_index": 30.0,
                    "ideb_anos_iniciais": 6.1,
                    "year": 2023,
                },
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "features.causal_event_study",
        pl.DataFrame(
            [
                {
                    "outcome_col": "ideb_anos_finais",
                    "treatment_col": "high_pix_exposure",
                    "reference_event_time": -2,
                    "event_time": 0,
                    "estimate": 0.02,
                    "std_error": 0.015,
                    "ci_lower": -0.01,
                    "ci_upper": 0.05,
                    "p_value": 0.18,
                    "n_obs": 5000,
                    "n_units": 2500,
                    "pre_trend_wald_stat": 2.4,
                    "pre_trend_pvalue": 0.30,
                    "parallel_trends_pass": True,
                    "methodological_note": "TWFE CR1",
                }
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "features.causal_cate_summary",
        pl.DataFrame(
            [
                {
                    "outcome_col": "ideb_anos_iniciais",
                    "stratum_col": "population_tier",
                    "stratum_value": "small_10k_to_50k",
                    "n_units": 1200,
                    "n_obs": 2400,
                    "att_estimate": 0.05,
                    "std_error": 0.02,
                    "ci_lower": 0.01,
                    "ci_upper": 0.09,
                    "p_value": 0.02,
                }
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "features.causal_rdd_results",
        pl.DataFrame(
            [
                {
                    "outcome_col": "ideb_anos_iniciais_2023",
                    "running_variable_col": "allied_mayor_vote_margin",
                    "bandwidth": 0.10,
                    "polynomial_order": 1,
                    "kernel": "triangular",
                    "n_left": 120,
                    "n_right": 135,
                    "local_ate": 0.04,
                    "std_error": 0.03,
                    "ci_lower": -0.02,
                    "ci_upper": 0.10,
                    "p_value": 0.18,
                }
            ]
        ),
    )
    _write_table(
        db,
        scratch,
        "features.counterfactual_reallocation",
        pl.DataFrame(
            [
                {
                    "ibge_code": "1100015",
                    "municipality_name": "Alta Floresta D'Oeste",
                    "uf": "RO",
                    "region": "Norte",
                    "baseline_brl": 3_000_000.0,
                    "simulated_brl": 3_400_000.0,
                    "delta_brl": 400_000.0,
                    "expected_outcome_gain": 0.01,
                    "total_budget_brl": 11_000_000.0,
                    "reallocated_budget_brl": 400_000.0,
                    "expected_net_gain": 0.01,
                    "solver_status": "Optimization terminated successfully.",
                    "disclaimer": "Simulacao condicional.",
                },
                {
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "uf": "SP",
                    "region": "Sudeste",
                    "baseline_brl": 8_000_000.0,
                    "simulated_brl": 7_600_000.0,
                    "delta_brl": -400_000.0,
                    "expected_outcome_gain": -0.005,
                    "total_budget_brl": 11_000_000.0,
                    "reallocated_budget_brl": 400_000.0,
                    "expected_net_gain": 0.01,
                    "solver_status": "Optimization terminated successfully.",
                    "disclaimer": "Simulacao condicional.",
                },
            ]
        ),
    )
    return settings


def test_api_wave1_to_wave4_endpoints(seeded_settings: Settings) -> None:
    client = TestClient(create_app(seeded_settings))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["duckdb_exists"] is True

    filters = client.get("/api/v1/wave1/filters")
    assert filters.status_code == 200
    assert filters.json()["fiscal_years"] == [2023]

    overview = client.get("/api/v1/wave1/overview")
    assert overview.status_code == 200
    assert overview.json()["municipalities_count"] == 2
    assert overview.json()["total_amount_brl"] == pytest.approx(11_000_000.0)

    top_atyp = client.get("/api/v1/municipalities/top-atypical", params={"limit": 5})
    assert top_atyp.status_code == 200
    assert top_atyp.json()[0]["ibge_code"] == "1100015"

    dossier = client.get("/api/v1/municipalities/1100015")
    assert dossier.status_code == 200
    body = dossier.json()
    assert len(body["cohorts"]) == 1
    assert len(body["outcomes"]) == 2
    assert body["reallocation"]["delta_brl"] == pytest.approx(400_000.0)
    assert "nao constituem prova" in body["methodological_disclaimer"]

    assert client.get("/api/v1/municipalities/9999999").status_code == 404
    assert client.get("/api/v1/municipalities/invalid").status_code == 422

    top_sup = client.get("/api/v1/suppliers/top-network")
    assert top_sup.status_code == 200
    assert top_sup.json()[0]["cnpj"] == "11724877000141"

    sup = client.get("/api/v1/suppliers/11.724.877/0001-41")
    assert sup.status_code == 200
    sup_body = sup.json()
    assert len(sup_body["cnaes"]) == 2
    assert sup_body["campaign_matches"][0]["match_confidence"] == pytest.approx(0.98)

    assert client.get("/api/v1/suppliers/00000000000191").status_code == 404
    assert client.get("/api/v1/suppliers/not-a-cnpj").status_code == 422
    assert client.get("/api/v1/suppliers/123456789012345").status_code == 422

    es = client.get("/api/v1/causal/event-study")
    assert es.status_code == 200
    assert es.json()[0]["parallel_trends_pass"] is True

    cate = client.get("/api/v1/causal/cate")
    assert cate.status_code == 200
    assert cate.json()[0]["stratum_value"] == "small_10k_to_50k"

    rdd = client.get("/api/v1/causal/rdd")
    assert rdd.status_code == 200
    assert rdd.json()[0]["outcome_col"] == "ideb_anos_iniciais_2023"

    audit = client.post(
        "/api/v1/prescriptive/audit-plan",
        json={
            "constraints": {"max_items": 1, "max_effort_hours": 40.0},
            "min_atypicality": 10.0,
        },
    )
    assert audit.status_code == 200
    assert len(audit.json()["selected"]) == 1

    sim = client.post(
        "/api/v1/prescriptive/reallocation",
        json={"constraints": {"reallocation_fraction": 0.20}, "limit": 10},
    )
    assert sim.status_code == 200
    sim_body = sim.json()
    assert sim_body["total_budget_brl"] == pytest.approx(11_000_000.0)
    assert sim_body["expected_net_gain"] >= 0.0
    assert sum(a["simulated_brl"] for a in sim_body["allocations"]) == pytest.approx(11_000_000.0)

    quality = client.get("/api/v1/quality")
    assert quality.status_code == 200
    assert "overall_status" in quality.json()
