"""Unit and end-to-end tests for Wave 4 (outcomes, causal inference, and counterfactual sim)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from radar_emendas.config import Settings
from radar_emendas.features.pipeline_wave4 import run_wave4_causal_pipeline
from radar_emendas.ingestion.outcomes import OutcomesConnector
from radar_emendas.modeling.causal import (
    CloseElectionRDDSpec,
    estimate_close_election_rdd,
    estimate_event_study_did,
)
from radar_emendas.prescriptive.simulator import (
    ReallocationCandidate,
    ReallocationConstraints,
    simulate_counterfactual_reallocation,
)
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.marts_wave4 import build_wave4_marts
from radar_emendas.processing.quality import CheckStatus, run_data_quality_checks
from radar_emendas.processing.staging_wave4 import run_wave4_staging_pipeline


def test_event_study_did_recovers_synthetic_effect_and_parallel_trends() -> None:
    rng = np.random.default_rng(42)
    years = [2017, 2019, 2021, 2023]
    rows: list[dict[str, object]] = []
    for unit_id in range(60):
        treated = 1.0 if unit_id < 30 else 0.0
        unit_fe = 4.5 + 0.03 * unit_id
        for yr in years:
            time_fe = 0.1 * ((yr - 2017) // 2)
            effect = 0.40 if (treated == 1.0 and yr == 2023) else 0.0
            noise = float(rng.normal(0.0, 0.05))
            rows.append(
                {
                    "ibge_code": f"11{unit_id:05d}",
                    "year": yr,
                    "high_pix_exposure": treated,
                    "ideb_anos_iniciais": unit_fe + time_fe + effect + noise,
                }
            )

    df = pl.DataFrame(rows)
    res = estimate_event_study_did(
        df,
        outcome_col="ideb_anos_iniciais",
        treatment_col="high_pix_exposure",
        treatment_year=2023,
    )
    assert res.reference_event_time == -2
    assert res.n_units == 60
    assert res.parallel_trends_pass is True
    post_pt = [pt for pt in res.points if pt.event_time == 0][0]
    assert 0.30 <= post_pt.estimate <= 0.50
    assert post_pt.p_value < 0.01


def test_close_election_rdd_recovers_cutoff_jump() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(-0.10, 0.10, size=240)
    y = 5.0 + 0.50 * (x >= 0.0) + 1.4 * x + rng.normal(0.0, 0.05, size=240)
    df = pl.DataFrame({"allied_mayor_vote_margin": x, "ideb": y})
    spec = CloseElectionRDDSpec(
        outcome_col="ideb",
        running_variable_col="allied_mayor_vote_margin",
        bandwidth=0.08,
        polynomial_order=1,
    )
    res = estimate_close_election_rdd(df, spec)
    assert 0.35 <= res.local_ate <= 0.65
    assert res.p_value < 0.01
    assert res.n_left > 20
    assert res.n_right > 20


def test_counterfactual_reallocation_conserves_budget_and_improves_impact() -> None:
    candidates = [
        ReallocationCandidate(
            ibge_code="1100015",
            municipality_name="Alta Atipicidade",
            uf="RO",
            region="Norte",
            population_reference=15000,
            baseline_allocation_brl=2_000_000.0,
            atypicality_score=85.0,
            vagueness_index=90.0,
            baseline_outcome=6.8,
            marginal_impact_per_million=0.10,
        ),
        ReallocationCandidate(
            ibge_code="2100055",
            municipality_name="Alta Necessidade A",
            uf="MA",
            region="Nordeste",
            population_reference=25000,
            baseline_allocation_brl=1_000_000.0,
            atypicality_score=15.0,
            vagueness_index=20.0,
            baseline_outcome=3.8,
            marginal_impact_per_million=0.25,
        ),
        ReallocationCandidate(
            ibge_code="2100105",
            municipality_name="Alta Necessidade B",
            uf="MA",
            region="Nordeste",
            population_reference=30000,
            baseline_allocation_brl=1_500_000.0,
            atypicality_score=20.0,
            vagueness_index=25.0,
            baseline_outcome=4.2,
            marginal_impact_per_million=0.22,
        ),
        ReallocationCandidate(
            ibge_code="3550308",
            municipality_name="Baseline Medio",
            uf="SP",
            region="Sudeste",
            population_reference=50000,
            baseline_allocation_brl=1_500_000.0,
            atypicality_score=35.0,
            vagueness_index=45.0,
            baseline_outcome=6.2,
            marginal_impact_per_million=0.12,
        ),
    ]
    res = simulate_counterfactual_reallocation(
        candidates,
        ReallocationConstraints(reallocation_fraction=0.25, max_atypicality_recipient=65.0),
    )
    by_code = {a.ibge_code: a for a in res.allocations}
    total_base = sum(a.baseline_brl for a in res.allocations)
    total_sim = sum(a.simulated_brl for a in res.allocations)
    assert abs(total_sim - total_base) < 1e-2
    assert by_code["1100015"].simulated_brl <= by_code["1100015"].baseline_brl + 1e-6
    assert res.expected_net_gain >= 0.0
    assert res.reallocated_budget_brl > 0.0


def test_wave4_connectors_and_end_to_end_pipeline(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()

    munis = [(f"11000{i}5", f"MUNICIPIO {i}", "RO", "Norte", 15000 + i * 5000) for i in range(1, 9)]
    muni_df = pl.DataFrame(
        [
            {
                "ibge_code": code,
                "municipality_name": name,
                "uf": uf,
                "region": reg,
                "population_reference": pop,
                "population_tier": "20k-50k" if pop >= 20000 else "<=20k",
            }
            for code, name, uf, reg, pop in munis
        ]
    )
    muni_df.write_parquet(settings.staging_dir / "ibge_municipalities.parquet")

    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    with db.connect() as conn:
        conn.execute(
            "CREATE OR REPLACE TABLE marts.dim_municipalities AS SELECT * FROM read_parquet(?)",
            [str(settings.staging_dir / "ibge_municipalities.parquet")],
        )
        funding_df = pl.DataFrame(
            [
                {
                    "ibge_code": code,
                    "source_system": "transferegov_pix",
                    "fiscal_year": 2023,
                    "amount_brl": float((idx + 1) * 300_000.0),
                }
                for idx, (code, _, _, _, _) in enumerate(munis)
            ]
        )
        funding_parquet = settings.staging_dir / "tmp_funding.parquet"
        funding_df.write_parquet(funding_parquet)
        conn.execute(
            "CREATE OR REPLACE TABLE marts.fct_municipality_year_funding AS "
            "SELECT * FROM read_parquet(?)",
            [str(funding_parquet)],
        )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/pesquisas/40/" in url:
            payload = [
                {
                    "id": 78187,
                    "res": [
                        {
                            "localidade": code[:6],
                            "res": {
                                "2017": f"{5.0 + idx * 0.1:.1f}",
                                "2019": f"{5.1 + idx * 0.1:.1f}",
                                "2021": f"{5.2 + idx * 0.1:.1f}",
                                "2023": f"{5.3 + idx * 0.1 + (0.3 if idx >= 6 else 0.0):.1f}",
                            },
                        }
                        for idx, (code, _, _, _, _) in enumerate(munis)
                    ],
                },
                {
                    "id": 78192,
                    "res": [
                        {
                            "localidade": code[:6],
                            "res": {
                                "2017": "4.2",
                                "2019": "4.3",
                                "2021": "4.4",
                                "2023": f"{4.5 + (0.2 if idx >= 6 else 0.0):.1f}",
                            },
                        }
                        for idx, (code, _, _, _, _) in enumerate(munis)
                    ],
                },
            ]
            return httpx.Response(200, json=payload)
        if "/pesquisas/38/" in url:
            payload = [
                {
                    "id": 47001,
                    "res": [
                        {
                            "localidade": code[:6],
                            "res": {
                                "2018": f"{22000 + idx * 500:.2f}",
                                "2019": f"{23000 + idx * 500:.2f}",
                                "2020": f"{24000 + idx * 500:.2f}",
                                "2021": f"{25000 + idx * 500:.2f}",
                                "2022": f"{26000 + idx * 500:.2f}",
                                "2023": f"{27000 + idx * 500 + (900 if idx >= 6 else 0):.2f}",
                            },
                        }
                        for idx, (code, _, _, _, _) in enumerate(munis)
                    ],
                }
            ]
            return httpx.Response(200, json=payload)
        if "/pesquisas/19/" in url:
            if "29764" in url:
                payload = [
                    {
                        "id": 29764,
                        "res": [
                            {
                                "localidade": code[:6],
                                "res": {
                                    "2018": "1200",
                                    "2019": "1250",
                                    "2020": "1260",
                                    "2021": "1300",
                                },
                            }
                            for code, _, _, _, _ in munis
                        ],
                    },
                    {
                        "id": 29765,
                        "res": [
                            {
                                "localidade": code[:6],
                                "res": {"2018": "2.1", "2019": "2.2", "2020": "2.2", "2021": "2.3"},
                            }
                            for code, _, _, _, _ in munis
                        ],
                    },
                ]
            else:
                payload = [
                    {
                        "id": 143536,
                        "res": [
                            {
                                "localidade": code[:6],
                                "res": {"2022": "1350", "2023": "1410", "2024": "1460"},
                            }
                            for code, _, _, _, _ in munis
                        ],
                    },
                    {
                        "id": 143558,
                        "res": [
                            {
                                "localidade": code[:6],
                                "res": {"2022": "2.4", "2023": "2.5", "2024": "2.6"},
                            }
                            for code, _, _, _, _ in munis
                        ],
                    },
                ]
            return httpx.Response(200, json=payload)
        if "/pesquisas/10111/" in url:
            payload = [
                {
                    "id": 329756,
                    "res": [
                        {
                            "localidade": code[:6],
                            "res": {"2010": f"{0.55 + idx * 0.03:.3f}"},
                        }
                        for idx, (code, _, _, _, _) in enumerate(munis)
                    ],
                }
            ]
            return httpx.Response(200, json=payload)
        payload = [
            {
                "id": 30279,
                "res": [
                    {
                        "localidade": code[:6],
                        "res": {
                            "2018": "12.1",
                            "2019": "11.8",
                            "2020": "11.5",
                            "2022": "10.9",
                            "2023": "10.4",
                            "2024": "9.9",
                        },
                    }
                    for code, _, _, _, _ in munis
                ],
            }
        ]
        return httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    artifacts = OutcomesConnector(uf_codes=("11",), client=client).fetch(settings.raw_dir)
    assert len(artifacts) == 5
    assert all(a.size_bytes > 0 for a in artifacts)

    staging_counts = run_wave4_staging_pipeline(settings)
    assert staging_counts["municipal_outcomes"] > 0
    assert staging_counts["municipality_idhm"] == 8

    mart_counts = build_wave4_marts(settings)
    assert mart_counts["marts.fct_municipal_outcomes"] == staging_counts["municipal_outcomes"]
    assert mart_counts["marts.fct_causal_panel"] == staging_counts["municipal_outcomes"]
    assert mart_counts["marts.dim_municipality_idhm"] == 8

    feat_counts = run_wave4_causal_pipeline(settings)
    assert feat_counts["features.causal_event_study"] > 0
    assert feat_counts["features.causal_cate_summary"] > 0
    assert feat_counts["features.counterfactual_reallocation"] == 8

    db = DuckDBManager(settings.duckdb_path)
    cate_strata = {
        r[0]
        for r in db.query_fetchall("SELECT DISTINCT stratum_col FROM features.causal_cate_summary")
    }
    assert "idhm_tier" in cate_strata

    report = run_data_quality_checks(settings, persist=False)
    checks_by_id = {c.check_id: c for c in report.checks}
    assert checks_by_id["outcomes_municipal_coverage"].status == CheckStatus.PASS
    assert checks_by_id["causal_event_study_validity"].status == CheckStatus.PASS
    assert checks_by_id["counterfactual_budget_conservation"].status == CheckStatus.PASS


def test_tse_mayoral_staging_and_rdd_pipeline(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()

    munis = [
        (f"1100{i:02d}5", f"CIDADE {i}", "RO", "Norte", 25000 + i * 1000)
        for i in range(1, 11)
    ]
    muni_df = pl.DataFrame(
        [
            {
                "ibge_code": code,
                "municipality_name": name,
                "uf": uf,
                "region": reg,
                "municipality_key": f"{uf}|{name}",
                "population_reference": pop,
                "population_tier": "small_10k_to_50k",
            }
            for code, name, uf, reg, pop in munis
        ]
    )
    muni_df.write_parquet(settings.staging_dir / "ibge_municipalities.parquet")

    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    with db.connect() as conn:
        conn.execute(
            "CREATE OR REPLACE TABLE marts.dim_municipalities AS SELECT * FROM read_parquet(?)",
            [str(settings.staging_dir / "ibge_municipalities.parquet")],
        )
        parl_df = pl.DataFrame(
            [{"name_norm": "PARL A", "party": "ABC"}, {"name_norm": "PARL B", "party": "XYZ"}]
        )
        parl_pq = settings.staging_dir / "tmp_parl.parquet"
        parl_df.write_parquet(parl_pq)
        conn.execute(
            "CREATE OR REPLACE TABLE marts.dim_parliamentarians AS SELECT * FROM read_parquet(?)",
            [str(parl_pq)],
        )
        pix_rows = [
            {
                "ibge_code": code,
                "fiscal_year": 2021,
                "author_name_norm": "PARL A",
                "amount_total_brl": float(1_200_000.0 if idx < 5 else 200_000.0),
            }
            for idx, (code, _, _, _, _) in enumerate(munis)
        ]
        pix_pq = settings.staging_dir / "tmp_pix.parquet"
        pl.DataFrame(pix_rows).write_parquet(pix_pq)
        conn.execute(
            "CREATE OR REPLACE TABLE marts.fct_emendas_pix AS SELECT * FROM read_parquet(?)",
            [str(pix_pq)],
        )
        fund_df = pl.DataFrame(
            [
                {
                    "ibge_code": code,
                    "source_system": "transferegov_pix",
                    "fiscal_year": yr,
                    "amount_brl": float(
                        (1_200_000.0 if idx < 5 else 200_000.0) if yr == 2021 else 500_000.0
                    ),
                }
                for idx, (code, _, _, _, _) in enumerate(munis)
                for yr in (2021, 2023)
            ]
        )
        fund_pq = settings.staging_dir / "tmp_fund.parquet"
        fund_df.write_parquet(fund_pq)
        conn.execute(
            "CREATE OR REPLACE TABLE marts.fct_municipality_year_funding AS "
            "SELECT * FROM read_parquet(?)",
            [str(fund_pq)],
        )

    out_dir = settings.raw_dir / "outcomes"
    out_dir.mkdir(parents=True, exist_ok=True)
    ideb_lines = []
    for idx, (code, _, _, _, _) in enumerate(munis):
        for yr in (2017, 2019, 2021, 2023):
            bump = 0.4 if (idx < 5 and yr == 2023) else 0.0
            ideb_lines.append(
                json.dumps(
                    {
                        "ibge_code6": code[:6],
                        "indicator": "ideb_anos_iniciais",
                        "year": yr,
                        "value_raw": f"{5.0 + bump:.2f}",
                    }
                )
            )
    (out_dir / "ideb_municipios.jsonl").write_text("\n".join(ideb_lines) + "\n", encoding="utf-8")

    tse_dir = settings.raw_dir / "tse"
    tse_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "ANO_ELEICAO;NR_TURNO;DS_CARGO;SG_UF;NM_MUNICIPIO;"
        "NM_CANDIDATO;SG_PARTIDO;QT_VOTOS_NOMINAIS"
    )
    csv_lines = [header]
    for idx, (_, name, uf, _, _) in enumerate(munis):
        if idx < 5:
            votes_a, votes_b = 520 + idx * 5, 480 - idx * 5
        else:
            votes_a, votes_b = 480 - (idx - 5) * 5, 520 + (idx - 5) * 5
        csv_lines.append(f"2020;1;PREFEITO;{uf};{name};CAND A;ABC;{votes_a}")
        csv_lines.append(f"2020;1;PREFEITO;{uf};{name};CAND B;XYZ;{votes_b}")
    with zipfile.ZipFile(tse_dir / "votacao_candidato_munzona_2020.zip", "w") as zf:
        zf.writestr("votacao_candidato_munzona_2020_RO.csv", "\n".join(csv_lines))

    st_counts = run_wave4_staging_pipeline(settings)
    assert st_counts["tse_mayoral_elections"] == 10

    m_counts = build_wave4_marts(settings)
    assert m_counts["marts.fct_mayoral_elections"] == 10
    assert m_counts["marts.fct_rdd_municipal_panel"] == 10

    f_counts = run_wave4_causal_pipeline(settings)
    assert f_counts["features.causal_rdd_results"] >= 1

    report = run_data_quality_checks(settings, persist=False)
    checks_by_id = {c.check_id: c for c in report.checks}
    assert checks_by_id["causal_rdd_validity"].status == CheckStatus.PASS
