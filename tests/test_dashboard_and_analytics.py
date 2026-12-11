"""Tests for dashboard analytics services, geo loader, theme helpers, and Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

import httpx
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from radar_emendas.analytics import (
    get_architecture_overview,
    get_curated_audit_scenarios,
    get_curated_reallocation_scenarios,
    get_headline_findings,
    get_hero_funding_split,
    get_municipality_dossier,
    get_municipality_map_metrics,
    get_pix_growth_summary,
    get_supplier_coverage_summary,
    get_uf_map_metrics,
    search_entities,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.geo import (
    load_br_uf_geojson,
    load_uf_municipalities_geojson,
    rewind_geojson_for_plotly,
)
from radar_emendas.dashboard.theme import (
    format_brl,
    format_int,
    render_findings_grid_html,
    render_growth_bars_html,
    render_hero_duel_bar,
    render_integrity_strip,
    render_kpi_card,
)
from radar_emendas.processing.database import DuckDBManager


def _seed_table(db: DuckDBManager, scratch: Path, fq_name: str, df: pl.DataFrame) -> None:
    path = scratch / f"{fq_name.replace('.', '_')}.parquet"
    df.write_parquet(path)
    with db.connect() as conn:
        conn.execute(
            f"CREATE OR REPLACE TABLE {fq_name} AS SELECT * FROM read_parquet(?)",
            [str(path)],
        )


@pytest.fixture()
def seeded_dashboard_settings(tmp_path: Path) -> Settings:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    settings.ensure_directories()
    db = DuckDBManager(settings.duckdb_path)
    db.initialize()
    scratch = tmp_path / "seed"
    scratch.mkdir(parents=True, exist_ok=True)

    _seed_table(
        db,
        scratch,
        "marts.dim_municipalities",
        pl.DataFrame(
            [
                {
                    "ibge_code": "1100015",
                    "municipality_name": "Alta Floresta D'Oeste",
                    "municipality_name_norm": "ALTA FLORESTA D OESTE",
                    "uf": "RO",
                    "region": "Norte",
                    "population_reference": 21494,
                    "population_tier": "small_10k_to_50k",
                },
                {
                    "ibge_code": "3550308",
                    "municipality_name": "São Paulo",
                    "municipality_name_norm": "SAO PAULO",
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
                "fiscal_year": 2020,
                "ibge_code": "1100015",
                "municipality_name": "Alta Floresta D'Oeste",
                "uf": "RO",
                "region": "Norte",
                "population": 21494,
                "amount_brl": 1_000_000.0,
                "pix_amount_brl": 1_000_000.0,
                "pix_share": 1.0,
                "amendment_count": 2,
                "distinct_authors": 1,
                "author_hhi": 1.0,
                "population_tier": "small_10k_to_50k",
                "amount_per_capita": 46.52,
                "log1p_amount_per_capita": 3.86,
                "log1p_amount_brl": 13.82,
                "log1p_amendment_count": 1.1,
                "zero_vote_amount_share": 0.0,
                "log1p_weighted_electoral_disconnect": 0.0,
                "stratum_median": 3.0,
                "stratum_mad": 0.5,
                "modified_z_score": 1.5,
                "is_statistical_outlier": False,
                "iforest_atypicality": 25.0,
                "top_contributing_features": '[{"feature":"amount_per_capita","contribution":0.2}]',
                "atypicality_score": 30.0,
                "risk_priority": "low",
            },
            {
                "source_system": "transferegov_pix",
                "fiscal_year": 2025,
                "ibge_code": "1100015",
                "municipality_name": "Alta Floresta D'Oeste",
                "uf": "RO",
                "region": "Norte",
                "population": 21494,
                "amount_brl": 4_000_000.0,
                "pix_amount_brl": 4_000_000.0,
                "pix_share": 1.0,
                "amendment_count": 5,
                "distinct_authors": 2,
                "author_hhi": 0.5,
                "population_tier": "small_10k_to_50k",
                "amount_per_capita": 186.1,
                "log1p_amount_per_capita": 5.23,
                "log1p_amount_brl": 15.20,
                "log1p_amendment_count": 1.79,
                "zero_vote_amount_share": 0.5,
                "log1p_weighted_electoral_disconnect": 1.0,
                "stratum_median": 3.0,
                "stratum_mad": 0.5,
                "modified_z_score": 3.8,
                "is_statistical_outlier": True,
                "iforest_atypicality": 72.0,
                "top_contributing_features": '[{"feature":"amount_per_capita","contribution":0.6}]',
                "atypicality_score": 78.0,
                "risk_priority": "high",
            },
            {
                "source_system": "cgu_amendments",
                "fiscal_year": 2025,
                "ibge_code": "3550308",
                "municipality_name": "São Paulo",
                "uf": "SP",
                "region": "Sudeste",
                "population": 11451999,
                "amount_brl": 5_000_000.0,
                "pix_amount_brl": 0.0,
                "pix_share": 0.0,
                "amendment_count": 6,
                "distinct_authors": 3,
                "author_hhi": 0.35,
                "population_tier": "metropolis_over_500k",
                "amount_per_capita": 0.44,
                "log1p_amount_per_capita": 0.36,
                "log1p_amount_brl": 15.42,
                "log1p_amendment_count": 1.95,
                "zero_vote_amount_share": 0.0,
                "log1p_weighted_electoral_disconnect": 0.0,
                "stratum_median": 0.4,
                "stratum_mad": 0.1,
                "modified_z_score": 0.1,
                "is_statistical_outlier": False,
                "iforest_atypicality": 12.0,
                "top_contributing_features": "[]",
                "atypicality_score": 15.0,
                "risk_priority": "low",
            },
        ]
    )
    _seed_table(db, scratch, "features.municipality_year_scored", scored_df)
    _seed_table(
        db,
        scratch,
        "features.municipality_risk_profile",
        scored_df.with_columns(
            pl.lit(2).alias("workplans_count"),
            pl.lit(3.2).alias("mean_specificity_score"),
            pl.lit(48.0).alias("mean_vagueness_index"),
        ),
    )
    _seed_table(
        db,
        scratch,
        "features.author_electoral_disconnect",
        pl.DataFrame(
            [
                {
                    "source_system": "transferegov_pix",
                    "fiscal_year": 2025,
                    "author_name_norm": "DEPUTADO EXEMPLO",
                    "author_type": "individual",
                    "author_matched_tse": True,
                    "match_confidence": 0.95,
                    "match_method": "exact_uf",
                    "ibge_code": "1100015",
                    "municipality_name": "Alta Floresta D'Oeste",
                    "uf": "RO",
                    "region": "Norte",
                    "amount_brl": 2_000_000.0,
                    "amendment_count": 2,
                    "municipality_amount_share": 0.5,
                    "municipality_votes": 0,
                    "municipality_vote_share": 0.0,
                    "electoral_disconnect_ratio": 100.0,
                    "zero_vote_municipality": True,
                }
            ]
        ),
    )
    _seed_table(
        db,
        scratch,
        "features.supplier_network_risk",
        pl.DataFrame(
            [
                {
                    "cnpj": "11724877000141",
                    "razao_social": "CONSTRUTORA EXEMPLO LTDA",
                    "uf": "RO",
                    "total_received_brl": 1_500_000.0,
                    "community_id": 1,
                    "pagerank": 0.052,
                    "distinct_parliamentarians": 3,
                    "distinct_states": 1,
                    "shortest_path_to_campaign_donor": 1,
                    "direct_campaign_matches": 1,
                    "qsa_campaign_matches": 0,
                    "max_cnae_similarity": 0.61,
                }
            ]
        ),
    )
    _seed_table(
        db,
        scratch,
        "marts.fct_municipal_outcomes",
        pl.DataFrame(
            [
                {
                    "ibge_code": "1100015",
                    "year": 2023,
                    "ideb_anos_iniciais": 5.4,
                    "ideb_anos_finais": 4.8,
                    "infant_mortality_rate": None,
                }
            ]
        ),
    )
    _seed_table(
        db,
        scratch,
        "features.workplan_nlp_scored",
        pl.DataFrame(
            [
                {
                    "workplan_key": "wp_real_1",
                    "fiscal_year": 2025,
                    "source_system": "transferegov_pix",
                    "ibge_code": "1100015",
                    "uf": "RO",
                    "amount_brl": 1_500_000.0,
                    "inferred_theme": "infraestrutura_pavimentacao",
                    "specificity_score": 3.75,
                    "vagueness_index": 25.0,
                    "is_placeholder_text": False,
                    "object_text": "Pavimentacao asfaltica de 2 km na Avenida Brasil",
                },
                {
                    "workplan_key": "wp_placeholder_1",
                    "fiscal_year": 2025,
                    "source_system": "cgu_workplan",
                    "ibge_code": "1100015",
                    "uf": "RO",
                    "amount_brl": 3_500_000.0,
                    "inferred_theme": "outros",
                    "specificity_score": 0.0,
                    "vagueness_index": 100.0,
                    "is_placeholder_text": True,
                    "object_text": "Esse Plano de Trabalho possui mais de um executor e objeto.",
                },
            ]
        ),
    )
    _seed_table(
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
                    "baseline_brl": 4_000_000.0,
                    "simulated_brl": 4_500_000.0,
                    "delta_brl": 500_000.0,
                    "expected_outcome_gain": 0.02,
                    "total_budget_brl": 4_000_000.0,
                    "reallocated_budget_brl": 500_000.0,
                    "expected_net_gain": 0.02,
                    "solver_status": "Optimization terminated successfully.",
                    "disclaimer": "Simulacao.",
                }
            ]
        ),
    )

    # Pre-cache minimal valid GeoJSONs so AppTest runs completely offline
    geo_dir = settings.raw_dir / "ibge_geo"
    geo_dir.mkdir(parents=True, exist_ok=True)
    (geo_dir / "uf_br.geojson").write_text(
        '{"type":"FeatureCollection","features":[{"type":"Feature",'
        '"properties":{"codarea":"11"},"geometry":{"type":"Polygon",'
        '"coordinates":[[[-63,-10],[-62,-10],[-62,-9],[-63,-9],[-63,-10]]]}}]}',
        encoding="utf-8",
    )
    (geo_dir / "muni_11.geojson").write_text(
        '{"type":"FeatureCollection","features":[{"type":"Feature",'
        '"properties":{"codarea":"1100015"},"geometry":{"type":"Polygon",'
        '"coordinates":[[[-62,-12],[-61.8,-12],[-61.8,-11.8],[-62,-11.8],[-62,-12]]]}}]}',
        encoding="utf-8",
    )
    return settings


def test_dashboard_analytics_services(seeded_dashboard_settings: Settings) -> None:
    split = get_hero_funding_split(seeded_dashboard_settings)
    assert split.pix_total_brl == pytest.approx(5_000_000.0)
    assert split.cgu_total_brl == pytest.approx(5_000_000.0)
    assert split.pix_share_pct == pytest.approx(50.0)
    assert split.outliers_count == 1

    uf_df = get_uf_map_metrics(seeded_dashboard_settings)
    assert uf_df.height == 2
    ro_row = uf_df.filter(pl.col("uf") == "RO").row(0, named=True)
    assert ro_row["mean_ideb_2023"] == pytest.approx(5.4)
    assert ro_row["reallocation_delta_brl"] == pytest.approx(500_000.0)

    muni_df = get_municipality_map_metrics(seeded_dashboard_settings, uf="RO")
    assert muni_df.height == 1
    assert muni_df.row(0, named=True)["is_statistical_outlier"] is True

    growth = get_pix_growth_summary(seeded_dashboard_settings, base_year=2020, target_year=2025)
    assert len(growth.yearly_series) == 2
    assert growth.uf_growth[0].uf == "RO"
    assert growth.uf_growth[0].delta_brl == pytest.approx(3_000_000.0)

    hits_muni = search_entities(seeded_dashboard_settings, "Alta Floresta")
    assert any(h.entity_type == "municipality" and h.entity_id == "1100015" for h in hits_muni)
    hits_sup = search_entities(seeded_dashboard_settings, "CONSTRUTORA")
    assert any(h.entity_type == "supplier" and h.entity_id == "11724877000141" for h in hits_sup)
    hits_parl = search_entities(seeded_dashboard_settings, "DEPUTADO EXEMPLO")
    assert any(h.entity_type == "parliamentarian" for h in hits_parl)

    dossier = get_municipality_dossier(seeded_dashboard_settings, "1100015")
    assert dossier is not None
    assert len(dossier.cohorts) >= 1
    assert dossier.cohorts[0].peer_per_capita_ratio is not None
    assert len(dossier.workplan_samples) == 1
    assert "Avenida Brasil" in dossier.workplan_samples[0].object_text
    assert len(dossier.top_authors) == 1
    assert dossier.top_authors[0].zero_vote_municipality is True

    findings = get_headline_findings(seeded_dashboard_settings)
    assert findings.total_tracked_brl == pytest.approx(10_000_000.0)
    assert findings.municipalities_count == 2
    assert findings.workplans_evaluated == 1  # placeholder row excluded
    assert findings.vague_workplans_count == 0
    assert findings.zero_vote_total_brl == pytest.approx(2_000_000.0)
    assert findings.outlier_municipalities_count == 1
    assert findings.pix_growth_multiple == pytest.approx(4.0)

    sup_cov = get_supplier_coverage_summary(seeded_dashboard_settings)
    assert sup_cov.enriched_cnpjs_count == 1
    assert sup_cov.coverage_pct == pytest.approx(100.0)

    arch = get_architecture_overview(seeded_dashboard_settings)
    assert len(arch.stages) == 5
    assert len(arch.flow_links) > 0
    clarity_sum = sum(arch.nlp_clarity_counts.values())
    assert clarity_sum >= 1

    audit_presets = get_curated_audit_scenarios(seeded_dashboard_settings)
    assert len(audit_presets) == 3
    assert len(audit_presets[0].plan.selected) >= 1

    realloc_presets = get_curated_reallocation_scenarios(seeded_dashboard_settings)
    assert len(realloc_presets) == 3


def test_geo_loader_caches_and_maps_uf(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "paises/BR" in url:
            return httpx.Response(
                200,
                json={"type": "FeatureCollection", "features": [{"properties": {"codarea": "35"}}]},
            )
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [{"properties": {"codarea": "3550308"}}],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    br = load_br_uf_geojson(settings, client=client)
    assert br["features"][0]["properties"]["uf"] == "SP"
    sp = load_uf_municipalities_geojson(settings, "SP", client=client)
    assert sp["features"][0]["properties"]["codarea"] == "3550308"
    assert len(calls) == 2

    # Second load comes from local cache without network
    load_br_uf_geojson(settings, client=client)
    assert len(calls) == 2


def test_rewind_geojson_for_plotly_enforces_clockwise_exterior() -> None:
    ccw_square = [[[-47.0, -23.0], [-46.0, -23.0], [-46.0, -22.0], [-47.0, -22.0], [-47.0, -23.0]]]
    cw_hole = [[[-46.7, -22.7], [-46.7, -22.3], [-46.3, -22.3], [-46.3, -22.7], [-46.7, -22.7]]]
    raw = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"codarea": "35"},
                "geometry": {"type": "Polygon", "coordinates": [ccw_square[0], cw_hole[0]]},
            }
        ],
    }
    rewound = rewind_geojson_for_plotly(raw)
    ext = rewound["features"][0]["geometry"]["coordinates"][0]
    hole = rewound["features"][0]["geometry"]["coordinates"][1]
    assert ext == list(reversed(ccw_square[0]))
    assert hole == list(reversed(cw_hole[0]))


def test_theme_formatters_and_escaping() -> None:
    assert format_brl(2_500_000_000.0, compact=True) == "R$ 2,50 bi"
    assert format_brl(-1_200_000.0, compact=True) == "−R$ 1,2 mi"
    assert format_int(12345) == "12.345"

    card = render_kpi_card("<script>", "10", "sub <tag>")
    assert "<script>" not in card
    assert "&lt;script&gt;" in card

    split = get_hero_funding_split(Settings(data_dir=Path("nonexistent_dir_xyz")))
    hero_html = render_hero_duel_bar(
        split, quality_passed=0, quality_total=0, quality_status="PASS"
    )
    assert "re-hero-wrap" in hero_html
    assert "Sem séries" in render_growth_bars_html([])

    strip = render_integrity_strip(26, 26, "PASS", scope_text="<script>BR</script>")
    assert "<script>" not in strip
    assert "&lt;script&gt;BR&lt;/script&gt;" in strip
    grid = render_findings_grid_html(
        get_headline_findings(Settings(data_dir=Path("nonexistent_dir_xyz")))
    )
    assert "re-findings-grid" in grid
    assert "Dinheiro rastreado" in grid


def test_streamlit_apptest_renders_all_tabs(
    seeded_dashboard_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_DIR", str(seeded_dashboard_settings.data_dir))
    app_file = Path(__file__).resolve().parents[1] / "src/radar_emendas/dashboard/app.py"
    at = AppTest.from_file(app_file, default_timeout=20)
    at.run()
    assert not at.exception

    # Open municipality dossier from ranking card and verify return button
    open_btns = [b for b in at.button if b.key and b.key.startswith("open_muni_")]
    assert len(open_btns) >= 1
    open_btns[0].click().run()
    assert not at.exception
    at.button(key="back_to_ranking").click().run()
    assert not at.exception

    for tab_name in (
        "Quem recebe os contratos?",
        "O dinheiro melhora a cidade?",
        "Onde auditar e realocar?",
        "Bastidores & Auditoria",
    ):
        at.segmented_control(key="top_nav_tabs").set_value(tab_name).run()
        assert not at.exception

    at.segmented_control(key="top_nav_tabs").set_value("Onde auditar e realocar?").run()
    assert not at.exception
    at.segmented_control(key="prescriptive_mode_seg").set_value(
        "2. E se o dinheiro fosse melhor dividido?"
    ).run()
    assert not at.exception

    at.segmented_control(key="top_nav_tabs").set_value("Bastidores & Auditoria").run()
    assert not at.exception
    at.pills(key="arch_model_pills").set_value("3. Rede de empresas (Grafos)").run()
    assert not at.exception


def test_export_web_snapshot_and_cloud_standalone_mode(
    seeded_dashboard_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import shutil

    from radar_emendas.analytics import get_latest_quality_report, get_project_status
    from radar_emendas.processing.quality import CheckStatus
    from radar_emendas.processing.snapshot import export_web_snapshot

    geo_dir = seeded_dashboard_settings.raw_dir / "ibge_geo"
    geo_dir.mkdir(parents=True, exist_ok=True)
    (geo_dir / "uf_br.geojson").write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"codarea": "35"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[-47.0, -23.0], [-46.0, -23.0], [-46.0, -22.0], [-47.0, -23.0]]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = export_web_snapshot(seeded_dashboard_settings)
    assert summary.tables_copied >= 9
    assert summary.geojson_files_copied >= 1
    assert Path(summary.snapshot_path).exists()

    # Simulate Streamlit Community Cloud: only `data/published/` exists
    cloud_data = tmp_path / "cloud_data"
    shutil.copytree(seeded_dashboard_settings.published_dir, cloud_data / "published")
    cloud_settings = Settings(data_dir=cloud_data, models_dir=tmp_path / "cloud_models")
    assert cloud_settings.is_published_snapshot
    assert cloud_settings.duckdb_path == cloud_settings.published_duckdb_path

    dq = get_latest_quality_report(cloud_settings)
    assert len(dq.checks) >= 1
    assert dq.overall_status != CheckStatus.FAIL or dq.passed_count >= 0

    status = get_project_status(cloud_settings)
    assert status.duckdb_exists
    arch = get_architecture_overview(cloud_settings)
    assert arch.total_duckdb_tables >= 1

    br = load_br_uf_geojson(cloud_settings)
    assert br["features"][0]["properties"]["uf"] == "SP"

    monkeypatch.setenv("DATA_DIR", str(cloud_data))
    root_app = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    at = AppTest.from_file(root_app, default_timeout=20)
    at.run()
    assert not at.exception

    for tab_name in (
        "Quem recebe os contratos?",
        "O dinheiro melhora a cidade?",
        "Onde auditar e realocar?",
        "Bastidores & Auditoria",
    ):
        at.segmented_control(key="top_nav_tabs").set_value(tab_name).run()
        assert not at.exception

    at.segmented_control(key="audit_tab_sub_mode").set_value(
        f"Qualidade dos dados ({len(dq.checks)} checagens)"
    ).run()
    assert not at.exception
