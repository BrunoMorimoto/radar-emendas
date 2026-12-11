"""Unit tests for plain-language PT-BR dashboard helpers."""

from __future__ import annotations

import math

import pytest

from radar_emendas.analytics import (
    EventStudySeriesRow,
    HeadlineFindings,
    HeroFundingSplit,
    PixGrowthSummary,
    PixYearPoint,
    SupplierCoverageSummary,
    SupplierRiskListItem,
)
from radar_emendas.dashboard.plain_language import (
    build_causal_headline,
    build_findings_headline,
    build_money_headline,
    build_suppliers_headline,
    classify_atypicality_label,
    classify_cnae_alignment,
    classify_vagueness_label,
    format_cnpj,
    format_peer_multiple,
    peer_ratio_from_log1p,
    summarize_causal_outcome,
    translate_campaign_role,
    translate_idhm_tier,
    translate_population_tier,
    translate_quality_layer,
    translate_theme,
    translate_xai_feature,
    truncate_workplan_text,
)


def test_peer_ratio_and_multiple_formatting() -> None:
    med_log1p = math.log1p(50.0)
    median_brl, ratio = peer_ratio_from_log1p(320.0, med_log1p)
    assert median_brl == pytest.approx(50.0)
    assert ratio == pytest.approx(6.4)
    assert format_peer_multiple(ratio) == "6,4× a mediana do porte"
    assert format_peer_multiple(0.3) == "abaixo da mediana do porte"
    assert format_peer_multiple(1.05) == "próximo da mediana do porte"
    assert format_peer_multiple(None) == "sem comparação de porte"
    assert peer_ratio_from_log1p(100.0, None) == (None, None)


def test_label_classifiers_and_translators() -> None:
    assert classify_atypicality_label(82.0, True) == ("Muito acima do padrão", "re-badge-risk")
    assert classify_atypicality_label(60.0, False) == ("Acima do padrão", "re-badge-warn")
    assert classify_atypicality_label(30.0, False) == ("Moderado", "re-badge-warn")
    assert classify_atypicality_label(10.0, False) == ("Dentro do padrão", "re-badge-pass")

    assert classify_vagueness_label(None) == ("Sem texto avaliado", "re-badge-warn")
    assert classify_vagueness_label(85.0) == ("Descrição muito genérica", "re-badge-risk")
    assert classify_vagueness_label(60.0) == ("Descrição pouco detalhada", "re-badge-warn")
    assert classify_vagueness_label(30.0) == ("Descrição razoável", "re-badge-pass")
    assert classify_vagueness_label(10.0) == ("Descrição detalhada", "re-badge-pass")

    assert translate_theme("saude") == "Saúde"
    assert translate_theme("infraestrutura_pavimentacao") == "Obras e Pavimentação"
    assert translate_theme("desconhecido") == "Outros"
    assert translate_population_tier("micro_up_to_10k") == "Até 10 mil hab."
    assert "parlamentares sem voto" in translate_xai_feature("zero_vote_amount_share")


def test_truncate_workplan_text_and_headline() -> None:
    short = truncate_workplan_text("  Aquisição   de ambulância UTI  ", max_chars=80)
    assert short == "Aquisição de ambulância UTI"

    long_txt = "Pavimentação asfáltica com drenagem pluvial " * 10
    truncated = truncate_workplan_text(long_txt, max_chars=50)
    assert len(truncated) <= 50
    assert truncated.endswith("…")

    split = HeroFundingSplit(
        pix_total_brl=27_520_000_000.0,
        cgu_total_brl=13_250_000_000.0,
        combined_total_brl=40_770_000_000.0,
        pix_share_pct=67.5,
        cgu_share_pct=32.5,
        municipalities_covered=5504,
        outliers_count=57,
        high_priority_count=12,
        year_label="2020–2025",
    )
    growth = PixGrowthSummary(
        base_year=2020,
        target_year=2025,
        yearly_series=[
            PixYearPoint(fiscal_year=2020, total_brl=554_000_000.0, municipalities_count=1200),
            PixYearPoint(fiscal_year=2025, total_brl=8_120_000_000.0, municipalities_count=4100),
        ],
    )
    headline, sub = build_money_headline(split, growth, selected_uf=None, selected_year=None)
    assert "67,5%" in headline
    assert "2020 e 2025" in headline
    assert "57 casos" in sub

    uf_head, _ = build_money_headline(
        split, growth, selected_uf="RO", selected_year=2023, uf_name="Rondônia"
    )
    assert "Rondônia (RO)" in uf_head
    assert "2023" in uf_head

    findings = HeadlineFindings(
        year_label="2020–2025",
        scope_label="Brasil",
        total_tracked_brl=40_770_000_000.0,
        municipalities_count=5504,
        pix_total_brl=27_520_000_000.0,
        cgu_total_brl=13_250_000_000.0,
        pix_growth_multiple=14.7,
        workplans_evaluated=104128,
        vague_workplans_count=77792,
        vague_workplans_pct=74.7,
        zero_vote_total_brl=1_080_000_000.0,
        zero_vote_authors_count=180,
        zero_vote_municipalities_count=920,
        outlier_cohorts_count=57,
        outlier_municipalities_count=36,
        outlier_total_brl=972_800_000.0,
    )
    f_head, f_sub = build_findings_headline(findings, selected_uf=None, selected_year=None)
    assert "40,77 bi" in f_head
    assert "74,7%" in f_head
    assert "0 votos" in f_head
    assert "14,7×" in f_sub


def test_tabs_2_3_4_plain_language_helpers() -> None:
    assert format_cnpj("11724877000141") == "11.724.877/0001-41"
    assert format_cnpj("123") == "123"
    assert translate_campaign_role("donor") == "Doador de campanha"
    assert translate_campaign_role("supplier") == "Fornecedor de campanha"
    assert classify_cnae_alignment(0.55)[0] == "Alta aderência ao ramo"
    assert classify_cnae_alignment(0.12) == ("Baixa aderência textual", "re-badge-risk")
    assert translate_quality_layer("raw") == "Arquivos originais (raw)"

    sup = SupplierRiskListItem(
        cnpj="11724877000141",
        razao_social="EMPRESA TESTE",
        uf="SP",
        total_received_brl=500_000_000.0,
        community_id=1,
        pagerank=0.05,
        distinct_parliamentarians=42,
        distinct_states=3,
        shortest_path_to_campaign_donor=1,
        direct_campaign_matches=1,
        qsa_campaign_matches=0,
        max_cnae_similarity=0.22,
    )
    sup_head, sup_sub = build_suppliers_headline([sup])
    assert "1 maiores empresas" in sup_head
    assert "42 parlamentares" in sup_sub

    sup_cov = SupplierCoverageSummary(
        enriched_cnpjs_count=1900,
        enriched_brl=22_400_000_000.0,
        total_private_cnpjs=33775,
        total_private_brl=27_887_000_000.0,
        coverage_pct=80.3,
    )
    cov_head, _ = build_suppliers_headline([sup], coverage=sup_cov)
    assert "80,3%" in cov_head
    assert translate_idhm_tier("very_high").startswith("IDHM Muito Alto")

    es_row = EventStudySeriesRow(
        outcome_col="ideb_anos_iniciais",
        treatment_col="high_pix_2021_exposure",
        reference_event_time=-2,
        event_time=2,
        estimate=0.012,
        std_error=0.017,
        ci_lower=-0.02,
        ci_upper=0.045,
        p_value=0.49,
        n_obs=15000,
        n_units=5513,
        pre_trend_wald_stat=0.2,
        pre_trend_pvalue=0.62,
        parallel_trends_pass=True,
        methodological_note="TWFE",
    )
    summary = summarize_causal_outcome([es_row], "ideb_anos_iniciais")
    assert summary["verdict"] == "Sem diferença comprovada"
    assert summary["badge_cls"] == "re-badge-warn"
    c_head, c_sub = build_causal_headline([es_row])
    assert "não melhoraram mais no IDEB" in c_head
    assert "5.513" in c_sub

    es_gdp = es_row.model_copy(update={"outcome_col": "log_gdp_per_capita"})
    gdp_summary = summarize_causal_outcome([es_gdp], "log_gdp_per_capita")
    assert gdp_summary["label"] == "Riqueza por habitante (PIB)"
    multi_rows = [
        es_row,
        es_gdp,
        es_row.model_copy(update={"outcome_col": "ideb_anos_finais"}),
        es_row.model_copy(update={"outcome_col": "infant_mortality_rate"}),
    ]
    c_multi, _ = build_causal_headline(multi_rows)
    assert "PIB ou emprego formal" in c_multi
