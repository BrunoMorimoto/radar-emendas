"""Modular tab views for the 5-front Radar Emendas Streamlit cockpit."""

from __future__ import annotations

import html
import json
import math
from typing import Any

import httpx
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    ArchitectureOverview,
    AuditPresetScenario,
    EfficiencyQuadrantSummary,
    HeadlineFindings,
    OSINTMentionRow,
    PixGrowthSummary,
    ReallocationPresetScenario,
    SanctionsOverviewSummary,
    SpotlightCaseCard,
    SupplierCoverageSummary,
    build_audit_plan_from_duckdb,
    get_architecture_overview,
    get_causal_cate_summary,
    get_causal_event_study,
    get_causal_rdd_results,
    get_curated_audit_scenarios,
    get_curated_reallocation_scenarios,
    get_efficiency_matrix_summary,
    get_headline_findings,
    get_municipality_dossier,
    get_municipality_map_metrics,
    get_pix_growth_summary,
    get_project_status,
    get_sanctions_overview,
    get_spotlight_cases,
    get_supplier_coverage_summary,
    get_supplier_dossier,
    get_top_atypical_municipalities,
    get_top_electoral_disconnect,
    get_uf_map_metrics,
    list_top_network_suppliers,
    run_counterfactual_simulation_from_duckdb,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.geo import (
    UF_CENTROIDS,
    UF_CODE_TO_SIGLA,
    UF_NAMES,
    UF_SIGLA_TO_CODE,
    load_br_uf_geojson,
    load_uf_municipalities_geojson,
)
from radar_emendas.dashboard.plain_language import (
    build_causal_headline,
    build_findings_headline,
    build_suppliers_headline,
    classify_atypicality_label,
    classify_cnae_alignment,
    classify_vagueness_label,
    format_cnpj,
    format_peer_multiple,
    format_ym_ptbr,
    peer_ratio_from_log1p,
    summarize_causal_outcome,
    translate_campaign_role,
    translate_idhm_tier,
    translate_population_tier,
    translate_quality_layer,
    translate_registry_names,
    translate_rfb_status,
    translate_sanction_timing,
    translate_theme,
    translate_xai_feature,
    truncate_workplan_text,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
    render_findings_grid_html,
    render_growth_bars_html,
    render_kpi_card,
)
from radar_emendas.prescriptive import (
    AuditOptimizationConstraints,
    ReallocationConstraints,
)
from radar_emendas.processing.quality import CheckStatus, DataQualityReport

_MAP_LAYERS: dict[str, tuple[str, str, str, list[str]]] = {
    "R$/morador": (
        "amount_per_capita",
        "amount_per_capita",
        "Total recebido por habitante (R$/hab)",
        ["#172A46", "#1D4ED8", "#0EA5E9", "#10B981", "#D97706"],
    ),
    "Volume total": (
        "total_amount_brl",
        "amount_brl",
        "Volume total de emendas mapeadas (R$)",
        ["#142922", "#047857", "#10B981", "#38BDF8", "#D97706"],
    ),
    "Fora da curva": (
        "mean_atypicality_score",
        "atypicality_score",
        "Desvio frente a cidades do mesmo porte (0–100)",
        ["#2B1818", "#991B1B", "#DC2626", "#F97316", "#FBBF24"],
    ),
    "Planos vagos": (
        "mean_vagueness_index",
        "mean_vagueness_index",
        "Quanto maior, menos detalhes sobre o gasto (0–100)",
        ["#2B2112", "#92400E", "#D97706", "#F59E0B", "#FDE047"],
    ),
    "IDEB": (
        "mean_ideb_2023",
        "ideb_2023",
        "Nota na educação — IDEB Anos Iniciais 2023 (INEP)",
        ["#991B1B", "#D97706", "#10B981", "#34D399"],
    ),
}

_OUTCOME_LABELS: dict[str, str] = {
    "ideb_anos_iniciais": "IDEB Anos Iniciais",
    "ideb_anos_finais": "IDEB Anos Finais",
    "infant_mortality_rate": "Mortalidade Infantil (DATASUS)",
    "log_gdp_per_capita": "PIB per capita (log, IBGE)",
    "formal_jobs_per_1k_pop": "Emprego Formal / mil hab. (CEMPRE)",
    "avg_monthly_wage_sm": "Salário Médio Mensal (SM, CEMPRE)",
    "ideb_anos_iniciais_2023": "IDEB Anos Iniciais (2023)",
    "ideb_anos_finais_2023": "IDEB Anos Finais (2023)",
    "infant_mortality_2022": "Mortalidade Infantil (2022)",
    "infant_mortality_2023": "Mortalidade Infantil (2023)",
    "log_gdp_per_capita_2023": "PIB per capita 2023 (log)",
    "formal_jobs_per_1k_2023": "Emprego Formal / mil hab. (2023)",
    "avg_monthly_wage_sm_2023": "Salário Médio Mensal 2023 (SM)",
    "log_pix_post_per_capita": "log(1 + Pix per capita 2021–2023)",
}

_STRATUM_LABELS: dict[str, str] = {
    "population_tier": "Porte Populacional",
    "region": "Região",
    "idhm_tier": "Faixa de IDHM (2010)",
}

_TIER_LABELS: dict[str, str] = {
    "micro_up_to_10k": "Até 10 mil hab.",
    "small_10k_to_50k": "10 mil – 50 mil hab.",
    "medium_50k_to_100k": "50 mil – 100 mil hab.",
    "large_100k_to_500k": "100 mil – 500 mil hab.",
    "metropolis_over_500k": "Acima de 500 mil hab.",
    "very_high": "IDHM Muito Alto (>= 0,80)",
    "high": "IDHM Alto (0,70–0,79)",
    "medium": "IDHM Médio (0,60–0,69)",
    "low": "IDHM Baixo (< 0,60)",
}


def _fmt_ptbr_num(value: Any, *, decimals: int = 1, suffix: str = "") -> str:
    """Format finite float in PT-BR comma notation for Plotly tooltips."""
    if value is None:
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(num):
        return "—"
    txt = f"{num:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{txt}{suffix}"


@st.cache_data(ttl=600, show_spinner=False)
def _cached_br_uf_geojson(raw_dir: str, data_dir: str) -> dict[str, Any] | None:
    try:
        return load_br_uf_geojson(Settings(data_dir=data_dir))
    except (httpx.HTTPError, OSError, ValueError):
        return None


@st.cache_data(ttl=600, show_spinner=False)
def _cached_uf_muni_geojson(uf: str, data_dir: str) -> dict[str, Any] | None:
    try:
        return load_uf_municipalities_geojson(Settings(data_dir=data_dir), uf)
    except (httpx.HTTPError, OSError, ValueError):
        return None


@st.cache_data(ttl=300, show_spinner=False)
def _cached_uf_metrics(
    db_path: str,
    data_dir: str,
    fiscal_year: int | None,
) -> list[dict[str, Any]]:
    df = get_uf_map_metrics(Settings(data_dir=data_dir), fiscal_year=fiscal_year)
    return df.to_dicts()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_muni_metrics(
    db_path: str,
    data_dir: str,
    uf: str,
    fiscal_year: int | None,
) -> list[dict[str, Any]]:
    df = get_municipality_map_metrics(
        Settings(data_dir=data_dir),
        uf=uf,
        fiscal_year=fiscal_year,
    )
    return df.to_dicts()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_pix_growth(db_path: str, data_dir: str) -> dict[str, Any]:
    return get_pix_growth_summary(Settings(data_dir=data_dir)).model_dump()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_audit_scenarios(
    db_path: str,
    data_dir: str,
    fiscal_year: int | None,
) -> list[dict[str, Any]]:
    return [
        s.model_dump()
        for s in get_curated_audit_scenarios(
            Settings(data_dir=data_dir), fiscal_year=fiscal_year
        )
    ]


@st.cache_data(ttl=300, show_spinner=False)
def _cached_realloc_scenarios(db_path: str, data_dir: str) -> list[dict[str, Any]]:
    return [
        s.model_dump()
        for s in get_curated_reallocation_scenarios(Settings(data_dir=data_dir), limit=24)
    ]


@st.cache_data(ttl=300, show_spinner=False)
def _cached_spotlight_cases(db_path: str, data_dir: str) -> list[dict[str, Any]]:
    return [c.model_dump() for c in get_spotlight_cases(Settings(data_dir=data_dir))]


@st.cache_data(ttl=300, show_spinner=False)
def _cached_sanctions_overview(db_path: str, data_dir: str) -> dict[str, Any]:
    return get_sanctions_overview(Settings(data_dir=data_dir), limit=30).model_dump()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_efficiency_summary(db_path: str, data_dir: str) -> dict[str, Any]:
    return get_efficiency_matrix_summary(
        Settings(data_dir=data_dir), limit_per_quadrant=10
    ).model_dump()


_EFFICIENCY_QUADRANT_LABELS: dict[str, tuple[str, str]] = {
    "alta_conversao": ("Alta conversão (Deu certo)", "re-badge-pass"),
    "baixa_conversao_alerta": ("Baixa conversão + Alerta", "re-badge-risk"),
    "alto_pix_estavel": ("Alto Pix · Estável", "re-badge-warn"),
    "baixo_medio_pix": ("Pix baixo / médio", "re-badge-warn"),
}


def _render_osint_mentions_block(mentions: list[OSINTMentionRow]) -> None:
    """Render verified OSINT press and control-body mentions with clickable source URLs."""
    if not mentions:
        return
    st.markdown(
        '<div class="re-section-title" style="font-size:1.05rem;margin-top:0.85rem;">'
        "Menções na imprensa & órgãos de controle (OSINT)</div>",
        unsafe_allow_html=True,
    )
    for item in mentions[:5]:
        date_part = f"{item.published_at} · " if item.published_at else ""
        conf_pct = f"{item.match_confidence * 100:.0f}%"
        st.markdown(
            f'<div class="re-card-subtle" style="margin-bottom:0.45rem;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'gap:0.4rem;flex-wrap:wrap;">'
            f'<span class="re-badge re-badge-warn">{html.escape(item.mention_category)}</span>'
            f'<span class="tn" style="font-size:0.74rem;color:#A6A39C;">'
            f"{html.escape(date_part)}{html.escape(item.source_name)} · "
            f"aderência {conf_pct}</span></div>"
            f'<div style="font-size:0.86rem;color:#FAFAF9;margin:0.25rem 0;">'
            f"{html.escape(item.title)}</div>"
            f'<a href="{html.escape(item.url)}" target="_blank" rel="noopener noreferrer" '
            f'style="font-size:0.76rem;color:#60A5FA;text-decoration:none;">'
            f"Abrir matéria / nota oficial ↗</a></div>",
            unsafe_allow_html=True,
        )
    st.caption(
        "Clipping automatizado (Google Notícias RSS / órgãos oficiais) apenas para contexto "
        "público; menções jornalísticas ou apurações não constituem condenação judicial."
    )


def _extract_selected_location(event: Any) -> str | None:
    if event is None:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return None
    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, dict):
        points = selection.get("points")
    if not points:
        return None
    first = points[0]
    loc = first.get("location") if isinstance(first, dict) else getattr(first, "location", None)
    return str(loc) if loc is not None else None


def _render_municipality_dossier_panel(settings: Settings, ibge_code: str) -> None:
    """Render full-width citizen-friendly dossier for a selected municipality."""
    dossier = get_municipality_dossier(settings, ibge_code)
    if dossier is None:
        st.warning(f"Cidade `{ibge_code}` não encontrada na base.")
        if st.button("Voltar ao panorama", key="back_missing_muni"):
            st.session_state["selected_ibge"] = None
            st.rerun()
        return

    tier_label = translate_population_tier(dossier.population_tier)
    idhm_suffix = (
        f" · IDHM {dossier.idhm_2010:.3f} ({translate_idhm_tier(dossier.idhm_tier)})"
        if dossier.idhm_2010 is not None
        else ""
    )
    c_title, c_back = st.columns([3.4, 1.0], vertical_alignment="center")
    with c_title:
        quad_badge = ""
        if dossier.efficiency_quadrant in _EFFICIENCY_QUADRANT_LABELS:
            q_lbl, q_cls = _EFFICIENCY_QUADRANT_LABELS[dossier.efficiency_quadrant]
            quad_badge = f'<span class="re-badge {q_cls}">{html.escape(q_lbl)}</span>'
        sanc_badge = ""
        if dossier.sanctioned_suppliers_count > 0:
            sanc_badge = (
                f'<span class="re-badge re-badge-risk">'
                f"{dossier.sanctioned_suppliers_count} fornecedor(es) sancionado(s) · "
                f"{html.escape(format_brl(dossier.sanctioned_amount_brl, compact=True))}</span>"
            )
        st.markdown(
            f'<div class="re-serif" style="font-size:1.85rem;line-height:1.15;">'
            f"{html.escape(dossier.municipality_name)} — {html.escape(dossier.uf)}</div>"
            f'<div class="re-sub" style="font-size:0.86rem;">{html.escape(dossier.region)} · '
            f"{html.escape(format_int(dossier.population_reference))} habitantes · "
            f"{html.escape(tier_label)}{html.escape(idhm_suffix)} · "
            f"Código IBGE {html.escape(dossier.ibge_code)}</div>"
            f'<div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-top:0.35rem;">'
            f"{quad_badge}{sanc_badge}</div>",
            unsafe_allow_html=True,
        )
    with c_back:
        if st.button("← Voltar ao panorama", key="back_to_ranking", width="stretch"):
            st.session_state["selected_ibge"] = None
            st.rerun()

    peak_cohort = max(dossier.cohorts, key=lambda c: c.atypicality_score, default=None)
    max_atyp = peak_cohort.atypicality_score if peak_cohort else 0.0
    total_vol = sum(c.amount_brl for c in dossier.cohorts)
    ideb_pts = [o for o in dossier.outcomes if o.ideb_anos_iniciais is not None]
    latest_ideb = f"{ideb_pts[-1].ideb_anos_iniciais:.1f}" if ideb_pts else "—"
    vagues = [c.mean_vagueness_index for c in dossier.cohorts if c.mean_vagueness_index is not None]
    mean_vague = (sum(vagues) / len(vagues)) if vagues else None
    vague_label, _ = classify_vagueness_label(mean_vague)

    peer_ratio = peak_cohort.peer_per_capita_ratio if peak_cohort else None
    peer_med_pc = peak_cohort.stratum_median_per_capita if peak_cohort else None
    peak_pc = peak_cohort.amount_per_capita if peak_cohort else None
    peer_txt = format_peer_multiple(peer_ratio)

    if peak_cohort and peak_pc is not None and peer_med_pc is not None:
        source_pt = "Emendas Pix" if peak_cohort.source_system == "transferegov_pix" else "CGU"
        summary_line = (
            f"Em {peak_cohort.fiscal_year} ({source_pt}), {dossier.municipality_name} recebeu "
            f"{format_brl(peak_pc)}/morador — {peer_txt} "
            f"(mediana das cidades com {tier_label.lower()}: {format_brl(peer_med_pc)}/morador)."
        )
        st.markdown(
            f'<div class="re-headline-box">'
            f'<div class="re-headline-title" style="font-size:1.15rem;">'
            f"{html.escape(summary_line)}</div></div>",
            unsafe_allow_html=True,
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card(
            "Total recebido",
            format_brl(total_vol, compact=True),
            f"{len(dossier.cohorts)} registros ano/fonte",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    peer_kpi_val = (
        f"{peer_ratio:.1f}×".replace(".", ",")
        if peer_ratio is not None and peer_ratio > 0
        else "—"
    )
    peer_sub = (
        f"mediana {format_brl(peer_med_pc)}/hab"
        if peer_med_pc is not None
        else "Comparação por porte"
    )
    k2.markdown(
        render_kpi_card(
            "Vs. cidades parecidas",
            peer_kpi_val,
            peer_sub,
            accent="#E05A47" if (peer_ratio or 0.0) >= 2.0 else "#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Clareza dos planos",
            vague_label,
            f"Índice {mean_vague:.0f}/100" if mean_vague is not None else "Sem planos textuais",
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card("Educação (IDEB)", latest_ideb, "Anos Iniciais (INEP)", accent="#3DD68C"),
        unsafe_allow_html=True,
    )

    col_wp, col_auth = st.columns([1.25, 1.0], gap="large")
    with col_wp:
        st.markdown(
            '<div class="re-section-title" style="font-size:1.15rem;margin-bottom:0.45rem;">'
            "No que disseram que o dinheiro seria gasto?</div>",
            unsafe_allow_html=True,
        )
        if dossier.workplan_samples:
            for wp in dossier.workplan_samples[:5]:
                theme_pt = translate_theme(wp.inferred_theme)
                v_lbl, v_cls = classify_vagueness_label(wp.vagueness_index)
                snippet = truncate_workplan_text(wp.object_text, max_chars=240)
                st.markdown(
                    f'<div class="re-quote">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;'
                    f'gap:0.4rem;flex-wrap:wrap;margin-bottom:0.25rem;">'
                    f'<span class="tn" style="font-size:0.78rem;color:#D6D4CF;font-weight:600;">'
                    f"{wp.fiscal_year} · {html.escape(format_brl(wp.amount_brl, compact=True))} · "
                    f"{html.escape(theme_pt)}</span>"
                    f'<span class="re-badge {v_cls}">{html.escape(v_lbl)}</span></div>'
                    f'<div style="font-size:0.84rem;color:#FAFAF9;line-height:1.4;">'
                    f'"{html.escape(snippet)}"</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Nenhum texto detalhado de plano de trabalho registrado para esta cidade.")

    with col_auth:
        st.markdown(
            '<div class="re-section-title" style="font-size:1.15rem;margin-bottom:0.45rem;">'
            "Quem mais enviou emendas para esta cidade</div>",
            unsafe_allow_html=True,
        )
        if dossier.top_authors:
            for auth in dossier.top_authors[:6]:
                if auth.zero_vote_municipality:
                    vote_badge = '<span class="re-badge re-badge-risk">0 votos nesta cidade</span>'
                elif auth.author_matched_tse and auth.municipality_votes is not None:
                    vote_badge = (
                        f'<span class="re-badge re-badge-pass">'
                        f"{html.escape(format_int(auth.municipality_votes))} votos</span>"
                    )
                else:
                    vote_badge = (
                        '<span class="re-badge re-badge-warn">'
                        "Emenda coletiva / sem vínculo TSE</span>"
                    )
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;'
                    f'gap:0.5rem;font-size:0.82rem;padding:0.4rem 0;'
                    f'border-bottom:1px solid rgba(250,250,249,0.08);">'
                    f'<div><b>{html.escape(auth.author_name_norm)}</b> '
                    f'<span class="tn" style="color:#A6A39C;">({auth.fiscal_year} · '
                    f"{html.escape(format_brl(auth.amount_brl, compact=True))})</span></div>"
                    f"{vote_badge}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Sem autoria individual desagregada para esta cidade.")

        if dossier.outcomes:
            out_df = pl.DataFrame(
                [o.model_dump() for o in dossier.outcomes], infer_schema_length=None
            ).to_pandas()
            if out_df["ideb_anos_iniciais"].notna().any():
                plot_df = out_df.rename(
                    columns={
                        "ideb_anos_iniciais": "Anos Iniciais",
                        "ideb_anos_finais": "Anos Finais",
                    }
                )
                fig = px.line(
                    plot_df,
                    x="year",
                    y=["Anos Iniciais", "Anos Finais"],
                    markers=True,
                    color_discrete_sequence=["#3DD68C", "#60A5FA"],
                )
                fig.update_traces(
                    hovertemplate=(
                        "<b>IDEB — %{fullData.name}</b><br>"
                        "Ano: %{x}<br>"
                        "Nota: %{y:.1f}<extra></extra>"
                    )
                )
                st.markdown(
                    '<div class="re-section-title" style="font-size:1.1rem;'
                    'margin-top:1.0rem;">Nota na educação (IDEB)</div>',
                    unsafe_allow_html=True,
                )
                apply_cockpit_plotly_layout(fig, height=230, title=None)
                fig.update_layout(
                    showlegend=True,
                    yaxis_title=None,
                    xaxis_title=None,
                    margin={"t": 34, "b": 14, "l": 36, "r": 12},
                    legend={
                        "orientation": "h",
                        "yanchor": "bottom",
                        "y": 1.02,
                        "x": 0.0,
                        "title_text": "",
                    },
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with st.expander("Como calculamos isso? (Detalhes técnicos)", expanded=False):
        st.caption(
            f"Score composto de atipicidade máxima: {max_atyp:.1f}/100 "
            f"(60% Modified Z-Score por porte/ano + 40% Isolation Forest)."
        )
        if peak_cohort and peak_cohort.modified_z_score is not None:
            st.caption(
                f"Modified Z-Score robusto (MAD) no pico: {peak_cohort.modified_z_score:.2f}"
            )
        if peak_cohort and peak_cohort.top_contributing_features:
            try:
                drivers = json.loads(peak_cohort.top_contributing_features)
            except json.JSONDecodeError:
                drivers = []
            if isinstance(drivers, list) and drivers:
                st.markdown("**Principais fatores (XAI / SHAP):**")
                for item in drivers[:4]:
                    if isinstance(item, dict):
                        raw_feat = str(item.get("feature", ""))
                        feat_pt = html.escape(translate_xai_feature(raw_feat))
                        contrib = float(item.get("contribution", 0.0))
                        st.markdown(
                            f'<div style="display:flex;justify-content:space-between;'
                            f'font-size:0.78rem;padding:0.2rem 0;border-bottom:'
                            f'1px solid rgba(250,250,249,0.06);">'
                            f"<span>{feat_pt}</span>"
                            f'<span class="tn" style="color:#E05A47;">{contrib:+.3f}</span></div>',
                            unsafe_allow_html=True,
                        )
        if dossier.reallocation is not None:
            r = dossier.reallocation
            delta_sign = "+" if r.delta_brl >= 0 else ""
            st.markdown(
                f'<div class="re-card-subtle" style="margin-top:0.5rem;">'
                f'<div class="re-hero-label">Simulador de redistribuição</div>'
                f'<div class="tn" style="font-size:0.84rem;margin-top:0.2rem;">'
                f"Pix 2023 real: <b>{html.escape(format_brl(r.baseline_brl, compact=True))}</b> → "
                f"Simulado: <b>{html.escape(format_brl(r.simulated_brl, compact=True))}</b> "
                f"({delta_sign}{html.escape(format_brl(r.delta_brl, compact=True))})"
                f"</div></div>",
                unsafe_allow_html=True,
            )
        cohort_rows = [
            {
                "Ano": c.fiscal_year,
                "Fonte": "Pix" if c.source_system == "transferegov_pix" else "CGU",
                "Valor": format_brl(c.amount_brl, compact=True),
                "Atip. (0–100)": round(c.atypicality_score, 1),
                "Vag. (0–100)": (
                    round(c.mean_vagueness_index, 1) if c.mean_vagueness_index is not None else None
                ),
            }
            for c in dossier.cohorts[:12]
        ]
        st.dataframe(cohort_rows, width="stretch", hide_index=True)

    _render_osint_mentions_block(dossier.osint_mentions)

    st.markdown(
        '<div class="re-disclaimer">Este dossiê compara repasses com cidades do mesmo porte '
        "populacional para priorizar fiscalização — não constitui prova de irregularidade.</div>",
        unsafe_allow_html=True,
    )


def render_municipalities_tab(
    settings: Settings,
    *,
    available_years: list[int],
    selected_year: int | None,
    selected_uf: str | None,
    selected_ibge: str | None,
    findings: HeadlineFindings | None = None,
) -> None:
    """Render Tab 1: Editorial vertical flow with protagonist map and full-width dossier."""
    if selected_ibge:
        _render_municipality_dossier_panel(settings, selected_ibge)
        return

    growth_raw = _cached_pix_growth(str(settings.duckdb_path), str(settings.data_dir))
    growth = PixGrowthSummary.model_validate(growth_raw)
    resolved_findings = findings or get_headline_findings(
        settings, fiscal_year=selected_year, uf=selected_uf
    )
    headline, subheadline = build_findings_headline(
        resolved_findings,
        selected_uf=selected_uf,
        selected_year=selected_year,
        uf_name=UF_NAMES.get(selected_uf) if selected_uf else None,
    )
    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">{html.escape(headline)}</div>'
        f'<div class="re-headline-sub">{html.escape(subheadline)}</div>'
        f"</div>"
        + render_findings_grid_html(resolved_findings)
        + '<div class="re-sub" style="margin:0.05rem 0 0.35rem 0;font-size:0.78rem;">'
        "Recorte territorial: repasses aos municípios (Pix + CGU municipal). "
        "Para empresas privadas punidas e alertas societários, veja "
        "<b>Quem recebe os contratos?</b>.</div>",
        unsafe_allow_html=True,
    )

    if selected_uf is None and selected_year is None:
        with st.expander(
            "Primeira vez aqui? Entenda em 30 segundos o que são Emendas Pix e como ler",
            expanded=False,
        ):
            g1, g2, g3 = st.columns(3, gap="medium")
            g1.markdown(
                '<div class="re-finding-card" style="border-top:2px solid #60A5FA;">'
                '<div class="re-finding-label" style="color:#60A5FA;">'
                "1. O que é uma Emenda?</div>"
                '<div class="re-finding-sub" style="margin-top:0.35rem;line-height:1.45;">'
                "É parte do orçamento federal que deputados e senadores escolhem para qual "
                "cidade enviar (saúde, escolas, obras ou custeio)."
                "</div></div>",
                unsafe_allow_html=True,
            )
            g2.markdown(
                '<div class="re-finding-card" style="border-top:2px solid #F59E0B;">'
                '<div class="re-finding-label" style="color:#F59E0B;">'
                '2. Por que "Emenda Pix"?</div>'
                '<div class="re-finding-sub" style="margin-top:0.35rem;line-height:1.45;">'
                "O dinheiro cai direto na conta da prefeitura — sem projeto prévio detalhado e sem "
                "o governo federal rastrear qual empresa foi contratada na ponta."
                "</div></div>",
                unsafe_allow_html=True,
            )
            g3.markdown(
                '<div class="re-finding-card" style="border-top:2px solid #3DD68C;">'
                '<div class="re-finding-label" style="color:#3DD68C;">'
                "3. Como ler os alertas?</div>"
                '<div class="re-finding-sub" style="margin-top:0.35rem;line-height:1.45;">'
                "Vermelho indica prioridade para fiscalização; verde mostra cidades que "
                "avançaram bem. Nenhum alerta aqui é acusação judicial."
                "</div></div>",
                unsafe_allow_html=True,
            )

    if selected_uf is None and selected_year is None:
        raw_spotlights = _cached_spotlight_cases(str(settings.duckdb_path), str(settings.data_dir))
        spotlights = [SpotlightCaseCard.model_validate(item) for item in raw_spotlights]
        if spotlights:
            st.markdown(
                '<div class="re-hero-label" style="margin:0.15rem 0 0.35rem 0;">'
                "Casos em destaque: o que o cruzamento de fontes revela</div>",
                unsafe_allow_html=True,
            )
            sp_cols = st.columns(len(spotlights), gap="small")
            for idx, sp in enumerate(spotlights):
                with sp_cols[idx]:
                    st.markdown(
                        f'<div class="re-finding-card" style="border-top:2px solid {sp.accent};'
                        'min-height:146px;display:flex;flex-direction:column;'
                        'justify-content:space-between;">'
                        f'<div><div class="re-finding-label" style="color:{sp.accent};'
                        'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
                        f"{html.escape(sp.tag)}</div>"
                        f'<div title="{html.escape(sp.title)}" '
                        'style="font-size:0.86rem;font-weight:600;color:#FAFAF9;'
                        "margin-top:0.2rem;line-height:1.25;white-space:nowrap;"
                        f'overflow:hidden;text-overflow:ellipsis;">{html.escape(sp.title)}</div>'
                        f'<div class="re-finding-value" style="font-size:1.18rem;'
                        f'color:{sp.accent};">{html.escape(sp.metric_highlight)}</div></div>'
                        f'<div class="re-finding-sub" title="{html.escape(sp.summary_line)}" '
                        "style=\"display:-webkit-box;-webkit-line-clamp:2;"
                        '-webkit-box-orient:vertical;overflow:hidden;">'
                        f"{html.escape(sp.summary_line)}</div>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Abrir dossiê →",
                        key=f"btn_{sp.case_key}",
                        width="stretch",
                    ):
                        if sp.entity_type == "supplier":
                            st.session_state["active_tab"] = "Quem recebe os contratos?"
                            st.session_state["selected_cnpj"] = sp.entity_id
                        else:
                            st.session_state["active_tab"] = "Para onde vai o dinheiro?"
                            st.session_state["selected_ibge"] = sp.entity_id
                            if sp.entity_uf:
                                st.session_state["selected_uf"] = sp.entity_uf
                        st.rerun()

    flt_uf, flt_yr, flt_act = st.columns(
        [1.45, 1.15, 1.15], gap="medium", vertical_alignment="center"
    )
    with flt_uf:
        uf_options = ["Brasil (Todos os estados)", *sorted(UF_SIGLA_TO_CODE.keys())]
        if st.session_state.get("_synced_uf_dropdown", "__unset__") != selected_uf:
            st.session_state["uf_dropdown_select"] = (
                selected_uf if selected_uf in uf_options else uf_options[0]
            )
            st.session_state["_synced_uf_dropdown"] = selected_uf
        picked_uf = st.selectbox(
            "Recorte por estado",
            options=uf_options,
            label_visibility="collapsed",
            key="uf_dropdown_select",
        )
        new_uf = None if picked_uf.startswith("Brasil") else picked_uf
        if new_uf != selected_uf:
            st.session_state["selected_uf"] = new_uf
            st.session_state["_synced_uf_dropdown"] = new_uf
            st.session_state["selected_ibge"] = None
            st.rerun()

    with flt_yr:
        if available_years:
            yr_options = [
                "Todos os anos (2020–2025)",
                *[str(y) for y in sorted(available_years, reverse=True)],
            ]
            if st.session_state.get("_synced_yr_dropdown", "__unset__") != selected_year:
                st.session_state["fiscal_year_select"] = (
                    str(selected_year) if selected_year in available_years else yr_options[0]
                )
                st.session_state["_synced_yr_dropdown"] = selected_year
            picked_yr = st.selectbox(
                "Recorte por ano",
                options=yr_options,
                label_visibility="collapsed",
                key="fiscal_year_select",
            )
            parsed_yr = None if picked_yr.startswith("Todos") else int(picked_yr)
            if parsed_yr != selected_year:
                st.session_state["selected_year"] = parsed_yr
                st.session_state["_synced_yr_dropdown"] = parsed_yr
                st.rerun()

    with flt_act:
        if selected_uf:
            if st.button("← Voltar para o Brasil", key="reset_to_br", width="stretch"):
                st.session_state["selected_uf"] = None
                st.session_state["selected_ibge"] = None
                st.rerun()
        else:
            st.markdown(
                '<div class="re-sub" style="text-align:right;margin:0;">'
                "Clique em um estado no mapa para abrir suas cidades</div>",
                unsafe_allow_html=True,
            )

    map_col, list_col = st.columns([1.55, 1.0], gap="large")

    with map_col:
        layer_options = list(_MAP_LAYERS.keys())
        layer_name = st.pills(
            "O que colorir no mapa?",
            options=layer_options,
            default=layer_options[0],
            label_visibility="collapsed",
            key="map_layer_pills",
        )
        if not layer_name or layer_name not in _MAP_LAYERS:
            layer_name = layer_options[0]

        uf_col_key, muni_col_key, metric_label, color_scale = _MAP_LAYERS[layer_name]

        if selected_uf is None:
            uf_rows = _cached_uf_metrics(
                str(settings.duckdb_path),
                str(settings.data_dir),
                selected_year,
            )
            geojson = _cached_br_uf_geojson(str(settings.raw_dir), str(settings.data_dir))
            st.markdown(
                f'<div class="re-serif" style="font-size:1.2rem;margin:0.25rem 0 0.1rem 0;">'
                f"Mapa do Brasil — {html.escape(metric_label)}</div>"
                '<div class="re-sub" style="margin-bottom:0.3rem;">'
                "Passe o mouse para ver valores ou clique em um estado para detalhar suas "
                "cidades</div>",
                unsafe_allow_html=True,
            )
            if uf_rows and geojson:
                pdf = pl.DataFrame(uf_rows).to_pandas()
                pdf["uf_code"] = pdf["uf"].map(UF_SIGLA_TO_CODE)
                pdf["uf_name"] = pdf["uf"].map(UF_NAMES).fillna(pdf["uf"])
                pdf = pdf.dropna(subset=["uf_code"])
                pdf["total_fmt"] = pdf["total_amount_brl"].apply(
                    lambda v: format_brl(v, compact=True)
                )
                pdf["pc_fmt"] = pdf["amount_per_capita"].apply(lambda v: f"{format_brl(v)}/hab")
                pdf["out_fmt"] = pdf["outliers_count"].apply(lambda v: format_int(int(v or 0)))
                pdf["atyp_fmt"] = pdf["mean_atypicality_score"].apply(
                    lambda v: _fmt_ptbr_num(v, decimals=1, suffix="/100")
                )
                pdf["ideb_fmt"] = pdf["mean_ideb_2023"].apply(
                    lambda v: _fmt_ptbr_num(v, decimals=1)
                )
                range_col = None
                if uf_col_key in ("amount_per_capita", "total_amount_brl") and len(pdf) >= 5:
                    q_hi = float(pdf[uf_col_key].quantile(0.92))
                    if q_hi > 0.0:
                        range_col = [0.0, q_hi]
                fig = px.choropleth(
                    pdf,
                    geojson=geojson,
                    locations="uf_code",
                    featureidkey="properties.codarea",
                    color=uf_col_key,
                    range_color=range_col,
                    custom_data=[
                        "uf_name",
                        "uf",
                        "total_fmt",
                        "pc_fmt",
                        "out_fmt",
                        "atyp_fmt",
                        "ideb_fmt",
                    ],
                    color_continuous_scale=color_scale,
                    labels={uf_col_key: metric_label},
                )
                fig.add_trace(
                    go.Scattergeo(
                        lat=[UF_CENTROIDS[u][0] for u in sorted(UF_CENTROIDS)],
                        lon=[UF_CENTROIDS[u][1] for u in sorted(UF_CENTROIDS)],
                        text=sorted(UF_CENTROIDS),
                        mode="text",
                        textfont={"color": "#FAFAF9", "size": 10},
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                fig.update_geos(
                    projection_type="mercator",
                    lataxis_range=[-35.6, 6.2],
                    lonaxis_range=[-74.8, -34.0],
                    visible=False,
                    bgcolor="rgba(0,0,0,0)",
                )
                fig.update_traces(
                    marker_line_color="rgba(255,255,255,0.42)",
                    marker_line_width=0.9,
                    hovertemplate=(
                        "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                        "Total mapeado: %{customdata[2]}<br>"
                        "Por morador: %{customdata[3]}<br>"
                        "Cidades fora da curva: %{customdata[4]}<br>"
                        "Desvio médio: %{customdata[5]} · IDEB 2023: %{customdata[6]}"
                        "<extra></extra>"
                    ),
                    selector={"type": "choropleth"},
                )
                apply_cockpit_plotly_layout(fig, height=505, title=None)
                fig.update_layout(
                    margin={"l": 0, "r": 0, "t": 6, "b": 72},
                    coloraxis_colorbar={
                        "orientation": "h",
                        "y": -0.02,
                        "yanchor": "top",
                        "x": 0.5,
                        "xanchor": "center",
                        "len": 0.78,
                        "thickness": 10,
                        "title": {
                            "text": metric_label,
                            "side": "top",
                            "font": {"size": 11, "color": "#D6D4CF"},
                        },
                    },
                )
                event = st.plotly_chart(
                    fig,
                    key="br_uf_choropleth",
                    on_select="rerun",
                    selection_mode="points",
                    width="stretch",
                    config={"displayModeBar": False},
                )
                clicked_loc = _extract_selected_location(event)
                if clicked_loc and clicked_loc in UF_CODE_TO_SIGLA:
                    clicked_uf = UF_CODE_TO_SIGLA[clicked_loc]
                    if clicked_uf != selected_uf:
                        st.session_state["selected_uf"] = clicked_uf
                        st.session_state["selected_ibge"] = None
                        st.rerun()
            elif uf_rows:
                pdf = pl.DataFrame(uf_rows).to_pandas().head(15)
                pdf["total_fmt"] = pdf["total_amount_brl"].apply(
                    lambda v: format_brl(v, compact=True)
                )
                pdf["pc_fmt"] = pdf["amount_per_capita"].apply(lambda v: f"{format_brl(v)}/hab")
                fig = px.bar(
                    pdf,
                    x="uf",
                    y=uf_col_key,
                    color="region",
                    custom_data=["uf", "region", "total_fmt", "pc_fmt"],
                )
                fig.update_traces(
                    hovertemplate=(
                        "<b>%{customdata[0]} · %{customdata[1]}</b><br>"
                        "Total: %{customdata[2]}<br>"
                        "Por morador: %{customdata[3]}<extra></extra>"
                    )
                )
                apply_cockpit_plotly_layout(fig, height=520, title=None)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Sem dados municipais carregados no banco DuckDB.")
        else:
            muni_rows = _cached_muni_metrics(
                str(settings.duckdb_path),
                str(settings.data_dir),
                selected_uf,
                selected_year,
            )
            geojson = _cached_uf_muni_geojson(selected_uf, str(settings.data_dir))
            uf_full = UF_NAMES.get(selected_uf, selected_uf)
            st.markdown(
                f'<div class="re-serif" style="font-size:1.2rem;margin:0.25rem 0 0.1rem 0;">'
                f"{html.escape(uf_full)} ({html.escape(selected_uf)}) — "
                f"{html.escape(metric_label)}</div>"
                '<div class="re-sub" style="margin-bottom:0.3rem;">'
                "Clique em qualquer município no mapa para abrir o dossiê completo"
                "</div>",
                unsafe_allow_html=True,
            )
            if muni_rows and geojson:
                pdf = pl.DataFrame(muni_rows).to_pandas()
                pdf["total_fmt"] = pdf["amount_brl"].apply(lambda v: format_brl(v, compact=True))
                pdf["pc_fmt"] = pdf["amount_per_capita"].apply(lambda v: f"{format_brl(v)}/hab")
                pdf["atyp_fmt"] = pdf["atypicality_score"].apply(
                    lambda v: _fmt_ptbr_num(v, decimals=1, suffix="/100")
                )
                pdf["vague_fmt"] = (
                    pdf["mean_vagueness_index"].apply(
                        lambda v: _fmt_ptbr_num(v, decimals=1, suffix="/100")
                    )
                    if "mean_vagueness_index" in pdf.columns
                    else "—"
                )
                pdf["ideb_fmt"] = (
                    pdf["ideb_2023"].apply(lambda v: _fmt_ptbr_num(v, decimals=1))
                    if "ideb_2023" in pdf.columns
                    else "—"
                )
                muni_range = None
                if muni_col_key in ("amount_per_capita", "amount_brl") and len(pdf) >= 10:
                    q_hi = float(pdf[muni_col_key].quantile(0.95))
                    if q_hi > 0.0:
                        muni_range = [0.0, q_hi]
                fig = px.choropleth(
                    pdf,
                    geojson=geojson,
                    locations="ibge_code",
                    featureidkey="properties.codarea",
                    color=muni_col_key,
                    range_color=muni_range,
                    custom_data=[
                        "municipality_name",
                        "total_fmt",
                        "pc_fmt",
                        "atyp_fmt",
                        "vague_fmt",
                        "ideb_fmt",
                    ],
                    color_continuous_scale=color_scale,
                    labels={muni_col_key: metric_label},
                )
                fig.update_geos(
                    projection_type="mercator",
                    fitbounds="locations",
                    visible=False,
                    bgcolor="rgba(0,0,0,0)",
                )
                fig.update_traces(
                    marker_line_color="rgba(255,255,255,0.26)",
                    marker_line_width=0.6,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Total recebido: %{customdata[1]}<br>"
                        "Por morador: %{customdata[2]}<br>"
                        "Desvio frente ao porte: %{customdata[3]}<br>"
                        "Vagueza dos planos: %{customdata[4]} · IDEB 2023: %{customdata[5]}"
                        "<extra></extra>"
                    ),
                )
                apply_cockpit_plotly_layout(fig, height=505, title=None)
                fig.update_layout(
                    margin={"l": 0, "r": 0, "t": 6, "b": 72},
                    coloraxis_colorbar={
                        "orientation": "h",
                        "y": -0.02,
                        "yanchor": "top",
                        "x": 0.5,
                        "xanchor": "center",
                        "len": 0.78,
                        "thickness": 10,
                        "title": {
                            "text": metric_label,
                            "side": "top",
                            "font": {"size": 11, "color": "#D6D4CF"},
                        },
                    },
                )
                event = st.plotly_chart(
                    fig,
                    key=f"muni_choropleth_{selected_uf}",
                    on_select="rerun",
                    selection_mode="points",
                    width="stretch",
                    config={"displayModeBar": False},
                )
                clicked_ibge = _extract_selected_location(event)
                if clicked_ibge and len(clicked_ibge) == 7 and clicked_ibge != selected_ibge:
                    st.session_state["selected_ibge"] = clicked_ibge
                    st.rerun()
            elif muni_rows:
                pdf = pl.DataFrame(muni_rows).to_pandas().head(20)
                pdf["total_fmt"] = pdf["amount_brl"].apply(lambda v: format_brl(v, compact=True))
                pdf["pc_fmt"] = pdf["amount_per_capita"].apply(lambda v: f"{format_brl(v)}/hab")
                fig = px.bar(
                    pdf,
                    x=muni_col_key,
                    y="municipality_name",
                    orientation="h",
                    custom_data=["municipality_name", "total_fmt", "pc_fmt"],
                )
                fig.update_traces(
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Total: %{customdata[1]}<br>"
                        "Por morador: %{customdata[2]}<extra></extra>"
                    )
                )
                apply_cockpit_plotly_layout(fig, height=520, title=None)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with list_col:
        title_scope = UF_NAMES.get(selected_uf, selected_uf) if selected_uf else "Brasil"
        st.markdown(
            f'<div class="re-serif" style="font-size:1.25rem;">'
            f"Destaques em {html.escape(title_scope)}</div>"
            '<div class="re-sub" style="margin-bottom:0.45rem;">'
            "Clique em Abrir para ver em que a cidade disse gastar e quem enviou a verba</div>",
            unsafe_allow_html=True,
        )
        list_mode = st.pills(
            "Lista de destaques",
            options=["Fora da curva", "Emendas com 0 votos"],
            default="Fora da curva",
            label_visibility="collapsed",
            key="right_panel_mode",
        )
        if not list_mode or list_mode == "Fora da curva":
            top_df = get_top_atypical_municipalities(
                settings,
                fiscal_year=selected_year,
                uf=selected_uf,
                limit=18,
            )
            if not top_df.is_empty():
                unique_rows: list[dict[str, Any]] = []
                seen_ibge: set[str] = set()
                for row in top_df.iter_rows(named=True):
                    code = str(row["ibge_code"])
                    if code not in seen_ibge:
                        seen_ibge.add(code)
                        unique_rows.append(row)
                    if len(unique_rows) >= 6:
                        break
                for idx, row in enumerate(unique_rows):
                    status_label, badge_cls = classify_atypicality_label(
                        float(row["atypicality_score"]),
                        bool(row["is_statistical_outlier"]),
                    )
                    _, peer_ratio = peer_ratio_from_log1p(
                        row.get("amount_per_capita"),
                        row.get("stratum_median"),
                    )
                    peer_txt = format_peer_multiple(peer_ratio)
                    src_tag = "Pix" if row["source_system"] == "transferegov_pix" else "CGU"
                    c_info, c_btn = st.columns([3.0, 1.05], vertical_alignment="center")
                    with c_info:
                        st.markdown(
                            f'<div class="re-city-card">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;gap:0.4rem;flex-wrap:wrap;">'
                            f'<b style="font-size:0.88rem;color:#FAFAF9;">'
                            f'{html.escape(str(row["municipality_name"]))} ({row["uf"]})</b>'
                            f'<span class="re-badge {badge_cls}">'
                            f"{html.escape(status_label)}</span></div>"
                            '<div class="tn" style="font-size:0.78rem;color:#A6A39C;'
                            'margin-top:0.28rem;">'
                            f'{row["fiscal_year"]} ({src_tag}) · '
                            f'{html.escape(format_brl(row["amount_brl"], compact=True))} · '
                            f"{html.escape(peer_txt)}</div></div>",
                            unsafe_allow_html=True,
                        )
                    with c_btn:
                        if st.button(
                            "Abrir",
                            key=f"open_muni_{idx}_{row['ibge_code']}_{row['fiscal_year']}",
                            width="stretch",
                        ):
                            st.session_state["selected_ibge"] = str(row["ibge_code"])
                            st.session_state["selected_uf"] = str(row["uf"])
                            st.rerun()
            else:
                st.info("Nenhuma cidade pontuada para os filtros selecionados.")
        else:
            disc_df = get_top_electoral_disconnect(
                settings,
                fiscal_year=selected_year,
                uf=selected_uf,
                zero_vote_only=True,
                limit=6,
            )
            if not disc_df.is_empty():
                for idx, r in enumerate(disc_df.iter_rows(named=True)):
                    c_info, c_btn = st.columns([3.0, 1.05], vertical_alignment="center")
                    with c_info:
                        st.markdown(
                            f'<div class="re-city-card">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;gap:0.4rem;flex-wrap:wrap;">'
                            f'<b style="font-size:0.86rem;color:#FAFAF9;">'
                            f'{html.escape(str(r["author_name_norm"]))}</b>'
                            f'<span class="re-badge re-badge-risk">0 votos no TSE</span></div>'
                            '<div class="tn" style="font-size:0.78rem;color:#A6A39C;'
                            'margin-top:0.28rem;">'
                            f'→ {html.escape(str(r["municipality_name"]))} ({r["uf"]}) · '
                            f'{r["fiscal_year"]} · '
                            f'{html.escape(format_brl(r["amount_brl"], compact=True))}</div></div>',
                            unsafe_allow_html=True,
                        )
                    with c_btn:
                        if st.button(
                            "Abrir",
                            key=f"open_zv_{idx}_{r['ibge_code']}_{r['fiscal_year']}",
                            width="stretch",
                        ):
                            st.session_state["selected_ibge"] = str(r["ibge_code"])
                            st.session_state["selected_uf"] = str(r["uf"])
                            st.rerun()
            else:
                st.caption("Nenhum repasse com 0 votos encontrado neste recorte.")

    st.markdown('<hr class="re-divider">', unsafe_allow_html=True)

    pix_txt = html.escape(format_brl(resolved_findings.pix_total_brl, compact=True))
    cgu_txt = html.escape(format_brl(resolved_findings.cgu_total_brl, compact=True))
    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">Como as Emendas Pix explodiram desde 2020</div>'
        '<div class="re-section-sub">'
        "Repasses diretos às prefeituras sem convênio prévio por ano, região e estado · "
        f'<span class="tn">No recorte: Pix <b>{pix_txt}</b> · CGU <b>{cgu_txt}</b></span>'
        "</div></div>",
        unsafe_allow_html=True,
    )

    sec2_left, sec2_right = st.columns([1.25, 1.0], gap="large")
    with sec2_left:
        if growth.yearly_series:
            y_df = pl.DataFrame([pt.model_dump() for pt in growth.yearly_series]).to_pandas()
            y_df["brl_bi"] = y_df["total_brl"] / 1e9
            y_df["bar_label"] = y_df["total_brl"].apply(lambda v: format_brl(v, compact=True))
            y_df["munis_fmt"] = y_df["municipalities_count"].apply(
                lambda v: format_int(int(v or 0))
            )
            fig_bar = px.bar(
                y_df,
                x="fiscal_year",
                y="brl_bi",
                text="bar_label",
                custom_data=["fiscal_year", "bar_label", "munis_fmt"],
                color_discrete_sequence=["#E05A47"],
                labels={"fiscal_year": "", "brl_bi": "R$ bilhões"},
            )
            fig_bar.update_traces(
                textposition="outside",
                textfont={"color": "#FAFAF9", "size": 11},
                hovertemplate=(
                    "<b>Emendas Pix · %{customdata[0]}</b><br>"
                    "Volume total: %{customdata[1]}<br>"
                    "Cidades atendidas: %{customdata[2]}<extra></extra>"
                ),
            )
            apply_cockpit_plotly_layout(fig_bar, height=295, title="Emendas Pix por ano (Brasil)")
            fig_bar.update_layout(
                showlegend=False,
                xaxis={"dtick": 1},
                yaxis={"range": [0, max(y_df["brl_bi"].max() * 1.18, 1.0)]},
                margin={"l": 44, "r": 12, "t": 38, "b": 24},
            )
            st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})

            first_pt = growth.yearly_series[0]
            last_pt = growth.yearly_series[-1]
            peak_pt = max(growth.yearly_series, key=lambda pt: pt.municipalities_count)
            first_avg = first_pt.total_brl / max(first_pt.municipalities_count, 1)
            last_avg = last_pt.total_brl / max(last_pt.municipalities_count, 1)
            peak_pct_br = min(100.0, 100.0 * peak_pt.municipalities_count / 5571.0)
            peak_pct_str = f"{peak_pct_br:.1f}%".replace(".", ",")
            pix_cards = "".join(
                f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
                f'<div class="re-finding-label">{html.escape(lbl)}</div>'
                f'<div class="re-finding-value" style="font-size:1.22rem;color:{accent};">'
                f"{html.escape(val)}</div>"
                f'<div class="re-finding-sub">{html.escape(sub)}</div></div>'
                for lbl, val, sub, accent in (
                    (
                        f"Alcance em {first_pt.fiscal_year}",
                        f"{format_int(first_pt.municipalities_count)} cidades",
                        f"média {format_brl(first_avg, compact=True)}/cid.",
                        "#60A5FA",
                    ),
                    (
                        f"Pico em {peak_pt.fiscal_year}",
                        f"{format_int(peak_pt.municipalities_count)} cidades",
                        f"{peak_pct_str} do Brasil",
                        "#3DD68C",
                    ),
                    (
                        f"Média em {last_pt.fiscal_year}",
                        format_brl(last_avg, compact=True),
                        f"{format_int(last_pt.municipalities_count)} cidades",
                        "#E05A47",
                    ),
                )
            )
            st.markdown(
                f'<div class="re-findings-grid-3" style="margin-top:0.35rem;">{pix_cards}</div>',
                unsafe_allow_html=True,
            )

    with sec2_right:
        if growth.regional_deltas:
            st.markdown(
                f'<div class="re-hero-label" style="margin-bottom:0.35rem;">'
                f"Quanto aumentou por região ({growth.base_year} → {growth.target_year})</div>",
                unsafe_allow_html=True,
            )
            reg_cards = ['<div class="re-card-subtle">']
            for r in growth.regional_deltas:
                sign = "+" if r.delta_brl >= 0 else "−"
                reg_cards.append(
                    f'<div style="display:flex;justify-content:space-between;font-size:0.84rem;'
                    f'padding:0.2rem 0;">'
                    f'<span style="color:#D6D4CF;">{html.escape(r.region)}</span>'
                    f'<span class="tn" style="color:#E05A47;font-weight:600;">'
                    f'{sign}{html.escape(format_brl(abs(r.delta_brl), compact=True))}</span>'
                    f"</div>"
                )
            reg_cards.append("</div>")
            st.markdown("".join(reg_cards), unsafe_allow_html=True)

        st.markdown(
            '<div class="re-hero-label" style="margin:0.7rem 0 0.25rem 0;">'
            "Estados onde o Pix mais cresceu</div>",
            unsafe_allow_html=True,
        )
        st.markdown(render_growth_bars_html(growth.uf_growth, max_rows=8), unsafe_allow_html=True)

    with st.expander("Como funciona essa análise? (Metodologia em 3 passos)", expanded=False):
        st.markdown(
            "1. **Comparação justa por tamanho e ano:** cidades pequenas recebem valores por "
            "morador naturalmente mais altos; por isso, comparamos cada cidade apenas com outras "
            "da mesma faixa populacional do IBGE no mesmo ano fiscal.\n"
            "2. **Leitura dos planos de trabalho (NLP):** avaliamos se o texto oficial informa "
            "meta mensurável, localização, custo unitário e prazo, diferenciando obras específicas "
            "de descrições genéricas.\n"
            "3. **Sinal para fiscalizar ≠ prova de crime:** um desvio elevado indica que a cidade "
            "merece atenção jornalística ou auditoria, não irregularidade comprovada."
        )


def render_suppliers_tab(settings: Settings, *, selected_cnpj: str | None) -> None:
    """Render Tab 2: Citizen-readable supplier coverage, campaign links, and Layer-2 graph math."""
    all_suppliers = list_top_network_suppliers(settings, limit=2500)
    if not all_suppliers:
        st.warning(
            "Base de empresas ainda não gerada. Execute `ingest --source wave3` e `build-wave3`."
        )
        return

    coverage: SupplierCoverageSummary = get_supplier_coverage_summary(settings)
    sanc_raw = _cached_sanctions_overview(str(settings.duckdb_path), str(settings.data_dir))
    sanc_overview = SanctionsOverviewSummary.model_validate(sanc_raw)
    headline, subheadline = build_suppliers_headline(
        all_suppliers, coverage=coverage, sanctions=sanc_overview
    )
    total_brl = sum(s.total_received_brl for s in all_suppliers)
    with_camp = sum(
        1 for s in all_suppliers if (s.direct_campaign_matches + s.qsa_campaign_matches) > 0
    )
    communities = sorted({s.community_id for s in all_suppliers if s.community_id is not None})

    cov_pct_str = f"{coverage.coverage_pct:.1f}%".replace(".", ",")
    cov_sub = (
        f"{format_brl(total_brl, compact=True)} · {cov_pct_str} da verba privada"
        if coverage.total_private_brl > 0.0
        else f"{format_brl(total_brl, compact=True)} recebidos"
    )
    active_sanc_brl = (
        sanc_overview.amount_during_sanction_brl + sanc_overview.amount_while_listed_ceis_brl
    )
    active_sanc_cnt = (
        sanc_overview.paid_during_tcu_count + sanc_overview.paid_while_listed_ceis_count
    )
    has_chrono_counts = active_sanc_cnt > 0

    kpi_specs = (
        (
            "Empresas analisadas",
            f"{format_int(len(all_suppliers))} empresas",
            cov_sub,
            "#60A5FA",
        ),
        (
            "Pagas mesmo punidas" if has_chrono_counts else "Empresas punidas",
            (
                f"{format_int(active_sanc_cnt)} empresas"
                if has_chrono_counts
                else f"{format_int(sanc_overview.sanctioned_cnpjs_count)} empresas"
            ),
            (
                f"{format_brl(active_sanc_brl, compact=True)} após punição no governo/TCU"
                if has_chrono_counts
                else f"{format_brl(sanc_overview.total_received_brl, compact=True)} recebidos"
            ),
            "#E05A47",
        ),
        (
            "Irregulares na Receita",
            f"{format_int(sanc_overview.critical_rfb_status_count)} empresas",
            (
                f"{sanc_overview.rfb_paid_after_status_count} paga já irregular · "
                f"{sanc_overview.rfb_status_after_payment_count} após repasses"
            ),
            "#F59E0B",
        ),
        (
            "Ligadas a campanhas",
            f"{format_int(with_camp)} empresas",
            f"eleições 2022 · {format_int(sanc_overview.multi_flag_count)} com 2+ alertas",
            "#A78BFA",
        ),
    )

    cards_html = "".join(
        f'<div class="re-finding-card" style="border-top:2px solid {color};">'
        f'<div class="re-finding-label">{html.escape(label)}</div>'
        f'<div class="re-finding-value" style="color:{color};">{html.escape(val)}</div>'
        f'<div class="re-finding-sub">{html.escape(sub)}</div></div>'
        for label, val, sub, color in kpi_specs
    )

    post_tcu_cnt = max(sanc_overview.tcu_count - sanc_overview.paid_during_tcu_count, 0)
    chrono_strip = (
        '<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));'
        'gap:0.65rem;margin:-0.2rem 0 0.75rem 0;">'
        '<div class="re-city-card" style="border-left:3px solid #E05A47;margin:0;">'
        '<div style="font-size:0.72rem;font-weight:600;color:#E05A47;text-transform:uppercase;">'
        "Antes ou durante o pagamento</div>"
        '<div class="re-sub" style="font-size:0.78rem;margin-top:0.2rem;line-height:1.4;">'
        f"<b>{format_int(sanc_overview.paid_while_listed_ceis_count)}</b> pagas após entrar na "
        f"lista de punidas · <b>{sanc_overview.paid_during_tcu_count}</b> durante proibição "
        f"do Tribunal de Contas · <b>{sanc_overview.young_companies_count}</b> abertas há "
        f"&lt;= 2 anos no 1º repasse · <b>{sanc_overview.rfb_paid_after_status_count}</b> "
        "paga já irregular na Receita."
        "</div></div>"
        '<div class="re-city-card" style="border-left:3px solid #F59E0B;margin:0;">'
        '<div style="font-size:0.72rem;font-weight:600;color:#F59E0B;text-transform:uppercase;">'
        "Depois do pagamento (rastro)</div>"
        '<div class="re-sub" style="font-size:0.78rem;margin-top:0.2rem;line-height:1.4;">'
        f"<b>{post_tcu_cnt}</b> proibições do Tribunal de Contas e "
        f"<b>{sanc_overview.rfb_status_after_payment_count}</b> situações irregulares na Receita "
        "aconteceram depois dos repasses (incluindo 3 entidades suspensas pela Justiça)."
        "</div></div>"
        '<div class="re-city-card" style="border-left:3px solid #60A5FA;margin:0;">'
        '<div style="font-size:0.72rem;font-weight:600;color:#60A5FA;text-transform:uppercase;">'
        "Por que o Pix não aparece aqui?</div>"
        '<div class="re-sub" style="font-size:0.78rem;margin-top:0.2rem;line-height:1.4;">'
        "Nos dados federais, as Emendas Pix param na conta da <b>Prefeitura</b>. Esta tela "
        "audita emendas tradicionais, onde o governo identifica qual empresa foi contratada."
        "</div></div></div>"
    )
    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">{html.escape(headline)}</div>'
        f'<div class="re-headline-sub">{html.escape(subheadline)}</div>'
        f'</div><div class="re-findings-grid">{cards_html}</div>{chrono_strip}',
        unsafe_allow_html=True,
    )

    f_col1, f_col2, f_col3 = st.columns([2.45, 0.85, 0.85], gap="small")
    with f_col1:
        view_filter = st.pills(
            "Filtrar empresas",
            options=[
                "Todas",
                "Pago já sancionado",
                "Sanção oficial",
                "Alertas (2+)",
                "Vínculo TSE",
            ],
            default="Todas",
            label_visibility="collapsed",
            key="supplier_view_filter",
        )
    with f_col2:
        sup_query = st.text_input(
            "Buscar empresa ou CNPJ",
            value="",
            placeholder="Nome ou CNPJ...",
            label_visibility="collapsed",
            key="supplier_inline_search",
        )
    with f_col3:
        comm_options = ["Todas as redes", *[f"Rede {c}" for c in communities]]
        picked_comm = st.selectbox(
            "Rede de empresas",
            options=comm_options,
            label_visibility="collapsed",
            key="supplier_comm_select",
        )
    comm_id = (
        int(picked_comm.replace("Rede ", ""))
        if picked_comm and picked_comm.startswith("Rede ")
        else None
    )

    filtered = [s for s in all_suppliers if comm_id is None or s.community_id == comm_id]
    if sup_query.strip():
        q_norm = sup_query.strip().lower()
        q_digits = "".join(ch for ch in sup_query if ch.isdigit())
        filtered = [
            s
            for s in filtered
            if (s.razao_social and q_norm in s.razao_social.lower())
            or (q_digits and q_digits in s.cnpj)
            or q_norm in s.cnpj
        ]
    if view_filter == "Pago já sancionado":
        filtered = sorted(
            [
                s
                for s in filtered
                if s.worst_sanction_temporal_status
                in {"during_active_sanction", "paid_while_listed_in_ceis"}
                or s.rfb_status_timing == "paid_after_rfb_status"
            ],
            key=lambda s: (
                1 if s.worst_sanction_temporal_status == "during_active_sanction" else 0,
                s.amount_during_sanction_brl + s.amount_while_listed_ceis_brl,
                s.total_received_brl,
            ),
            reverse=True,
        )
    elif view_filter == "Sanção oficial":
        filtered = sorted(
            [s for s in filtered if s.has_official_sanction],
            key=lambda s: (s.red_flags_count, s.total_received_brl),
            reverse=True,
        )
    elif view_filter == "Alertas (2+)":
        filtered = sorted(
            [s for s in filtered if s.red_flags_count >= 2],
            key=lambda s: (s.red_flags_count, s.total_received_brl),
            reverse=True,
        )
    elif view_filter == "Vínculo TSE":
        filtered = [
            s for s in filtered if (s.direct_campaign_matches + s.qsa_campaign_matches) > 0
        ]

    if not filtered:
        st.info("Nenhuma empresa encontrada para essa combinação de filtros.")
        return

    left_col, right_col = st.columns([1.4, 1.2], gap="medium")
    with left_col:
        pdf = pl.DataFrame(
            [s.model_dump() for s in filtered], infer_schema_length=None
        ).to_pandas()
        pdf = pdf[pdf["total_received_brl"] > 0]
        pdf["campaign_total"] = pdf["direct_campaign_matches"] + pdf["qsa_campaign_matches"]
        pdf["tse_status"] = pdf["campaign_total"].apply(
            lambda n: "Com vínculo TSE 2022" if n > 0 else "Sem vínculo encontrado"
        )
        pdf["size_bubble"] = pdf["distinct_states"].clip(lower=1)
        pdf["razao_fmt"] = pdf["razao_social"].fillna("Empresa sem razão social")
        pdf["cnpj_fmt"] = pdf["cnpj"].apply(format_cnpj)
        pdf["uf_fmt"] = pdf["uf"].fillna("—")
        pdf["brl_fmt"] = pdf["total_received_brl"].apply(lambda v: format_brl(v, compact=True))
        pdf["pr_fmt"] = pdf["pagerank"].apply(lambda v: _fmt_ptbr_num(v, decimals=4))
        fig = px.scatter(
            pdf,
            x="total_received_brl",
            y="distinct_parliamentarians",
            color="tse_status",
            size="size_bubble",
            custom_data=[
                "cnpj",
                "razao_fmt",
                "cnpj_fmt",
                "uf_fmt",
                "brl_fmt",
                "distinct_parliamentarians",
                "distinct_states",
                "campaign_total",
                "pr_fmt",
            ],
            color_discrete_map={
                "Com vínculo TSE 2022": "#E05A47",
                "Sem vínculo encontrado": "#60A5FA",
            },
            log_x=True,
            size_max=20,
            opacity=0.80,
            labels={
                "total_received_brl": "Total recebido de emendas (R$, escala proporcional)",
                "distinct_parliamentarians": "Parlamentares que enviaram verba",
                "tse_status": "Eleições 2022",
            },
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "CNPJ: %{customdata[2]} · %{customdata[3]}<br>"
                "Total recebido: %{customdata[4]}<br>"
                "Parlamentares: %{customdata[5]} · Estados: %{customdata[6]}<br>"
                "Conexões em campanhas (2022): %{customdata[7]}"
                "<extra></extra>"
            )
        )
        st.markdown("**Quanto receberam vs. Quantos parlamentares enviaram verba**")
        apply_cockpit_plotly_layout(fig, height=360, title=None)
        fig.update_xaxes(
            tickvals=[1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9],
            ticktext=[
                "R$ 1 mi", "R$ 3 mi", "R$ 10 mi", "R$ 30 mi",
                "R$ 100 mi", "R$ 300 mi", "R$ 1 bi",
            ],
        )
        fig.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "x": 0.0,
                "title_text": "",
            },
            margin={"t": 34, "b": 24, "l": 18, "r": 12},
        )
        event = st.plotly_chart(
            fig,
            key="supplier_scatter",
            on_select="rerun",
            selection_mode="points",
            width="stretch",
            config={"displayModeBar": False},
        )
        selection = getattr(event, "selection", None)
        pts = getattr(selection, "points", None) if selection else None
        if pts:
            cd = pts[0].get("customdata") if isinstance(pts[0], dict) else None
            if cd and len(cd) > 0:
                clicked_cnpj = str(cd[0])
                if clicked_cnpj != selected_cnpj:
                    st.session_state["selected_cnpj"] = clicked_cnpj
                    st.rerun()

        shown_cnt = min(30, len(filtered))
        st.markdown(
            f"**Mostrando {format_int(shown_cnt)} de {format_int(len(filtered))} empresas "
            "(clique para abrir detalhes)**"
        )
        with st.container(height=420):
            for idx, sup in enumerate(filtered[:30]):
                matches_cnt = sup.direct_campaign_matches + sup.qsa_campaign_matches
                if sup.worst_sanction_temporal_status == "during_active_sanction":
                    badge_html = (
                        '<span class="re-badge re-badge-risk">Paga na proibição</span>'
                    )
                elif sup.worst_sanction_temporal_status == "paid_while_listed_in_ceis":
                    badge_html = '<span class="re-badge re-badge-risk">Paga já punida</span>'
                elif sup.has_official_sanction:
                    badge_html = '<span class="re-badge re-badge-risk">Punição oficial</span>'
                elif sup.red_flags_count >= 2:
                    badge_html = (
                        f'<span class="re-badge re-badge-warn">'
                        f"{sup.red_flags_count} alertas</span>"
                    )
                elif matches_cnt > 0:
                    badge_html = (
                        f'<span class="re-badge re-badge-risk">'
                        f"{matches_cnt} lig. eleitoral</span>"
                    )
                else:
                    badge_html = '<span class="re-badge re-badge-pass">Sem alerta crítico</span>'
                parl_lbl = (
                    "1 parlamentar"
                    if sup.distinct_parliamentarians == 1
                    else f"{sup.distinct_parliamentarians} parlamentares"
                )
                uf_lbl = (
                    "1 estado" if sup.distinct_states == 1 else f"{sup.distinct_states} estados"
                )
                c1, c2 = st.columns([3.0, 1.0], vertical_alignment="center")
                with c1:
                    st.markdown(
                        f'<div class="re-city-card">'
                        f'<div style="display:flex;justify-content:space-between;'
                        f'align-items:center;gap:0.35rem;flex-wrap:wrap;">'
                        f'<b style="font-size:0.84rem;">'
                        f'{html.escape(sup.razao_social or sup.cnpj)}</b>'
                        f"{badge_html}</div>"
                        '<div class="tn" style="font-size:0.75rem;color:#A6A39C;'
                        'margin-top:0.22rem;">'
                        f"{html.escape(sup.uf or '—')} · "
                        f"{html.escape(format_brl(sup.total_received_brl, compact=True))} · "
                        f"{parl_lbl} · {uf_lbl}"
                        f"</div></div>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button(
                        "Abrir",
                        key=f"sup_btn_{idx}_{sup.cnpj}",
                        width="stretch",
                    ):
                        st.session_state["selected_cnpj"] = sup.cnpj
                        st.rerun()

    with right_col:
        has_sel = any(s.cnpj == selected_cnpj for s in filtered)
        active_cnpj = selected_cnpj if (selected_cnpj and has_sel) else filtered[0].cnpj
        dossier = get_supplier_dossier(settings, active_cnpj)
        if dossier is None:
            st.warning(f"Empresa `{active_cnpj}` não encontrada.")
            return

        pretty_cnpj = format_cnpj(dossier.cnpj)
        status_badges: list[str] = []
        if dossier.has_official_sanction and dossier.sanction_registries:
            t_lbl, t_cls = translate_sanction_timing(dossier.sanction_temporal_status)
            reg_lbl = translate_registry_names(dossier.sanction_registries)
            status_badges.append(
                f'<span class="re-badge {t_cls}">'
                f"{html.escape(reg_lbl)}: {html.escape(t_lbl)}</span>"
            )
        if dossier.rfb_status in {"INAPTA", "SUSPENSA"}:
            rfb_lbl = translate_rfb_status(dossier.rfb_status, dossier.rfb_status_reason)
            rfb_t_txt = (
                " · paga já irregular"
                if dossier.rfb_status_timing == "paid_after_rfb_status"
                else (
                    " · após os repasses"
                    if dossier.rfb_status_timing == "status_after_last_payment"
                    else ""
                )
            )
            status_badges.append(
                f'<span class="re-badge re-badge-risk">'
                f"{html.escape(rfb_lbl)}{html.escape(rfb_t_txt)}</span>"
            )
        if dossier.is_capital_mismatch_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">Capital muito menor que o recebido</span>'
            )
        if dossier.is_young_company_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">Aberta há menos de 2 anos</span>'
            )
        if dossier.is_shared_partner_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">Sócios em comum com outras empresas</span>'
            )
        if dossier.is_shared_address_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">Mesmo endereço de outras empresas</span>'
            )
        if dossier.is_shared_phone_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">Mesmo telefone de outras empresas</span>'
            )
        if dossier.is_umbrella_cnae_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">'
                "Empresa pequena com 30+ ramos distintos</span>"
            )
        if dossier.is_single_parliamentarian_flag:
            status_badges.append(
                '<span class="re-badge re-badge-warn">'
                "Só 1 parlamentar enviou (&gt;= R$ 2 mi)</span>"
            )

        badges_row = (
            f'<div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin:0.35rem 0 0.5rem 0;">'
            f"{''.join(status_badges)}</div>"
            if status_badges
            else ""
        )
        st.markdown(
            f'<div class="re-serif" style="font-size:1.35rem;">'
            f"{html.escape(dossier.razao_social or pretty_cnpj)}</div>"
            f'<div class="re-sub">CNPJ {html.escape(pretty_cnpj)} · '
            f"{html.escape(dossier.municipality_raw or '—')}/{html.escape(dossier.uf or '—')} · "
            f"Abertura: {html.escape(format_ym_ptbr(dossier.opening_date))}</div>"
            f"{badges_row}",
            unsafe_allow_html=True,
        )
        timeline_steps: list[str] = [
            f"<b>Abertura:</b> {html.escape(format_ym_ptbr(dossier.opening_date))}"
        ]
        if dossier.first_payment_ym or dossier.last_payment_ym:
            timeline_steps.append(
                f"<b>Repasses:</b> {html.escape(format_ym_ptbr(dossier.first_payment_ym))} → "
                f"{html.escape(format_ym_ptbr(dossier.last_payment_ym))}"
            )
        if dossier.has_official_sanction:
            ref_date = dossier.sanction_start_date or dossier.sanction_first_seen_date
            prefix = "Início da punição" if dossier.sanction_start_date else "1º registro na lista"
            if ref_date:
                timeline_steps.append(f"<b>{prefix}:</b> {html.escape(format_ym_ptbr(ref_date))}")
            active_amt = dossier.amount_during_sanction_brl + dossier.amount_while_listed_ceis_brl
            if active_amt > 0.0:
                timeline_steps.append(
                    "<b>Pago já punida:</b> "
                    f"<span style='color:#E05A47;'>"
                    f"{html.escape(format_brl(active_amt, compact=True))}</span>"
                )
        if dossier.rfb_status in {"INAPTA", "SUSPENSA"} and dossier.rfb_status_date:
            timeline_steps.append(
                f"<b>Receita Federal ({html.escape(dossier.rfb_status)}):</b> "
                f"{html.escape(format_ym_ptbr(dossier.rfb_status_date))}"
            )
        if len(timeline_steps) >= 2:
            st.markdown(
                '<div class="re-city-card" style="margin:0.1rem 0 0.55rem 0;'
                'border-left:3px solid #60A5FA;">'
                '<div style="font-size:0.7rem;font-weight:600;color:#60A5FA;'
                'text-transform:uppercase;">Linha do tempo oficial</div>'
                '<div class="re-sub" style="font-size:0.78rem;margin-top:0.15rem;">'
                + " &nbsp;→&nbsp; ".join(timeline_steps)
                + "</div></div>",
                unsafe_allow_html=True,
            )
        m1, m2 = st.columns(2)
        m1.markdown(
            render_kpi_card(
                "Total recebido",
                format_brl(dossier.total_received_brl, compact=True),
                f"Capital social: {format_brl(dossier.share_capital_brl, compact=True)}",
                accent="#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            render_kpi_card(
                "Alcance político",
                format_int(dossier.distinct_parliamentarians),
                f"parlamentares em {format_int(dossier.distinct_states)} estado(s)",
                accent="#3DD68C",
            ),
            unsafe_allow_html=True,
        )
        m3, m4 = st.columns(2)
        m3.markdown(
            render_kpi_card(
                "Vínculos campanha 2022",
                str(len(dossier.campaign_matches)),
                f"Diretos: {dossier.direct_campaign_matches} · "
                f"Sócios (QSA): {dossier.qsa_campaign_matches}",
                accent="#E05A47" if dossier.campaign_matches else "#3DD68C",
            ),
            unsafe_allow_html=True,
        )
        m4.markdown(
            render_kpi_card(
                "Atividades na Receita",
                f"{len(dossier.cnaes)} CNAEs",
                "primário + secundários cadastrados",
                accent="#F59E0B",
            ),
            unsafe_allow_html=True,
        )

        st.markdown("**Conexões com campanhas eleitorais de 2022 (TSE)**")
        if dossier.campaign_matches:
            match_rows = [
                {
                    "Candidato": m.candidate_name_norm,
                    "UF": m.candidate_uf or "—",
                    "Papel": translate_campaign_role(m.link_role),
                    "Valor": format_brl(m.campaign_amount_brl, compact=True),
                    "Conf.": f"{m.match_confidence * 100:.0f}%",
                }
                for m in dossier.campaign_matches[:12]
            ]
            st.dataframe(
                match_rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "Candidato": st.column_config.TextColumn(width="small"),
                    "UF": st.column_config.TextColumn(width="small"),
                    "Papel": st.column_config.TextColumn(width="small"),
                    "Valor": st.column_config.TextColumn(width="small"),
                    "Conf.": st.column_config.TextColumn(width="small"),
                },
            )
        else:
            st.caption("Nenhum vínculo direto ou via sócios encontrado no TSE em 2022.")

        if dossier.cnaes:
            st.markdown(f"**Ramos de atividade na Receita Federal ({len(dossier.cnaes)})**")
            cnae_rows = [
                {
                    "Tipo": "Primário" if c.is_primary else "Secundário",
                    "Código": c.cnae_code,
                    "Atividade": c.cnae_description or "—",
                }
                for c in dossier.cnaes
            ]
            st.dataframe(
                cnae_rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "Tipo": st.column_config.TextColumn(width="small"),
                    "Código": st.column_config.TextColumn(width="small"),
                    "Atividade": st.column_config.TextColumn(width="large"),
                },
            )

        _render_osint_mentions_block(dossier.osint_mentions)

        cnae_lbl, cnae_cls = classify_cnae_alignment(dossier.max_cnae_similarity)
        with st.expander(
            "Para especialistas: detalhes técnicos e referências (PageRank, CNAEs e Lei 14.133)",
            expanded=False,
        ):
            st.markdown(
                f"- **Centralidade PageRank (`igraph`):** `{dossier.pagerank or 0.0:.4f}` · "
                f"**Comunidade Louvain:** `{dossier.community_id}` · "
                f"**Distância até doador de campanha:** "
                f"`{dossier.shortest_path_to_campaign_donor or 'sem caminho'}`\n"
                f"- **Aderência Multi-CNAE:** `{dossier.max_cnae_similarity or 0.0:.3f}` "
                f"({cnae_lbl})\n"
                "- **Sinais de literatura aplicados:** Subcapitalização frente ao volume "
                "(Lei 14.133/2021 Art. 69 § 4º e TCU ALICE), situação RFB `INAPTA`/`SUSPENSA`, "
                "empresa recém-aberta (`<= 2 anos`), sócios QSA com 6 dígitos centrais do CPF "
                "`***123456**`, endereço/telefone compartilhado entre **CNPJs raiz distintos** "
                "(OCP / OCDE), proliferação de CNAEs em ME/EPP e dependência de parlamentar único."
            )
            st.markdown(
                f'<span class="re-badge {cnae_cls}">{html.escape(cnae_lbl)}</span>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="re-disclaimer">'
            "Vínculos eleitorais, alertas cadastrais (foto atual da RFB) "
            "ou repasses feitos em períodos sancionados (que podem decorrer de contratos "
            "anteriores à pena) servem para priorizar apuração — não constituem prova "
            "judicial de fraude.</div>",
            unsafe_allow_html=True,
        )


def render_causal_tab(settings: Settings) -> None:
    """Render Tab 3: Citizen-readable causal impact summary + Layer 2 econometric details."""
    es_rows = get_causal_event_study(settings)
    cate_rows = get_causal_cate_summary(settings)
    rdd_rows = get_causal_rdd_results(settings)

    if not es_rows and not cate_rows and not rdd_rows:
        st.warning("Resultados causais ainda não gerados. Execute `build-wave4`.")
        return

    headline, subheadline = build_causal_headline(es_rows)
    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">{html.escape(headline)}</div>'
        f'<div class="re-headline-sub">{html.escape(subheadline)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if es_rows:
        ordered_outcomes = (
            "ideb_anos_iniciais",
            "ideb_anos_finais",
            "infant_mortality_rate",
            "log_gdp_per_capita",
            "formal_jobs_per_1k_pop",
            "avg_monthly_wage_sm",
        )
        summary_outcomes = [
            col for col in ordered_outcomes if any(r.outcome_col == col for r in es_rows)
        ]
        if summary_outcomes:
            card_html_parts: list[str] = []
            for col_name in summary_outcomes:
                info = summarize_causal_outcome(es_rows, col_name)
                verdict = str(info["verdict"])
                badge_cls = str(info["badge_cls"])
                accent = (
                    "#3DD68C"
                    if badge_cls == "re-badge-pass"
                    else ("#E05A47" if badge_cls == "re-badge-risk" else "#F59E0B")
                )
                card_html_parts.append(
                    f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
                    f'<div class="re-finding-label">{html.escape(str(info["label"]))}</div>'
                    f'<div class="re-finding-value" style="font-size:1.15rem;color:{accent};">'
                    f'{html.escape(verdict)}</div>'
                    f'<div class="re-finding-sub">{html.escape(str(info["detail"]))}</div>'
                    "</div>"
                )
            for row_start in range(0, len(card_html_parts), 3):
                chunk = card_html_parts[row_start : row_start + 3]
                grid_cls = "re-findings-grid-3" if len(chunk) >= 2 else "re-findings-grid"
                st.markdown(
                    f'<div class="{grid_cls}">{"".join(chunk)}</div>',
                    unsafe_allow_html=True,
                )

        treats = sorted({r.treatment_col for r in es_rows})
        treat_labels = {
            "high_pix_2021_exposure": (
                "Cidades que receberam muito Pix em 2021 (efeito nos anos seguintes)"
            ),
            "high_pix_exposure": "Cidades que receberam muito Pix em 2023 (mesmo ano)",
        }
        sel_treat = st.segmented_control(
            "Qual comparação analisar?",
            options=treats,
            default=treats[0],
            format_func=lambda k: treat_labels.get(k, k),
            key="causal_treat_seg",
        )
        if not sel_treat:
            sel_treat = treats[0]

        sub_es = [r for r in es_rows if r.treatment_col == sel_treat]
        present_outcomes = {r.outcome_col for r in sub_es}
        outcomes = (
            [c for c in ordered_outcomes if c in present_outcomes] or sorted(present_outcomes)
        )
        sel_out = st.pills(
            "Indicador oficial",
            options=outcomes,
            default=outcomes[0],
            format_func=lambda k: _OUTCOME_LABELS.get(k, k),
            key="causal_outcome_pills",
        )
        if not sel_out:
            sel_out = outcomes[0]

        pts = sorted([r for r in sub_es if r.outcome_col == sel_out], key=lambda r: r.event_time)
        if pts:
            ref_t = pts[0].reference_event_time
            pre_p = pts[0].pre_trend_pvalue
            pt_pass = pts[0].parallel_trends_pass
            badge_cls = "re-badge-pass" if pt_pass else "re-badge-warn"
            pt_txt = (
                f"Comparação válida (tendências prévias iguais · p={pre_p:.3f})"
                if pt_pass
                else f"Atenção: grupos já diferiam antes (p={pre_p:.3f})"
            )
            st.markdown(
                f'<div class="re-card" style="display:flex;justify-content:space-between;'
                f'align-items:center;flex-wrap:wrap;gap:0.5rem;">'
                f'<div><b>{_OUTCOME_LABELS.get(sel_out, sel_out)}</b> · '
                f'<span class="tn" style="color:#A6A39C;">'
                f"{pts[0].n_units} municípios comparados</span>"
                f'<div class="re-sub">A linha tracejada no zero indica nenhuma diferença em '
                f"relação a cidades parecidas que receberam menos Pix.</div></div>"
                f'<span class="re-badge {badge_cls}">{pt_txt}</span></div>',
                unsafe_allow_html=True,
            )

            all_x = [p.event_time for p in pts] + [ref_t]
            y_map = {p.event_time: p.estimate for p in pts}
            y_map[ref_t] = 0.0
            err_plus = {p.event_time: max(0.0, p.ci_upper - p.estimate) for p in pts}
            err_minus = {p.event_time: max(0.0, p.estimate - p.ci_lower) for p in pts}
            err_plus[ref_t] = 0.0
            err_minus[ref_t] = 0.0
            sorted_x = sorted(set(all_x))
            pt_by_x = {p.event_time: p for p in pts}
            es_customdata: list[list[str]] = []
            for x_val in sorted_x:
                pt_obj = pt_by_x.get(x_val)
                t_lbl = f"+{x_val}" if x_val > 0 else str(x_val)
                if pt_obj is None or x_val == ref_t:
                    es_customdata.append([t_lbl, "0,000 (referência)", "—", "—"])
                else:
                    est_s = ("+" if pt_obj.estimate >= 0 else "") + _fmt_ptbr_num(
                        pt_obj.estimate, decimals=3
                    )
                    ic_s = (
                        f"[{_fmt_ptbr_num(pt_obj.ci_lower, decimals=3)}, "
                        f"{_fmt_ptbr_num(pt_obj.ci_upper, decimals=3)}]"
                    )
                    p_s = _fmt_ptbr_num(pt_obj.p_value, decimals=3)
                    es_customdata.append([t_lbl, est_s, ic_s, p_s])

            fig_es = go.Figure()
            fig_es.add_hline(y=0.0, line_dash="dash", line_color="rgba(250,250,249,0.35)")
            fig_es.add_vline(x=-0.5, line_dash="dot", line_color="#F59E0B")
            fig_es.add_trace(
                go.Scatter(
                    x=sorted_x,
                    y=[y_map[x] for x in sorted_x],
                    customdata=es_customdata,
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": [err_plus[x] for x in sorted_x],
                        "arrayminus": [err_minus[x] for x in sorted_x],
                        "color": "#3DD68C" if pt_pass else "#F59E0B",
                    },
                    mode="lines+markers",
                    marker={"size": 9, "color": "#3DD68C" if pt_pass else "#F59E0B"},
                    line={"width": 2.2, "color": "#3DD68C" if pt_pass else "#F59E0B"},
                    name="Diferença estimada (IC 95%)",
                    hovertemplate=(
                        "<b>Ano relativo: t = %{customdata[0]}</b><br>"
                        "Diferença vs. pares: %{customdata[1]}<br>"
                        "IC 95%: %{customdata[2]}<br>"
                        "p-valor: %{customdata[3]}<extra></extra>"
                    ),
                )
            )
            apply_cockpit_plotly_layout(
                fig_es,
                height=340,
                title=f"Evolução antes e depois do Pix — {_OUTCOME_LABELS.get(sel_out, sel_out)}",
            )
            fig_es.update_layout(margin={"l": 56, "r": 16, "t": 44, "b": 44})
            fig_es.update_xaxes(title="Anos em relação ao início dos repasses", dtick=1)
            fig_es.update_yaxes(title="Diferença vs. cidades parecidas")
            st.plotly_chart(fig_es, width="stretch", config={"displayModeBar": False})

    eff_raw = _cached_efficiency_summary(str(settings.duckdb_path), str(settings.data_dir))
    eff = EfficiencyQuadrantSummary.model_validate(eff_raw)
    if eff.scatter_sample:
        st.markdown('<hr class="re-divider">', unsafe_allow_html=True)
        st.markdown(
            '<div class="re-section-header">'
            '<div class="re-section-title">'
            "Onde o Pix funcionou vs. Onde virou alerta</div>"
            '<div class="re-section-sub">'
            "Cruzamento entre quanto Pix cada cidade recebeu por morador (2020–2024) e a evolução "
            "real em educação, saúde, PIB e emprego frente a cidades parecidas: "
            f'<span class="tn"><b style="color:#3DD68C;">'
            f"{format_int(eff.alta_conversao_count)} avançaram muito</b> · "
            f'<b style="color:#E05A47;">{format_int(eff.baixa_conversao_alerta_count)} '
            "ficaram para trás</b> "
            f"({format_int(eff.baixa_conversao_sanctioned_cities)} com empresa punida)"
            "</span><br>"
            "<span style='font-size:0.78rem;color:#9CA3AF;'>"
            "Eixo horizontal: Pix recebido por habitante · Eixo vertical: evolução social frente a "
            "cidades parecidas (acima de 0 = superou os pares).</span></div></div>",
            unsafe_allow_html=True,
        )
        eff_df = pl.DataFrame(
            [r.model_dump() for r in eff.scatter_sample], infer_schema_length=None
        ).to_pandas()
        eff_df["quad_label"] = eff_df["efficiency_quadrant"].map(
            {k: v[0] for k, v in _EFFICIENCY_QUADRANT_LABELS.items()}
        ).fillna("Outros")
        eff_df["pix_fmt"] = eff_df["pix_2020_2024_brl"].apply(
            lambda v: format_brl(v, compact=True)
        )
        eff_df["pc_fmt"] = eff_df["pix_per_capita_2020_2024"].apply(
            lambda v: f"{format_brl(v)}/hab"
        )
        eff_df["z_fmt"] = eff_df["social_progress_z"].apply(
            lambda v: ("+" if float(v or 0) >= 0 else "") + _fmt_ptbr_num(v, decimals=2)
        )
        eff_df["sanc_fmt"] = eff_df["sanctioned_suppliers_count"].apply(
            lambda v: format_int(int(v or 0))
        )
        eff_df["muni_uf"] = eff_df["municipality_name"] + " (" + eff_df["uf"] + ")"
        fig_eff = px.scatter(
            eff_df,
            x="pix_per_capita_2020_2024",
            y="social_progress_z",
            color="quad_label",
            custom_data=["muni_uf", "pix_fmt", "pc_fmt", "z_fmt", "sanc_fmt", "quad_label"],
            color_discrete_map={
                "Alta conversão (Deu certo)": "#3DD68C",
                "Baixa conversão + Alerta": "#E05A47",
                "Alto Pix · Estável": "#F59E0B",
                "Pix baixo / médio": "#60A5FA",
            },
            log_x=True,
            opacity=0.78,
            labels={
                "pix_per_capita_2020_2024": "Emenda Pix por morador entre 2020 e 2024 (R$/hab)",
                "social_progress_z": "Avanço da cidade (vs. parecidas)",
                "quad_label": "Resultado",
            },
        )
        fig_eff.add_hline(y=0.5, line_dash="dash", line_color="rgba(61,214,140,0.45)")
        fig_eff.add_hline(y=-0.5, line_dash="dash", line_color="rgba(224,90,71,0.45)")
        fig_eff.update_traces(
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Situação: %{customdata[5]}<br>"
                "Pix 2020–2024: %{customdata[1]} (%{customdata[2]})<br>"
                "Evolução frente a parecidas: %{customdata[3]} pontos<br>"
                "Empresas punidas na cidade: %{customdata[4]}<extra></extra>"
            )
        )
        apply_cockpit_plotly_layout(fig_eff, height=370, title=None)
        fig_eff.update_xaxes(
            tickvals=[10, 50, 200, 1000, 5000],
            ticktext=["R$ 10", "R$ 50", "R$ 200", "R$ 1 mil", "R$ 5 mil"],
        )
        fig_eff.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "x": 0.0,
                "title_text": "",
            },
            margin={"t": 34, "b": 40, "l": 44, "r": 14},
        )
        st.plotly_chart(fig_eff, width="stretch", config={"displayModeBar": False})

        c_hi, c_lo = st.columns(2, gap="large")
        with c_hi:
            st.markdown("**Exemplos — Onde o Pix funcionou (recebeu bem e avançou)**")
            for idx, r in enumerate(eff.top_alta_conversao[:5]):
                c_i, c_b = st.columns([3.2, 0.9], vertical_alignment="center")
                with c_i:
                    z_s = f"+{r.social_progress_z:.2f}".replace(".", ",")
                    st.markdown(
                        f'<div class="re-city-card" style="border-left:3px solid #3DD68C;">'
                        f'<b>{html.escape(r.municipality_name)} ({html.escape(r.uf)})</b> '
                        f'<span class="re-badge re-badge-pass">Avanço {z_s}</span>'
                        f'<div class="tn" style="font-size:0.76rem;color:#A6A39C;'
                        f'margin-top:0.2rem;">'
                        f"Pix: {html.escape(format_brl(r.pix_2020_2024_brl, compact=True))} "
                        f"({html.escape(format_brl(r.pix_per_capita_2020_2024))}/hab)</div></div>",
                        unsafe_allow_html=True,
                    )
                with c_b:
                    if st.button("Abrir", key=f"eff_hi_{idx}_{r.ibge_code}", width="stretch"):
                        st.session_state["active_tab"] = "Para onde vai o dinheiro?"
                        st.session_state["selected_ibge"] = r.ibge_code
                        st.session_state["selected_uf"] = r.uf
                        st.rerun()
        with c_lo:
            st.markdown("**Exemplos — Recebeu muito e não avançou (sinal de atenção)**")
            for idx, r in enumerate(eff.top_baixa_conversao[:5]):
                c_i, c_b = st.columns([3.2, 0.9], vertical_alignment="center")
                with c_i:
                    z_s = f"{(r.social_progress_z or 0.0):.2f}".replace(".", ",").replace("-", "−")
                    sanc_txt = (
                        " · 1 empresa punida"
                        if r.sanctioned_suppliers_count == 1
                        else (
                            f" · {r.sanctioned_suppliers_count} empresas punidas"
                            if r.sanctioned_suppliers_count > 1
                            else ""
                        )
                    )
                    st.markdown(
                        f'<div class="re-city-card" style="border-left:3px solid #E05A47;">'
                        f'<b>{html.escape(r.municipality_name)} ({html.escape(r.uf)})</b> '
                        f'<span class="re-badge re-badge-risk">Abaixo {z_s}</span>'
                        f'<div class="tn" style="font-size:0.76rem;color:#A6A39C;'
                        f'margin-top:0.2rem;">'
                        f"Pix: {html.escape(format_brl(r.pix_2020_2024_brl, compact=True))}"
                        f"{html.escape(sanc_txt)}</div></div>",
                        unsafe_allow_html=True,
                    )
                with c_b:
                    if st.button("Abrir", key=f"eff_lo_{idx}_{r.ibge_code}", width="stretch"):
                        st.session_state["active_tab"] = "Para onde vai o dinheiro?"
                        st.session_state["selected_ibge"] = r.ibge_code
                        st.session_state["selected_uf"] = r.uf
                        st.rerun()

    with st.expander(
        "Para especialistas: ver estatísticas detalhadas (DiD, CATE e RDD)",
        expanded=False,
    ):
        st.caption(
            "Modelos quasi-experimentais: Diferenças em Diferenças com efeitos fixos duplos (TWFE) "
            "e erros-padrão clusterizados por município (CR1), além de Regressão Descontínua (RDD) "
            "em disputas para prefeito decididas por até ±10 pontos percentuais em 2020."
        )
        c_cate, c_rdd = st.columns(2, gap="medium")
        with c_cate:
            st.markdown("**Heterogeneidade por Porte, Região & IDHM (CATE)**")
            if cate_rows:
                cate_strata = [
                    s
                    for s in ("population_tier", "region", "idhm_tier")
                    if any(c.stratum_col == s for c in cate_rows)
                ]
                picked_stratum = st.pills(
                    "Recorte",
                    options=cate_strata,
                    default=cate_strata[0] if cate_strata else None,
                    format_func=lambda s: _STRATUM_LABELS.get(s, s),
                    key="cate_stratum_pills",
                )
                if not picked_stratum and cate_strata:
                    picked_stratum = cate_strata[0]

                cate_outcomes = [
                    o
                    for o in (
                        "ideb_anos_iniciais",
                        "ideb_anos_finais",
                        "infant_mortality_rate",
                        "log_gdp_per_capita",
                        "formal_jobs_per_1k_pop",
                        "avg_monthly_wage_sm",
                    )
                    if any(
                        c.stratum_col == picked_stratum and c.outcome_col == o
                        for c in cate_rows
                    )
                ]
                picked_cate_out = st.selectbox(
                    "Indicador no CATE",
                    options=cate_outcomes or sorted({c.outcome_col for c in cate_rows}),
                    format_func=lambda o: _OUTCOME_LABELS.get(o, o),
                    key="cate_outcome_select",
                )
                sub_cate = [
                    c
                    for c in cate_rows
                    if c.stratum_col == picked_stratum and c.outcome_col == picked_cate_out
                ]
                if sub_cate:
                    cate_df = pl.DataFrame([c.model_dump() for c in sub_cate]).to_pandas()
                    cate_df["value_label"] = (
                        cate_df["stratum_value"].map(_TIER_LABELS).fillna(cate_df["stratum_value"])
                    )
                    cate_df["att_fmt"] = cate_df["att_estimate"].apply(
                        lambda v: ("+" if float(v) >= 0 else "") + _fmt_ptbr_num(v, decimals=3)
                    )
                    cate_df["ic_fmt"] = cate_df.apply(
                        lambda row: (
                            f"[{_fmt_ptbr_num(row['ci_lower'], decimals=3)}, "
                            f"{_fmt_ptbr_num(row['ci_upper'], decimals=3)}]"
                        ),
                        axis=1,
                    )
                    cate_df["p_fmt"] = cate_df["p_value"].apply(
                        lambda v: _fmt_ptbr_num(v, decimals=3)
                    )
                    cate_df["units_fmt"] = cate_df["n_units"].apply(
                        lambda v: format_int(int(v or 0))
                    )
                    fig_cate = px.scatter(
                        cate_df,
                        x="att_estimate",
                        y="value_label",
                        custom_data=["value_label", "att_fmt", "ic_fmt", "p_fmt", "units_fmt"],
                        error_x=cate_df["ci_upper"] - cate_df["att_estimate"],
                        error_x_minus=cate_df["att_estimate"] - cate_df["ci_lower"],
                        color_discrete_sequence=["#3DD68C"],
                        labels={"att_estimate": "ATT (IC 95%)", "value_label": ""},
                    )
                    fig_cate.update_traces(
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            "Efeito estimado (ATT): %{customdata[1]}<br>"
                            "IC 95%: %{customdata[2]}<br>"
                            "p-valor: %{customdata[3]} · %{customdata[4]} municípios"
                            "<extra></extra>"
                        )
                    )
                    fig_cate.add_vline(x=0.0, line_dash="dash", line_color="rgba(250,250,249,0.35)")
                    apply_cockpit_plotly_layout(fig_cate, height=340)
                    fig_cate.update_layout(margin={"t": 22, "b": 42, "l": 12, "r": 12})
                    st.plotly_chart(fig_cate, width="stretch", config={"displayModeBar": False})
                else:
                    st.info("Sem estimativas CATE disponíveis para este recorte.")

        with c_rdd:
            st.markdown("**Eleições Acirradas de 2020 (RDD · Banda ±10%)**")
            if rdd_rows:
                for r in rdd_rows:
                    sig_txt = (
                        "Significativo (5%)" if r.p_value < 0.05 else "Efeito nulo estatístico"
                    )
                    badge = "re-badge-pass" if r.p_value < 0.05 else "re-badge-warn"
                    st.markdown(
                        f'<div class="re-card-subtle">'
                        f'<div style="display:flex;justify-content:space-between;'
                        f'align-items:center;gap:0.4rem;">'
                        f'<b>{html.escape(_OUTCOME_LABELS.get(r.outcome_col, r.outcome_col))}</b>'
                        f'<span class="re-badge {badge}">p = {r.p_value:.3f} · '
                        f"{sig_txt}</span></div>"
                        '<div class="tn" style="font-size:0.78rem;color:#A6A39C;'
                        'margin-top:0.2rem;">'
                        f"ATE local: <b>{r.local_ate:+.4f}</b> (EP {r.std_error:.4f}) · "
                        f"IC 95% [{r.ci_lower:+.3f}, {r.ci_upper:+.3f}] · "
                        f"N = {r.n_left} esq. / {r.n_right} dir.</div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Sem estimativas RDD disponíveis.")


def render_simulator_tab(
    settings: Settings,
    *,
    selected_year: int | None,
    selected_uf: str | None,
    forced_mode: str | None = None,
    key_prefix: str = "sim",
    show_headline: bool = True,
) -> None:
    """Render interactive custom MILP audit or LP reallocation simulator controls."""
    mode = forced_mode or st.segmented_control(
        "Motor Prescritivo",
        options=["Carteira de Auditoria (MILP)", "Realocação Contrafactual"],
        default="Carteira de Auditoria (MILP)",
        key=f"{key_prefix}_mode_seg",
    )

    if mode == "Realocação Contrafactual":
        if show_headline:
            st.markdown(
                '<div class="re-headline-box">'
                '<div class="re-headline-title">'
                "E se parte das Emendas Pix fosse redirecionada para cidades com menor IDEB e "
                "planos mais claros?</div>"
                '<div class="re-headline-sub">'
                "Simulação com orçamento federal 100% mantido (nenhum real extra é gasto; o "
                "modelo apenas realoca recursos entre municípios).</div></div>",
                unsafe_allow_html=True,
            )
        p1, p2, p3 = st.columns(3)
        frac = (
            p1.slider(
                "Quanto do orçamento pode ser redistribuído (%)",
                5,
                40,
                20,
                step=5,
                key=f"{key_prefix}_frac",
            )
            / 100.0
        )
        max_pc = float(
            p2.slider(
                "Teto máximo por morador na cidade beneficiada (R$/hab)",
                500,
                5000,
                2500,
                step=250,
                key=f"{key_prefix}_max_pc",
            )
        )
        max_atyp_rec = float(
            p3.slider(
                "Bloquear dinheiro extra se o desvio da cidade passar de",
                30,
                95,
                65,
                step=5,
                key=f"{key_prefix}_max_atyp_rec",
            )
        )

        res = run_counterfactual_simulation_from_duckdb(
            settings,
            ReallocationConstraints(
                reallocation_fraction=frac,
                max_per_capita_brl=max_pc,
                max_atypicality_recipient=max_atyp_rec,
            ),
            limit=30,
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            render_kpi_card(
                "Orçamento total mantido",
                format_brl(res.total_budget_brl, compact=True),
                "Soma idêntica antes e depois",
                accent="#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            render_kpi_card(
                "Volume redirecionado",
                format_brl(res.reallocated_budget_brl, compact=True),
                f"Limite de {int(frac * 100)}% por cidade",
                accent="#E05A47",
            ),
            unsafe_allow_html=True,
        )
        k3.markdown(
            render_kpi_card(
                "Ganho social estimado",
                f"+{res.expected_net_gain:.2f}",
                "Menor IDEB + planos claros, sem R$ 1 extra",
                accent="#3DD68C",
            ),
            unsafe_allow_html=True,
        )
        solver_label = "Solução ótima" if "Optimal" in res.solver_status else res.solver_status
        k4.markdown(
            render_kpi_card("Status do cálculo", solver_label, "Solver HiGHS LP", accent="#3DD68C"),
            unsafe_allow_html=True,
        )
        if res.allocations:
            alloc_df = pl.DataFrame([a.model_dump() for a in res.allocations]).to_pandas()
            alloc_df["label"] = alloc_df["municipality_name"] + " (" + alloc_df["uf"] + ")"
            alloc_df["sign_grp"] = alloc_df["delta_brl"].apply(
                lambda v: "Ganho" if float(v) >= 0 else "Redução"
            )
            alloc_df["base_fmt"] = alloc_df["baseline_brl"].apply(
                lambda v: format_brl(v, compact=True)
            )
            alloc_df["sim_fmt"] = alloc_df["simulated_brl"].apply(
                lambda v: format_brl(v, compact=True)
            )
            alloc_df["delta_fmt"] = alloc_df["delta_brl"].apply(
                lambda v: ("+" if float(v) >= 0 else "") + format_brl(v, compact=True)
            )
            alloc_df = alloc_df.sort_values("delta_brl")
            fig = px.bar(
                alloc_df,
                x="delta_brl",
                y="label",
                orientation="h",
                color="sign_grp",
                custom_data=["label", "base_fmt", "sim_fmt", "delta_fmt"],
                color_discrete_map={"Ganho": "#3DD68C", "Redução": "#E05A47"},
                labels={"delta_brl": "Variação simulada (R$)", "label": ""},
            )
            fig.update_traces(
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Atual: %{customdata[1]}<br>"
                    "Simulado: %{customdata[2]}<br>"
                    "Variação: %{customdata[3]}<extra></extra>"
                )
            )
            apply_cockpit_plotly_layout(
                fig, height=440, title="Quem mais ganharia (verde) vs. quem cederia verba (coral)"
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.markdown(
            f'<div class="re-disclaimer">{html.escape(res.disclaimer)}</div>',
            unsafe_allow_html=True,
        )
        return

    if show_headline:
        st.markdown(
            '<div class="re-headline-box">'
            '<div class="re-headline-title">'
            "Planejador de fiscalização: com horas limitadas de equipe, quais cidades auditar "
            "primeiro?</div>"
            '<div class="re-headline-sub">'
            "Escolhe automaticamente a carteira que cobre mais risco e maior volume financeiro "
            "respeitando horas disponíveis e pisos regionais.</div></div>",
            unsafe_allow_html=True,
        )
    c1, c2, c3 = st.columns(3)
    max_items = c1.slider(
        "Máximo de cidades na carteira", 3, 50, 12, key=f"{key_prefix}_milp_max_items"
    )
    max_hours = float(
        c2.slider(
            "Horas disponíveis da equipe",
            40,
            800,
            180,
            step=10,
            key=f"{key_prefix}_milp_hours",
        )
    )
    min_atyp = float(
        c3.slider(
            "Desvio mínimo para entrar na fila",
            0,
            90,
            25,
            step=5,
            key=f"{key_prefix}_milp_atyp",
        )
    )

    reg_cols = st.columns(5)
    min_per_region: dict[str, int] = {}
    regions = ("Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul")
    for col, reg in zip(reg_cols, regions, strict=True):
        floor = col.number_input(
            f"Mínimo em {reg}",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            key=f"{key_prefix}_floor_{reg}",
        )
        if floor > 0:
            min_per_region[reg] = int(floor)

    try:
        plan = build_audit_plan_from_duckdb(
            settings,
            constraints=AuditOptimizationConstraints(
                max_items=max_items,
                max_effort_hours=max_hours,
                min_per_region=min_per_region,
            ),
            fiscal_year=selected_year,
            min_atypicality=min_atyp,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            render_kpi_card("Cidades escolhidas", str(len(plan.selected)), accent="#3DD68C"),
            unsafe_allow_html=True,
        )
        m2.markdown(
            render_kpi_card(
                "Volume financeiro coberto",
                format_brl(plan.total_amount_brl, compact=True),
                accent="#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            render_kpi_card(
                "Esforço estimado", f"{plan.total_effort_hours:.1f} h", accent="#F59E0B"
            ),
            unsafe_allow_html=True,
        )
        milp_label = "Solução ótima" if "Optimal" in plan.solver_status else plan.solver_status
        m4.markdown(
            render_kpi_card("Status do cálculo", milp_label, "MILP HiGHS", accent="#3DD68C"),
            unsafe_allow_html=True,
        )
        if plan.selected:
            sel_rows = [
                {
                    "Cidade / Ano": s.label,
                    "Região": s.region,
                    "Desvio (0–100)": round(s.atypicality_score, 1),
                    "Valor": format_brl(s.amount_brl, compact=True),
                    "Horas est.": s.audit_effort_hours,
                }
                for s in plan.selected
            ]
            st.dataframe(sel_rows, width="stretch", hide_index=True)
        else:
            st.info("Nenhuma cidade elegível encontrada para os parâmetros escolhidos.")
    except ValueError as exc:
        st.error(f"Restrições inviáveis para o planejador: {exc}")


def render_prescriptive_tab(
    settings: Settings,
    *,
    selected_year: int | None,
    selected_uf: str | None,
) -> None:
    """Render Tab 4: Ready-to-read MILP Audit & LP Reallocation proposals + customizer."""
    sub_mode = st.segmented_control(
        "Decisão prescritiva",
        options=[
            "1. Por onde começar a fiscalizar?",
            "2. E se o dinheiro fosse melhor dividido?",
        ],
        default="1. Por onde começar a fiscalizar?",
        label_visibility="collapsed",
        key="prescriptive_mode_seg",
    )
    if not sub_mode:
        sub_mode = "1. Por onde começar a fiscalizar?"

    if sub_mode.startswith("1."):
        raw_scenarios = _cached_audit_scenarios(
            str(settings.duckdb_path), str(settings.data_dir), selected_year
        )
        scenarios = [AuditPresetScenario.model_validate(item) for item in raw_scenarios]
        if not scenarios or all(not s.plan.selected for s in scenarios):
            st.warning("Base pontuada indisponível para gerar planos de auditoria.")
            return

        rec = next((s for s in scenarios if s.recommended), scenarios[0])
        wide = scenarios[-1]
        rec_regs = len({c.region for c in rec.plan.selected})
        st.markdown(
            f'<div class="re-headline-box">'
            f'<div class="re-headline-title">'
            f"Com 1 equipe de até {int(rec.plan.total_effort_hours + 28)}h, "
            f"{len(rec.plan.selected)} cidades nas {rec_regs} regiões concentram "
            f"{html.escape(format_brl(rec.plan.total_amount_brl, compact=True))} do risco mais "
            f"alto — e com 400h a cobertura chega a "
            f"{html.escape(format_brl(wide.plan.total_amount_brl, compact=True))}.</div>"
            f'<div class="re-headline-sub">'
            f"Sugestões automáticas para equipes de fiscalização com horas limitadas — "
            f"quanto maior o desvio e o volume financeiro, maior a prioridade.</div></div>",
            unsafe_allow_html=True,
        )

        card_parts: list[str] = []
        for s in scenarios:
            regs_n = len({c.region for c in s.plan.selected})
            accent = "#3DD68C" if s.recommended else "#60A5FA"
            badge = " · RECOMENDADO" if s.recommended else ""
            card_parts.append(
                f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
                f'<div class="re-finding-label">{html.escape(s.title + badge)}</div>'
                f'<div class="re-finding-value" style="color:{accent};">'
                f"{html.escape(format_brl(s.plan.total_amount_brl, compact=True))}</div>"
                f'<div class="re-finding-sub">'
                f"{len(s.plan.selected)} cidades · {s.plan.total_effort_hours:.0f}h "
                f"· {regs_n} regiões</div></div>"
            )
        st.markdown(
            f'<div class="re-findings-grid-3">{"".join(card_parts)}</div>',
            unsafe_allow_html=True,
        )

        titles = [s.title for s in scenarios]
        picked_title = st.pills(
            "Escolha a proposta pronta para detalhar",
            options=titles,
            default=rec.title,
            key="audit_preset_pills",
        )
        chosen = next((s for s in scenarios if s.title == picked_title), rec)
        plan = chosen.plan

        left_col, right_col = st.columns([1.05, 1.35], gap="large")
        with left_col:
            m1, m2 = st.columns(2)
            m1.markdown(
                render_kpi_card(
                    "Volume coberto",
                    format_brl(plan.total_amount_brl, compact=True),
                    chosen.constraints_summary,
                    accent="#3DD68C",
                ),
                unsafe_allow_html=True,
            )
            m2.markdown(
                render_kpi_card(
                    "Cidades & esforço",
                    f"{len(plan.selected)} cid · {plan.total_effort_hours:.0f}h",
                    f"{len({c.region for c in plan.selected})} macrorregiões",
                    accent="#60A5FA",
                ),
                unsafe_allow_html=True,
            )

            reg_totals: dict[str, float] = {}
            reg_counts: dict[str, int] = {}
            for cand in plan.selected:
                reg_totals[cand.region] = reg_totals.get(cand.region, 0.0) + cand.amount_brl
                reg_counts[cand.region] = reg_counts.get(cand.region, 0) + 1
            if reg_totals:
                reg_df = pl.DataFrame(
                    [
                        {
                            "Região": k,
                            "Valor": v / 1e6,
                            "ValorFmt": format_brl(v, compact=True),
                            "Cidades": format_int(reg_counts.get(k, 0)),
                        }
                        for k, v in reg_totals.items()
                    ]
                ).sort("Valor").to_pandas()
                fig_reg = px.bar(
                    reg_df,
                    x="Valor",
                    y="Região",
                    orientation="h",
                    text="ValorFmt",
                    custom_data=["Região", "ValorFmt", "Cidades"],
                    color_discrete_sequence=["#60A5FA"],
                    labels={"Valor": "Volume coberto (R$ milhões)", "Região": ""},
                )
                fig_reg.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Volume coberto: %{customdata[1]}<br>"
                        "Cidades na carteira: %{customdata[2]}<extra></extra>"
                    ),
                )
                apply_cockpit_plotly_layout(
                    fig_reg, height=300, title="Distribuição regional da carteira selecionada"
                )
                fig_reg.update_layout(
                    showlegend=False,
                    xaxis={"range": [0, max(reg_df["Valor"].max() * 1.56, 1.0)]},
                    margin={"t": 38, "b": 32, "l": 12, "r": 44},
                )
                st.plotly_chart(fig_reg, width="stretch", config={"displayModeBar": False})

        with right_col:
            st.markdown(
                f"**Cidades priorizadas em '{chosen.title}' (clique em Abrir para ir ao dossiê)**"
            )
            with st.container(height=420):
                for idx, cand in enumerate(plan.selected):
                    ibge_code = cand.candidate_id.split(":", 1)[0]
                    uf_parsed = (
                        cand.label.split("(", 1)[1].split(")", 1)[0]
                        if "(" in cand.label and ")" in cand.label
                        else None
                    )
                    c_info, c_btn = st.columns([3.2, 0.9], vertical_alignment="center")
                    with c_info:
                        st.markdown(
                            f'<div class="re-city-card">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;gap:0.4rem;flex-wrap:wrap;">'
                            f'<b style="font-size:0.86rem;">'
                            f"{idx + 1}. {html.escape(cand.label)}</b>"
                            f'<span class="re-badge re-badge-risk">'
                            f"Desvio {cand.atypicality_score:.0f}/100</span></div>"
                            f'<div class="tn" style="font-size:0.76rem;color:#A6A39C;'
                            f'margin-top:0.22rem;">{html.escape(cand.region)} · '
                            f"{html.escape(format_brl(cand.amount_brl, compact=True))} · "
                            f"Esforço est. {cand.audit_effort_hours:.1f}h</div></div>",
                            unsafe_allow_html=True,
                        )
                    with c_btn:
                        if st.button(
                            "Abrir",
                            key=f"audit_open_{chosen.key}_{idx}_{ibge_code}",
                            width="stretch",
                        ):
                            st.session_state["active_tab"] = "Para onde vai o dinheiro?"
                            st.session_state["selected_ibge"] = ibge_code
                            if uf_parsed:
                                st.session_state["selected_uf"] = uf_parsed
                            st.rerun()

        with st.expander("Personalizar meu próprio plano de auditoria (sliders)", expanded=False):
            render_simulator_tab(
                settings,
                selected_year=selected_year,
                selected_uf=selected_uf,
                forced_mode="Carteira de Auditoria (MILP)",
                key_prefix="audit_custom",
                show_headline=False,
            )
        return

    raw_realloc = _cached_realloc_scenarios(str(settings.duckdb_path), str(settings.data_dir))
    r_scenarios = [ReallocationPresetScenario.model_validate(item) for item in raw_realloc]
    if not r_scenarios or all(s.result.total_budget_brl <= 0.0 for s in r_scenarios):
        st.warning("Painel causal indisponível para simular realocação.")
        return

    rec_lp = next((s for s in r_scenarios if s.recommended), r_scenarios[0])
    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">'
        f"Mantendo 100% do orçamento federal "
        f"({html.escape(format_brl(rec_lp.result.total_budget_brl, compact=True))}), "
        f"realocar até 20% para cidades de menor nota na educação e planos claros movimenta "
        f"{html.escape(format_brl(rec_lp.result.reallocated_budget_brl, compact=True))} "
        f"com ganho estimado de +{rec_lp.result.expected_net_gain:.1f} pontos — sem gastar R$ 1 "
        'extra.</div><div class="re-headline-sub">'
        "Simulações que mantêm exatamente o mesmo orçamento total, levando mais verba "
        "para municípios com maior carência escolar e projetos bem detalhados.</div></div>",
        unsafe_allow_html=True,
    )

    lp_cards: list[str] = []
    for s in r_scenarios:
        accent = "#3DD68C" if s.recommended else "#60A5FA"
        badge = " · RECOMENDADO" if s.recommended else ""
        lp_cards.append(
            f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
            f'<div class="re-finding-label">{html.escape(s.title + badge)}</div>'
            f'<div class="re-finding-value" style="color:{accent};">'
            f"+{s.result.expected_net_gain:.1f} pts</div>"
            f'<div class="re-finding-sub">'
            f"{html.escape(format_brl(s.result.reallocated_budget_brl, compact=True))} "
            f"movidos · {format_int(s.result.gainers_count)} cidades ganham</div></div>"
        )
    st.markdown(
        f'<div class="re-findings-grid-3">{"".join(lp_cards)}</div>',
        unsafe_allow_html=True,
    )

    lp_titles = [s.title for s in r_scenarios]
    picked_lp = st.pills(
        "Escolha a proposta de redistribuição para detalhar",
        options=lp_titles,
        default=rec_lp.title,
        key="realloc_preset_pills",
    )
    chosen_lp = next((s for s in r_scenarios if s.title == picked_lp), rec_lp)
    res_lp = chosen_lp.result

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card(
            "Orçamento 100% mantido",
            format_brl(res_lp.total_budget_brl, compact=True),
            "Zero real extra no orçamento",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Volume redirecionado",
            format_brl(res_lp.reallocated_budget_brl, compact=True),
            chosen_lp.constraints_summary,
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Cidades que ganham / cedem",
            f"+{format_int(res_lp.gainers_count)} / −{format_int(res_lp.losers_count)}",
            "municípios com variação > R$ 1",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "Ganho social estimado",
            f"+{res_lp.expected_net_gain:.1f} pts",
            "Menor IDEB + planos claros, sem R$ 1 extra",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1.0, 1.35], gap="large")
    with c_left:
        if res_lp.regional_deltas_brl:
            reg_rows_lp = [
                {
                    "Região": k,
                    "Saldo (R$ mi)": v / 1e6,
                    "Direção": "Ganho" if v >= 0 else "Redução",
                    "SaldoFmt": ("+" if v >= 0 else "") + format_brl(v, compact=True),
                    "TextoBarra": (
                        f"+{_fmt_ptbr_num(v / 1e6, decimals=1)} mi"
                        if v >= 0
                        else f"−{_fmt_ptbr_num(abs(v) / 1e6, decimals=1)} mi"
                    ),
                }
                for k, v in res_lp.regional_deltas_brl.items()
            ]
            reg_df = pl.DataFrame(reg_rows_lp).sort("Saldo (R$ mi)").to_pandas()
            fig_reg_lp = px.bar(
                reg_df,
                x="Saldo (R$ mi)",
                y="Região",
                orientation="h",
                color="Direção",
                custom_data=["Região", "SaldoFmt"],
                color_discrete_map={"Ganho": "#3DD68C", "Redução": "#E05A47"},
                text="TextoBarra",
                labels={"Saldo (R$ mi)": "Saldo líquido simulado (R$ mi)", "Região": ""},
            )
            fig_reg_lp.update_traces(
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Saldo líquido simulado: %{customdata[1]}<extra></extra>"
                ),
            )
            fig_reg_lp.add_vline(x=0.0, line_dash="dash", line_color="rgba(250,250,249,0.35)")
            span = max(
                abs(float(reg_df["Saldo (R$ mi)"].min())),
                abs(float(reg_df["Saldo (R$ mi)"].max())),
                15.0,
            )
            min_x = min(float(reg_df["Saldo (R$ mi)"].min()) - 0.55 * span, -25.0)
            max_x = max(float(reg_df["Saldo (R$ mi)"].max()) + 0.55 * span, 25.0)
            apply_cockpit_plotly_layout(
                fig_reg_lp, height=380, title="Balanço líquido por região (R$ milhões)"
            )
            fig_reg_lp.update_layout(
                showlegend=False,
                xaxis={"range": [min_x, max_x]},
                margin={"t": 40, "b": 34, "l": 18, "r": 26},
            )
            st.plotly_chart(fig_reg_lp, width="stretch", config={"displayModeBar": False})

    with c_right:
        if res_lp.allocations:
            alloc_df = pl.DataFrame([a.model_dump() for a in res_lp.allocations]).to_pandas()
            alloc_df["label"] = alloc_df["municipality_name"] + " (" + alloc_df["uf"] + ")"
            alloc_df["sign_grp"] = alloc_df["delta_brl"].apply(
                lambda v: "Ganho" if float(v) >= 0 else "Redução"
            )
            alloc_df["base_fmt"] = alloc_df["baseline_brl"].apply(
                lambda v: format_brl(v, compact=True)
            )
            alloc_df["sim_fmt"] = alloc_df["simulated_brl"].apply(
                lambda v: format_brl(v, compact=True)
            )
            alloc_df["delta_fmt"] = alloc_df["delta_brl"].apply(
                lambda v: ("+" if float(v) >= 0 else "") + format_brl(v, compact=True)
            )
            alloc_df = alloc_df.sort_values("delta_brl")
            fig_cities = px.bar(
                alloc_df,
                x="delta_brl",
                y="label",
                orientation="h",
                color="sign_grp",
                custom_data=["label", "base_fmt", "sim_fmt", "delta_fmt"],
                color_discrete_map={"Ganho": "#3DD68C", "Redução": "#E05A47"},
                labels={"delta_brl": "Variação simulada (R$)", "label": ""},
            )
            fig_cities.update_traces(
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Atual: %{customdata[1]}<br>"
                    "Simulado: %{customdata[2]}<br>"
                    "Variação: %{customdata[3]}<extra></extra>"
                )
            )
            apply_cockpit_plotly_layout(
                fig_cities,
                height=380,
                title="Principais cidades que ganhariam (verde) vs. cederiam (coral)",
            )
            fig_cities.update_layout(showlegend=False, margin={"t": 40, "b": 34, "l": 12, "r": 12})
            st.plotly_chart(fig_cities, width="stretch", config={"displayModeBar": False})

    with st.expander("Simular minha própria regra de redistribuição (sliders)", expanded=False):
        render_simulator_tab(
            settings,
            selected_year=selected_year,
            selected_uf=selected_uf,
            forced_mode="Realocação Contrafactual",
            key_prefix="realloc_custom",
            show_headline=False,
        )
    st.markdown(
        '<div class="re-disclaimer">'
        "Simulação contrafactual condicional sob aproximação linear de retornos marginais; "
        "utilize como apoio prescritivo de alocação, não como garantia causal determinística."
        "</div>",
        unsafe_allow_html=True,
    )


def render_architecture_and_models_tab(settings: Settings, dq_report: DataQualityReport) -> None:
    """Render Tab 5 showcase explaining the Medallion data architecture and 6 analytical models."""
    arch: ArchitectureOverview = get_architecture_overview(settings)
    total_checks = len(dq_report.checks)
    cov_pct = float(arch.network_stats.get("coverage_pct") or 0.0)
    enr_cnpjs = int(arch.network_stats.get("enriched_cnpjs") or 0)

    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">'
        f"Como o Radar Emendas funciona por trás dos panos: {arch.total_sources_count} fontes "
        f"públicas, arquitetura Medallion em DuckDB e 6 motores analíticos.</div>"
        f'<div class="re-headline-sub">'
        f"Espaço técnico: mostra os 6 motores matemáticos, as fontes oficiais e os 31 testes "
        f"automáticos de auditoria por trás do painel (do arquivo bruto SHA-256 até modelos "
        f"estatísticos, NLP, grafos, econometria causal e otimização).</div></div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card(
            "Fontes oficiais",
            f"{arch.total_sources_count} órgãos",
            "Bases públicas integradas",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Camadas no DuckDB",
            f"{format_int(arch.total_duckdb_tables)} tabelas",
            f"{format_int(arch.total_raw_files)} arquivos SHA-256",
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Cobertura privada (RFB)",
            f"{cov_pct:.1f}%".replace(".", ","),
            f"{format_int(enr_cnpjs)} empresas no grafo",
            accent="#E05A47",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "Auditoria automática",
            f"{dq_report.passed_count}/{total_checks} OK",
            "controles aprovados",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">1. Arquitetura Medallion de ponta a ponta</div>'
        '<div class="re-section-sub">'
        "Cada camada isola responsabilidades para garantir reprodutibilidade e impedir vazamento "
        "de dados (com contagens reais do banco local).</div></div>",
        unsafe_allow_html=True,
    )

    stage_colors = {
        "sources": "#60A5FA",
        "raw": "#A78BFA",
        "staging": "#F59E0B",
        "marts": "#3DD68C",
        "features": "#E05A47",
    }
    flow_parts: list[str] = ['<div class="re-arch-flow">']
    for idx, stg in enumerate(arch.stages):
        color = stage_colors.get(stg.stage_key, "#60A5FA")
        if idx > 0:
            flow_parts.append('<div class="re-arch-arrow">→</div>')
        flow_parts.append(
            f'<div class="re-arch-step" style="border-top:2px solid {color};">'
            f'<div class="re-arch-step-num" style="color:{color};">'
            f"{html.escape(stg.highlight or f'{stg.tables_count} tabelas')}</div>"
            f'<div class="re-arch-step-title">{html.escape(stg.title)}</div>'
            f'<div class="re-arch-step-sub">{html.escape(stg.subtitle)}</div>'
            "</div>"
        )
    flow_parts.append("</div>")
    st.markdown("".join(flow_parts), unsafe_allow_html=True)

    if arch.flow_links:
        nodes = list(
            dict.fromkeys(
                [lnk.source for lnk in arch.flow_links] + [lnk.target for lnk in arch.flow_links]
            )
        )
        node_idx = {name: i for i, name in enumerate(nodes)}
        node_colors = [
            "#60A5FA"
            if not n.startswith("Motor ") and not n.startswith("Aba ")
            else ("#F59E0B" if n.startswith("Motor ") else "#3DD68C")
            for n in nodes
        ]
        fig_sankey = go.Figure(
            data=[
                go.Sankey(
                    arrangement="snap",
                    node={
                        "pad": 16,
                        "thickness": 16,
                        "line": {"color": "rgba(255,255,255,0.18)", "width": 0.8},
                        "label": nodes,
                        "color": node_colors,
                        "hovertemplate": (
                            "<b>%{label}</b><br>Conexões no pipeline: %{value}<extra></extra>"
                        ),
                    },
                    link={
                        "source": [node_idx[lnk.source] for lnk in arch.flow_links],
                        "target": [node_idx[lnk.target] for lnk in arch.flow_links],
                        "value": [lnk.value for lnk in arch.flow_links],
                        "color": "rgba(148, 163, 184, 0.22)",
                        "hovertemplate": (
                            "<b>%{source.label} → %{target.label}</b><br>"
                            "Peso no fluxo: %{value}<extra></extra>"
                        ),
                    },
                )
            ]
        )
        apply_cockpit_plotly_layout(
            fig_sankey,
            height=340,
            title="Fluxo de dados: das 8 fontes oficiais aos motores analíticos e abas do painel",
        )
        fig_sankey.update_layout(
            font={"color": "#FAFAF9", "size": 12},
            margin={"l": 12, "r": 12, "t": 40, "b": 12},
        )
        st.plotly_chart(fig_sankey, width="stretch", config={"displayModeBar": False})

    st.markdown('<hr class="re-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">2. Por trás dos panos: nossos 6 motores analíticos</div>'
        '<div class="re-section-sub">'
        "Escolha um motor para ver como ele funciona em linguagem simples e com gráficos reais "
        "da nossa base.</div></div>",
        unsafe_allow_html=True,
    )

    model_options = [
        "1. Cidades fora da curva",
        "2. Leitura de planos (NLP)",
        "3. Rede de empresas (Grafos)",
        "4. Impacto na cidade (Causal)",
        "5. Otimizadores (MILP & LP)",
        "6. Sanções, Cronologia & OSINT",
    ]
    picked_model = st.pills(
        "Modelo analítico",
        options=model_options,
        default=model_options[0],
        label_visibility="collapsed",
        key="arch_model_pills",
    )
    if not picked_model:
        picked_model = model_options[0]

    left_m, right_m = st.columns([1.05, 1.3], gap="large")

    if picked_model.startswith("1."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Detecção estratificada de anomalias + SHAP</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Cidades minúsculas naturalmente recebem valores por morador muito maiores do que "
                "capitais — comparar tudo junto criaria falsos alarmes.<br><br>"
                "<b>Como fazemos:</b><br>"
                "1. Separamos por <b>ano fiscal</b>, <b>fonte (Pix ou CGU)</b> e <b>faixa "
                "populacional do IBGE</b> (5 estratos).<br>"
                "2. Aplicamos <code>log1p</code> nos valores per capita e calculamos a mediana e o "
                "<b>Modified Z-Score (MAD)</b> robusto a extremos.<br>"
                "3. Combinamos com <b>Isolation Forest</b> multivariado (concentração em poucos "
                "parlamentares, quantidade de repasses e 0 votos no TSE).<br>"
                "4. Explicamos cada pontuação de 0 a 100 com <b>TreeSHAP</b>."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            ps = arch.peer_sample
            if ps.values_per_capita:
                fig_hist = px.histogram(
                    x=ps.values_per_capita,
                    nbins=32,
                    color_discrete_sequence=["#60A5FA"],
                    labels={"x": "Valor recebido por morador (R$/hab — cap p99)", "y": "Cidades"},
                )
                fig_hist.update_traces(
                    hovertemplate=(
                        "<b>Faixa per capita</b><br>"
                        "Valor: R$ %{x:.0f}/hab<br>"
                        "Municípios: %{y}<extra></extra>"
                    )
                )
                fig_hist.add_vline(
                    x=ps.median_per_capita,
                    line_dash="dash",
                    line_color="#3DD68C",
                    annotation_text=f"Mediana: {format_brl(ps.median_per_capita)}/hab",
                    annotation_position="top right",
                    annotation_font_color="#3DD68C",
                )
                if ps.outlier_threshold_per_capita is not None:
                    max_x = max(ps.values_per_capita)
                    if ps.outlier_threshold_per_capita <= max_x * 1.15:
                        fig_hist.add_vline(
                            x=ps.outlier_threshold_per_capita,
                            line_dash="dot",
                            line_color="#E05A47",
                            annotation_text="Limiar fora da curva (Z >= 3,5)",
                            annotation_position="bottom right",
                            annotation_font_color="#E05A47",
                        )
                apply_cockpit_plotly_layout(
                    fig_hist,
                    height=320,
                    title=(
                        f"Pix por morador — 10 a 50 mil hab. "
                        f"({ps.fiscal_year} · {ps.outlier_count}/{ps.total_count} outliers)"
                    ),
                )
                fig_hist.update_layout(
                    showlegend=False, margin={"t": 40, "b": 36, "l": 36, "r": 14}
                )
                st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Distribuição de exemplo indisponível nesta base.")

    elif picked_model.startswith("2."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Rubrica de clareza em PT-BR + HDBSCAN</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Avaliamos se o texto oficial do plano de trabalho diz concretamente o que será "
                "comprado ou construído, ou se usa fórmulas genéricas como "
                "<i>'apoio à gestão municipal'</i>.<br><br>"
                "<b>Os 4 critérios auditados (0 a 5 pontos):</b><br>"
                "• <b>Meta mensurável:</b> verbos de entrega + quantidades/unidades.<br>"
                "• <b>Localização:</b> bairro, escola, hospital, trecho ou estrada.<br>"
                "• <b>Escopo / custo unitário:</b> especificação técnica do item ou obra.<br>"
                "• <b>Prazo / etapa:</b> referência temporal de execução.<br><br>"
                "Antes de calcular médias, filtramos textos de protocolo vazio "
                "(<i>'Não informado'</i>) com <code>is_placeholder_text</code>."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            if arch.nlp_clarity_counts:
                nlp_df = pl.DataFrame(
                    [
                        {"Categoria": k, "Planos": v, "PlanosFmt": format_int(v)}
                        for k, v in arch.nlp_clarity_counts.items()
                    ]
                ).to_pandas()
                fig_nlp = px.bar(
                    nlp_df,
                    x="Planos",
                    y="Categoria",
                    orientation="h",
                    text="PlanosFmt",
                    custom_data=["Categoria", "PlanosFmt"],
                    color="Categoria",
                    color_discrete_map={
                        "Descrição detalhada (0–24)": "#3DD68C",
                        "Descrição razoável (25–49)": "#60A5FA",
                        "Pouco detalhada (50–74)": "#F59E0B",
                        "Muito genérica (75–100)": "#E05A47",
                    },
                )
                fig_nlp.update_traces(
                    textposition="outside",
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Planos avaliados: %{customdata[1]}<extra></extra>"
                    ),
                )
                apply_cockpit_plotly_layout(
                    fig_nlp,
                    height=320,
                    title="Qualidade dos planos de trabalho reais avaliados (sem placeholders)",
                )
                fig_nlp.update_layout(
                    showlegend=False,
                    xaxis={"range": [0, max(nlp_df["Planos"].max() * 1.22, 10)]},
                    margin={"t": 40, "b": 28, "l": 12, "r": 24},
                )
                st.plotly_chart(fig_nlp, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Métricas de NLP ainda não materializadas.")

    elif picked_model.startswith("3."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Grafo societário (igraph) + Higiene de CPF mascarado</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Construímos um grafo direcionado ligando <b>parlamentares</b>, "
                "<b>CNPJs privados</b>, <b>sócios (QSA)</b> e <b>doações/fornecedores de campanha "
                "no TSE 2022</b>.<br><br>"
                "<b>Cuidados obrigatórios do projeto:</b><br>"
                "• A Receita Federal mascara CPFs de sócios como <code>***123456**</code>. "
                "Nunca cruzamos só pelo nome (evita falsos positivos por homônimo): exigimos os "
                "6 dígitos centrais + nome normalizado e gravamos "
                "<code>match_confidence</code>.<br>"
                "• Na aderência de atividade (TF-IDF cosseno), avaliamos o objeto contra "
                "<b>todos os CNAEs</b> da empresa (primário + secundários), usando o máximo."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            edges_cnt = int(arch.network_stats.get("edges_count") or 0)
            camp_cnt = int(arch.network_stats.get("suppliers_with_campaign_links") or 0)
            comms_cnt = int(arch.network_stats.get("communities_count") or 0)
            cov_w = min(max(cov_pct, 0.0), 100.0)
            st.markdown(
                f'<div class="re-model-box">'
                f'<div class="re-hero-label" style="margin-bottom:0.45rem;">'
                f"Fluxo de resolução de entidades</div>"
                f'<div class="re-entity-flow">'
                f'<div class="re-entity-node" style="border-top:2px solid #F59E0B;">'
                f'<b style="font-size:0.84rem;">Parlamentar</b>'
                f'<div class="re-sub">Autor da emenda</div></div>'
                f'<div class="re-arch-arrow">→</div>'
                f'<div class="re-entity-node" style="border-top:2px solid #60A5FA;">'
                f'<b style="font-size:0.84rem;">CNPJ Privado</b>'
                f'<div class="re-sub">{format_int(enr_cnpjs)} empresas + CNAEs</div></div>'
                f'<div class="re-arch-arrow">→</div>'
                f'<div class="re-entity-node" style="border-top:2px solid #A78BFA;">'
                f'<b style="font-size:0.84rem;">Sócio QSA</b>'
                f'<div class="re-sub">***123456** (conf. 98%)</div></div>'
                f'<div class="re-arch-arrow">→</div>'
                f'<div class="re-entity-node" style="border-top:2px solid #E05A47;">'
                f'<b style="font-size:0.84rem;">TSE 2022</b>'
                f'<div class="re-sub">{format_int(camp_cnt)} empresas ligadas</div></div>'
                f"</div>"
                f'<div class="re-hero-label" style="margin-top:0.65rem;">'
                f"Cobertura atual do volume pago a empresas privadas</div>"
                f'<div class="re-coverage-track">'
                f'<div class="re-coverage-fill" style="width:{cov_w:.1f}%;"></div></div>'
                f'<div class="re-sub tn">'
                f"<b>{cov_pct:.1f}%</b> cobertos · {format_int(edges_cnt)} arestas · "
                f"{format_int(comms_cnt)} comunidades Louvain · centralidade via PageRank"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    elif picked_model.startswith("4."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Inferência Causal: Event-Study DiD, CATE & Eleições Acirradas (RDD)</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Correlação não prova impacto: cidades mais ricas ou mais vulneráveis já evoluem "
                "de forma diferente. Para medir efeito líquido das Emendas Pix:<br><br>"
                "• <b>Event-Study (TWFE DiD):</b> controla características fixas de cada cidade e "
                "choques nacionais de cada ano; testa <i>tendências paralelas</i> "
                "antes do repasse.<br>"
                "• <b>CATE Estratificado:</b> separa o efeito por porte, macrorregião e "
                "<b>faixa de IDHM (baseline 2010)</b>.<br>"
                "• <b>RDD (Eleições 2020):</b> compara prefeituras onde candidato aliado venceu ou "
                "perdeu por margem mínima (±10 p.p.)."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            years_demo = [-3, -2, -1, 0, 1, 2, 3]
            ctrl_y = [4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4]
            treat_y = [5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7]
            cf_y = [None, None, 5.3, 5.4, 5.5, 5.6, 5.7]
            fig_did = go.Figure()
            fig_did.add_vline(x=-0.5, line_dash="dot", line_color="#F59E0B")
            fig_did.add_trace(
                go.Scatter(
                    x=years_demo,
                    y=treat_y,
                    mode="lines+markers",
                    name="Grupo com muito Pix (observado)",
                    line={"color": "#E05A47", "width": 2.5},
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Ano relativo: t = %{x}<br>"
                        "Indicador: %{y:.1f}<extra></extra>"
                    ),
                )
            )
            fig_did.add_trace(
                go.Scatter(
                    x=years_demo,
                    y=ctrl_y,
                    mode="lines+markers",
                    name="Grupo controle parecido",
                    line={"color": "#60A5FA", "width": 2.5},
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Ano relativo: t = %{x}<br>"
                        "Indicador: %{y:.1f}<extra></extra>"
                    ),
                )
            )
            fig_did.add_trace(
                go.Scatter(
                    x=years_demo,
                    y=cf_y,
                    mode="lines",
                    name="Referência paralela esperada",
                    line={"color": "#3DD68C", "width": 2, "dash": "dash"},
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Ano relativo: t = %{x}<br>"
                        "Indicador: %{y:.1f}<extra></extra>"
                    ),
                )
            )
            apply_cockpit_plotly_layout(
                fig_did,
                height=320,
                title="Esquema visual: como o DiD verifica tendências paralelas antes de 2021",
            )
            fig_did.update_xaxes(title="Anos relativos ao repasse (t = 0)", dtick=1)
            fig_did.update_yaxes(title="Indicador ilustrativo")
            fig_did.update_layout(
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
                margin={"t": 54, "b": 38, "l": 44, "r": 14},
            )
            st.plotly_chart(fig_did, width="stretch", config={"displayModeBar": False})

    elif picked_model.startswith("5."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Otimizadores Prescritivos (SciPy HiGHS MILP & LP)</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Além de diagnosticar, o projeto responde a duas perguntas práticas de gestão "
                "pública usando programação matemática exata (<b>HiGHS</b>):<br><br>"
                "1. <b>Planejador de Auditoria (MILP):</b> com horas limitadas da equipe de "
                "controle, quais cidades escolher para maximizar cobertura de risco × volume?<br>"
                "2. <b>Simulador Contrafactual (LP):</b> mantendo o orçamento federal 100% fixo, "
                "quanto ganho estimado teríamos ao realocar verba de outliers para cidades com "
                "maior carência educacional e planos detalhados?"
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            sim_munis = int(arch.prescriptive_stats.get("simulated_municipalities") or 0)
            c_milp, c_lp = st.columns(2, gap="medium")
            with c_milp:
                st.markdown(
                    '<div class="re-model-box" style="border-top:2px solid #F59E0B;">'
                    '<div class="re-hero-label" style="color:#F59E0B;">MILP · Auditoria</div>'
                    '<b style="font-size:1.0rem;">Carteira de Fiscalização</b>'
                    '<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    "• <b>Decisão:</b> escolher cidade (0 ou 1)<br>"
                    "• <b>Objetivo:</b> max ∑ risco × log(1 + R$)<br>"
                    "• <b>Restrições:</b> teto de cidades, horas da equipe e cotas mínimas "
                    "por macrorregião</div></div>",
                    unsafe_allow_html=True,
                )
            with c_lp:
                st.markdown(
                    f'<div class="re-model-box" style="border-top:2px solid #3DD68C;">'
                    f'<div class="re-hero-label" style="color:#3DD68C;">LP · Contrafactual</div>'
                    f'<b style="font-size:1.0rem;">Redistribuição de Orçamento</b>'
                    f'<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    f"• <b>Decisão:</b> novo valor contínuo ({format_int(sim_munis)} cidades)<br>"
                    f"• <b>Objetivo:</b> max impacto condicional × clareza NLP<br>"
                    f"• <b>Restrições:</b> soma total idêntica (conservação 100%) + teto "
                    f"per capita + trava de atipicidade</div></div>",
                    unsafe_allow_html=True,
                )

    else:
        sanc_arch = SanctionsOverviewSummary.model_validate(
            _cached_sanctions_overview(str(settings.duckdb_path), str(settings.data_dir))
        )
        eff_arch = EfficiencyQuadrantSummary.model_validate(
            _cached_efficiency_summary(str(settings.duckdb_path), str(settings.data_dir))
        )
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Sanções Oficiais, Cronologia Real, 9 Alertas RFB & OSINT</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Cruza pagamentos federais pelo <b>mês real de saída do dinheiro</b> "
                "(<code>payment_year_month</code>, tratando Restos a Pagar) contra listas oficiais "
                "e sinais cadastrais da literatura:<br><br>"
                "• <b>Sanções & Cronologia:</b> espelhos OpenSanctions BR (CGU CEIS, TCU "
                "Licitantes Inidôneos, MTE Lista Suja) com deduplicação financeira entre listas "
                "e limite inferior de permanência no CEIS "
                "(<code>first_seen</code>–<code>last_seen</code>).<br>"
                "• <b>9 Sinais RFB/QSA:</b> <code>INAPTA</code>/<code>SUSPENSA</code> (separada "
                "de <code>BAIXADA</code>), endereço/telefone por raízes CNPJ distintas, ME/EPP "
                "guarda-chuva (30+ CNAEs), parlamentar único, capital social &gt;= 50× e sócios "
                "QSA via CPF mascarado.<br>"
                "• <b>Ponto cego estrutural do Pix:</b> na base federal, Emendas Pix param no "
                "CNPJ da Prefeitura; CNPJs privados auditados refletem emendas c/ favorecido final."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            c_sanc, c_eff = st.columns(2, gap="medium")
            with c_sanc:
                st.markdown(
                    '<div class="re-model-box" style="border-top:2px solid #E05A47;">'
                    '<div class="re-hero-label" style="color:#E05A47;">Sanções & RFB</div>'
                    f'<b style="font-size:1.0rem;">{format_int(sanc_arch.sanctioned_cnpjs_count)} '
                    "CNPJs sancionados</b>"
                    '<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    f"• <b>{sanc_arch.paid_during_tcu_count} TCU</b> pagas na inidoneidade<br>"
                    f"• <b>{sanc_arch.paid_while_listed_ceis_count} CEIS</b> pagas já listadas<br>"
                    f"• <b>{sanc_arch.critical_rfb_status_count} RFB</b> Inapta/Suspensa "
                    f"({sanc_arch.rfb_paid_after_status_count} paga já inapta)<br>"
                    f"• <b>{sanc_arch.young_companies_count} jovens</b> "
                    "(&lt;= 2 anos no 1º repasse)"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
            with c_eff:
                st.markdown(
                    '<div class="re-model-box" style="border-top:2px solid #3DD68C;">'
                    '<div class="re-hero-label" style="color:#3DD68C;">Eficiência & OSINT</div>'
                    f'<b style="font-size:1.0rem;">{format_int(eff_arch.alta_conversao_count)} '
                    f"alta vs. {format_int(eff_arch.baixa_conversao_alerta_count)} alerta</b>"
                    '<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    f"• Matriz estratificada por <b>porte + IDHM 2010</b><br>"
                    f"• <b>{format_int(eff_arch.baixa_conversao_sanctioned_cities)}</b> cidades "
                    "em baixa conversão tiveram fornecedor sancionado<br>"
                    "• <b>Clipping OSINT</b> com lista restrita de veículos, órgãos de controle "
                    "e trava anti-homônimo</div></div>",
                    unsafe_allow_html=True,
                )

    st.markdown('<hr class="re-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">3. Quatro princípios de rigor metodológico</div></div>',
        unsafe_allow_html=True,
    )
    principles_html = "".join(
        f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
        f'<div class="re-finding-label">{html.escape(tag)}</div>'
        f'<div class="re-finding-value" style="font-size:1.02rem;color:#FAFAF9;">'
        f"{html.escape(title)}</div>"
        f'<div class="re-finding-sub">{html.escape(body)}</div></div>'
        for tag, title, body, accent in (
            (
                "Regra 1",
                "Sinal estatístico ≠ prova",
                "Desvios priorizam auditoria, não provam culpa.",
                "#E05A47",
            ),
            (
                "Regra 2",
                "Zero vazamento temporal",
                "Comparação estrita por ano fiscal e regime.",
                "#60A5FA",
            ),
            (
                "Regra 3",
                "Higiene de entidades",
                "CPF mascarado traz confiança; lê todos os CNAEs.",
                "#A78BFA",
            ),
            (
                "Regra 4",
                "Reconciliação total",
                "SHA-256 nos brutos e soma fechada até o mart.",
                "#3DD68C",
            ),
        )
    )
    st.markdown(f'<div class="re-findings-grid">{principles_html}</div>', unsafe_allow_html=True)


def render_quality_tab(settings: Settings, dq_report: DataQualityReport) -> None:
    """Render Tab 4: Citizen-readable data audit, Medallion inventory, and honest caveats."""
    status = get_project_status(settings)
    sup_cov = get_supplier_coverage_summary(settings)
    total_checks = len(dq_report.checks)
    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">'
        f"Auditoria automática dos dados: {dq_report.passed_count}/{total_checks} checagens "
        f"aprovadas — dos arquivos oficiais brutos (SHA-256) até os modelos finais.</div>"
        f'<div class="re-headline-sub">'
        f"Todo número exibido neste painel passa por validação financeira, verificação de chaves "
        f"do IBGE/TSE e testes de sanidade estatística antes de ir para a tela.</div></div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    overall_label = (
        "APROVADA"
        if dq_report.overall_status == CheckStatus.PASS
        else dq_report.overall_status.value
    )
    k1.markdown(
        render_kpi_card(
            "Situação geral",
            overall_label,
            f"{dq_report.passed_count} checagens aprovadas",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "OK / Alerta / Falha",
            f"{dq_report.passed_count} / {dq_report.warned_count} / {dq_report.failed_count}",
            "Controles automatizados",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Arquivos brutos / tratados",
            f"{status.raw_files_count} / {status.staging_files_count}",
            "Camadas raw e staging",
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "Tabelas analíticas",
            str(status.feature_files_count),
            f"DuckDB: {'ativo' if status.duckdb_exists else 'ausente'}",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )

    layers = ["Todas", *sorted({c.layer for c in dq_report.checks})]
    picked_layer = st.pills(
        "Etapa do pipeline",
        options=layers,
        default="Todas",
        format_func=lambda k: "Todas as etapas" if k == "Todas" else translate_quality_layer(k),
        key="dq_layer_pills",
    )
    filtered = [
        c
        for c in dq_report.checks
        if not picked_layer or picked_layer == "Todas" or c.layer == picked_layer
    ]
    rows = [
        {
            "Etapa": translate_quality_layer(c.layer),
            "Controle": c.name,
            "Status": c.status.value,
            "Valor medido": c.metric_value,
            "Regra esperada": c.threshold or "—",
            "Detalhes": c.details,
        }
        for c in filtered
    ]
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Etapa": st.column_config.TextColumn(width="medium"),
            "Controle": st.column_config.TextColumn(width="medium"),
            "Status": st.column_config.TextColumn(width="small"),
            "Valor medido": st.column_config.NumberColumn(width="small"),
            "Regra esperada": st.column_config.TextColumn(width="small"),
            "Detalhes": st.column_config.TextColumn(width="large"),
        },
    )

    with st.expander("Limitações conhecidas e transparência metodológica", expanded=True):
        st.markdown(
            "1. **Contratos municipais (PNCP):** municípios com até 20 mil habitantes têm prazo "
            "legal estendido até 2027 para publicar contratos no PNCP (Lei 14.133/2021, Art. 176); "
            "por isso a ingestão usa janela `/atualizacao` focada em entes obrigados.\n"
            "2. **CPFs mascarados na Receita Federal (QSA):** sócios aparecem como `***123456**`; "
            "para evitar acusações erradas por homônimos, só ligamos sócios a campanhas usando os "
            "6 dígitos centrais + nome normalizado e registrando `match_confidence`.\n"
            f"3. **Cobertura societária ({format_int(sup_cov.enriched_cnpjs_count)} CNPJs · "
            f"{sup_cov.coverage_pct:.1f}% do volume privado):** o grafo societário cobre os "
            "principais fornecedores privados enriquecidos via Receita Federal — mantendo as "
            "entidades públicas isoladas fora da amostra privada.\n"
            "4. **Horizonte curto para impacto causal:** as séries de IDEB e mortalidade "
            "infantil vão até 2023/2022; ausência de efeito estatístico no curto prazo é um achado "
            "empírico válido e não descarta efeitos em janelas futuras."
        )

    st.caption(f"Banco DuckDB local: `{status.duckdb_path}` · Schemas: {', '.join(status.schemas)}")
    if dq_report.overall_status == CheckStatus.FAIL:
        st.error("Há falhas críticas nos controles de qualidade; verifique a tabela acima.")
