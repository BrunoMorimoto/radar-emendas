"""Dashboard tab view module: municipalities.py."""

from __future__ import annotations

import html
import json
from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    HeadlineFindings,
    PixGrowthSummary,
    SpotlightCaseCard,
    get_headline_findings,
    get_municipality_dossier,
    get_top_atypical_municipalities,
    get_top_electoral_disconnect,
    get_top_parliamentarians,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.geo import (
    UF_CENTROIDS,
    UF_CODE_TO_SIGLA,
    UF_NAMES,
    UF_SIGLA_TO_CODE,
)
from radar_emendas.dashboard.plain_language import (
    build_findings_headline,
    classify_atypicality_label,
    classify_vagueness_label,
    format_peer_multiple,
    peer_ratio_from_log1p,
    translate_idhm_tier,
    translate_population_tier,
    translate_theme,
    translate_xai_feature,
    truncate_workplan_text,
)
from radar_emendas.dashboard.tabs.common import (
    _EFFICIENCY_QUADRANT_LABELS,
    _MAP_LAYERS,
    _cached_br_uf_geojson,
    _cached_muni_metrics,
    _cached_pix_growth,
    _cached_spotlight_cases,
    _cached_uf_metrics,
    _cached_uf_muni_geojson,
    _extract_selected_location,
    _fmt_ptbr_num,
    _render_osint_mentions_block,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
    render_findings_grid_html,
    render_growth_bars_html,
    render_kpi_card,
)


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
            for idx, auth in enumerate(dossier.top_authors[:6]):
                if auth.zero_vote_municipality:
                    vote_badge = '<span class="re-badge re-badge-risk">0 votos</span>'
                elif auth.author_matched_tse and auth.municipality_votes is not None:
                    vote_badge = (
                        f'<span class="re-badge re-badge-pass">'
                        f"{html.escape(format_int(auth.municipality_votes))} votos</span>"
                    )
                else:
                    vote_badge = (
                        '<span class="re-badge re-badge-warn">Coletiva / sem TSE</span>'
                    )
                a_info, a_btn = st.columns([3.4, 0.85], vertical_alignment="center")
                with a_info:
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;'
                        f'align-items:center;gap:0.4rem;font-size:0.82rem;padding:0.35rem 0;'
                        f'border-bottom:1px solid rgba(250,250,249,0.08);">'
                        f'<div><b>{html.escape(auth.author_name_norm)}</b> '
                        f'<span class="tn" style="color:#A6A39C;">({auth.fiscal_year} · '
                        f"{html.escape(format_brl(auth.amount_brl, compact=True))})</span></div>"
                        f"{vote_badge}</div>",
                        unsafe_allow_html=True,
                    )
                with a_btn:
                    if st.button(
                        "Abrir",
                        key=f"muni_auth_{idx}_{auth.fiscal_year}_{auth.author_name_norm[:12]}",
                        width="stretch",
                    ):
                        st.session_state["selected_ibge"] = None
                        st.session_state["selected_author"] = auth.author_name_norm
                        st.rerun()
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
    if selected_uf is None and selected_year is None:
        headline = (
            "Cruzamento oficial de Emendas Pix e CGU com planos de trabalho, "
            "TSE, Receita Federal, sanções e indicadores sociais."
        )
        subheadline = (
            "Cada cidade é comparada apenas com pares do mesmo porte populacional no mesmo ano "
            "— use a busca acima ou clique no mapa."
        )
    else:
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
        + render_findings_grid_html(resolved_findings),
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
            st.caption(
                "Recorte territorial: repasses aos municípios (Pix + CGU municipal). "
                "Para empresas privadas punidas e alertas societários, veja "
                "Quem recebe os contratos?."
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
                        f'<div class="re-spotlight-card" style="border-top:2px solid {sp.accent};">'
                        f'<div><div class="re-finding-label" style="color:{sp.accent};">'
                        f"{html.escape(sp.tag)}</div>"
                        f'<div style="font-size:0.84rem;font-weight:600;color:#FAFAF9;'
                        f'margin-top:0.18rem;line-height:1.25;">{html.escape(sp.title)}</div>'
                        f'<div class="re-finding-value" style="font-size:1.15rem;'
                        f'color:{sp.accent};">{html.escape(sp.metric_highlight)}</div></div>'
                        f'<div class="re-finding-sub" style="margin-top:0.35rem;line-height:1.35;">'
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
            options=["Fora da curva", "Emendas com 0 votos", "Parlamentares"],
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
        elif list_mode == "Parlamentares":
            top_parls = get_top_parliamentarians(
                settings,
                fiscal_year=selected_year,
                uf=selected_uf,
                limit=6,
            )
            if top_parls:
                for idx, parl in enumerate(top_parls):
                    meta_tag = (
                        f"{parl.party}/{parl.uf}"
                        if parl.party and parl.uf
                        else (parl.chamber or "Parlamentar")
                    )
                    zv_part = (
                        f" · {format_brl(parl.zero_vote_brl, compact=True)} c/ 0 votos"
                        if parl.zero_vote_brl > 0
                        else ""
                    )
                    badge_cls = "re-badge-risk" if parl.zero_vote_brl > 0 else "re-badge-pass"
                    c_info, c_btn = st.columns([3.0, 1.05], vertical_alignment="center")
                    with c_info:
                        st.markdown(
                            f'<div class="re-city-card">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;gap:0.4rem;flex-wrap:wrap;">'
                            f'<b style="font-size:0.86rem;color:#FAFAF9;">'
                            f"{html.escape(parl.display_name)}</b>"
                            f'<span class="re-badge {badge_cls}">'
                            f"{html.escape(meta_tag)}</span></div>"
                            '<div class="tn" style="font-size:0.78rem;color:#A6A39C;'
                            'margin-top:0.28rem;">'
                            f"{html.escape(format_brl(parl.total_brl, compact=True))} · "
                            f"{html.escape(format_int(parl.municipalities_count))} cidades"
                            f"{html.escape(zv_part)}</div></div>",
                            unsafe_allow_html=True,
                        )
                    with c_btn:
                        if st.button(
                            "Abrir",
                            key=f"open_parl_{idx}_{parl.author_name_norm[:18]}",
                            width="stretch",
                        ):
                            st.session_state["selected_ibge"] = None
                            st.session_state["selected_author"] = parl.author_name_norm
                            if parl.uf:
                                st.session_state["selected_uf"] = parl.uf
                            st.rerun()
            else:
                st.caption("Nenhum parlamentar individual encontrado neste recorte.")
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


