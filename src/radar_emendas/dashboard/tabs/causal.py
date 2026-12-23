"""Dashboard tab view module: causal.py."""

from __future__ import annotations

import html

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    EfficiencyQuadrantSummary,
    get_causal_cate_summary,
    get_causal_event_study,
    get_causal_rdd_results,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.plain_language import (
    build_causal_headline,
    summarize_causal_outcome,
)
from radar_emendas.dashboard.tabs.common import (
    _EFFICIENCY_QUADRANT_LABELS,
    _OUTCOME_LABELS,
    _STRATUM_LABELS,
    _TIER_LABELS,
    _cached_efficiency_summary,
    _fmt_ptbr_num,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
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
            st.markdown(
                f'<div class="re-findings-grid-3">{"".join(card_html_parts)}</div>',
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


