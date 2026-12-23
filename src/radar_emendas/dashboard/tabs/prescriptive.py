"""Dashboard tab view module: prescriptive.py."""

from __future__ import annotations

import html

import plotly.express as px
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    AuditPresetScenario,
    ReallocationPresetScenario,
    build_audit_plan_from_duckdb,
    run_counterfactual_simulation_from_duckdb,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.tabs.common import (
    _cached_audit_scenarios,
    _cached_realloc_scenarios,
    _fmt_ptbr_num,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
    render_kpi_card,
)
from radar_emendas.prescriptive import (
    AuditOptimizationConstraints,
    ReallocationConstraints,
)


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


