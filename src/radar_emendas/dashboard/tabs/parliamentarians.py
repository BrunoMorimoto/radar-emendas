"""Parliamentarian dossier view closing the City <-> Supplier <-> Parliamentarian triangle."""

from __future__ import annotations

import html

import streamlit as st

from radar_emendas.analytics import get_parliamentarian_dossier
from radar_emendas.config import Settings
from radar_emendas.dashboard.plain_language import (
    classify_vagueness_label,
    format_cnpj,
    translate_registry_names,
)
from radar_emendas.dashboard.tabs.common import _EFFICIENCY_QUADRANT_LABELS
from radar_emendas.dashboard.theme import format_brl, format_int, render_kpi_card


def render_parliamentarian_dossier_panel(settings: Settings, author_name_norm: str) -> None:
    """Render an interactive plain-language dossier for a federal parliamentarian or bancada."""
    dossier = get_parliamentarian_dossier(settings, author_name_norm)
    if st.button("← Voltar ao panorama", key="back_from_parliamentarian"):
        st.session_state["selected_author"] = None
        st.rerun()

    if dossier is None:
        st.warning(f"Parlamentar `{author_name_norm}` não encontrado na base.")
        return

    badges: list[str] = []
    if dossier.chamber:
        chamber_lbl = (
            "Câmara dos Deputados"
            if dossier.chamber.upper() == "CAMARA"
            else ("Senado Federal" if dossier.chamber.upper() == "SENADO" else dossier.chamber)
        )
        badges.append(f'<span class="re-badge re-badge-pass">{html.escape(chamber_lbl)}</span>')
    if dossier.party:
        party_uf = f"{dossier.party}/{dossier.uf}" if dossier.uf else dossier.party
        badges.append(f'<span class="re-badge re-badge-warn">{html.escape(party_uf)}</span>')
    elif dossier.uf:
        badges.append(f'<span class="re-badge re-badge-warn">{html.escape(dossier.uf)}</span>')
    if dossier.sanctioned_suppliers_count > 0:
        s_txt = (
            "1 empresa punida na ponta"
            if dossier.sanctioned_suppliers_count == 1
            else f"{dossier.sanctioned_suppliers_count} empresas punidas na ponta"
        )
        badges.append(f'<span class="re-badge re-badge-risk">{html.escape(s_txt)}</span>')

    badges_html = (
        f'<div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin:0.3rem 0 0.7rem 0;">'
        f"{''.join(badges)}</div>"
        if badges
        else ""
    )
    st.markdown(
        f'<div class="re-serif" style="font-size:1.75rem;">'
        f"{html.escape(dossier.display_name)}</div>"
        f'<div class="re-sub">Dossiê completo de emendas destinadas (2020–2025)</div>'
        f"{badges_html}",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card(
            "Total enviado",
            format_brl(dossier.total_sent_brl, compact=True),
            "soma registrada no período",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Cidades atendidas",
            format_int(dossier.municipalities_count),
            "municípios com repasses",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    zv_pct_str = f"{dossier.zero_vote_share_pct:.1f}%".replace(".", ",")
    k3.markdown(
        render_kpi_card(
            "Cidades com 0 votos",
            format_brl(dossier.zero_vote_brl, compact=True),
            f"{zv_pct_str} do total · {format_int(dossier.zero_vote_cities_count)} cidades",
            accent="#E05A47" if dossier.zero_vote_brl > 0 else "#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    vague_lbl, _ = classify_vagueness_label(dossier.mean_workplan_vagueness)
    k4.markdown(
        render_kpi_card(
            "Clareza média dos planos",
            vague_lbl.replace("Descrição ", "").capitalize(),
            (
                f"Índice {dossier.mean_workplan_vagueness:.0f}/100 nas cidades atendidas"
                if dossier.mean_workplan_vagueness is not None
                else "Sem planos avaliados"
            ),
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )

    if dossier.sanctioned_suppliers_count > 0:
        st.markdown(
            '<div class="re-city-card" style="border-left:3px solid #E05A47;'
            'margin:0.55rem 0 0.7rem 0;">'
            '<div style="font-size:0.75rem;font-weight:600;color:#E05A47;'
            'text-transform:uppercase;">Sobreposição com empresas punidas</div>'
            '<div class="re-sub" style="font-size:0.82rem;margin-top:0.2rem;">'
            f"Foram identificados <b>{format_int(dossier.sanctioned_suppliers_count)}</b> "
            "fornecedor(es) privado(s) punidos (CEIS/TCU/MTE) recebendo "
            f"<b>{html.escape(format_brl(dossier.sanctioned_payments_brl, compact=True))}</b> "
            "ligados a emendas deste autor. A contratação é feita pelo órgão executor — "
            "não indica responsabilidade automática do parlamentar.</div></div>",
            unsafe_allow_html=True,
        )

    c_cities, c_sups = st.columns([1.15, 1.05], gap="large")
    with c_cities:
        st.markdown("**Cidades que mais receberam emendas (clique para abrir)**")
        if dossier.top_cities:
            with st.container(height=420):
                for idx, city in enumerate(dossier.top_cities[:15]):
                    eff_info = _EFFICIENCY_QUADRANT_LABELS.get(city.efficiency_quadrant or "")
                    zv_badge = (
                        '<span class="re-badge re-badge-risk">0 votos</span>'
                        if city.zero_vote_municipality
                        else ""
                    )
                    eff_badge = (
                        f'<span class="re-badge {eff_info[1]}">{html.escape(eff_info[0])}</span>'
                        if eff_info and city.efficiency_quadrant in {
                            "alta_conversao",
                            "baixa_conversao_alerta",
                        }
                        else ""
                    )
                    votes_txt = (
                        f"{format_int(city.votes)} votos"
                        if city.votes is not None
                        else "votos não informados"
                    )
                    col_i, col_b = st.columns([3.2, 0.9], vertical_alignment="center")
                    with col_i:
                        st.markdown(
                            f'<div class="re-city-card">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;gap:0.3rem;flex-wrap:wrap;">'
                            f'<b style="font-size:0.86rem;">'
                            f"{html.escape(city.municipality_name)} ({html.escape(city.uf)})</b>"
                            f'<div style="display:flex;gap:0.25rem;">{zv_badge}{eff_badge}</div>'
                            f"</div>"
                            f'<div class="tn" style="font-size:0.75rem;color:#A6A39C;'
                            f'margin-top:0.2rem;">'
                            f"{html.escape(format_brl(city.total_brl, compact=True))} · "
                            f"{votes_txt}</div></div>",
                            unsafe_allow_html=True,
                        )
                    with col_b:
                        if st.button(
                            "Abrir",
                            key=f"parl_city_{idx}_{city.ibge_code}",
                            width="stretch",
                        ):
                            st.session_state["selected_author"] = None
                            st.session_state["selected_ibge"] = city.ibge_code
                            st.session_state["selected_uf"] = city.uf
                            st.rerun()
        else:
            st.caption("Sem repasses municipais detalhados para este autor.")

    with c_sups:
        shown_sups = dossier.sanctioned_payments_sample or dossier.top_suppliers
        sups_title = (
            "**Empresas punidas ligadas às emendas (clique para abrir)**"
            if dossier.sanctioned_payments_sample
            else "**Principais empresas privadas financiadas (clique para abrir)**"
        )
        st.markdown(sups_title)
        if shown_sups:
            with st.container(height=420):
                for idx, sup in enumerate(shown_sups[:12]):
                    badge = (
                        f'<span class="re-badge re-badge-risk">'
                        f"{html.escape(translate_registry_names(sup.sanction_registries))}"
                        "</span>"
                        if sup.has_official_sanction
                        else (
                            f'<span class="re-badge re-badge-warn">'
                            f"{sup.red_flags_count} alertas</span>"
                            if sup.red_flags_count >= 2
                            else ""
                        )
                    )
                    col_i, col_b = st.columns([3.2, 0.9], vertical_alignment="center")
                    with col_i:
                        st.markdown(
                            f'<div class="re-city-card">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;gap:0.3rem;flex-wrap:wrap;">'
                            f'<b style="font-size:0.84rem;">'
                            f"{html.escape(sup.razao_social or format_cnpj(sup.cnpj))}</b>"
                            f"{badge}</div>"
                            f'<div class="tn" style="font-size:0.75rem;color:#A6A39C;'
                            f'margin-top:0.2rem;">'
                            f"{html.escape(sup.uf or '—')} · "
                            f"{html.escape(format_brl(sup.total_brl, compact=True))} · "
                            f"{html.escape(format_cnpj(sup.cnpj))}</div></div>",
                            unsafe_allow_html=True,
                        )
                    with col_b:
                        if st.button(
                            "Abrir",
                            key=f"parl_sup_{idx}_{sup.cnpj}",
                            width="stretch",
                        ):
                            st.session_state["selected_author"] = None
                            st.session_state["active_tab"] = "Quem recebe os contratos?"
                            st.session_state["selected_cnpj"] = sup.cnpj
                            st.rerun()
        else:
            st.caption(
                "Sem empresas privadas identificadas nas emendas tradicionais deste autor "
                "(repasses podem ter ocorrido via Emenda Pix direto à conta da prefeitura)."
            )

    st.markdown(
        '<div class="re-disclaimer">'
        "Sinais de atipicidade estatística, centralidade em grafos ou dispersão de preços "
        "indicam desvios em relação a pares estratificados e servem exclusivamente para "
        "priorização investigativa — não constituem prova jurídica de irregularidade. "
        "A execução contratual e a escolha de fornecedores cabem ao órgão público recebedor."
        "</div>",
        unsafe_allow_html=True,
    )
