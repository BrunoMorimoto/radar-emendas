"""Dashboard tab view module: suppliers.py."""

from __future__ import annotations

import html

import plotly.express as px
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    SanctionsOverviewSummary,
    SupplierCoverageSummary,
    get_supplier_coverage_summary,
    get_supplier_dossier,
    list_top_network_suppliers,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.plain_language import (
    build_suppliers_headline,
    classify_cnae_alignment,
    format_cnpj,
    format_ym_ptbr,
    translate_campaign_role,
    translate_registry_names,
    translate_rfb_status,
    translate_sanction_timing,
)
from radar_emendas.dashboard.tabs.common import (
    _cached_sanctions_overview,
    _fmt_ptbr_num,
    _render_osint_mentions_block,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
    render_kpi_card,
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


