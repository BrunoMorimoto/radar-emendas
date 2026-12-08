"""Modular tab views for the 5-front Radar Emendas Streamlit cockpit."""

from __future__ import annotations

import html
import json
from typing import Any

import httpx
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    build_audit_plan_from_duckdb,
    get_causal_cate_summary,
    get_causal_event_study,
    get_causal_rdd_results,
    get_municipality_dossier,
    get_municipality_map_metrics,
    get_pix_growth_summary,
    get_project_status,
    get_supplier_dossier,
    get_top_atypical_municipalities,
    get_top_electoral_disconnect,
    get_uf_map_metrics,
    list_top_network_suppliers,
    run_counterfactual_simulation_from_duckdb,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.geo import (
    UF_CODE_TO_SIGLA,
    UF_NAMES,
    UF_SIGLA_TO_CODE,
    load_br_uf_geojson,
    load_uf_municipalities_geojson,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
    render_growth_bars_html,
    render_kpi_card,
)
from radar_emendas.prescriptive import (
    AuditOptimizationConstraints,
    ReallocationConstraints,
)
from radar_emendas.processing.quality import CheckStatus, DataQualityReport

_MAP_LAYERS: dict[str, tuple[str, str, str, list[str]]] = {
    "Atipicidade": (
        "mean_atypicality_score",
        "atypicality_score",
        "Score médio de atipicidade (0–100)",
        ["#1B1A17", "#6B3A2E", "#B84733", "#E05A47"],
    ),
    "R$ per capita": (
        "amount_per_capita",
        "amount_per_capita",
        "Repasse total por habitante (R$/hab)",
        ["#1B1A17", "#1E3A5F", "#2563EB", "#60A5FA"],
    ),
    "Vagueza NLP": (
        "mean_vagueness_index",
        "mean_vagueness_index",
        "Índice de vagueza dos planos (0–100)",
        ["#1B1A17", "#4D3C1A", "#B45309", "#F59E0B"],
    ),
    "IDEB 2023": (
        "mean_ideb_2023",
        "ideb_2023",
        "IDEB Anos Iniciais 2023",
        ["#6B2D26", "#4B3F2F", "#1E5242", "#3DD68C"],
    ),
    "Realocação": (
        "reallocation_delta_brl",
        "reallocation_delta_brl",
        "Delta simulado na realocação (R$)",
        ["#E05A47", "#22201D", "#2E7D5B", "#3DD68C"],
    ),
}

_OUTCOME_LABELS: dict[str, str] = {
    "ideb_anos_iniciais": "IDEB Anos Iniciais",
    "ideb_anos_finais": "IDEB Anos Finais",
    "infant_mortality_rate": "Mortalidade Infantil (DATASUS)",
    "ideb_anos_iniciais_2023": "IDEB Anos Iniciais (2023)",
    "ideb_anos_finais_2023": "IDEB Anos Finais (2023)",
    "infant_mortality_2022": "Mortalidade Infantil (2022)",
    "log_pix_post_per_capita": "log(1 + Pix per capita 2021–2023)",
}

_STRATUM_LABELS: dict[str, str] = {
    "population_tier": "Porte Populacional",
    "region": "Região",
}

_TIER_LABELS: dict[str, str] = {
    "micro_up_to_10k": "Até 10 mil hab.",
    "small_10k_to_50k": "10 mil – 50 mil hab.",
    "medium_50k_to_100k": "50 mil – 100 mil hab.",
    "large_100k_to_500k": "100 mil – 500 mil hab.",
    "metropolis_over_500k": "Acima de 500 mil hab.",
}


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
    dossier = get_municipality_dossier(settings, ibge_code)
    if dossier is None:
        st.warning(f"Município `{ibge_code}` não encontrado na base.")
        if st.button("Voltar ao ranking", key="back_missing_muni"):
            st.session_state["selected_ibge"] = None
            st.rerun()
        return

    c_title, c_back = st.columns([2.4, 1.5])
    with c_title:
        st.markdown(
            f'<div class="re-serif" style="font-size:1.45rem;">'
            f"{html.escape(dossier.municipality_name)}</div>"
            f'<div class="re-sub">{html.escape(dossier.uf)} · {html.escape(dossier.region)} · '
            f"IBGE {html.escape(dossier.ibge_code)} · "
            f"Pop. {html.escape(format_int(dossier.population_reference))}</div>",
            unsafe_allow_html=True,
        )
    with c_back:
        if st.button("← Voltar", key="back_to_ranking", use_container_width=True):
            st.session_state["selected_ibge"] = None
            st.rerun()

    max_atyp = max((c.atypicality_score for c in dossier.cohorts), default=0.0)
    total_vol = sum(c.amount_brl for c in dossier.cohorts)
    ideb_pts = [o for o in dossier.outcomes if o.ideb_anos_iniciais is not None]
    latest_ideb = f"{ideb_pts[-1].ideb_anos_iniciais:.1f}" if ideb_pts else "—"
    vagues = [c.mean_vagueness_index for c in dossier.cohorts if c.mean_vagueness_index is not None]
    mean_vague = f"{sum(vagues) / len(vagues):.1f}" if vagues else "—"

    k1, k2 = st.columns(2)
    k1.markdown(
        render_kpi_card("Maior Atipicidade", f"{max_atyp:.1f}", "Score 0–100", accent="#E05A47"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Volume Total",
            format_brl(total_vol, compact=True),
            f"{len(dossier.cohorts)} coorte(s)",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k3, k4 = st.columns(2)
    k3.markdown(
        render_kpi_card("IDEB Recente", latest_ideb, "Anos Iniciais", accent="#3DD68C"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card("Vagueza NLP", mean_vague, "0 = preciso, 100 = vago", accent="#F59E0B"),
        unsafe_allow_html=True,
    )

    if dossier.reallocation is not None:
        r = dossier.reallocation
        delta_sign = "+" if r.delta_brl >= 0 else ""
        st.markdown(
            f'<div class="re-card-subtle"><div class="re-hero-label">Simulador Contrafactual</div>'
            f'<div class="tn" style="font-size:0.86rem;margin-top:0.2rem;">'
            f"Base Pix 2023: <b>{html.escape(format_brl(r.baseline_brl, compact=True))}</b> → "
            f"Simulado: <b>{html.escape(format_brl(r.simulated_brl, compact=True))}</b> "
            f"({delta_sign}{html.escape(format_brl(r.delta_brl, compact=True))})"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    if dossier.cohorts:
        st.markdown("**Coortes & Fatores XAI (SHAP)**")
        top_cohort = max(dossier.cohorts, key=lambda c: c.atypicality_score)
        if top_cohort.top_contributing_features:
            try:
                drivers = json.loads(top_cohort.top_contributing_features)
            except json.JSONDecodeError:
                drivers = []
            if isinstance(drivers, list) and drivers:
                for item in drivers[:4]:
                    if isinstance(item, dict):
                        feat = html.escape(str(item.get("feature", "")))
                        contrib = float(item.get("contribution", 0.0))
                        st.markdown(
                            f'<div style="display:flex;justify-content:space-between;'
                            f'font-size:0.78rem;padding:0.15rem 0;border-bottom:'
                            f'1px solid rgba(250,250,249,0.06);">'
                            f"<span>{feat}</span>"
                            f'<span class="tn" style="color:#E05A47;">{contrib:+.3f}</span></div>',
                            unsafe_allow_html=True,
                        )
        cohort_rows = [
            {
                "Ano": c.fiscal_year,
                "Fonte": "Pix" if c.source_system == "transferegov_pix" else "CGU",
                "Valor": format_brl(c.amount_brl, compact=True),
                "Atip.": round(c.atypicality_score, 1),
                "Vag.": round(c.mean_vagueness_index, 1) if c.mean_vagueness_index else None,
            }
            for c in dossier.cohorts[:8]
        ]
        st.dataframe(cohort_rows, use_container_width=True, hide_index=True)

    if dossier.outcomes:
        out_df = pl.DataFrame([o.model_dump() for o in dossier.outcomes]).to_pandas()
        if out_df["ideb_anos_iniciais"].notna().any():
            fig = px.line(
                out_df,
                x="year",
                y=["ideb_anos_iniciais", "ideb_anos_finais"],
                markers=True,
                color_discrete_sequence=["#3DD68C", "#60A5FA"],
            )
            apply_cockpit_plotly_layout(fig, height=190, title="Série IDEB (INEP)")
            fig.update_layout(showlegend=True, yaxis_title=None, xaxis_title=None)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f'<div class="re-disclaimer">{html.escape(dossier.methodological_disclaimer)}</div>',
        unsafe_allow_html=True,
    )


def render_municipalities_tab(
    settings: Settings,
    *,
    available_years: list[int],
    selected_year: int | None,
    selected_uf: str | None,
    selected_ibge: str | None,
) -> None:
    """Render Tab 1: 3-column Apuração-inspired cockpit with UF→Municipality drill-down."""
    left_col, center_col, right_col = st.columns([1.05, 2.25, 1.35], gap="medium")

    with left_col, st.container(height=690):
        st.markdown(
            '<div class="re-serif" style="font-size:1.15rem;">O que mudou desde 2020</div>'
            '<div class="re-sub">Expansão das Emendas Pix por macrorregião e UF</div>',
            unsafe_allow_html=True,
        )
        growth_raw = _cached_pix_growth(str(settings.duckdb_path), str(settings.data_dir))
        growth = PixGrowthSummaryModel_validate(growth_raw)

        if growth["yearly_series"]:
            y_df = pl.DataFrame(growth["yearly_series"]).to_pandas()
            y_df["brl_bi"] = y_df["total_brl"] / 1e9
            fig_sp = px.area(
                y_df,
                x="fiscal_year",
                y="brl_bi",
                markers=True,
                color_discrete_sequence=["#E05A47"],
                labels={"fiscal_year": "", "brl_bi": "R$ bi"},
            )
            apply_cockpit_plotly_layout(fig_sp, height=175, title="Trajetória Pix (R$ bi)")
            fig_sp.update_layout(showlegend=False, xaxis={"dtick": 1})
            st.plotly_chart(fig_sp, use_container_width=True)

        if growth["regional_deltas"]:
            st.markdown(
                f'<div class="re-hero-label" style="margin-top:0.3rem;">'
                f'Variação {growth["base_year"]} → {growth["target_year"]} por Região</div>',
                unsafe_allow_html=True,
            )
            reg_cards = ['<div class="re-card-subtle">']
            for r in growth["regional_deltas"]:
                sign = "+" if r["delta_brl"] >= 0 else "−"
                reg_cards.append(
                    f'<div style="display:flex;justify-content:space-between;font-size:0.78rem;'
                    f'padding:0.15rem 0;">'
                    f'<span style="color:#D6D4CF;">{html.escape(r["region"])}</span>'
                    f'<span class="tn" style="color:#E05A47;font-weight:600;">'
                    f'{sign}{html.escape(format_brl(abs(r["delta_brl"]), compact=True))}</span>'
                    f"</div>"
                )
            reg_cards.append("</div>")
            st.markdown("".join(reg_cards), unsafe_allow_html=True)

        st.markdown(
            '<div class="re-hero-label" style="margin-top:0.35rem;">'
            "Onde o Pix mais cresceu (UFs)</div>",
            unsafe_allow_html=True,
        )
        from radar_emendas.analytics import PixUFGrowthRow

        uf_growth_objs = [PixUFGrowthRow.model_validate(item) for item in growth["uf_growth"]]
        st.markdown(render_growth_bars_html(uf_growth_objs, max_rows=10), unsafe_allow_html=True)

    with center_col:
        ctrl1, ctrl2 = st.columns([1.2, 1.5])
        with ctrl1:
            if selected_uf:
                if st.button("← Brasil (27 UFs)", key="reset_to_br", use_container_width=True):
                    st.session_state["selected_uf"] = None
                    st.session_state["selected_ibge"] = None
                    st.rerun()
            else:
                st.markdown(
                    '<div class="re-card-subtle" style="padding:0.42rem 0.7rem;">'
                    '<span style="font-size:0.8rem;color:#3DD68C;font-weight:600;">'
                    "Visão Nacional · Brasil</span></div>",
                    unsafe_allow_html=True,
                )
        with ctrl2:
            uf_options = ["Brasil (Todas)", *sorted(UF_SIGLA_TO_CODE.keys())]
            uf_idx = uf_options.index(selected_uf) if selected_uf in uf_options else 0
            picked_uf = st.selectbox(
                "Estado",
                options=uf_options,
                index=uf_idx,
                label_visibility="collapsed",
                key="uf_dropdown_select",
            )
            new_uf = None if picked_uf == "Brasil (Todas)" else picked_uf
            if new_uf != selected_uf:
                st.session_state["selected_uf"] = new_uf
                st.session_state["selected_ibge"] = None
                st.rerun()

        layer_name = st.pills(
            "Camada do mapa",
            options=list(_MAP_LAYERS.keys()),
            default="Atipicidade",
            label_visibility="collapsed",
            key="map_layer_pills",
        )
        if not layer_name:
            layer_name = "Atipicidade"

        uf_col_key, muni_col_key, metric_label, color_scale = _MAP_LAYERS[layer_name]

        if selected_uf is None:
            uf_rows = _cached_uf_metrics(
                str(settings.duckdb_path),
                str(settings.data_dir),
                selected_year,
            )
            geojson = _cached_br_uf_geojson(str(settings.raw_dir), str(settings.data_dir))
            st.markdown(
                f'<div class="re-serif" style="font-size:1.08rem;margin:0.15rem 0 0.2rem 0;">'
                f"Brasil — {html.escape(metric_label)} "
                f'<span class="re-sub">(clique em um estado para detalhar)</span></div>',
                unsafe_allow_html=True,
            )
            if uf_rows and geojson:
                pdf = pl.DataFrame(uf_rows).to_pandas()
                pdf["uf_code"] = pdf["uf"].map(UF_SIGLA_TO_CODE)
                pdf["uf_name"] = pdf["uf"].map(UF_NAMES).fillna(pdf["uf"])
                pdf = pdf.dropna(subset=["uf_code"])
                fig = px.choropleth(
                    pdf,
                    geojson=geojson,
                    locations="uf_code",
                    featureidkey="properties.codarea",
                    color=uf_col_key,
                    hover_name="uf_name",
                    hover_data={
                        "uf_code": False,
                        "uf": True,
                        "total_amount_brl": ":,.0f",
                        "outliers_count": True,
                        "mean_atypicality_score": ":.1f",
                    },
                    color_continuous_scale=color_scale,
                    labels={uf_col_key: metric_label, "uf": "UF"},
                )
                fig.update_geos(
                    fitbounds="locations",
                    visible=False,
                    bgcolor="rgba(0,0,0,0)",
                )
                fig.update_traces(marker_line_color="rgba(250,250,249,0.28)", marker_line_width=0.7)
                apply_cockpit_plotly_layout(fig, height=480, title=None)
                event = st.plotly_chart(
                    fig,
                    key="br_uf_choropleth",
                    on_select="rerun",
                    selection_mode="points",
                    use_container_width=True,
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
                fig = px.bar(pdf, x="uf", y=uf_col_key, color="region")
                apply_cockpit_plotly_layout(fig, height=480, title=None)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("Sem métricas municipais carregadas no banco DuckDB.")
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
                f'<div class="re-serif" style="font-size:1.08rem;margin:0.15rem 0 0.2rem 0;">'
                f"{html.escape(uf_full)} ({html.escape(selected_uf)}) — "
                f"{html.escape(metric_label)} "
                f'<span class="re-sub">(clique em um município)</span></div>',
                unsafe_allow_html=True,
            )
            if muni_rows and geojson:
                pdf = pl.DataFrame(muni_rows).to_pandas()
                fig = px.choropleth(
                    pdf,
                    geojson=geojson,
                    locations="ibge_code",
                    featureidkey="properties.codarea",
                    color=muni_col_key,
                    hover_name="municipality_name",
                    hover_data={
                        "ibge_code": True,
                        "amount_brl": ":,.0f",
                        "amount_per_capita": ":,.1f",
                        "atypicality_score": ":.1f",
                        "risk_priority": True,
                    },
                    color_continuous_scale=color_scale,
                    labels={muni_col_key: metric_label, "ibge_code": "IBGE"},
                )
                fig.update_geos(
                    fitbounds="locations",
                    visible=False,
                    bgcolor="rgba(0,0,0,0)",
                )
                fig.update_traces(marker_line_color="rgba(250,250,249,0.22)", marker_line_width=0.5)
                apply_cockpit_plotly_layout(fig, height=480, title=None)
                event = st.plotly_chart(
                    fig,
                    key=f"muni_choropleth_{selected_uf}",
                    on_select="rerun",
                    selection_mode="points",
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                clicked_ibge = _extract_selected_location(event)
                if clicked_ibge and len(clicked_ibge) == 7 and clicked_ibge != selected_ibge:
                    st.session_state["selected_ibge"] = clicked_ibge
                    st.rerun()
            elif muni_rows:
                pdf = pl.DataFrame(muni_rows).to_pandas().head(20)
                fig = px.bar(pdf, x=muni_col_key, y="municipality_name", orientation="h")
                apply_cockpit_plotly_layout(fig, height=480, title=None)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        if available_years:
            slider_options = ["Todos (2020–2025)", *[str(y) for y in sorted(available_years)]]
            cur_val = str(selected_year) if selected_year in available_years else slider_options[0]
            picked_yr = st.select_slider(
                "Janela fiscal (replay histórico)",
                options=slider_options,
                value=cur_val,
                key="fiscal_year_scrubber",
            )
            parsed_yr = None if picked_yr.startswith("Todos") else int(picked_yr)
            if parsed_yr != selected_year:
                st.session_state["selected_year"] = parsed_yr
                st.rerun()

    with right_col, st.container(height=690):
        if selected_ibge:
            _render_municipality_dossier_panel(settings, selected_ibge)
        else:
            title_scope = selected_uf or "Brasil"
            st.markdown(
                f'<div class="re-serif" style="font-size:1.2rem;">'
                f"Atipicidade & Desconexão · {html.escape(title_scope)}</div>"
                '<div class="re-sub">Selecione um município para abrir o dossiê completo</div>',
                unsafe_allow_html=True,
            )
            top_df = get_top_atypical_municipalities(
                settings,
                fiscal_year=selected_year,
                uf=selected_uf,
                limit=8,
            )
            if not top_df.is_empty():
                for idx, row in enumerate(top_df.iter_rows(named=True)):
                    badge_cls = (
                        "re-badge-risk" if row["is_statistical_outlier"] else "re-badge-warn"
                    )
                    c_info, c_btn = st.columns([2.7, 1.3])
                    with c_info:
                        st.markdown(
                            f'<div class="re-card-subtle">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'align-items:center;">'
                            f'<b style="font-size:0.84rem;">'
                            f'{html.escape(str(row["municipality_name"]))} ({row["uf"]})</b>'
                            f'<span class="re-badge {badge_cls}">'
                            f'{row["atypicality_score"]:.1f}</span></div>'
                            f'<div class="tn" style="font-size:0.74rem;color:#A6A39C;">'
                            f'{row["fiscal_year"]} · '
                            f'{html.escape(format_brl(row["amount_brl"], compact=True))} · '
                            f'Z={row["modified_z_score"]:.2f}</div></div>',
                            unsafe_allow_html=True,
                        )
                    with c_btn:
                        if st.button(
                            "Dossiê",
                            key=f"open_muni_{idx}_{row['ibge_code']}_{row['fiscal_year']}",
                            use_container_width=True,
                        ):
                            st.session_state["selected_ibge"] = str(row["ibge_code"])
                            st.session_state["selected_uf"] = str(row["uf"])
                            st.rerun()
            else:
                st.info("Sem coortes pontuadas para os filtros selecionados.")

            st.markdown(
                '<div class="re-hero-label" style="margin-top:0.5rem;">'
                "Emendas sem Voto (Top 5 com TSE resolvido)</div>",
                unsafe_allow_html=True,
            )
            disc_df = get_top_electoral_disconnect(
                settings,
                fiscal_year=selected_year,
                uf=selected_uf,
                zero_vote_only=True,
                limit=5,
            )
            if not disc_df.is_empty():
                for r in disc_df.iter_rows(named=True):
                    st.markdown(
                        f'<div style="font-size:0.76rem;padding:0.25rem 0;'
                        f'border-bottom:1px solid rgba(250,250,249,0.06);">'
                        f'<b>{html.escape(str(r["author_name_norm"]))}</b> → '
                        f'{html.escape(str(r["municipality_name"]))} ({r["uf"]})<br>'
                        f'<span class="tn" style="color:#A6A39C;">'
                        f'{r["fiscal_year"]} · '
                        f'{html.escape(format_brl(r["amount_brl"], compact=True))} · '
                        f"0 votos registrados</span></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Nenhum repasse com voto zero encontrado neste recorte.")


def PixGrowthSummaryModel_validate(raw: dict[str, Any]) -> dict[str, Any]:
    return raw


def render_suppliers_tab(settings: Settings, *, selected_cnpj: str | None) -> None:
    """Render Tab 2: Wave 3 corporate graph, PageRank ranking, and supplier dossier."""
    all_suppliers = list_top_network_suppliers(settings, limit=150)
    if not all_suppliers:
        st.warning(
        "Base da Onda 3 ainda não materializada. Execute `ingest --source wave3` e `build-wave3`."
    )
        return

    communities = sorted({s.community_id for s in all_suppliers if s.community_id is not None})
    comm_options = ["Todas", *[f"Comunidade {c}" for c in communities]]
    picked_comm = st.pills(
        "Comunidade Louvain",
        options=comm_options,
        default="Todas",
        key="supplier_comm_pills",
    )
    comm_id = (
        int(picked_comm.replace("Comunidade ", ""))
        if picked_comm and picked_comm.startswith("Comunidade ")
        else None
    )
    filtered = [s for s in all_suppliers if comm_id is None or s.community_id == comm_id]

    left_col, right_col = st.columns([1.45, 1.15], gap="medium")
    with left_col:
        pdf = pl.DataFrame([s.model_dump() for s in filtered]).to_pandas()
        fig = px.scatter(
            pdf,
            x="total_received_brl",
            y="pagerank",
            color=pdf["community_id"].astype(str),
            size="distinct_parliamentarians",
            custom_data=["cnpj"],
            hover_name="razao_social",
            hover_data={
                "cnpj": True,
                "uf": True,
                "max_cnae_similarity": ":.3f",
                "direct_campaign_matches": True,
                "qsa_campaign_matches": True,
            },
            log_x=True,
            labels={
                "total_received_brl": "Total Recebido de Emendas (R$, esc. log)",
                "pagerank": "Centralidade PageRank (igraph)",
                "color": "Comunidade",
            },
        )
        apply_cockpit_plotly_layout(
            fig,
            height=360,
            title="Centralidade PageRank vs. Materialidade Recebida (150 Fornecedores RFB)",
        )
        event = st.plotly_chart(
            fig,
            key="supplier_scatter",
            on_select="rerun",
            selection_mode="points",
            use_container_width=True,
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

        st.markdown("**Top Fornecedores da Rede (clique para abrir Dossiê)**")
        with st.container(height=275):
            for idx, sup in enumerate(filtered[:25]):
                c1, c2 = st.columns([3.4, 1.0])
                with c1:
                    st.markdown(
                        f'<div class="re-card-subtle">'
                        f'<b>{html.escape(sup.razao_social or sup.cnpj)}</b> '
                        f'<span class="re-badge re-badge-pass">PR {sup.pagerank:.4f}</span><br>'
                        f'<span class="tn" style="font-size:0.75rem;color:#A6A39C;">'
                        f"CNPJ {sup.cnpj} ({sup.uf or '—'}) · "
                        f"{html.escape(format_brl(sup.total_received_brl, compact=True))} · "
                        f"CNAE sim {sup.max_cnae_similarity:.2f} · "
                        f"Matches TSE {sup.direct_campaign_matches + sup.qsa_campaign_matches}"
                        f"</span></div>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button(
                        "Inspecionar",
                        key=f"sup_btn_{idx}_{sup.cnpj}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_cnpj"] = sup.cnpj
                        st.rerun()

    with right_col, st.container(height=680):
        active_cnpj = selected_cnpj or filtered[0].cnpj
        dossier = get_supplier_dossier(settings, active_cnpj)
        if dossier is None:
            st.warning(f"Fornecedor `{active_cnpj}` não encontrado.")
            return

        st.markdown(
            f'<div class="re-serif" style="font-size:1.35rem;">'
            f"{html.escape(dossier.razao_social or dossier.cnpj)}</div>"
            f'<div class="re-sub">CNPJ {html.escape(dossier.cnpj)} · '
            f"{html.escape(dossier.municipality_raw or '')}/{html.escape(dossier.uf or '')} · "
            f"Abertura: {html.escape(dossier.opening_date or '—')}</div>",
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.markdown(
            render_kpi_card(
                "Total Recebido",
                format_brl(dossier.total_received_brl, compact=True),
                f"Capital: {format_brl(dossier.share_capital_brl, compact=True)}",
                accent="#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            render_kpi_card(
                "PageRank / Comunidade",
                f"{dossier.pagerank or 0.0:.4f}",
                f"Comunidade {dossier.community_id} · Dist. doador: "
                f"{dossier.shortest_path_to_campaign_donor or '—'}",
                accent="#E05A47",
            ),
            unsafe_allow_html=True,
        )
        m3, m4 = st.columns(2)
        m3.markdown(
            render_kpi_card(
                "Aderência Multi-CNAE",
                f"{dossier.max_cnae_similarity or 0.0:.3f}",
                f"{len(dossier.cnaes)} CNAEs avaliados",
                accent="#3DD68C",
            ),
            unsafe_allow_html=True,
        )
        m4.markdown(
            render_kpi_card(
                "Vínculos Campanha 2022",
                str(len(dossier.campaign_matches)),
                f"Diretos: {dossier.direct_campaign_matches} · QSA: {dossier.qsa_campaign_matches}",
                accent="#F59E0B",
            ),
            unsafe_allow_html=True,
        )

        if dossier.campaign_matches:
            st.markdown("**Conexões Eleitorais Resolvidas (com `match_confidence`)**")
            match_rows = [
                {
                    "Candidato": m.candidate_name_norm,
                    "UF": m.candidate_uf,
                    "Papel": m.link_role,
                    "Valor TSE": format_brl(m.campaign_amount_brl, compact=True),
                    "Conf.": f"{m.match_confidence:.2f}",
                    "Método": m.match_method,
                }
                for m in dossier.campaign_matches[:12]
            ]
            st.dataframe(match_rows, use_container_width=True, hide_index=True)

        if dossier.cnaes:
            st.markdown(f"**CNAEs Oficiais (Primário + Secundários: {len(dossier.cnaes)})**")
            cnae_rows = [
                {
                    "Código": c.cnae_code,
                    "Tipo": "Primário" if c.is_primary else "Secundário",
                    "Descrição": c.cnae_description or "—",
                }
                for c in dossier.cnaes
            ]
            st.dataframe(cnae_rows, use_container_width=True, hide_index=True)

        st.markdown(
            f'<div class="re-disclaimer">{html.escape(dossier.methodological_disclaimer)}</div>',
            unsafe_allow_html=True,
        )


def render_causal_tab(settings: Settings) -> None:
    """Render Tab 3: Wave 4 Event-Study DiD, Stratified CATE, and Close-Elections RDD."""
    es_rows = get_causal_event_study(settings)
    cate_rows = get_causal_cate_summary(settings)
    rdd_rows = get_causal_rdd_results(settings)

    if not es_rows and not cate_rows and not rdd_rows:
        st.warning("Resultados causais da Onda 4 ainda não gerados. Execute `build-wave4`.")
        return

    st.markdown(
        '<div class="re-serif" style="font-size:1.35rem;">'
        "Laboratório Econométrico — Avaliação de Impacto</div>"
        '<div class="re-sub">Diferenças em Diferenças (TWFE + SE clusterizado por município), '
        "CATE estratificado e RDD em eleições municipais acirradas de 2020</div>",
        unsafe_allow_html=True,
    )

    if es_rows:
        treats = sorted({r.treatment_col for r in es_rows})
        treat_labels = {
            "high_pix_2021_exposure": "Exposição Pix 2021 (Defasado t+1 / t+2)",
            "high_pix_exposure": "Exposição Pix 2023 (Contemporâneo)",
        }
        sel_treat = st.segmented_control(
            "Desenho de tratamento",
            options=treats,
            default=treats[0],
            format_func=lambda k: treat_labels.get(k, k),
            key="causal_treat_seg",
        )
        if not sel_treat:
            sel_treat = treats[0]

        sub_es = [r for r in es_rows if r.treatment_col == sel_treat]
        outcomes = sorted({r.outcome_col for r in sub_es})
        sel_out = st.pills(
            "Desfecho avaliado",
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
                f"Tendências Paralelas: PASS (p={pre_p:.4f})"
                if pt_pass
                else f"Tendências Paralelas: ALERTA (p={pre_p:.4f})"
            )
            st.markdown(
                f'<div class="re-card" style="display:flex;justify-content:space-between;'
                f'align-items:center;flex-wrap:wrap;gap:0.5rem;">'
                f'<div><b>{_OUTCOME_LABELS.get(sel_out, sel_out)}</b> · '
                f'<span class="tn" style="color:#A6A39C;">{pts[0].n_units} municípios · '
                f"Período-base t={ref_t}</span></div>"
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

            fig_es = go.Figure()
            fig_es.add_hline(y=0.0, line_dash="dash", line_color="rgba(250,250,249,0.35)")
            fig_es.add_vline(x=-0.5, line_dash="dot", line_color="#F59E0B")
            fig_es.add_trace(
                go.Scatter(
                    x=sorted_x,
                    y=[y_map[x] for x in sorted_x],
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
                    name="Estimativa TWFE (IC 95%)",
                )
            )
            apply_cockpit_plotly_layout(
                fig_es,
                height=340,
                title=f"Event-Study DiD — {_OUTCOME_LABELS.get(sel_out, sel_out)}",
            )
            fig_es.update_xaxes(title="Tempo relativo ao início da exposição (anos)", dtick=1)
            fig_es.update_yaxes(title="Diferença estimada vs. pares")
            st.plotly_chart(fig_es, use_container_width=True)

    c_cate, c_rdd = st.columns(2, gap="medium")
    with c_cate:
        st.markdown("**Heterogeneidade por Porte & Região (CATE)**")
        if cate_rows:
            cate_df = pl.DataFrame([c.model_dump() for c in cate_rows]).to_pandas()
            cate_df["outcome_label"] = (
                cate_df["outcome_col"].map(_OUTCOME_LABELS).fillna(cate_df["outcome_col"])
            )
            cate_df["stratum_label"] = (
                cate_df["stratum_col"].map(_STRATUM_LABELS).fillna(cate_df["stratum_col"])
            )
            cate_df["value_label"] = (
                cate_df["stratum_value"].map(_TIER_LABELS).fillna(cate_df["stratum_value"])
            )
            fig_cate = px.scatter(
                cate_df,
                x="att_estimate",
                y="value_label",
                color="outcome_label",
                facet_row="stratum_label",
                error_x=cate_df["ci_upper"] - cate_df["att_estimate"],
                error_x_minus=cate_df["att_estimate"] - cate_df["ci_lower"],
                color_discrete_sequence=["#3DD68C", "#60A5FA"],
                labels={"att_estimate": "ATT (IC 95%)", "value_label": ""},
            )
            fig_cate.add_vline(x=0.0, line_dash="dash", line_color="rgba(250,250,249,0.3)")
            fig_cate.update_yaxes(matches=None)
            fig_cate.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
            apply_cockpit_plotly_layout(fig_cate, height=440)
            fig_cate.update_layout(
                margin={"t": 54, "b": 46, "l": 12, "r": 12},
                legend={
                    "orientation": "h",
                    "yanchor": "bottom",
                    "y": 1.04,
                    "x": 0.0,
                    "title_text": "",
                },
            )
            st.plotly_chart(fig_cate, use_container_width=True, config={"displayModeBar": False})

    with c_rdd:
        st.markdown("**Close-Elections RDD (Prefeitos 2020 · Banda ±10%)**")
        if rdd_rows:
            for r in rdd_rows:
                sig_txt = "Significativo (5%)" if r.p_value < 0.05 else "Efeito nulo estatístico"
                badge = "re-badge-pass" if r.p_value < 0.05 else "re-badge-warn"
                st.markdown(
                    f'<div class="re-card-subtle">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<b>{html.escape(_OUTCOME_LABELS.get(r.outcome_col, r.outcome_col))}</b>'
                    f'<span class="re-badge {badge}">p = {r.p_value:.3f} · {sig_txt}</span></div>'
                    f'<div class="tn" style="font-size:0.78rem;color:#A6A39C;margin-top:0.2rem;">'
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
) -> None:
    """Render Tab 4: Prescriptive MILP Audit Portfolio + Counterfactual Reallocation."""
    mode = st.segmented_control(
        "Motor Prescritivo",
        options=["Carteira de Auditoria (MILP)", "Realocação Contrafactual"],
        default="Carteira de Auditoria (MILP)",
        key="sim_mode_seg",
    )

    if mode == "Realocação Contrafactual":
        st.markdown(
            '<div class="re-serif" style="font-size:1.3rem;">'
            "Simulador Contrafactual de Realocação Orçamentária (HiGHS LP)</div>",
            unsafe_allow_html=True,
        )
        p1, p2, p3 = st.columns(3)
        frac = p1.slider("Fração máxima realocável (%)", 5, 40, 20, step=5) / 100.0
        max_pc = float(p2.slider("Teto per capita recebedor (R$/hab)", 500, 5000, 2500, step=250))
        max_atyp_rec = float(p3.slider("Trava de atipicidade para receber", 30, 95, 65, step=5))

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
                "Orçamento Base",
                format_brl(res.total_budget_brl, compact=True),
                accent="#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            render_kpi_card(
                "Volume Realocado",
                format_brl(res.reallocated_budget_brl, compact=True),
                accent="#E05A47",
            ),
            unsafe_allow_html=True,
        )
        k3.markdown(
            render_kpi_card(
                "Ganho Ponderado",
                f"+{res.expected_net_gain:.3f}",
                "Índice condicional",
                accent="#3DD68C",
            ),
            unsafe_allow_html=True,
        )
        solver_label = "Ótimo" if "Optimal" in res.solver_status else res.solver_status
        k4.markdown(
            render_kpi_card("Status Solver", solver_label, accent="#3DD68C"),
            unsafe_allow_html=True,
        )
        if res.allocations:
            alloc_df = pl.DataFrame([a.model_dump() for a in res.allocations]).to_pandas()
            alloc_df["label"] = alloc_df["municipality_name"] + " (" + alloc_df["uf"] + ")"
            alloc_df = alloc_df.sort_values("delta_brl")
            fig = px.bar(
                alloc_df,
                x="delta_brl",
                y="label",
                orientation="h",
                color=alloc_df["delta_brl"] >= 0,
                color_discrete_map={True: "#3DD68C", False: "#E05A47"},
                labels={"delta_brl": "Variação Simulada (R$)", "label": ""},
            )
            apply_cockpit_plotly_layout(
                fig, height=480, title="Maiores Variações (Receptores vs. Doadores)"
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            f'<div class="re-disclaimer">{html.escape(res.disclaimer)}</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        '<div class="re-serif" style="font-size:1.3rem;">'
        "Otimizador Prescritivo de Carteira de Auditoria (MILP)</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    max_items = c1.slider("Máximo de municípios", 3, 50, 12, key="milp_max_items")
    max_hours = float(
        c2.slider("Capacidade da equipe (horas)", 40, 800, 180, step=10, key="milp_hours")
    )
    min_atyp = float(c3.slider("Atipicidade mínima elegível", 0, 90, 25, step=5, key="milp_atyp"))

    reg_cols = st.columns(5)
    min_per_region: dict[str, int] = {}
    regions = ("Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul")
    for col, reg in zip(reg_cols, regions, strict=True):
        floor = col.number_input(
            f"Piso {reg}", min_value=0, max_value=10, value=0, step=1, key=f"floor_{reg}"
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
            render_kpi_card("Selecionados", str(len(plan.selected)), accent="#3DD68C"),
            unsafe_allow_html=True,
        )
        m2.markdown(
            render_kpi_card(
                "Materialidade Coberta",
                format_brl(plan.total_amount_brl, compact=True),
                accent="#60A5FA",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            render_kpi_card("Esforço Total", f"{plan.total_effort_hours:.1f} h", accent="#F59E0B"),
            unsafe_allow_html=True,
        )
        milp_label = "Ótimo" if "Optimal" in plan.solver_status else plan.solver_status
        m4.markdown(
            render_kpi_card("Status Solver", milp_label, accent="#3DD68C"),
            unsafe_allow_html=True,
        )
        if plan.selected:
            sel_rows = [
                {
                    "Coorte": s.label,
                    "Região": s.region,
                    "Atipicidade": round(s.atypicality_score, 1),
                    "Valor": format_brl(s.amount_brl, compact=True),
                    "Horas": s.audit_effort_hours,
                }
                for s in plan.selected
            ]
            st.dataframe(sel_rows, use_container_width=True, hide_index=True)
        else:
            st.info("Nenhum candidato elegível encontrado para os parâmetros escolhidos.")
    except ValueError as exc:
        st.error(f"Restrições inviáveis para o solver MILP: {exc}")


def render_quality_tab(settings: Settings, dq_report: DataQualityReport) -> None:
    """Render Tab 5: Medallion inventory and 26 automated data quality checks."""
    status = get_project_status(settings)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card(
            "Status Geral",
            dq_report.overall_status.value,
            f"{dq_report.passed_count} PASS",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Checks OK / Warn / Fail",
            f"{dq_report.passed_count} / {dq_report.warned_count} / {dq_report.failed_count}",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Arquivos Raw / Staging",
            f"{status.raw_files_count} / {status.staging_files_count}",
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "Feature Tables",
            str(status.feature_files_count),
            f"DuckDB: {'OK' if status.duckdb_exists else 'Ausente'}",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )

    layers = ["Todas", *sorted({c.layer for c in dq_report.checks})]
    picked_layer = st.pills(
        "Camada Medallion", options=layers, default="Todas", key="dq_layer_pills"
    )
    filtered = [
        c
        for c in dq_report.checks
        if not picked_layer or picked_layer == "Todas" or c.layer == picked_layer
    ]
    rows = [
        {
            "Check": c.check_id,
            "Camada": c.layer,
            "Controle": c.name,
            "Status": c.status.value,
            "Métrica": c.metric_value,
            "Limiar": c.threshold or "—",
            "Detalhes": c.details,
        }
        for c in filtered
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(f"Banco DuckDB local: `{status.duckdb_path}` · Schemas: {', '.join(status.schemas)}")
    if dq_report.overall_status == CheckStatus.FAIL:
        st.error("Há falhas críticas nos controles de qualidade; verifique a tabela acima.")
