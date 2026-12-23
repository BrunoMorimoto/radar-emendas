"""Streamlit analytical cockpit for radar-emendas (Apuração 2026 inspired)."""

from __future__ import annotations

import html

import streamlit as st

from radar_emendas.analytics import (
    get_headline_findings,
    get_latest_quality_report,
    get_snapshot_freshness_date,
    get_wave1_filter_options,
    search_entities,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.theme import COCKPIT_CSS
from radar_emendas.dashboard.views import (
    render_architecture_and_models_tab,
    render_causal_tab,
    render_municipalities_tab,
    render_parliamentarian_dossier_panel,
    render_prescriptive_tab,
    render_quality_tab,
    render_suppliers_tab,
)

st.set_page_config(
    page_title="Radar Emendas — Cockpit Analítico",
    layout="wide",
    initial_sidebar_state="collapsed",
)

AUTHOR_NAME = "Bruno Morimoto"
AUTHOR_GITHUB_URL = "https://github.com/BrunoMorimoto/radar-emendas"
AUTHOR_LINKEDIN_URL: str | None = "https://www.linkedin.com/in/bruno-morimoto-329844250"

TABS: list[str] = [
    "Para onde vai o dinheiro?",
    "Quem recebe os contratos?",
    "O dinheiro melhora a cidade?",
    "Onde auditar e realocar?",
    "Bastidores & Auditoria",
]


@st.cache_data(ttl=300, show_spinner=False)
def _cached_quality(db_path: str, data_dir: str) -> dict[str, object]:
    return get_latest_quality_report(Settings(data_dir=data_dir)).model_dump()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_findings(
    db_path: str,
    data_dir: str,
    fiscal_year: int | None,
    uf: str | None,
) -> dict[str, object]:
    return get_headline_findings(
        Settings(data_dir=data_dir),
        fiscal_year=fiscal_year,
        uf=uf,
    ).model_dump()


def _init_state_from_query_params() -> None:
    if st.session_state.get("_initialized_qp"):
        return
    qp = st.query_params
    tab_val = qp.get("tab")
    st.session_state["active_tab"] = tab_val if tab_val in TABS else TABS[0]
    st.session_state["selected_uf"] = qp.get("uf") or None
    st.session_state["selected_ibge"] = qp.get("ibge") or None
    st.session_state["selected_cnpj"] = qp.get("cnpj") or None
    st.session_state["selected_author"] = qp.get("author") or None
    year_qp = qp.get("year")
    st.session_state["selected_year"] = int(year_qp) if year_qp and year_qp.isdigit() else None
    st.session_state["_initialized_qp"] = True


def _sync_query_params() -> None:
    params: dict[str, str] = {"tab": str(st.session_state.get("active_tab") or TABS[0])}
    if st.session_state.get("selected_uf"):
        params["uf"] = str(st.session_state["selected_uf"])
    if st.session_state.get("selected_ibge"):
        params["ibge"] = str(st.session_state["selected_ibge"])
    if st.session_state.get("selected_cnpj"):
        params["cnpj"] = str(st.session_state["selected_cnpj"])
    if st.session_state.get("selected_author"):
        params["author"] = str(st.session_state["selected_author"])
    if st.session_state.get("selected_year") is not None:
        params["year"] = str(st.session_state["selected_year"])
    st.query_params.from_dict(params)


def main() -> None:
    """Render the Radar Emendas 5-tab Streamlit cockpit."""
    st.markdown(COCKPIT_CSS, unsafe_allow_html=True)
    _init_state_from_query_params()

    settings = Settings()
    options = get_wave1_filter_options(settings)

    h_brand, h_search = st.columns([2.4, 1.3], gap="medium")
    with h_brand:
        author_links = [
            f'<a href="{html.escape(AUTHOR_GITHUB_URL)}" target="_blank" '
            'style="color:#60A5FA;text-decoration:none;">GitHub</a>'
        ]
        if AUTHOR_LINKEDIN_URL:
            author_links.append(
                f'<a href="{html.escape(AUTHOR_LINKEDIN_URL)}" target="_blank" '
                'style="color:#60A5FA;text-decoration:none;">LinkedIn</a>'
            )
        st.markdown(
            '<div class="re-brand">Radar Emendas</div>'
            '<div class="re-sub">Para onde vai o dinheiro das emendas no Brasil · '
            f"Por <b>{html.escape(AUTHOR_NAME)}</b> ({' · '.join(author_links)})</div>",
            unsafe_allow_html=True,
        )
    with h_search:
        if st.session_state.pop("_clear_quick_search", False):
            st.session_state["cockpit_quick_search"] = ""
        query_text = st.text_input(
            "Busca rápida",
            value="",
            placeholder="Consulte sua cidade, deputado, senador ou CNPJ...",
            label_visibility="collapsed",
            key="cockpit_quick_search",
        )

    current_tab = st.session_state.get("active_tab", TABS[0])
    if st.session_state.get("_synced_active_tab") != current_tab:
        st.session_state["top_nav_tabs"] = current_tab if current_tab in TABS else TABS[0]
        st.session_state["_synced_active_tab"] = st.session_state["top_nav_tabs"]
    picked_tab = st.segmented_control(
        "Navegação",
        options=TABS,
        default=current_tab if current_tab in TABS else TABS[0],
        label_visibility="collapsed",
        key="top_nav_tabs",
    )
    if picked_tab and picked_tab != st.session_state.get("active_tab"):
        st.session_state["active_tab"] = picked_tab
        st.session_state["_synced_active_tab"] = picked_tab
        st.session_state["selected_author"] = None
        _sync_query_params()
        st.rerun()

    if query_text.strip() and len(query_text.strip()) >= 2:
        hits = search_entities(settings, query_text, limit=6)
        if hits:
            btn_cols = st.columns(min(len(hits), 4))
            for idx, hit in enumerate(hits[:4]):
                with btn_cols[idx]:
                    icon = (
                        "Cidade"
                        if hit.entity_type == "municipality"
                        else ("Empresa" if hit.entity_type == "supplier" else "Autor")
                    )
                    if st.button(
                        f"{icon}: {hit.label}",
                        key=f"hit_{idx}_{hit.entity_type}_{hit.entity_id}",
                        width="stretch",
                    ):
                        if hit.entity_type == "municipality":
                            st.session_state["active_tab"] = "Para onde vai o dinheiro?"
                            st.session_state["selected_author"] = None
                            st.session_state["selected_ibge"] = hit.entity_id
                            st.session_state["selected_uf"] = hit.uf
                        elif hit.entity_type == "supplier":
                            st.session_state["active_tab"] = "Quem recebe os contratos?"
                            st.session_state["selected_author"] = None
                            st.session_state["selected_cnpj"] = hit.entity_id
                        else:
                            st.session_state["active_tab"] = "Para onde vai o dinheiro?"
                            st.session_state["selected_ibge"] = None
                            st.session_state["selected_author"] = hit.entity_id
                            if hit.uf:
                                st.session_state["selected_uf"] = hit.uf
                        st.session_state["_clear_quick_search"] = True
                        _sync_query_params()
                        st.rerun()
        else:
            st.caption("Nenhum resultado encontrado para a busca.")

    from radar_emendas.analytics import HeadlineFindings
    from radar_emendas.processing.quality import DataQualityReport

    selected_year: int | None = st.session_state.get("selected_year")
    selected_uf: str | None = st.session_state.get("selected_uf")
    selected_ibge: str | None = st.session_state.get("selected_ibge")
    selected_cnpj: str | None = st.session_state.get("selected_cnpj")
    selected_author: str | None = st.session_state.get("selected_author")

    dq_dict = _cached_quality(str(settings.duckdb_path), str(settings.data_dir))
    dq_report = DataQualityReport.model_validate(dq_dict)
    findings_dict = _cached_findings(
        str(settings.duckdb_path),
        str(settings.data_dir),
        selected_year,
        selected_uf,
    )
    findings = HeadlineFindings.model_validate(findings_dict)

    st.markdown(
        '<hr class="re-divider" style="margin:0.45rem 0 0.9rem 0;">',
        unsafe_allow_html=True,
    )

    _sync_query_params()

    active_tab = st.session_state.get("active_tab", TABS[0])
    if active_tab == "Para onde vai o dinheiro?":
        if selected_author:
            render_parliamentarian_dossier_panel(settings, selected_author)
        else:
            render_municipalities_tab(
                settings,
                available_years=options.fiscal_years,
                selected_year=selected_year,
                selected_uf=selected_uf,
                selected_ibge=selected_ibge,
                findings=findings,
            )
    elif active_tab == "Quem recebe os contratos?":
        render_suppliers_tab(settings, selected_cnpj=selected_cnpj)
    elif active_tab == "O dinheiro melhora a cidade?":
        render_causal_tab(settings)
    elif active_tab == "Onde auditar e realocar?":
        render_prescriptive_tab(
            settings,
            selected_year=selected_year,
            selected_uf=selected_uf,
        )
    else:
        checks_lbl = f"Qualidade dos dados ({len(dq_report.checks)} checagens)"
        sub_audit = st.segmented_control(
            "Bastidores",
            options=["Como o projeto funciona", checks_lbl],
            default="Como o projeto funciona",
            label_visibility="collapsed",
            key="audit_tab_sub_mode",
        )
        if sub_audit == checks_lbl:
            render_quality_tab(settings, dq_report)
        else:
            render_architecture_and_models_tab(settings, dq_report)

    footer_note = (
        "Receber mais que cidades parecidas é um sinal para fiscalizar — "
        "não é prova de irregularidade"
    )
    footer_links = [
        f'<a href="{html.escape(AUTHOR_GITHUB_URL)}" target="_blank" '
        'style="color:#60A5FA;text-decoration:none;">GitHub</a>'
    ]
    if AUTHOR_LINKEDIN_URL:
        footer_links.append(
            f'<a href="{html.escape(AUTHOR_LINKEDIN_URL)}" target="_blank" '
            'style="color:#60A5FA;text-decoration:none;">LinkedIn</a>'
        )
    fresh_date = get_snapshot_freshness_date(settings)
    fresh_txt = f" · Atualizado em {fresh_date}" if fresh_date else ""
    st.markdown(
        '<div class="re-footer">'
        "<span>Fontes oficiais: Transferegov · CGU · IBGE · TSE · "
        "PNCP · Receita Federal · INEP · DATASUS · "
        f"Base validada ({dq_report.passed_count}/{len(dq_report.checks)} checagens)"
        f"{html.escape(fresh_txt)} · "
        f"Desenvolvido por <b>{html.escape(AUTHOR_NAME)}</b> "
        f"({' · '.join(footer_links)})</span>"
        f"<span>{html.escape(footer_note)}</span>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
