"""Modular tab views for the 5-front Radar Emendas Streamlit cockpit."""

from __future__ import annotations

import html
import math
from typing import Any

import httpx
import streamlit as st

from radar_emendas.analytics import (
    OSINTMentionRow,
    get_curated_audit_scenarios,
    get_curated_reallocation_scenarios,
    get_efficiency_matrix_summary,
    get_municipality_map_metrics,
    get_pix_growth_summary,
    get_sanctions_overview,
    get_spotlight_cases,
    get_uf_map_metrics,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.geo import (
    load_br_uf_geojson,
    load_uf_municipalities_geojson,
)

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


