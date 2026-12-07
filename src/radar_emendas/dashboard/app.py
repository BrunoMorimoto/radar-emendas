"""Streamlit dashboard for radar-emendas."""

from __future__ import annotations

import streamlit as st

from radar_emendas.analytics.metrics import get_project_status
from radar_emendas.config import Settings

st.set_page_config(
    page_title="Radar Emendas — Analytics & Prescriptive Platform",
    layout="wide",
)


def main() -> None:
    settings = Settings()
    status = get_project_status(settings)

    st.title("Radar Emendas — Inteligência Analítica e Prescritiva")
    st.info(
        "Nota metodológica: scores de anomalia indicam **atipicidade estatística** frente a pares "
        "estratificados e servem para priorização analítica/auditoria — não constituem prova "
        "jurídica de irregularidade."
    )

    section = st.sidebar.radio(
        "Frentes Analíticas",
        options=[
            "1. Visão Geral & Status da Base",
            "2. Anomalias Estratificadas & XAI (SHAP)",
            "3. Emendas sem Voto & Grafo Societário",
            "4. Auditoria Textual (NLP & CNAE)",
            "5. Impacto Causal & Simulador Prescritivo (MILP)",
        ],
    )

    if section == "1. Visão Geral & Status da Base":
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Arquivos Raw", status.raw_files_count)
        col2.metric("Arquivos Staging", status.staging_files_count)
        col3.metric("Tabelas Features", status.feature_files_count)
        col4.metric("DuckDB Pronto", "Sim" if status.duckdb_exists else "Não")
        st.caption(f"Banco DuckDB: `{status.duckdb_path}`")
        if not status.duckdb_exists:
            st.warning("Execute `uv run radar-emendas init-db` para inicializar os schemas locais.")
    else:
        st.subheader(section)
        st.write(
            "Módulo pronto para receber os datasets da Onda 1–4. "
            "Consulte `docs/architecture.md` para o roadmap de ingestão e modelagem."
        )


if __name__ == "__main__":
    main()
