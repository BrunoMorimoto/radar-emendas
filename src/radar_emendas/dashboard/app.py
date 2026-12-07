"""Streamlit dashboard for radar-emendas."""

from __future__ import annotations

import json

import plotly.express as px
import streamlit as st

from radar_emendas.analytics.metrics import (
    build_audit_plan_from_duckdb,
    get_funding_by_uf,
    get_project_status,
    get_top_atypical_municipalities,
    get_top_electoral_disconnect,
    get_wave1_filter_options,
    get_wave1_overview,
)
from radar_emendas.config import Settings
from radar_emendas.prescriptive.optimizer import AuditOptimizationConstraints
from radar_emendas.processing.quality import run_data_quality_checks

st.set_page_config(
    page_title="Radar Emendas — Analytics & Prescriptive Platform",
    layout="wide",
)


def _format_brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main() -> None:
    settings = Settings()
    status = get_project_status(settings)
    options = get_wave1_filter_options(settings)

    st.title("Radar Emendas — Inteligência Analítica e Prescritiva")
    st.info(
        "Nota metodológica: scores de atipicidade medem **desvios estatísticos** frente a pares "
        "estratificados por ano fiscal e faixa populacional — servem para priorização analítica e "
        "auditoria, e **não** constituem prova jurídica de irregularidade."
    )

    section = st.sidebar.radio(
        "Frentes Analíticas",
        options=[
            "1. Visão Geral & Status da Base",
            "2. Anomalias Estratificadas & XAI (SHAP)",
            "3. Emendas sem Voto (Desconexão Eleitoral)",
            "4. Auditoria Textual (NLP & CNAE — Onda 2)",
            "5. Simulador Prescritivo de Auditoria (MILP)",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Filtros Globais (Onda 1)")
    selected_source = st.sidebar.selectbox(
        "Fonte de Dados",
        options=["Todas", *options.source_systems],
        index=0,
    )
    selected_year = st.sidebar.selectbox(
        "Ano Fiscal",
        options=["Todos", *[str(y) for y in options.fiscal_years]],
        index=0,
    )
    selected_region = st.sidebar.selectbox(
        "Região",
        options=["Todas", *options.regions],
        index=0,
    )
    selected_uf = st.sidebar.selectbox(
        "UF",
        options=["Todas", *options.ufs],
        index=0,
    )

    source_filter = None if selected_source == "Todas" else selected_source
    year_filter = None if selected_year == "Todos" else int(selected_year)
    region_filter = None if selected_region == "Todas" else selected_region
    uf_filter = None if selected_uf == "Todas" else selected_uf

    has_wave1_scores = bool(options.source_systems)

    if section == "1. Visão Geral & Status da Base":
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Arquivos Raw", status.raw_files_count)
        col2.metric("Arquivos Staging", status.staging_files_count)
        col3.metric("Tabelas Features", status.feature_files_count)
        col4.metric("DuckDB Pronto", "Sim" if status.duckdb_exists else "Não")
        st.caption(f"Banco DuckDB: `{status.duckdb_path}`")

        if not has_wave1_scores:
            st.warning(
                "Base analítica da Onda 1 ainda não populada. Execute:\n"
                "`uv run radar-emendas ingest`, `uv run radar-emendas build-marts` e "
                "`uv run radar-emendas score`."
            )
            return

        overview = get_wave1_overview(
            settings,
            source_system=source_filter,
            fiscal_year=year_filter,
            region=region_filter,
            uf=uf_filter,
        )
        st.subheader("Resumo Executivo (Coortes Pontuadas)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Volume Total", _format_brl(overview.total_amount_brl))
        k2.metric("Emendas Pix (Especiais)", _format_brl(overview.total_pix_brl))
        k3.metric("Municípios Atendidos", f"{overview.municipalities_count:,}".replace(",", "."))
        k4.metric("Outliers Estatísticos", overview.outliers_count)

        uf_df = get_funding_by_uf(
            settings,
            source_system=source_filter,
            fiscal_year=year_filter,
        )
        if not uf_df.is_empty():
            fig = px.bar(
                uf_df.to_pandas(),
                x="uf",
                y="total_amount_brl",
                color="region",
                hover_data=["municipalities_count", "outliers_count", "mean_atypicality_score"],
                title="Volume de Emendas por UF e Região",
                labels={"uf": "UF", "total_amount_brl": "Valor Total (R$)", "region": "Região"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Controles de Qualidade & Confiabilidade dos Dados")
        dq_report = run_data_quality_checks(settings, persist=False)
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Status Geral", dq_report.overall_status.value)
        q2.metric("PASS", dq_report.passed_count)
        q3.metric("WARN", dq_report.warned_count)
        q4.metric("FAIL", dq_report.failed_count)
        st.dataframe(
            [check.model_dump() for check in dq_report.checks],
            use_container_width=True,
        )

    elif section == "2. Anomalias Estratificadas & XAI (SHAP)":
        if not has_wave1_scores:
            st.warning("Execute `ingest`, `build-marts` e `score` para visualizar as anomalias.")
            return

        tier_option = st.selectbox(
            "Faixa Populacional (IBGE)",
            options=["Todas", *options.population_tiers],
            index=0,
        )
        tier_filter = None if tier_option == "Todas" else tier_option
        scored_df = get_top_atypical_municipalities(
            settings,
            source_system=source_filter,
            fiscal_year=year_filter,
            region=region_filter,
            uf=uf_filter,
            population_tier=tier_filter,
            limit=200,
        )
        if scored_df.is_empty():
            st.info("Nenhum município encontrado para os filtros selecionados.")
            return

        pdf = scored_df.to_pandas()
        fig = px.scatter(
            pdf,
            x="log1p_amount_per_capita",
            y="atypicality_score",
            size="amount_brl",
            color="population_tier",
            hover_name="municipality_name",
            hover_data=[
                "uf",
                "fiscal_year",
                "modified_z_score",
                "iforest_atypicality",
                "risk_priority",
            ],
            title="Atipicidade Estatística vs. log1p(Valor Per Capita) — Estratificado por Porte",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Ranking de Priorização Estatística")
        display_cols = [
            "fiscal_year",
            "source_system",
            "municipality_name",
            "uf",
            "population_tier",
            "amount_brl",
            "amount_per_capita",
            "modified_z_score",
            "iforest_atypicality",
            "atypicality_score",
            "risk_priority",
        ]
        st.dataframe(pdf[display_cols], use_container_width=True)

        st.subheader("Explicabilidade (XAI — Principais Fatores de Atipicidade)")
        labels = [
            (
                f"{row['municipality_name']} ({row['uf']}) — "
                f"{row['fiscal_year']} [{row['source_system']}]"
            )
            for row in scored_df.head(30).iter_rows(named=True)
        ]
        selected_idx = st.selectbox(
            "Inspecionar município:",
            range(len(labels)),
            format_func=lambda i: labels[i],
        )
        row_data = scored_df.row(selected_idx, named=True)
        drivers = json.loads(row_data["top_contributing_features"] or "[]")
        if drivers:
            st.json(drivers)
        else:
            st.caption("Sem decomposição de drivers disponível para esta coorte.")

    elif section == "3. Emendas sem Voto (Desconexão Eleitoral)":
        if not has_wave1_scores:
            st.warning("Execute `ingest`, `build-marts` e `score` (com TSE) para esta visão.")
            return

        zero_only = st.checkbox(
            "Mostrar apenas municípios com 0 votos registrados para o autor",
            value=False,
        )
        disc_df = get_top_electoral_disconnect(
            settings,
            source_system=source_filter,
            fiscal_year=year_filter,
            uf=uf_filter,
            zero_vote_only=zero_only,
            limit=200,
        )
        if disc_df.is_empty():
            st.info(
                "Sem registros de desconexão eleitoral para os filtros atuais "
                "(verifique se a ingestão do TSE foi executada)."
            )
            return

        pdf = disc_df.to_pandas()
        fig = px.scatter(
            pdf,
            x="municipality_vote_share",
            y="municipality_amount_share",
            size="amount_brl",
            color="zero_vote_municipality",
            hover_name="author_name_norm",
            hover_data=[
                "municipality_name",
                "uf",
                "fiscal_year",
                "municipality_votes",
                "electoral_disconnect_ratio",
            ],
            title="Participação de Recursos vs. Participação de Votos por Município",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pdf, use_container_width=True)

    elif section == "4. Auditoria Textual (NLP & CNAE — Onda 2)":
        st.subheader(section)
        st.write(
            "Módulo planejado para a Onda 2 (Planos de Trabalho Transferegov + PNCP + "
            "similaridade semântica sobre todos os CNAEs primários e secundários)."
        )

    elif section == "5. Simulador Prescritivo de Auditoria (MILP)":
        if not has_wave1_scores:
            st.warning(
                "Execute `ingest`, `build-marts` e `score` para simular carteiras de auditoria."
            )
            return

        st.subheader("Otimização de Carteira de Auditoria (MILP — SciPy HiGHS)")
        c1, c2, c3 = st.columns(3)
        max_items = c1.slider(
            "Máximo de municípios na carteira", min_value=3, max_value=50, value=12
        )
        max_hours = c2.slider(
            "Capacidade total da equipe (horas)", min_value=40, max_value=800, value=180, step=10
        )
        min_atyp = c3.slider(
            "Atipicidade mínima elegível", min_value=0, max_value=90, value=25, step=5
        )

        st.caption("Cotas mínimas opcionais de cobertura regional:")
        reg_cols = st.columns(5)
        region_names = ["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]
        min_per_region: dict[str, int] = {}
        for col, reg in zip(reg_cols, region_names, strict=True):
            floor = col.number_input(reg, min_value=0, max_value=10, value=0, step=1)
            if floor > 0:
                min_per_region[reg] = int(floor)

        try:
            plan = build_audit_plan_from_duckdb(
                settings,
                constraints=AuditOptimizationConstraints(
                    max_items=max_items,
                    max_effort_hours=float(max_hours),
                    min_per_region=min_per_region,
                ),
                source_system=source_filter,
                fiscal_year=year_filter,
                min_atypicality=float(min_atyp),
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Selecionados", len(plan.selected))
            m2.metric("Materialidade Coberta", _format_brl(plan.total_amount_brl))
            m3.metric("Esforço Total (h)", f"{plan.total_effort_hours:.1f} h")
            m4.metric("Status Solver", plan.solver_status)
            if plan.selected:
                st.dataframe(
                    [item.model_dump() for item in plan.selected],
                    use_container_width=True,
                )
            else:
                st.info("Nenhum candidato elegível encontrado para os filtros informados.")
        except ValueError as exc:
            st.error(f"Restrições inviáveis para o solver MILP: {exc}")


if __name__ == "__main__":
    main()
