"""Dashboard tab view module: architecture.py."""

from __future__ import annotations

import html

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from radar_emendas.analytics import (
    ArchitectureOverview,
    EfficiencyQuadrantSummary,
    SanctionsOverviewSummary,
    get_architecture_overview,
    get_model_backtest_lift,
    get_project_status,
    get_supplier_coverage_summary,
)
from radar_emendas.config import Settings
from radar_emendas.dashboard.plain_language import (
    translate_quality_layer,
)
from radar_emendas.dashboard.tabs.common import (
    _cached_efficiency_summary,
    _cached_sanctions_overview,
)
from radar_emendas.dashboard.theme import (
    apply_cockpit_plotly_layout,
    format_brl,
    format_int,
    render_kpi_card,
)
from radar_emendas.processing.quality import CheckStatus, DataQualityReport


def render_architecture_and_models_tab(settings: Settings, dq_report: DataQualityReport) -> None:
    """Render Tab 5 showcase explaining the Medallion data architecture and 6 analytical models."""
    arch: ArchitectureOverview = get_architecture_overview(settings)
    total_checks = len(dq_report.checks)
    cov_pct = float(arch.network_stats.get("coverage_pct") or 0.0)
    enr_cnpjs = int(arch.network_stats.get("enriched_cnpjs") or 0)

    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">'
        f"Como o Radar Emendas funciona por trás dos panos: {arch.total_sources_count} fontes "
        f"públicas, arquitetura Medallion em DuckDB e 6 motores analíticos.</div>"
        f'<div class="re-headline-sub">'
        f"Espaço técnico: mostra os 6 motores matemáticos, as fontes oficiais e os 31 testes "
        f"automáticos de auditoria por trás do painel (do arquivo bruto SHA-256 até modelos "
        f"estatísticos, NLP, grafos, econometria causal e otimização).</div></div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card(
            "Fontes oficiais",
            f"{arch.total_sources_count} órgãos",
            "Bases públicas integradas",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "Camadas no DuckDB",
            f"{format_int(arch.total_duckdb_tables)} tabelas",
            f"{format_int(arch.total_raw_files)} arquivos SHA-256",
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Cobertura privada (RFB)",
            f"{cov_pct:.1f}%".replace(".", ","),
            f"{format_int(enr_cnpjs)} empresas no grafo",
            accent="#E05A47",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "Auditoria automática",
            f"{dq_report.passed_count}/{total_checks} OK",
            "controles aprovados",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">1. Arquitetura Medallion de ponta a ponta</div>'
        '<div class="re-section-sub">'
        "Cada camada isola responsabilidades para garantir reprodutibilidade e impedir vazamento "
        "de dados (com contagens reais do banco local).</div></div>",
        unsafe_allow_html=True,
    )

    stage_colors = {
        "sources": "#60A5FA",
        "raw": "#A78BFA",
        "staging": "#F59E0B",
        "marts": "#3DD68C",
        "features": "#E05A47",
    }
    flow_parts: list[str] = ['<div class="re-arch-flow">']
    for idx, stg in enumerate(arch.stages):
        color = stage_colors.get(stg.stage_key, "#60A5FA")
        if idx > 0:
            flow_parts.append('<div class="re-arch-arrow">→</div>')
        flow_parts.append(
            f'<div class="re-arch-step" style="border-top:2px solid {color};">'
            f'<div class="re-arch-step-num" style="color:{color};">'
            f"{html.escape(stg.highlight or f'{stg.tables_count} tabelas')}</div>"
            f'<div class="re-arch-step-title">{html.escape(stg.title)}</div>'
            f'<div class="re-arch-step-sub">{html.escape(stg.subtitle)}</div>'
            "</div>"
        )
    flow_parts.append("</div>")
    st.markdown("".join(flow_parts), unsafe_allow_html=True)

    if arch.flow_links:
        nodes = list(
            dict.fromkeys(
                [lnk.source for lnk in arch.flow_links] + [lnk.target for lnk in arch.flow_links]
            )
        )
        node_idx = {name: i for i, name in enumerate(nodes)}
        node_colors = [
            "#60A5FA"
            if not n.startswith("Motor ") and not n.startswith("Aba ")
            else ("#F59E0B" if n.startswith("Motor ") else "#3DD68C")
            for n in nodes
        ]
        fig_sankey = go.Figure(
            data=[
                go.Sankey(
                    arrangement="snap",
                    node={
                        "pad": 16,
                        "thickness": 16,
                        "line": {"color": "rgba(255,255,255,0.18)", "width": 0.8},
                        "label": nodes,
                        "color": node_colors,
                        "hovertemplate": (
                            "<b>%{label}</b><br>Conexões no pipeline: %{value}<extra></extra>"
                        ),
                    },
                    link={
                        "source": [node_idx[lnk.source] for lnk in arch.flow_links],
                        "target": [node_idx[lnk.target] for lnk in arch.flow_links],
                        "value": [lnk.value for lnk in arch.flow_links],
                        "color": "rgba(148, 163, 184, 0.22)",
                        "hovertemplate": (
                            "<b>%{source.label} → %{target.label}</b><br>"
                            "Peso no fluxo: %{value}<extra></extra>"
                        ),
                    },
                )
            ]
        )
        apply_cockpit_plotly_layout(
            fig_sankey,
            height=340,
            title="Fluxo de dados: das 8 fontes oficiais aos motores analíticos e abas do painel",
        )
        fig_sankey.update_layout(
            font={"color": "#FAFAF9", "size": 12},
            margin={"l": 12, "r": 12, "t": 40, "b": 12},
        )
        st.plotly_chart(fig_sankey, width="stretch", config={"displayModeBar": False})

    st.markdown('<hr class="re-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">2. Por trás dos panos: nossos 6 motores analíticos</div>'
        '<div class="re-section-sub">'
        "Escolha um motor para ver como ele funciona em linguagem simples e com gráficos reais "
        "da nossa base.</div></div>",
        unsafe_allow_html=True,
    )

    model_options = [
        "1. Cidades fora da curva",
        "2. Leitura de planos (NLP)",
        "3. Rede de empresas (Grafos)",
        "4. Impacto na cidade (Causal)",
        "5. Otimizadores (MILP & LP)",
        "6. Sanções, Cronologia & OSINT",
    ]
    picked_model = st.pills(
        "Modelo analítico",
        options=model_options,
        default=model_options[0],
        label_visibility="collapsed",
        key="arch_model_pills",
    )
    if not picked_model:
        picked_model = model_options[0]

    left_m, right_m = st.columns([1.05, 1.3], gap="large")

    if picked_model.startswith("1."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Detecção estratificada de anomalias + SHAP</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Cidades minúsculas naturalmente recebem valores por morador muito maiores do que "
                "capitais — comparar tudo junto criaria falsos alarmes.<br><br>"
                "<b>Como fazemos:</b><br>"
                "1. Separamos por <b>ano fiscal</b>, <b>fonte (Pix ou CGU)</b> e <b>faixa "
                "populacional do IBGE</b> (5 estratos).<br>"
                "2. Aplicamos <code>log1p</code> nos valores per capita e calculamos a mediana e o "
                "<b>Modified Z-Score (MAD)</b> robusto a extremos.<br>"
                "3. Combinamos com <b>Isolation Forest</b> multivariado (concentração em poucos "
                "parlamentares, quantidade de repasses e 0 votos no TSE).<br>"
                "4. Explicamos cada pontuação de 0 a 100 com <b>TreeSHAP</b>."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            ps = arch.peer_sample
            if ps.values_per_capita:
                fig_hist = px.histogram(
                    x=ps.values_per_capita,
                    nbins=32,
                    color_discrete_sequence=["#60A5FA"],
                    labels={"x": "Valor recebido por morador (R$/hab — cap p99)", "y": "Cidades"},
                )
                fig_hist.update_traces(
                    hovertemplate=(
                        "<b>Faixa per capita</b><br>"
                        "Valor: R$ %{x:.0f}/hab<br>"
                        "Municípios: %{y}<extra></extra>"
                    )
                )
                fig_hist.add_vline(
                    x=ps.median_per_capita,
                    line_dash="dash",
                    line_color="#3DD68C",
                    annotation_text=f"Mediana: {format_brl(ps.median_per_capita)}/hab",
                    annotation_position="top right",
                    annotation_font_color="#3DD68C",
                )
                if ps.outlier_threshold_per_capita is not None:
                    max_x = max(ps.values_per_capita)
                    if ps.outlier_threshold_per_capita <= max_x * 1.15:
                        fig_hist.add_vline(
                            x=ps.outlier_threshold_per_capita,
                            line_dash="dot",
                            line_color="#E05A47",
                            annotation_text="Limiar fora da curva (Z >= 3,5)",
                            annotation_position="bottom right",
                            annotation_font_color="#E05A47",
                        )
                apply_cockpit_plotly_layout(
                    fig_hist,
                    height=320,
                    title=(
                        f"Pix por morador — 10 a 50 mil hab. "
                        f"({ps.fiscal_year} · {ps.outlier_count}/{ps.total_count} outliers)"
                    ),
                )
                fig_hist.update_layout(
                    showlegend=False, margin={"t": 40, "b": 36, "l": 36, "r": 14}
                )
                st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Distribuição de exemplo indisponível nesta base.")

    elif picked_model.startswith("2."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Rubrica de clareza em PT-BR + HDBSCAN</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Avaliamos se o texto oficial do plano de trabalho diz concretamente o que será "
                "comprado ou construído, ou se usa fórmulas genéricas como "
                "<i>'apoio à gestão municipal'</i>.<br><br>"
                "<b>Os 4 critérios auditados (0 a 5 pontos):</b><br>"
                "• <b>Meta mensurável:</b> verbos de entrega + quantidades/unidades.<br>"
                "• <b>Localização:</b> bairro, escola, hospital, trecho ou estrada.<br>"
                "• <b>Escopo / custo unitário:</b> especificação técnica do item ou obra.<br>"
                "• <b>Prazo / etapa:</b> referência temporal de execução.<br><br>"
                "Antes de calcular médias, filtramos textos de protocolo vazio "
                "(<i>'Não informado'</i>) com <code>is_placeholder_text</code>."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            if arch.nlp_clarity_counts:
                nlp_df = pl.DataFrame(
                    [
                        {"Categoria": k, "Planos": v, "PlanosFmt": format_int(v)}
                        for k, v in arch.nlp_clarity_counts.items()
                    ]
                ).to_pandas()
                fig_nlp = px.bar(
                    nlp_df,
                    x="Planos",
                    y="Categoria",
                    orientation="h",
                    text="PlanosFmt",
                    custom_data=["Categoria", "PlanosFmt"],
                    color="Categoria",
                    color_discrete_map={
                        "Descrição detalhada (0–24)": "#3DD68C",
                        "Descrição razoável (25–49)": "#60A5FA",
                        "Pouco detalhada (50–74)": "#F59E0B",
                        "Muito genérica (75–100)": "#E05A47",
                    },
                )
                fig_nlp.update_traces(
                    textposition="outside",
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Planos avaliados: %{customdata[1]}<extra></extra>"
                    ),
                )
                apply_cockpit_plotly_layout(
                    fig_nlp,
                    height=320,
                    title="Qualidade dos planos de trabalho reais avaliados (sem placeholders)",
                )
                fig_nlp.update_layout(
                    showlegend=False,
                    xaxis={"range": [0, max(nlp_df["Planos"].max() * 1.22, 10)]},
                    margin={"t": 40, "b": 28, "l": 12, "r": 24},
                )
                st.plotly_chart(fig_nlp, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Métricas de NLP ainda não materializadas.")

    elif picked_model.startswith("3."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Grafo societário (igraph) + Higiene de CPF mascarado</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Construímos um grafo direcionado ligando <b>parlamentares</b>, "
                "<b>CNPJs privados</b>, <b>sócios (QSA)</b> e <b>doações/fornecedores de campanha "
                "no TSE 2022</b>.<br><br>"
                "<b>Cuidados obrigatórios do projeto:</b><br>"
                "• A Receita Federal mascara CPFs de sócios como <code>***123456**</code>. "
                "Nunca cruzamos só pelo nome (evita falsos positivos por homônimo): exigimos os "
                "6 dígitos centrais + nome normalizado e gravamos "
                "<code>match_confidence</code>.<br>"
                "• Na aderência de atividade (TF-IDF cosseno), avaliamos o objeto contra "
                "<b>todos os CNAEs</b> da empresa (primário + secundários), usando o máximo."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            edges_cnt = int(arch.network_stats.get("edges_count") or 0)
            camp_cnt = int(arch.network_stats.get("suppliers_with_campaign_links") or 0)
            comms_cnt = int(arch.network_stats.get("communities_count") or 0)
            cov_w = min(max(cov_pct, 0.0), 100.0)
            st.markdown(
                f'<div class="re-model-box">'
                f'<div class="re-hero-label" style="margin-bottom:0.45rem;">'
                f"Fluxo de resolução de entidades</div>"
                f'<div class="re-entity-flow">'
                f'<div class="re-entity-node" style="border-top:2px solid #F59E0B;">'
                f'<b style="font-size:0.84rem;">Parlamentar</b>'
                f'<div class="re-sub">Autor da emenda</div></div>'
                f'<div class="re-arch-arrow">→</div>'
                f'<div class="re-entity-node" style="border-top:2px solid #60A5FA;">'
                f'<b style="font-size:0.84rem;">CNPJ Privado</b>'
                f'<div class="re-sub">{format_int(enr_cnpjs)} empresas + CNAEs</div></div>'
                f'<div class="re-arch-arrow">→</div>'
                f'<div class="re-entity-node" style="border-top:2px solid #A78BFA;">'
                f'<b style="font-size:0.84rem;">Sócio QSA</b>'
                f'<div class="re-sub">***123456** (conf. 98%)</div></div>'
                f'<div class="re-arch-arrow">→</div>'
                f'<div class="re-entity-node" style="border-top:2px solid #E05A47;">'
                f'<b style="font-size:0.84rem;">TSE 2022</b>'
                f'<div class="re-sub">{format_int(camp_cnt)} empresas ligadas</div></div>'
                f"</div>"
                f'<div class="re-hero-label" style="margin-top:0.65rem;">'
                f"Cobertura atual do volume pago a empresas privadas</div>"
                f'<div class="re-coverage-track">'
                f'<div class="re-coverage-fill" style="width:{cov_w:.1f}%;"></div></div>'
                f'<div class="re-sub tn">'
                f"<b>{cov_pct:.1f}%</b> cobertos · {format_int(edges_cnt)} arestas · "
                f"{format_int(comms_cnt)} comunidades Louvain · centralidade via PageRank"
                f"</div></div>",
                unsafe_allow_html=True,
            )

    elif picked_model.startswith("4."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Inferência Causal: Event-Study DiD, CATE & Eleições Acirradas (RDD)</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Correlação não prova impacto: cidades mais ricas ou mais vulneráveis já evoluem "
                "de forma diferente. Para medir efeito líquido das Emendas Pix:<br><br>"
                "• <b>Event-Study (TWFE DiD):</b> controla características fixas de cada cidade e "
                "choques nacionais de cada ano; testa <i>tendências paralelas</i> "
                "antes do repasse.<br>"
                "• <b>CATE Estratificado:</b> separa o efeito por porte, macrorregião e "
                "<b>faixa de IDHM (baseline 2010)</b>.<br>"
                "• <b>RDD (Eleições 2020):</b> compara prefeituras onde candidato aliado venceu ou "
                "perdeu por margem mínima (±10 p.p.)."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            years_demo = [-3, -2, -1, 0, 1, 2, 3]
            ctrl_y = [4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4]
            treat_y = [5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7]
            cf_y = [None, None, 5.3, 5.4, 5.5, 5.6, 5.7]
            fig_did = go.Figure()
            fig_did.add_vline(x=-0.5, line_dash="dot", line_color="#F59E0B")
            fig_did.add_trace(
                go.Scatter(
                    x=years_demo,
                    y=treat_y,
                    mode="lines+markers",
                    name="Grupo com muito Pix (observado)",
                    line={"color": "#E05A47", "width": 2.5},
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Ano relativo: t = %{x}<br>"
                        "Indicador: %{y:.1f}<extra></extra>"
                    ),
                )
            )
            fig_did.add_trace(
                go.Scatter(
                    x=years_demo,
                    y=ctrl_y,
                    mode="lines+markers",
                    name="Grupo controle parecido",
                    line={"color": "#60A5FA", "width": 2.5},
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Ano relativo: t = %{x}<br>"
                        "Indicador: %{y:.1f}<extra></extra>"
                    ),
                )
            )
            fig_did.add_trace(
                go.Scatter(
                    x=years_demo,
                    y=cf_y,
                    mode="lines",
                    name="Referência paralela esperada",
                    line={"color": "#3DD68C", "width": 2, "dash": "dash"},
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "Ano relativo: t = %{x}<br>"
                        "Indicador: %{y:.1f}<extra></extra>"
                    ),
                )
            )
            apply_cockpit_plotly_layout(
                fig_did,
                height=320,
                title="Esquema visual: como o DiD verifica tendências paralelas antes de 2021",
            )
            fig_did.update_xaxes(title="Anos relativos ao repasse (t = 0)", dtick=1)
            fig_did.update_yaxes(title="Indicador ilustrativo")
            fig_did.update_layout(
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
                margin={"t": 54, "b": 38, "l": 44, "r": 14},
            )
            st.plotly_chart(fig_did, width="stretch", config={"displayModeBar": False})

    elif picked_model.startswith("5."):
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Otimizadores Prescritivos (SciPy HiGHS MILP & LP)</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Além de diagnosticar, o projeto responde a duas perguntas práticas de gestão "
                "pública usando programação matemática exata (<b>HiGHS</b>):<br><br>"
                "1. <b>Planejador de Auditoria (MILP):</b> com horas limitadas da equipe de "
                "controle, quais cidades escolher para maximizar cobertura de risco × volume?<br>"
                "2. <b>Simulador Contrafactual (LP):</b> mantendo o orçamento federal 100% fixo, "
                "quanto ganho estimado teríamos ao realocar verba de outliers para cidades com "
                "maior carência educacional e planos detalhados?"
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            sim_munis = int(arch.prescriptive_stats.get("simulated_municipalities") or 0)
            c_milp, c_lp = st.columns(2, gap="medium")
            with c_milp:
                st.markdown(
                    '<div class="re-model-box" style="border-top:2px solid #F59E0B;">'
                    '<div class="re-hero-label" style="color:#F59E0B;">MILP · Auditoria</div>'
                    '<b style="font-size:1.0rem;">Carteira de Fiscalização</b>'
                    '<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    "• <b>Decisão:</b> escolher cidade (0 ou 1)<br>"
                    "• <b>Objetivo:</b> max ∑ risco × log(1 + R$)<br>"
                    "• <b>Restrições:</b> teto de cidades, horas da equipe e cotas mínimas "
                    "por macrorregião</div></div>",
                    unsafe_allow_html=True,
                )
            with c_lp:
                st.markdown(
                    f'<div class="re-model-box" style="border-top:2px solid #3DD68C;">'
                    f'<div class="re-hero-label" style="color:#3DD68C;">LP · Contrafactual</div>'
                    f'<b style="font-size:1.0rem;">Redistribuição de Orçamento</b>'
                    f'<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    f"• <b>Decisão:</b> novo valor contínuo ({format_int(sim_munis)} cidades)<br>"
                    f"• <b>Objetivo:</b> max impacto condicional × clareza NLP<br>"
                    f"• <b>Restrições:</b> soma total idêntica (conservação 100%) + teto "
                    f"per capita + trava de atipicidade</div></div>",
                    unsafe_allow_html=True,
                )

    else:
        sanc_arch = SanctionsOverviewSummary.model_validate(
            _cached_sanctions_overview(str(settings.duckdb_path), str(settings.data_dir))
        )
        eff_arch = EfficiencyQuadrantSummary.model_validate(
            _cached_efficiency_summary(str(settings.duckdb_path), str(settings.data_dir))
        )
        with left_m:
            st.markdown(
                '<div class="re-model-box">'
                '<div class="re-serif" style="font-size:1.25rem;margin-bottom:0.35rem;">'
                "Sanções Oficiais, Cronologia Real, 9 Alertas RFB & OSINT</div>"
                '<div class="re-sub" style="font-size:0.86rem;line-height:1.5;">'
                "Cruza pagamentos federais pelo <b>mês real de saída do dinheiro</b> "
                "(<code>payment_year_month</code>, tratando Restos a Pagar) contra listas oficiais "
                "e sinais cadastrais da literatura:<br><br>"
                "• <b>Sanções & Cronologia:</b> espelhos OpenSanctions BR (CGU CEIS, TCU "
                "Licitantes Inidôneos, MTE Lista Suja) com deduplicação financeira entre listas "
                "e limite inferior de permanência no CEIS "
                "(<code>first_seen</code>–<code>last_seen</code>).<br>"
                "• <b>9 Sinais RFB/QSA:</b> <code>INAPTA</code>/<code>SUSPENSA</code> (separada "
                "de <code>BAIXADA</code>), endereço/telefone por raízes CNPJ distintas, ME/EPP "
                "guarda-chuva (30+ CNAEs), parlamentar único, capital social &gt;= 50× e sócios "
                "QSA via CPF mascarado.<br>"
                "• <b>Ponto cego estrutural do Pix:</b> na base federal, Emendas Pix param no "
                "CNPJ da Prefeitura; CNPJs privados auditados refletem emendas c/ favorecido final."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with right_m:
            c_sanc, c_eff = st.columns(2, gap="medium")
            with c_sanc:
                st.markdown(
                    '<div class="re-model-box" style="border-top:2px solid #E05A47;">'
                    '<div class="re-hero-label" style="color:#E05A47;">Sanções & RFB</div>'
                    f'<b style="font-size:1.0rem;">{format_int(sanc_arch.sanctioned_cnpjs_count)} '
                    "CNPJs sancionados</b>"
                    '<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    f"• <b>{sanc_arch.paid_during_tcu_count} TCU</b> pagas na inidoneidade<br>"
                    f"• <b>{sanc_arch.paid_while_listed_ceis_count} CEIS</b> pagas já listadas<br>"
                    f"• <b>{sanc_arch.critical_rfb_status_count} RFB</b> Inapta/Suspensa "
                    f"({sanc_arch.rfb_paid_after_status_count} paga já inapta)<br>"
                    f"• <b>{sanc_arch.young_companies_count} jovens</b> "
                    "(&lt;= 2 anos no 1º repasse)"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
            with c_eff:
                st.markdown(
                    '<div class="re-model-box" style="border-top:2px solid #3DD68C;">'
                    '<div class="re-hero-label" style="color:#3DD68C;">Eficiência & OSINT</div>'
                    f'<b style="font-size:1.0rem;">{format_int(eff_arch.alta_conversao_count)} '
                    f"alta vs. {format_int(eff_arch.baixa_conversao_alerta_count)} alerta</b>"
                    '<div class="re-sub" style="margin-top:0.4rem;line-height:1.45;">'
                    f"• Matriz estratificada por <b>porte + IDHM 2010</b><br>"
                    f"• <b>{format_int(eff_arch.baixa_conversao_sanctioned_cities)}</b> cidades "
                    "em baixa conversão tiveram fornecedor sancionado<br>"
                    "• <b>Clipping OSINT</b> com lista restrita de veículos, órgãos de controle "
                    "e trava anti-homônimo</div></div>",
                    unsafe_allow_html=True,
                )

    lift_summary = get_model_backtest_lift(settings)
    if lift_summary.metrics:
        st.markdown('<hr class="re-divider">', unsafe_allow_html=True)
        st.markdown(
            '<div class="re-section-header">'
            '<div class="re-section-title">'
            "3. Validação Empírica (Lift): o score de risco realmente prioriza alertas?</div>"
            '<div class="re-section-sub">'
            f"{html.escape(lift_summary.methodological_note)}</div></div>",
            unsafe_allow_html=True,
        )
        lift_cols = st.columns(len(lift_summary.metrics), gap="medium")
        for idx, met in enumerate(lift_summary.metrics):
            accent = "#3DD68C" if met.lift_multiple >= 1.7 else "#F59E0B"
            lift_str = f"{met.lift_multiple:.2f}×".replace(".", ",")
            top_str = f"{met.top_rate_pct:.1f}%".replace(".", ",")
            base_str = f"{met.base_rate_pct:.1f}%".replace(".", ",")
            with lift_cols[idx]:
                st.markdown(
                    f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
                    f'<div class="re-finding-label">{html.escape(met.target_label)}</div>'
                    f'<div class="re-finding-value" style="color:{accent};">Lift {lift_str}</div>'
                    f'<div class="re-finding-sub">'
                    f"{html.escape(met.top_bucket_label)}: <b>{top_str}</b> vs. média da base "
                    f"<b>{base_str}</b></div></div>",
                    unsafe_allow_html=True,
                )

        chart_rows = []
        for met in lift_summary.metrics:
            chart_rows.append(
                {
                    "Indicador": met.target_label,
                    "Grupo": "Top 10% do ranking",
                    "Taxa (%)": met.top_rate_pct,
                    "Texto": f"{met.top_rate_pct:.1f}%".replace(".", ","),
                }
            )
            chart_rows.append(
                {
                    "Indicador": met.target_label,
                    "Grupo": "Média da base (100%)",
                    "Taxa (%)": met.base_rate_pct,
                    "Texto": f"{met.base_rate_pct:.1f}%".replace(".", ","),
                }
            )
        lift_df = pl.DataFrame(chart_rows).to_pandas()
        fig_lift = px.bar(
            lift_df,
            x="Taxa (%)",
            y="Indicador",
            color="Grupo",
            barmode="group",
            orientation="h",
            text="Texto",
            color_discrete_map={
                "Top 10% do ranking": "#E05A47",
                "Média da base (100%)": "#60A5FA",
            },
            labels={"Taxa (%)": "Percentual observado (%)", "Indicador": ""},
        )
        fig_lift.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:.1f}%<extra></extra>",
        )
        apply_cockpit_plotly_layout(
            fig_lift,
            height=290,
            title="Comparativo fora-do-rótulo: Top 10% dos modelos vs. média nacional",
        )
        fig_lift.update_layout(
            xaxis={"range": [0, max(float(lift_df["Taxa (%)"].max()) * 1.32, 10.0)]},
            title={
                "text": "Comparativo fora-do-rótulo: Top 10% dos modelos vs. média nacional",
                "x": 0.0,
                "xanchor": "left",
                "y": 0.96,
                "yanchor": "top",
            },
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.03,
                "x": 0.0,
                "title_text": "",
            },
            margin={"t": 78, "b": 34, "l": 16, "r": 32},
        )
        st.plotly_chart(fig_lift, width="stretch", config={"displayModeBar": False})

    st.markdown('<hr class="re-divider">', unsafe_allow_html=True)
    st.markdown(
        '<div class="re-section-header">'
        '<div class="re-section-title">4. Quatro princípios de rigor metodológico</div></div>',
        unsafe_allow_html=True,
    )
    principles_html = "".join(
        f'<div class="re-finding-card" style="border-top:2px solid {accent};">'
        f'<div class="re-finding-label">{html.escape(tag)}</div>'
        f'<div class="re-finding-value" style="font-size:1.02rem;color:#FAFAF9;">'
        f"{html.escape(title)}</div>"
        f'<div class="re-finding-sub">{html.escape(body)}</div></div>'
        for tag, title, body, accent in (
            (
                "Regra 1",
                "Sinal estatístico ≠ prova",
                "Desvios priorizam auditoria, não provam culpa.",
                "#E05A47",
            ),
            (
                "Regra 2",
                "Zero vazamento temporal",
                "Comparação estrita por ano fiscal e regime.",
                "#60A5FA",
            ),
            (
                "Regra 3",
                "Higiene de entidades",
                "CPF mascarado traz confiança; lê todos os CNAEs.",
                "#A78BFA",
            ),
            (
                "Regra 4",
                "Reconciliação total",
                "SHA-256 nos brutos e soma fechada até o mart.",
                "#3DD68C",
            ),
        )
    )
    st.markdown(f'<div class="re-findings-grid">{principles_html}</div>', unsafe_allow_html=True)


def render_quality_tab(settings: Settings, dq_report: DataQualityReport) -> None:
    """Render Tab 4: Citizen-readable data audit, Medallion inventory, and honest caveats."""
    status = get_project_status(settings)
    sup_cov = get_supplier_coverage_summary(settings)
    total_checks = len(dq_report.checks)
    st.markdown(
        f'<div class="re-headline-box">'
        f'<div class="re-headline-title">'
        f"Auditoria automática dos dados: {dq_report.passed_count}/{total_checks} checagens "
        f"aprovadas — dos arquivos oficiais brutos (SHA-256) até os modelos finais.</div>"
        f'<div class="re-headline-sub">'
        f"Todo número exibido neste painel passa por validação financeira, verificação de chaves "
        f"do IBGE/TSE e testes de sanidade estatística antes de ir para a tela.</div></div>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    overall_label = (
        "APROVADA"
        if dq_report.overall_status == CheckStatus.PASS
        else dq_report.overall_status.value
    )
    k1.markdown(
        render_kpi_card(
            "Situação geral",
            overall_label,
            f"{dq_report.passed_count} checagens aprovadas",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card(
            "OK / Alerta / Falha",
            f"{dq_report.passed_count} / {dq_report.warned_count} / {dq_report.failed_count}",
            "Controles automatizados",
            accent="#60A5FA",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card(
            "Arquivos brutos / tratados",
            f"{status.raw_files_count} / {status.staging_files_count}",
            "Camadas raw e staging",
            accent="#F59E0B",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card(
            "Tabelas analíticas",
            str(status.feature_files_count),
            f"DuckDB: {'ativo' if status.duckdb_exists else 'ausente'}",
            accent="#3DD68C",
        ),
        unsafe_allow_html=True,
    )

    layers = ["Todas", *sorted({c.layer for c in dq_report.checks})]
    picked_layer = st.pills(
        "Etapa do pipeline",
        options=layers,
        default="Todas",
        format_func=lambda k: "Todas as etapas" if k == "Todas" else translate_quality_layer(k),
        key="dq_layer_pills",
    )
    filtered = [
        c
        for c in dq_report.checks
        if not picked_layer or picked_layer == "Todas" or c.layer == picked_layer
    ]
    rows = [
        {
            "Etapa": translate_quality_layer(c.layer),
            "Controle": c.name,
            "Status": c.status.value,
            "Valor medido": c.metric_value,
            "Regra esperada": c.threshold or "—",
            "Detalhes": c.details,
        }
        for c in filtered
    ]
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Etapa": st.column_config.TextColumn(width="medium"),
            "Controle": st.column_config.TextColumn(width="medium"),
            "Status": st.column_config.TextColumn(width="small"),
            "Valor medido": st.column_config.NumberColumn(width="small"),
            "Regra esperada": st.column_config.TextColumn(width="small"),
            "Detalhes": st.column_config.TextColumn(width="large"),
        },
    )

    with st.expander("Limitações conhecidas e transparência metodológica", expanded=True):
        st.markdown(
            "1. **Contratos municipais (PNCP):** municípios com até 20 mil habitantes têm prazo "
            "legal estendido até 2027 para publicar contratos no PNCP (Lei 14.133/2021, Art. 176); "
            "por isso a ingestão usa janela `/atualizacao` focada em entes obrigados.\n"
            "2. **CPFs mascarados na Receita Federal (QSA):** sócios aparecem como `***123456**`; "
            "para evitar acusações erradas por homônimos, só ligamos sócios a campanhas usando os "
            "6 dígitos centrais + nome normalizado e registrando `match_confidence`.\n"
            f"3. **Cobertura societária ({format_int(sup_cov.enriched_cnpjs_count)} CNPJs · "
            f"{sup_cov.coverage_pct:.1f}% do volume privado):** o grafo societário cobre os "
            "principais fornecedores privados enriquecidos via Receita Federal — mantendo as "
            "entidades públicas isoladas fora da amostra privada.\n"
            "4. **Horizonte curto para impacto causal:** as séries de IDEB e mortalidade "
            "infantil vão até 2023/2022; ausência de efeito estatístico no curto prazo é um achado "
            "empírico válido e não descarta efeitos em janelas futuras."
        )

    st.caption(f"Banco DuckDB local: `{status.duckdb_path}` · Schemas: {', '.join(status.schemas)}")
    if dq_report.overall_status == CheckStatus.FAIL:
        st.error("Há falhas críticas nos controles de qualidade; verifique a tabela acima.")
