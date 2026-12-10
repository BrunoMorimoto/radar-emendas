# Radar Emendas

Plataforma ponta a ponta de **engenharia de dados, detecção de anomalias, NLP em português, grafos societários, inferência causal e otimização prescritiva** construída sobre dados oficiais do orçamento público brasileiro (**Emendas Parlamentares e *Emendas Pix***, 2020–presente).

Projetado como um **cockpit analítico em 2 camadas**: a superfície traduz achados estatísticos para cidadãos e jornalistas em linguagem clara, enquanto os bastidores e painéis expansíveis expõem Modified Z-Scores estratificados por porte, explicações SHAP, PageRank e comunidades de Louvain, estimativas TWFE Event-Study / RDD e modelos matemáticos HiGHS (MILP e LP) para auditores e cientistas de dados.

> [!IMPORTANT]
> **Cautela Metodológica:** Scores de atipicidade, centralidade em grafos e métricas de desconexão eleitoral identificam **atipicidade estatística** em relação a pares estratificados para priorização investigativa — **nunca** constituem prova jurídica de fraude ou irregularidade.

---

## Principais Achados Empíricos (Dados Oficiais Reais, 2020–2025)

Todas as métricas abaixo foram materializadas diretamente de **8 fontes públicas oficiais brasileiras** em camadas locais **Parquet + DuckDB** e verificadas por **27 controles automatizados de qualidade (`PASS`, `0` alertas, `0` falhas)**:

| Frente Analítica | Achado Verificado | Cobertura & Escopo |
|---|---|---|
| **Volume & Crescimento** | **R$ 40,77 bi** rastreados em **5.504 municípios**; *Emendas Pix* cresceram **14,7×** entre 2020 e 2025 | `48.229` planos Transferegov Pix (`96,91%` IBGE) + `40.732` emendas CGU + `547.336` pagamentos a favorecidos |
| **Clareza dos Planos (NLP)** | **74,7%** (`77.792` de `104.128` textos reais) classificados como pouco detalhados ou genéricos (`vagueness_index >= 50`) | `106.664` planos de trabalho unificados (`100%` com texto) + `500` contratos PNCP |
| **Desconexão Eleitoral (TSE)** | **R$ 1,08 bi** enviados por **180 parlamentares individuais** para **920 municípios** onde tiveram **0 votos** | `1.943.562` linhas municipais do TSE (`93,68%` de resolução dos autores individuais) |
| **Outliers Estratificados** | **36 municípios** (`57` coortes município×ano, **R$ 972,8 mi**) muito acima (`|Z| >= 3,5`) de cidades do mesmo porte | `26.177` coortes município×ano em `5` faixas populacionais do IBGE |
| **Grafo Societário & Campanhas** | **94 de 1.900** maiores empresas privadas (**80,31%** do volume pago a CNPJs privados — **R$ 22,40 bi** de **R$ 27,89 bi**) têm vínculo direto ou via sócios (QSA) com campanhas de 2022 | `21.327` arestas (`15` comunidades Louvain), `28.083` CNAEs (primário + secundários) |
| **Impacto Causal (Curto Prazo)** | Sem ganho estatisticamente comprovado em IDEB, mortalidade infantil, PIB ou emprego formal frente a cidades parecidas (`p >= 0,05`) | `6` indicadores longitudinais (`44.536` linhas, `99,98%` dos municípios) + **IDHM 2010** (`5.565` cidades), `84` CATEs, `58` pontos Event-Study e `8` modelos RDD (eleições 2020) |
| **Otimização Prescritiva (HiGHS)** | Carteiras prontas de auditoria (**MILP**) e realocação contrafactual (**LP**) mantendo **100% do orçamento federal** (`R$ 0,00` de variação líquida) | `3` planos MILP (horas × pisos regionais) + `3` cenários LP em `4.261` municípios |

---

## Painel Interativo (5 Abas)

O cockpit em Streamlit ([streamlit_app.py](streamlit_app.py) / [app.py](src/radar_emendas/dashboard/app.py)) consome exclusivamente a camada de serviços desacoplada em Pydantic (`analytics/`) — mantendo todo o SQL fora do código de interface e operando também em modo nuvem com snapshot web read-only (`data/published/radar_emendas_web.duckdb`, `39,26 MB`).

1. **Para onde vai o dinheiro?** — Mapa coroplético nacional clicável por UF e município, 4 achados principais, dossiê completo da cidade e explosão das Emendas Pix desde 2020.
2. **Quem recebe os contratos?** — Cobertura de **80,31%** do volume privado enriquecido na Receita Federal, gráfico interativo de dispersão (valor × alcance político), busca instantânea por empresa/CNPJ e vínculos com campanhas de 2022 no TSE.
3. **O dinheiro melhora a cidade?** — Avaliação causal de **6 indicadores oficiais** (IDEB Anos Iniciais/Finais, Mortalidade Infantil DATASUS, PIB per capita IBGE, Emprego Formal e Salário Médio CEMPRE), gráfico Event-Study DiD, estratificação CATE por porte/região/IDHM 2010 e RDD em eleições acirradas.
4. **Onde auditar e realocar?** — `3` propostas prontas de auditoria (**MILP** com restrição de horas e cotas regionais), `3` propostas prontas de realocação orçamentária contrafactual (**LP** com conservação exata do orçamento) e simulador interativo personalizado.
5. **Bastidores & Auditoria** — Diagrama Sankey interativo do pipeline Medallion, explicação visual dos 5 motores analíticos, auditoria completa dos **27 controles automatizados** e limitações metodológicas.

| Panorama Nacional & Achados | Rede de Fornecedores & Campanhas |
|---|---|
| ![Aba 1 Panorama Nacional](docs/assets/tab1_overview.png) | ![Aba 2 Fornecedores](docs/assets/tab2_suppliers.png) |
| **Impacto Causal & Contrafactual** | **Auditoria de Dados & Bastidores** |
| ![Aba 3 Impacto Causal](docs/assets/tab3_causal_impact.png) | ![Aba 4 Auditoria](docs/assets/tab4_quality_audit.png) |

---

## Arquitetura Medallion & Fluxo Analítico

```mermaid
flowchart LR
    subgraph Sources["8 Fontes Públicas Oficiais"]
        S1["IBGE & Câmara/Senado"]
        S2["Transferegov (Pix & Planos)"]
        S3["CGU Portal da Transparência"]
        S4["TSE (Votos & Campanhas 2022)"]
        S5["PNCP & Receita Federal (QSA/CNAE)"]
        S6["INEP IDEB & DATASUS & CEMPRE"]
    end

    subgraph Medallion["Lakehouse Local Auditável (Parquet + DuckDB)"]
        R["raw/ (37 arquivos auditados + SHA-256 + GeoJSON)"]
        ST["staging/ (Parquet tipado, IBGE 7 dígitos, CNPJ 14 dígitos)"]
        MA["marts/ (dim_* e fct_*)"]
        FE["features/ (scores ML, NLP, grafos, causal e LP)"]
        PUB["published/ (snapshot web 39,26 MB + GeoJSON)"]
        R --> ST --> MA --> FE --> PUB
    end

    subgraph Services["Camada de Serviços Desacoplada"]
        AN["analytics/ (metrics.py, services.py) + 27 Checagens DQ"]
    end

    subgraph Delivery["Camadas de Consumo"]
        CLI["CLI (radar-emendas)"]
        API["FastAPI REST (/api/v1/*)"]
        UI["Cockpit Streamlit (Local & Cloud)"]
    end

    Sources --> R
    FE --> AN
    MA --> AN
    PUB --> AN
    AN --> CLI
    AN --> API
    AN --> UI
```

---

## Motor Analítico em 4 Ondas

1. **Onda 1 — Core, Anomalias Estratificadas, Desconexão Eleitoral & Auditoria MILP:**
   - Transformação `log1p(valor per capita)` e **Modified Z-Score (MAD)** estritamente dentro de coortes `(source_system, fiscal_year, population_tier)`, Isolation Forest por ano fiscal + explicabilidade **TreeSHAP**, cruzamento de votos TSE por município×parlamentar e otimização binária **MILP** (`scipy.optimize.milp`).
2. **Onda 2 — NLP em Planos de Trabalho (PT-BR) & Contratações Públicas (PNCP):**
   - Rubrica de especificidade (`0..5`) e vagueza (`0..100`) avaliando meta mensurável, localização, escopo/custo unitário e prazo (filtrando textos vazios via `is_placeholder_text`), classificação temática e dispersão de preços unitários com TF-IDF + HDBSCAN.
3. **Onda 3 — Grafo Societário & Campanhas Eleitorais:**
   - Grafo direcionado em `igraph` (PageRank, detecção de comunidades Louvain, menor caminho até doadores/fornecedores de campanha 2022) e similaridade semântica TF-IDF de n-gramas de caracteres contra **todos** os CNAEs da empresa (primário + secundários, usando o `max`).
4. **Onda 4 — Inferência Causal & Simulador Contrafactual:**
   - **Event-Study TWFE DiD** com erros-padrão clusterizados por município (`CR1`) e teste conjunto de Wald para tendências paralelas, **CATE estratificado** (porte IBGE, macrorregião e **faixa de IDHM 2010**), **RDD local linear** em disputas para prefeito decididas por até `±10 p.p.` em 2020 (kernel triangular, `HC1`) e programação linear (**LP HiGHS**) conservando 100% do orçamento federal.

---

## Salvaguardas Metodológicas & Limitações Conhecidas

- **Zero distorção por porte e zero vazamento temporal:** Municípios pequenos têm valores per capita naturalmente maiores; todos os scores são comparados exclusivamente dentro da mesma faixa populacional do IBGE e do mesmo ano fiscal/regime regulatório.
- **Higiene em CPFs mascarados do QSA (`***123456**`):** A Receita Federal mascara CPFs de sócios. Nunca cruzamos apenas pelo nome — exigimos os **6 dígitos centrais + nome normalizado** e registramos `match_confidence` em cada aresta do grafo.
- **Avaliação multi-CNAE completa:** A aderência textual entre o plano/contrato e o ramo da empresa considera **todos os `28.083` CNAEs** (primário + secundários) das `1.900` empresas enriquecidas.
- **Prazos municipais do PNCP:** Pela Lei 14.133/2021 (Art. 176), municípios com até 20 mil habitantes têm prazo até 2027 para publicar contratos no PNCP; a ingestão utiliza a janela `/atualizacao` focada nos entes obrigados.
- **Cobertura privada e horizonte causal:** O grafo societário cobre os **1.900 maiores CNPJs privados** (`80,31%` de todo o volume pago a empresas privadas), mantendo órgãos públicos isolados. As séries de IDEB e mortalidade vão até `2023`/`2022` — efeito nulo no curto prazo é um achado empírico válido e não descarta efeitos futuros.

---

## Execução Local, Snapshot Web & Testes

Requer **Python 3.12+** e **[uv](https://docs.astral.sh/uv/)**.

```powershell
# 1. Instalar dependências de runtime, ML/grafos e desenvolvimento
uv sync --group dev --group ml

# 2. Abrir o cockpit Streamlit (http://localhost:8501)
uv run streamlit run streamlit_app.py

# 3. Exportar snapshot web enxuto (data/published/radar_emendas_web.duckdb)
uv run radar-emendas export-snapshot

# 4. Executar a API FastAPI REST (http://127.0.0.1:8000/docs)
uv run radar-emendas api --port 8000

# 5. Validar os 27 controles automatizados de qualidade
uv run radar-emendas validate --strict

# 6. Executar suíte de testes e linter
uv run pytest -v
uv run ruff check
```

### Publicação no Streamlit Community Cloud

O repositório já inclui o ponto de entrada [streamlit_app.py](streamlit_app.py), dependências enxutas em [requirements.txt](requirements.txt), tema em [.streamlit/config.toml](.streamlit/config.toml) e snapshot publicado (`39,26 MB`) + malhas GeoJSON em `data/published/`:

- **Repository:** `BrunoMorimoto/radar-emendas`
- **Branch:** `main`
- **Main file path:** `streamlit_app.py`
- **Python version (Advanced settings):** `3.12`

<details>
<summary>Comandos completos para reconstrução das 4 Ondas a partir do zero</summary>

```powershell
Copy-Item .env.example .env  # Opcional: CGU_API_KEY
uv run radar-emendas init-db
uv run radar-emendas ingest --source all
uv run radar-emendas build-wave1
uv run radar-emendas ingest --source transferegov_workplans
uv run radar-emendas ingest --source pncp --pncp-mode atualizacao --pncp-start 20241001 --pncp-end 20241004 --pncp-max-pages 4
uv run radar-emendas build-wave2
uv run radar-emendas ingest --source wave3 --rfb-top-n 1900 --election-years 2022
uv run radar-emendas build-wave3
uv run radar-emendas ingest --source wave4
uv run radar-emendas build-wave4
uv run radar-emendas validate --strict
uv run radar-emendas export-snapshot
```

</details>
