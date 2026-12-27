# Radar Emendas

[![CI](https://github.com/BrunoMorimoto/radar-emendas/actions/workflows/ci.yml/badge.svg)](https://github.com/BrunoMorimoto/radar-emendas/actions/workflows/ci.yml)
[![Monthly Web Snapshot Refresh](https://github.com/BrunoMorimoto/radar-emendas/actions/workflows/monthly_refresh.yml/badge.svg)](https://github.com/BrunoMorimoto/radar-emendas/actions/workflows/monthly_refresh.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Aplicação interativa no ar (Streamlit Cloud + DuckDB read-only):**
> **[https://radar-emendas.streamlit.app/](https://radar-emendas.streamlit.app/)**

**Por [Bruno Morimoto](https://www.linkedin.com/in/bruno-morimoto-329844250)** · [LinkedIn](https://www.linkedin.com/in/bruno-morimoto-329844250) · [GitHub](https://github.com/BrunoMorimoto/radar-emendas)

Plataforma ponta a ponta de **engenharia de dados, detecção de anomalias, NLP em português, grafos societários, inferência causal e otimização prescritiva** construída sobre dados oficiais do orçamento público brasileiro (**Emendas Parlamentares e *Emendas Pix***, 2020–presente).

Projetado como um **cockpit analítico em 2 camadas**: a superfície traduz achados estatísticos para cidadãos e jornalistas em linguagem clara, enquanto os bastidores e painéis expansíveis expõem Modified Z-Scores estratificados por porte, explicações SHAP, PageRank e comunidades de Louvain, estimativas TWFE Event-Study / RDD e modelos matemáticos HiGHS (MILP e LP) para auditores e cientistas de dados.

> [!IMPORTANT]
> **Cautela Metodológica:** Scores de atipicidade, alertas cadastrais (RFB/QSA), centralidade em grafos, sanções administrativas (CEIS/TCU/MTE) e menções na imprensa (OSINT) servem exclusivamente para **priorização investigativa e controle social** — **nunca** equivalem a sentença judicial ou prova de dolo/fraude.

---

## Principais Achados Empíricos (Dados Oficiais Reais, 2020–2025)

Todas as métricas abaixo foram materializadas diretamente de **fontes públicas oficiais brasileiras** (além de espelhos públicos do OpenSanctions BR e clipping OSINT verificado) em camadas locais **Parquet + DuckDB** e validadas por **31 controles automatizados de qualidade (`PASS`, `0` alertas, `0` falhas)**:

| Frente Analítica | Achado Verificado | Cobertura & Escopo |
|---|---|---|
| **Volume & Crescimento** | **R$ 40,77 bi** rastreados em **5.504 municípios**; *Emendas Pix* cresceram **14,7×** entre 2020 e 2025 | `48.229` planos Transferegov Pix (`96,91%` IBGE) + `40.732` emendas CGU + `547.336` pagamentos a favorecidos |
| **Clareza dos Planos (NLP)** | **74,7%** (`77.792` de `104.128` textos reais) classificados como pouco detalhados ou genéricos (`vagueness_index >= 50`) | `106.664` planos de trabalho unificados (`100%` com texto) + `500` contratos PNCP |
| **Desconexão Eleitoral (TSE)** | **R$ 1,08 bi** enviados por **180 parlamentares individuais** para **920 municípios** onde tiveram **0 votos** | `1.943.562` linhas municipais do TSE (`93,68%` de resolução dos autores individuais) |
| **Outliers Estratificados** | **36 municípios** (`57` coortes município×ano, **R$ 972,8 mi**) muito acima (`|Z| >= 3,5`) de cidades do mesmo porte | `26.177` coortes município×ano em `5` faixas populacionais do IBGE |
| **Grafo Societário & Campanhas** | **94 de 1.900** maiores empresas privadas (**80,31%** do volume pago a CNPJs privados — **R$ 22,40 bi** de **R$ 27,89 bi**) têm vínculo direto ou via sócios (QSA) com campanhas de 2022 | `21.327` arestas (`15` comunidades Louvain), `28.083` CNAEs (primário + secundários) |
| **Sanções Oficiais & Cronologia (CEIS/TCU/MTE)** | **1.790 CNPJs privados sancionados** (**R$ 1,94 bi**): pelo **mês real de pagamento (`payment_year_month`)**, **4 empresas do TCU** receberam **R$ 7,69 mi durante inidoneidade** (inclusive Restos a Pagar) e **411 no CEIS/CGU** receberam **R$ 112,62 mi após já listadas** — totalizando **R$ 120,31 mi** com sanção ativa/listada (`9` TCU + `1` MTE foram sancionadas após os repasses) | `9.984` sanções corporativas via OpenSanctions BR (`br_ceis`, `br_tcu_debarred`, `br_slavery`) + `19.781` repasses mensais cruzados |
| **9 Alertas Cadastrais (RFB/QSA)** | Entre os **1.900** maiores fornecedores: **27** com `INAPTA`/`SUSPENSA` (**1** paga já `INAPTA`; **26** após os repasses, incl. suspensões judiciais), **53** abertas há `<= 2 anos` no 1º pagamento, **145** com sócio compartilhado QSA já ativo antes do 1º repasse (`entry_date`), **214** clusters de sócio mascarado, **60** endereços e **61** telefones compartilhados entre raízes distintas, **78** ME/EPP guarda-chuva (`30+` CNAEs), **355** com parlamentar único (`>= R$ 2 mi`) e **30** com repasse `>= 50×` capital | Heurísticas baseadas em Lei 14.133/2021 (Art. 69 § 4º), TCU ALICE, CGU, OCP, OCDE e Fazekas/GTI |
| **Impacto Causal & Matriz de Eficiência** | Sem ganho causal médio comprovado no curto prazo (`p >= 0,05`); na matriz estratificada por porte e IDHM, **418 municípios** alcançam **Alta Conversão** vs. **276 em Baixa Conversão + Alerta** (`46` com fornecedores sancionados) | `6` indicadores longitudinais (`44.536` linhas, `99,98%` dos municípios) + **IDHM 2010** (`5.565` cidades), `84` CATEs, `58` pontos Event-Study e `8` modelos RDD |
| **Clipping OSINT (Imprensa & Controle)** | **10 menções verificadas** de alta precisão em relatórios de órgãos de controle e veículos jornalísticos | `164` notícias coletadas via Google News RSS (`pt-BR`) em `32` alvos prioritários com filtro anti-homônimo e antiruído |
| **Otimização Prescritiva (HiGHS)** | Carteiras prontas de auditoria (**MILP**) e realocação contrafactual (**LP**) mantendo **100% do orçamento federal** (`R$ 0,00` de variação líquida) | `3` planos MILP (horas × pisos regionais) + `3` cenários LP em `4.261` municípios |

---

## Painel Interativo (5 Abas)

O cockpit em Streamlit ([streamlit_app.py](streamlit_app.py) / [app.py](src/radar_emendas/dashboard/app.py)) foi modularizado em [`src/radar_emendas/dashboard/tabs/`](src/radar_emendas/dashboard/tabs/) (um módulo por aba + painel do parlamentar, mantendo `views.py` como fachada de compatibilidade) e consome exclusivamente a camada de serviços desacoplada em Pydantic (`analytics/`), mantendo todo o SQL fora do código de interface e operando também em modo nuvem com snapshot web read-only (`data/published/radar_emendas_web.duckdb`, `42,26 MB`, `25` tabelas).

1. **Para onde vai o dinheiro?** — Vitrine interativa com **4 casos em destaque** (cruzando cronologia de sanções, alertas societários e eficiência municipal), mapa coroplético nacional clicável por UF e município, dossiê completo da cidade (com selo de eficiência, menções OSINT e botões para abrir o **Dossiê do Parlamentar** fechando o triângulo **Cidade ↔ Fornecedor ↔ Parlamentar**), busca global unificada e explosão das Emendas Pix desde 2020.
2. **Quem recebe os contratos?** — Painel unificado com cronologia real (**Antes / Durante vs. Pós-pagamento**), explicação do **ponto cego das Emendas Pix** no dado federal, filtro rápido `"Pago já sancionado"`, cobertura de **80,31%** do volume privado enriquecido na Receita Federal, linha do tempo individual do fornecedor, **9 alertas da literatura**, vínculos TSE de 2022 e clipping OSINT.
3. **O dinheiro melhora a cidade?** — Avaliação causal de **6 indicadores oficiais** (IDEB Anos Iniciais/Finais, Mortalidade Infantil DATASUS, Riqueza por habitante/PIB IBGE, Emprego Formal e Salário Médio CEMPRE), **Matriz de Eficiência Estratificada** (*Onde o Pix funcionou vs. Onde virou alerta*), gráficos Event-Study/CATE/RDD e exemplos contrastantes clicáveis.
4. **Onde auditar e realocar?** — `3` propostas prontas de auditoria (**MILP** com restrição de horas e cotas regionais), `3` propostas prontas de realocação orçamentária contrafactual (**LP** com conservação exata do orçamento) e simulador interativo personalizado.
5. **Bastidores & Auditoria** — Diagrama Sankey interativo do pipeline Medallion, explicação visual dos **6 motores analíticos**, **Validação Empírica (Lift)** (`Top 10%` vs. taxa base: **1,78×** para municípios com fornecedor sancionado, **2,39×** para `baixa_conversao_alerta` e **1,30×** para PageRank vs. pagos já sancionados), auditoria completa dos **31 controles automatizados** e limitações metodológicas.

| Panorama Nacional & Achados | Rede de Fornecedores & Campanhas |
|---|---|
| ![Aba 1 Panorama Nacional](docs/assets/tab1_overview.png) | ![Aba 2 Fornecedores](docs/assets/tab2_suppliers.png) |
| **Impacto Causal & Contrafactual** | **Auditoria de Dados & Bastidores** |
| ![Aba 3 Impacto Causal](docs/assets/tab3_causal_impact.png) | ![Aba 4 Auditoria](docs/assets/tab4_quality_audit.png) |

---

## Arquitetura Medallion & Fluxo Analítico

```mermaid
flowchart LR
    subgraph Sources["Fontes Públicas, Sanções & OSINT"]
        S1["IBGE & Câmara/Senado"]
        S2["Transferegov (Pix & Planos)"]
        S3["CGU Portal da Transparência"]
        S4["TSE (Votos & Campanhas 2022)"]
        S5["PNCP & Receita Federal (QSA/CNAE)"]
        S6["INEP IDEB & DATASUS & CEMPRE"]
        S7["OpenSanctions BR & Google News RSS"]
    end

    subgraph Medallion["Lakehouse Local Auditável (Parquet + DuckDB)"]
        R["raw/ (arquivos auditados + SHA-256 + GeoJSON)"]
        ST["staging/ (Parquet tipado, IBGE 7 dígitos, CNPJ 14 dígitos)"]
        MA["marts/ (dim_* e fct_*)"]
        FE["features/ (scores ML, NLP, grafos, causal, LP e Onda 5)"]
        PUB["published/ (snapshot web 42,26 MB, 25 tabelas + GeoJSON)"]
        R --> ST --> MA --> FE --> PUB
    end

    subgraph Services["Camada de Serviços Desacoplada"]
        AN["analytics/ (metrics.py, services.py) + 31 Checagens DQ"]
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

## Motor Analítico em 5 Ondas

1. **Onda 1 — Core, Anomalias Estratificadas, Desconexão Eleitoral & Auditoria MILP:**
   - Transformação `log1p(valor per capita)` e **Modified Z-Score (MAD)** estritamente dentro de coortes `(source_system, fiscal_year, population_tier)`, Isolation Forest por ano fiscal + explicabilidade **TreeSHAP**, cruzamento de votos TSE por município×parlamentar e otimização binária **MILP** (`scipy.optimize.milp`).
2. **Onda 2 — NLP em Planos de Trabalho (PT-BR) & Contratações Públicas (PNCP):**
   - Rubrica de especificidade (`0..5`) e vagueza (`0..100`) avaliando meta mensurável, localização, escopo/custo unitário e prazo (filtrando textos vazios via `is_placeholder_text`), classificação temática e dispersão de preços unitários com TF-IDF + HDBSCAN.
3. **Onda 3 — Grafo Societário & Campanhas Eleitorais:**
   - Grafo direcionado em `igraph` (PageRank, detecção de comunidades Louvain, menor caminho até doadores/fornecedores de campanha 2022) e similaridade semântica TF-IDF de n-gramas de caracteres contra **todos** os CNAEs da empresa (primário + secundários, usando o `max`).
4. **Onda 4 — Inferência Causal & Simulador Contrafactual:**
   - **Event-Study TWFE DiD** com erros-padrão clusterizados por município (`CR1`) e teste conjunto de Wald para tendências paralelas, **CATE estratificado** (porte IBGE, macrorregião e **faixa de IDHM 2010**), **RDD local linear** em disputas para prefeito decididas por até `±10 p.p.` em 2020 (kernel triangular, `HC1`) e programação linear (**LP HiGHS**) conservando 100% do orçamento federal.
5. **Onda 5 — Sanções Oficiais, 9 Alertas da Literatura RFB/QSA, Matriz de Eficiência & Clipping OSINT:**
   - Cruzamento automatizado de CNPJs privados com espelhos do **OpenSanctions BR** (`br_ceis`, `br_tcu_debarred`, `br_slavery`) com verificação de janela temporal e deduplicação financeira; expansão para **9 bandeiras de alerta RFB/QSA** referenciadas na literatura (`INAPTA`/`SUSPENSA` separada de `BAIXADA`, endereço e telefone compartilhados apenas entre raízes `cnpj[:8]` distintas, ME/EPP guarda-chuva `30+` CNAEs, parlamentar único `>= R$ 2 mi`, clusters QSA por CPF mascarado, capital incompatível `>= 50×`, empresa jovem `<= 2 anos` e sanção oficial); **Matriz de Eficiência Municipal** comparando evolução social vs. pares do mesmo porte/IDHM; e **OSINT Media Clipping** em veículos confiáveis e órgãos de controle com filtro anti-homônimo e descarte de ruído.

---

## Salvaguardas Metodológicas & Limitações Conhecidas

- **Zero distorção por porte e zero vazamento temporal:** Municípios pequenos têm valores per capita naturalmente maiores; todos os scores são comparados exclusivamente dentro da mesma faixa populacional do IBGE e do mesmo ano fiscal/regime regulatório.
- **Higiene em CPFs mascarados do QSA (`***123456**`):** A Receita Federal mascara CPFs de sócios. Nunca cruzamos apenas pelo nome — exigimos os **6 dígitos centrais + nome normalizado** e registramos `match_confidence` em cada aresta do grafo.
- **Avaliação multi-CNAE completa:** A aderência textual entre o plano/contrato e o ramo da empresa considera **todos os `28.083` CNAEs** (primário + secundários) das `1.900` empresas enriquecidas.
- **Prazos municipais do PNCP:** Pela Lei 14.133/2021 (Art. 176), municípios com até 20 mil habitantes têm prazo até 2027 para publicar contratos no PNCP; a ingestão utiliza a janela `/atualizacao` focada nos entes obrigados.
- **Cobertura privada, ponto cego do Pix e horizonte causal:** Na base federal da CGU/Transferegov, as **Emendas Pix (Transferências Especiais)** param no CNPJ da Prefeitura — o governo federal não rastreia qual empresa foi contratada na ponta. Os cruzamentos privados cobrem os **1.900 maiores CNPJs privados** de emendas com favorecido identificável (`80,31%` do volume privado). As séries de IDEB e mortalidade vão até `2023`/`2022` — efeito nulo no curto prazo é um achado empírico válido e não descarta efeitos futuros.
- **Cronologia rigorosa (Restos a Pagar & foto RFB):** `42,5%` das linhas da CGU correspondem a Restos a Pagar pagos anos após o ano fiscal de origem; por isso a cronologia compara o mês real de pagamento (`payment_year_month`) contra as datas oficiais de sanção e o limite inferior (`first_seen`–`last_seen`) no CEIS. Repasses durante sanção podem decorrer de contratos firmados antes da penalidade, e atributos cadastrais atuais da RFB (endereço, telefone, capital e CNAEs) refletem a foto atual da base sem histórico retroativo.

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

# 5. Validar os 31 controles automatizados de qualidade
uv run radar-emendas validate --strict

# 6. Executar suíte de testes (57 testes) e linter
uv run pytest -v
uv run ruff check

# 7. Atualizar mensalmente o snapshot web (sanções, OSINT e parlamentares) de forma atômica
uv run radar-emendas refresh-web
```

### Atualização Mensal Gratuita (GitHub Actions)

O repositório inclui o motor atômico [`refresh_cloud.py`](src/radar_emendas/processing/refresh_cloud.py) (comando `uv run radar-emendas refresh-web`) e o template pronto em [`docs/workflows/monthly_refresh.yml`](docs/workflows/monthly_refresh.yml) (`cron: "0 9 10 * *"`, todo dia 10 às 06:00 BRT — após os lotes da Lista Suja do MTE nos dias 6–9 e picos do CEIS no início do mês — além de execução manual `workflow_dispatch`). Ele atualiza sanções oficiais (OpenSanctions BR), clipping OSINT (Google News RSS) e cadastro de parlamentares (Câmara/Senado) em cópia temporária, valida integridade e teto de `80 MB`, move atomicamente para `data/published/radar_emendas_web.duckdb` e exibe a data `Atualizado em DD/MM/AAAA` no rodapé do painel.

### Publicação no Streamlit Community Cloud

O repositório já inclui o ponto de entrada [streamlit_app.py](streamlit_app.py), dependências enxutas em [requirements.txt](requirements.txt), tema em [.streamlit/config.toml](.streamlit/config.toml) e snapshot publicado (`42,26 MB`, `25` tabelas, incl. `marts.dim_parliamentarians`) + malhas GeoJSON em `data/published/`:

- **Repository:** `BrunoMorimoto/radar-emendas`
- **Branch:** `main`
- **Main file path:** `streamlit_app.py`
- **Python version (Advanced settings):** `3.12`

<details>
<summary>Comandos completos para reconstrução das 5 Ondas a partir do zero</summary>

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
uv run radar-emendas ingest --source wave5
uv run radar-emendas build-wave5
uv run radar-emendas validate --strict
uv run radar-emendas export-snapshot
```

</details>

---

## Autor

**Bruno Morimoto** — [LinkedIn](https://www.linkedin.com/in/bruno-morimoto-329844250) · [GitHub](https://github.com/BrunoMorimoto/radar-emendas)

## Licença

Distribuído sob a licença [MIT](LICENSE).
