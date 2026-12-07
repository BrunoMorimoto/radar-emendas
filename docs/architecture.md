# Architecture & Methodology — `radar-emendas`

## 1. Medallion Data Architecture

All data stays local and auditable using **DuckDB** and **Parquet**:

| Layer | Path | Purpose |
| :--- | :--- | :--- |
| **Raw** | `data/raw/` | Immutable snapshots downloaded from official sources with SHA-256 hash and fetch timestamp. |
| **Staging** | `data/staging/` | Cleaned, normalized Parquet (7-digit IBGE codes, 14-digit CNPJs, ISO dates, numeric BRL). |
| **Marts** | `data/marts/` | Curated analytical tables and `radar_emendas.duckdb`. |
| **Features** | `data/features/` | Fiscal-year-safe feature store feeding anomaly, graph, NLP, causal, and prescriptive models. |

## 2. Official Public Data Sources

- **Portal da Transparencia (CGU):** Consolidated parliamentary amendments (2020–present; bulk downloads + optional REST API via `CGU_API_KEY`).
- **Transferegov.br:** Special Transfers (*Emendas Pix*) — action plans, workplans, execution status, and management reports.
- **Camara dos Deputados & Senado Federal:** Legislator registry, party affiliation, state (`UF`), and legislatures.
- **IBGE:** 7-digit municipality codes, population estimates, GDP per capita, and socioeconomic indicators.
- **TSE:** Municipal vote totals per candidate/legislator and campaign donor/supplier records.
- **PNCP & State TCEs:** Municipal procurement, contracts, and unit prices.
- **Receita Federal (CNPJ / QSA):** Company opening date, share capital, primary + secondary CNAEs, and partner registry (with masked CPFs).
- **DATASUS & INEP (IDEB):** Health and education outcome indicators for causal impact evaluation.

## 3. Incremental 4-Wave Roadmap

1. **Wave 1 — Core, Stratified Anomalies, Electoral Disconnect & Prescriptive v1:**
   - Sources: CGU + Transferegov + IBGE + Camara/Senado + TSE (Votes).
   - Deliverables: Stratified `log1p` Modified Z-Score (MAD), annual cohort Isolation Forest + SHAP surrogate, "Emendas sem Voto" electoral disconnect index, and MILP audit optimizer (`scipy.optimize.milp`).
2. **Wave 2 — NLP on Workplans & Procurement (PNCP):**
   - Sources: Transferegov Workplans + PNCP.
   - Deliverables: Workplan vagueness/specificity index, thematic classification, structured unit/quantity extraction, and HDBSCAN unit-price dispersion alerts.
3. **Wave 3 — Corporate & Campaign Finance Graph:**
   - Sources: Receita Federal (CNPJ + QSA + all CNAEs filtered via DuckDB) + TSE (Donors/Suppliers).
   - Deliverables: Probabilistic entity resolution (`match_confidence`), induced subgraph (`igraph`), Louvain communities, PageRank centrality, shortest paths, and `max(cos_sim(object, all_CNAEs))`.
4. **Wave 4 — Causal Inference & Allocative Policy Simulation:**
   - Sources: DATASUS + INEP (IDEB).
   - Deliverables: Staggered Event-Study DiD (`t-3..t+2` pre-trend checks), Close-Elections RDD, heterogeneous treatment effects (CATE), and counterfactual reallocation simulator.

## 4. Methodological Safeguards

- **Statistical atypicality != legal wrongdoing:** Every score must be presented with peer-group context, SHAP/feature decomposition, and clear disclaimers.
- **Zero temporal leakage:** All normalization, feature windows, and train/validation splits respect fiscal-year boundaries.
- **CNAE secondary coverage:** Semantic mismatch checks must evaluate primary and all secondary CNAEs (`max` cosine similarity).
- **Entity resolution uncertainty:** Masked QSA CPFs must never be hard-joined on name alone; edges store explicit confidence scores.
