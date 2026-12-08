# radar-emendas

Analytical, Machine Learning, graph, causal inference, and prescriptive decision platform for investigating **Brazilian parliamentary amendments** and **Emendas Pix** (Transferencias Especiais, 2020–present).

> **Methodological Note:** Statistical anomaly, network centrality, and price dispersion metrics quantify **statistical atypicality** relative to stratified peers—they are prioritization signals for audit and research, **not** legal proof of wrongdoing.

## Implemented 4-Wave Architecture

All raw snapshots, cleaned Parquet tables, analytical marts, and temporal feature stores stay local and auditable in **DuckDB + Parquet** (`data/raw` -> `data/staging` -> `data/marts` -> `data/features`).

1. **Wave 1 — Core, Stratified Anomalies, Electoral Disconnect & Audit MILP:**
   - Sources: IBGE, Camara/Senado, Transferegov (*Emendas Pix*), CGU (Emendas + PorFavorecido), TSE (Municipal Votes).
   - Outputs: Stratified `log1p` Modified Z-Score (MAD), annual cohort Isolation Forest + SHAP drivers, electoral disconnect (*Emendas sem Voto*), and binary MILP audit portfolio optimizer (`scipy.optimize.milp`).
2. **Wave 2 — PT-BR NLP on Workplans & Public Procurement (PNCP):**
   - Sources: Transferegov Special Transfer workplans/executors, CGU workplans, PNCP contracts (`/contratos/atualizacao` & per-CNPJ).
   - Outputs: Specificity/vagueness scoring, thematic classification, structured unit/quantity extraction, and HDBSCAN unit-price dispersion alerts (`features.municipality_risk_profile`).
3. **Wave 3 — Corporate & Electoral Campaign Network Graph:**
   - Sources: Receita Federal CNPJ/QSA/all-CNAEs (`BrasilAPI`) + TSE campaign finance (`receitas`/`despesas`).
   - Outputs: Probabilistic entity resolution with masked CPF hygiene (`partner_cpf_middle6` + normalized name, carrying `match_confidence`), induced `igraph` PageRank/Louvain communities, shortest paths to donors, and multi-CNAE semantic alignment (`max_cnae_cosine_similarity`).
4. **Wave 4 — Causal Inference & Counterfactual Policy Simulation:**
   - Sources: INEP IDEB (`2017–2023`) and DATASUS Infant Mortality (`2018–2022`) via IBGE Pesquisas API.
   - Outputs: Two-Way Fixed-Effects Event-Study DiD with municipality-clustered SEs (`CR1`) and joint Wald pre-trend tests, stratified CATE, Close-Elections sharp RDD estimator, and linear-programming counterfactual budget reallocation simulator.

## Decoupled Service & API Layer

- **`analytics/` (`metrics.py`, `services.py`)**: Framework-independent Pydantic services consumed by the CLI, the **FastAPI** REST layer (`src/radar_emendas/api/app.py`), and the upcoming **Streamlit** UI.
- **Data Quality Controls (`processing/quality.py`)**: `validate --strict` enforces 25 automated controls across raw SHA-256 checksums, primary keys, IBGE/TSE reconciliation, model bounds, graph/CNAE coverage, causal CI integrity, and budget conservation.

## Quickstart

Requires **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**.

```powershell
# 1. Install dependencies (including ML/graph stack)
uv sync --group dev --group ml

# 2. Optional environment template (CGU_API_KEY)
Copy-Item .env.example .env

# 3. Run the 4-wave Medallion pipeline & strict validation
uv run radar-emendas init-db
uv run radar-emendas ingest --source all
uv run radar-emendas build-wave1
uv run radar-emendas ingest --source transferegov_workplans
uv run radar-emendas ingest --source pncp --pncp-mode atualizacao --pncp-start 20241001 --pncp-end 20241001 --pncp-max-pages 4
uv run radar-emendas build-wave2
uv run radar-emendas ingest --source wave3 --rfb-top-n 50 --election-years 2022
uv run radar-emendas build-wave3
uv run radar-emendas ingest --source wave4
uv run radar-emendas build-wave4
uv run radar-emendas validate --strict

# 4. Run FastAPI REST service (OpenAPI docs at http://127.0.0.1:8000/docs)
uv run radar-emendas api --port 8000
```

## Verification

```powershell
uv run pytest -v
uv run ruff check
```
