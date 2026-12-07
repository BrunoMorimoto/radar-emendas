# radar-emendas

Analytical, Machine Learning, causal inference, and prescriptive decision platform for investigating **Brazilian parliamentary amendments** and **Emendas Pix** (Transferencias Especiais, 2020–present).

> **Methodological Note:** Statistical anomaly and risk scores measure **statistical atypicality** relative to stratified peers—they are prioritization signals for audit and research, **not** legal proof of wrongdoing.

## Architecture Overview

- **Storage (Medallion + Feature Store):** Local DuckDB + Parquet (`data/raw` -> `data/staging` -> `data/marts` -> `data/features`) keeping immutable raw files for full auditability.
- **5 Analytical Fronts:**
  1. **Graph Analytics (`modeling/graph.py`):** Directed weighted network (`Parliamentarian -> Amendment -> Municipality/NGO -> Contract -> Supplier -> QSA/TSE`) with entity-resolution confidence and induced subgraphs.
  2. **Anomaly Detection & XAI (`modeling/anomaly.py`):** Population/socioeconomic stratification, `log1p` Modified Z-Score (MAD), cohort-aware Isolation Forest/LOF ensembles, and SHAP surrogate explanations.
  3. **NLP & LLMs (`modeling/nlp.py`):** Workplan specificity scoring, thematic classification, `max(cos_sim(object, all_CNAEs))`, and structured unit-price dispersion via HDBSCAN.
  4. **Causal Inference (`modeling/causal.py`):** Staggered Event-Study DiD, Close-Elections RDD, and CATE estimation on health/education indicators.
  5. **Prescriptive Optimization (`prescriptive/optimizer.py`):** Mixed-Integer Linear Programming (`scipy.optimize.milp`) for optimal audit portfolio selection under capacity/regional constraints and counterfactual allocation simulations.
- **Consumption:** Decoupled `analytics/` service layer powering a `Streamlit` dashboard, `Typer` CLI, and `JupyterLab` notebooks (ready for a future `FastAPI` layer).

See [`docs/architecture.md`](docs/architecture.md) for the full 4-wave roadmap and official data sources.

## Quickstart

Requires **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**.

```powershell
# 1. Install core + dev + JupyterLab dependencies
uv sync --group dev --group notebooks

# 2. Optional: install ML, causal inference, or NLP dependency groups when needed
uv sync --group dev --group notebooks --group ml --group causal

# 3. Copy environment template (optional CGU API key)
Copy-Item .env.example .env

# 4. Initialize Medallion directories and DuckDB schemas
uv run radar-emendas init-db
uv run radar-emendas status

# 5. Launch JupyterLab or Streamlit dashboard
uv run jupyter lab
uv run radar-emendas dashboard
```

## Verification

```powershell
uv run pytest
uv run ruff check
```
