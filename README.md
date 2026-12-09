# radar-emendas

End-to-end **data engineering, anomaly detection, PT-BR NLP, network graph, causal inference, and prescriptive optimization** platform built on official Brazilian public budget data (**Parliamentary Amendments & *Emendas Pix***, 2020–present).

Designed as a **2-layer analytical cockpit**: surface views translate statistical findings into plain Portuguese for citizens and journalists, while collapsible technical drawers expose peer-stratified Z-Scores, SHAP drivers, PageRank/Louvain metrics, TWFE Event-Study / RDD estimates, and HiGHS linear programming models for auditors and data scientists.

> [!IMPORTANT]
> **Methodological Caution:** Anomaly scores, graph centrality, and electoral-disconnect metrics identify **statistical atypicality** relative to stratified peer cohorts for investigative prioritization — they are **never** legal proof of fraud or wrongdoing.

---

## Key Empirical Findings (Real Official Data, 2020–2025)

All metrics below were materialized directly from 8 official Brazilian public sources into local **DuckDB + Parquet** marts and verified via **26 automated quality checks (`PASS`, `0 warnings`, `0 failures`)**:

| Front | Verified Finding | Coverage & Scope |
|---|---|---|
| **Budget Volume & Growth** | **R\$ 40.77B** tracked across **5,504 municipalities**; *Emendas Pix* grew **14.7×** (R\$ 554.4M in 2020 → R\$ 8.12B in 2025) | Transferegov Pix (`48,229` plans) + CGU Amendments (`40,734`) + `547,336` payments |
| **Workplan Clarity (NLP)** | **74.7%** (`77,792` of `104,128` real texts) score as low-detail / generic (`vagueness_index >= 50`) | `106,664` unified workplans (`100%` text coverage) + `500` PNCP contracts |
| **Electoral Disconnect** | **R\$ 1.08B** sent by **180 individual parliamentarians** to **920 municipalities** where they received **0 votes** | `1,943,562` TSE municipal vote rows (`94.55%` author resolution) |
| **Stratified Outliers** | **36 municipalities** (`57` municipality×year cohorts, **R\$ 972.8M**) deviate strongly (`\|Z\| >= 3.5`) from same-size peers | `26,177` municipality×year cohorts across `5` IBGE population tiers |
| **Corporate & Campaign Graph** | **4 of 150** top corporate recipients (**R\$ 9.85B** sample) have direct or QSA partner links to **2022 TSE campaigns** | `4,673` edges (`9` Louvain communities), `2,280` RFB primary + secondary CNAEs |
| **Causal Impact (Short-Term)** | No statistically significant short-term IDEB or infant-mortality gain vs. matched peers (`high_pix_2021_exposure`, `p >= 0.05`) | `34,296` outcome rows (`99.96%` of Brazil) + `5,393` 2020 mayoral elections (RDD) |

---

## Interactive Cockpit Showcase

The Streamlit cockpit ([app.py](src/radar_emendas/dashboard/app.py)) consumes the framework-independent Pydantic service layer (`analytics/`) — keeping SQL strictly outside UI code so FastAPI and Streamlit share identical business logic.

| 1. Where the Money Goes (National Map + 4 Findings) | 2. Corporate Recipients & 2022 Campaign Network |
|---|---|
| ![Tab 1 Overview](docs/assets/tab1_overview.png) | ![Tab 2 Suppliers](docs/assets/tab2_suppliers.png) |
| **3. Causal Impact & Counterfactual Reallocation** | **4. Data Audit (26 Checks) & Limitations** |
| ![Tab 3 Causal Impact](docs/assets/tab3_causal_impact.png) | ![Tab 4 Quality Audit](docs/assets/tab4_quality_audit.png) |

---

## Medallion & Analytical Architecture

```mermaid
flowchart LR
    subgraph Sources["8 Official Public Sources"]
        S1["IBGE & Camara/Senado"]
        S2["Transferegov (Pix & Workplans)"]
        S3["CGU Portal da Transparencia"]
        S4["TSE (Votes & 2022 Campaigns)"]
        S5["PNCP & Receita Federal (CNPJ/QSA/CNAE)"]
        S6["INEP IDEB & DATASUS (IBGE API)"]
    end

    subgraph Medallion["Local Auditable Lakehouse (Parquet + DuckDB)"]
        R["raw/ (34 files, SHA-256 checksums)"]
        ST["staging/ (typed Parquet, 7-digit IBGE, 14-digit CNPJ)"]
        MA["marts/ (dim_* and fct_* schemas)"]
        FE["features/ (temporal ML, NLP, graph & causal tables)"]
        R --> ST --> MA --> FE
    end

    subgraph Services["Decoupled Service Layer"]
        AN["analytics/ (metrics.py, services.py) + 26 DQ Checks"]
    end

    subgraph Delivery["Consumers"]
        CLI["CLI (radar-emendas)"]
        API["FastAPI REST (/api/v1/*)"]
        UI["Streamlit Editorial Cockpit"]
    end

    Sources --> R
    FE --> AN
    MA --> AN
    AN --> CLI
    AN --> API
    AN --> UI
```

---

## 4-Wave Analytical Engine

1. **Wave 1 — Core, Stratified Anomalies, Electoral Disconnect & Audit MILP:**
   - Stratified `log1p(amount_per_capita)` Modified Z-Score (MAD) inside `(source_system, fiscal_year, population_tier)` cohorts, per-year Isolation Forest + SHAP explanations, TSE author-municipality zero-vote disconnect, and binary MILP audit portfolio optimization (`scipy.optimize.milp`).
2. **Wave 2 — PT-BR Workplan NLP & Public Procurement (PNCP):**
   - Specificity (`0..5`) and vagueness (`0..100`) rubric checking measurable targets, locations, unit costs, and timelines; policy-theme classification; unit/quantity extraction; and TF-IDF + HDBSCAN unit-price dispersion (`features.municipality_risk_profile`).
3. **Wave 3 — Corporate & Campaign Graph:**
   - Weighted `igraph` PageRank, Louvain community detection, geodesic distance to 2022 campaign donors, and character n-gram TF-IDF alignment across **all** primary + secondary CNAEs (`max_cnae_cosine_similarity`).
4. **Wave 4 — Causal Inference & Counterfactual Policy Simulator:**
   - Two-Way Fixed Effects (TWFE) Event-Study DiD with municipality-clustered `CR1` SEs and joint Wald pre-trend tests, stratified CATE (`population_tier` and `region`), Close-Elections sharp local linear RDD (`±10%` bandwidth, triangular kernel, `HC1` SEs), and budget-conserving counterfactual linear programming (`scipy.optimize.linprog` via HiGHS).

---

## Methodological Safeguards & Known Limitations

- **No small-municipality distortion & zero temporal leakage:** Per-capita transfers are `log1p`-transformed and scored strictly within `(source_system, fiscal_year, population_tier)` cohorts so sparse rural municipalities or regime shifts (`2020` vs `2025`) never distort baselines.
- **Masked QSA CPFs (`***123456**`):** Receita Federal masks partner CPFs; campaign links are never joined by name alone — partner matches require `middle6 + normalized name` and carry an explicit `match_confidence` score on every graph edge.
- **Multi-CNAE evaluation:** Contract text similarity is evaluated as the `max` cosine similarity across a company's primary and **all** secondary CNAEs (`2,280` CNAEs across `150` companies), avoiding false positives on legitimate secondary activities.
- **PNCP municipal threshold:** Under Law 14.133/2021 (Art. 176), municipalities under 20k inhabitants have until 2027 to publish to PNCP; Wave 2 uses `/contratos/atualizacao` snapshots focused on reporting entities.
- **Sample scope & outcome horizon:** The Wave 3 graph covers the top `150` corporate recipients enriched via BrasilAPI/Receita Federal (not the entire national vendor universe), and official INEP IDEB / DATASUS series end in `2023` / `2022` — null short-term causal effects reflect available post-Pix history and do not preclude longer-horizon effects.

---

## Quickstart & Verification

Requires **Python 3.12+** and **[uv](https://docs.astral.sh/uv/)**.

```powershell
# 1. Install runtime + ML/graph + dev dependencies
uv sync --group dev --group ml

# 2. Run the Streamlit editorial cockpit (http://localhost:8501)
uv run streamlit run src/radar_emendas/dashboard/app.py

# 3. Run the FastAPI REST server (OpenAPI docs at http://127.0.0.1:8000/docs)
uv run radar-emendas api --port 8000

# 4. Run automated quality audit (26 strict checks)
uv run radar-emendas validate --strict

# 5. Run tests & linter
uv run pytest -v
uv run ruff check
```

<details>
<summary>Full 4-Wave Data Ingestion & Rebuild Commands (from scratch)</summary>

```powershell
Copy-Item .env.example .env  # Optional CGU_API_KEY
uv run radar-emendas init-db
uv run radar-emendas ingest --source all
uv run radar-emendas build-wave1
uv run radar-emendas ingest --source transferegov_workplans
uv run radar-emendas ingest --source pncp --pncp-mode atualizacao --pncp-start 20241001 --pncp-end 20241004 --pncp-max-pages 4
uv run radar-emendas build-wave2
uv run radar-emendas ingest --source wave3 --rfb-top-n 150 --election-years 2022
uv run radar-emendas build-wave3
uv run radar-emendas ingest --source wave4
uv run radar-emendas build-wave4
uv run radar-emendas validate --strict
```

</details>
