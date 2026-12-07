# Project Rules — `radar-emendas`

## Domain & Methodological Rigor
- This project analyzes Brazilian public budget data (Parliamentary Amendments and *Emendas Pix* / Special Transfers, 2020–present) for investigative analytics, causal evaluation, and prescriptive decision support.
- **Inferential caution is mandatory:** Anomaly detection models identify **statistical atypicality** (deviations from stratified peers), NEVER legal proof of fraud or wrongdoing. Reflect this distinction in code naming, docstrings, metrics, and UI labels (use `atypicality_score`, `risk_priority`, `statistical_outlier` instead of `fraud_flag`).
- **Prevent data leakage:** Always respect fiscal-year temporal boundaries (`year` cohorts and forward-looking temporal splits). Never normalize or train unsupervised/supervised models across regulatory regime shifts without controlling for fiscal year.
- **Stratify before scoring:** Per-capita values in small municipalities have heavy-tailed volatility. Apply `log1p` and stratify by population tier / socioeconomic peer group before computing robust dispersion (Modified Z-Score / MAD, IQR, Isolation Forest).
- **Entity resolution hygiene:** Receita Federal QSA masks partner CPFs (`***123456**`). Never hard-join solely by name; always carry a `match_confidence` score on graph edges.
- **CNAE matching hygiene:** Always evaluate semantic similarity against ALL CNAEs (primary + secondary) of a CNPJ (`max` similarity), never only the primary CNAE.

## Data Architecture (Medallion + Feature Store)
- `data/raw/`: Immutable original files from official sources (CGU, Transferegov, IBGE, TSE, PNCP, Receita Federal, Camara/Senado) with collection metadata and SHA-256 checksums for full auditability.
- `data/staging/`: Cleaned, typed, standardized Parquet files (7-digit IBGE municipality codes, normalized 14-digit CNPJs, ISO dates, numeric BRL values).
- `data/marts/`: Analytical DuckDB database and Parquet marts.
- `data/features/`: Reproducible temporal feature tables feeding ML, graph, NLP, causal, and prescriptive modules.

## Engineering Conventions
- Write all code, identifiers, schemas, docstrings, and Git commits in English.
- Keep `analytics/` decoupled from `dashboard/` so a future FastAPI layer can consume the exact same services.
- Never hardcode secrets or API keys; read via `radar_emendas.config.Settings`.
- Always use parameterized SQL queries in DuckDB.
- Run `uv run pytest` and `uv run ruff check` after every change.
