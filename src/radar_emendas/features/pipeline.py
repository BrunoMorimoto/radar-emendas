"""End-to-end Wave 1 feature materialization and stratified atypicality scoring pipeline."""

from __future__ import annotations

import logging

import polars as pl

from radar_emendas.config import Settings
from radar_emendas.features.builder import (
    build_municipality_year_features,
    compute_electoral_disconnect,
)
from radar_emendas.modeling.anomaly import score_municipality_atypicality
from radar_emendas.processing.database import DuckDBManager

logger = logging.getLogger(__name__)


def _table_exists(db_manager: DuckDBManager, schema_name: str, table_name: str) -> bool:
    rows = db_manager.query_fetchall(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = ? AND table_name = ?
        """,
        [schema_name, table_name],
        read_only=False,
    )
    return bool(rows)


def run_wave1_scoring_pipeline(
    settings: Settings,
    *,
    use_shap: bool = True,
) -> dict[str, int]:
    """Compute Wave 1 features, electoral disconnect, and atypicality scores into DuckDB."""
    settings.ensure_directories()
    db_manager = DuckDBManager(settings.duckdb_path)
    db_manager.initialize()

    if not _table_exists(db_manager, "marts", "fct_municipality_year_funding"):
        raise RuntimeError(
            "Mart `marts.fct_municipality_year_funding` not found. Run `build-marts` first."
        )

    funding_df = db_manager.query_polars("SELECT * FROM marts.fct_municipality_year_funding")
    has_author_mart = _table_exists(db_manager, "marts", "fct_author_municipality_year")
    author_df = (
        db_manager.query_polars("SELECT * FROM marts.fct_author_municipality_year")
        if has_author_mart
        else None
    )

    counts: dict[str, int] = {}
    scored_authors: pl.DataFrame | None = None
    if author_df is not None and not author_df.is_empty():
        scored_authors = compute_electoral_disconnect(author_df)
        author_parquet = settings.features_dir / "author_electoral_disconnect.parquet"
        scored_authors.write_parquet(author_parquet)
        with db_manager.connect() as conn:
            conn.execute(
                """
                CREATE OR REPLACE TABLE features.author_electoral_disconnect AS
                SELECT * FROM read_parquet(?)
                """,
                [str(author_parquet)],
            )
        counts["features.author_electoral_disconnect"] = scored_authors.height

    feature_df = build_municipality_year_features(funding_df, scored_authors)
    scored_muni_df = score_municipality_atypicality(
        feature_df,
        random_seed=settings.random_seed,
        use_shap=use_shap,
    )
    muni_parquet = settings.features_dir / "municipality_year_scored.parquet"
    scored_muni_df.write_parquet(muni_parquet)

    with db_manager.connect() as conn:
        conn.execute(
            """
            CREATE OR REPLACE TABLE features.municipality_year_scored AS
            SELECT * FROM read_parquet(?)
            """,
            [str(muni_parquet)],
        )
    counts["features.municipality_year_scored"] = scored_muni_df.height
    logger.info("Materialized Wave 1 feature & atypicality tables: %s", counts)
    return counts
