"""DuckDB database lifecycle and Medallion schema manager."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

logger = logging.getLogger(__name__)

MEDALLION_SCHEMAS: tuple[str, ...] = ("raw", "staging", "marts", "features")


class DuckDBManager:
    """Manages local DuckDB connections and Medallion schema initialization."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def connect(self, *, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        """Open a managed DuckDB connection."""
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = duckdb.connect(str(self.db_path), read_only=read_only)
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self) -> list[str]:
        """Create Medallion schemas and audit metadata table idempotently."""
        with self.connect() as conn:
            for schema_name in MEDALLION_SCHEMAS:
                conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema_name}")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS raw.ingestion_audit (
                    source_name VARCHAR NOT NULL,
                    source_url VARCHAR NOT NULL,
                    local_path VARCHAR NOT NULL,
                    fiscal_year INTEGER,
                    sha256 VARCHAR NOT NULL,
                    size_bytes BIGINT NOT NULL,
                    fetched_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            rows = conn.execute(
                """
                SELECT schema_name
                FROM information_schema.schemata
                WHERE schema_name IN ('raw', 'staging', 'marts', 'features')
                ORDER BY schema_name
                """
            ).fetchall()
        schemas = [row[0] for row in rows]
        logger.info("Initialized DuckDB at %s with schemas: %s", self.db_path, schemas)
        return schemas

    def query_fetchall(
        self,
        sql: str,
        params: list[Any] | tuple[Any, ...] | None = None,
        *,
        read_only: bool = True,
    ) -> list[tuple[Any, ...]]:
        """Execute a parameterized SQL query and return all rows."""
        with self.connect(read_only=read_only) as conn:
            cursor = conn.execute(sql, params or [])
            return cursor.fetchall()

    def query_polars(
        self,
        sql: str,
        params: list[Any] | tuple[Any, ...] | None = None,
        *,
        read_only: bool = True,
    ) -> pl.DataFrame:
        """Execute a parameterized SQL query and return a Polars DataFrame."""
        with self.connect(read_only=read_only) as conn:
            relation = conn.sql(sql, params=params) if params else conn.sql(sql)
            arrow_table = relation.to_arrow_table()
            result = pl.from_arrow(arrow_table)
            assert isinstance(result, pl.DataFrame)
            return result
