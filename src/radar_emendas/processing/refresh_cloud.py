"""Free atomic monthly cloud refresh for `data/published/radar_emendas_web.duckdb`.

Refreshes lightweight, open-access public sources directly against a temporary copy of the
published DuckDB snapshot (zero paid servers, zero WAF bypasses):
1. Official sanctions mirrors (OpenSanctions BR: CEIS, TCU Debarred, MTE Lista Suja)
2. OSINT media & control-body clipping (Google News RSS pt-BR)
3. Current parliamentarians registry (Camara dos Deputados & Senado Federal)
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from radar_emendas.config import Settings
from radar_emendas.ingestion.legislature import LegislatureConnector
from radar_emendas.ingestion.osint import OSINTMediaConnector, select_priority_osint_targets
from radar_emendas.ingestion.sanctions import SanctionsConnector
from radar_emendas.processing.database import DuckDBManager
from radar_emendas.processing.osint_wave5 import build_osint_marts
from radar_emendas.processing.sanctions_wave5 import build_sanctions_staging
from radar_emendas.processing.staging import stage_legislature

logger = logging.getLogger(__name__)

MAX_SNAPSHOT_BYTES = 80 * 1024 * 1024


class CloudRefreshSummary(BaseModel):
    """Audit summary returned after refreshing the published cloud snapshot."""

    snapshot_path: str
    refreshed_at: str
    size_mb: float
    sanctions_staged_count: int = 0
    newly_flagged_suppliers_count: int = 0
    osint_mentions_count: int = 0
    parliamentarians_count: int = 0
    sources_updated: list[str] = []
    warnings: list[str] = []


def _table_exists(
    conn: Any,
    schema_name: str,
    table_name: str,
    catalog_name: str | None = None,
) -> bool:
    if catalog_name is not None:
        return bool(
            conn.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_catalog = ? AND table_schema = ? AND table_name = ?",
                [catalog_name, schema_name, table_name],
            ).fetchall()
        )
    return bool(
        conn.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = ? AND table_name = ?",
            [schema_name, table_name],
        ).fetchall()
    )


def _apply_sanctions_delta(
    tmp_db_path: Path,
    staging_db_path: Path,
) -> int:
    """Update sanction flags on the 1,900 enriched suppliers without touching Wave 1-4 marts."""
    newly_flagged = 0
    db_mgr = DuckDBManager(tmp_db_path)
    with db_mgr.connect() as conn:
        if not _table_exists(conn, "features", "supplier_corporate_flags"):
            return 0
        conn.execute("ATTACH ? AS sanc_src (READ_ONLY)", [str(staging_db_path)])
        try:
            if not _table_exists(conn, "staging", "official_sanctions", catalog_name="sanc_src"):
                return 0
            sanc_rows = conn.execute(
                """
                SELECT
                    cnpj,
                    STRING_AGG(DISTINCT registry, ', ' ORDER BY registry) AS regs,
                    MIN(start_date) AS earliest_start,
                    MIN(first_seen_date) AS earliest_fs,
                    MAX(last_seen_date) AS latest_ls
                FROM sanc_src.staging.official_sanctions
                WHERE cnpj IS NOT NULL AND LENGTH(cnpj) = 14
                GROUP BY cnpj
                """
            ).fetchall()
        finally:
            conn.execute("DETACH sanc_src")

        if not sanc_rows:
            return 0

        sanc_map = {str(r[0]): r[1:] for r in sanc_rows}
        flag_rows = conn.execute(
            """
            SELECT cnpj, has_official_sanction, sanction_registries, red_flags_count
            FROM features.supplier_corporate_flags
            """
        ).fetchall()

        updates: list[tuple[str, str | None, int, str]] = []
        for cnpj_raw, had_sanc, _old_regs, red_cnt in flag_rows:
            cnpj = str(cnpj_raw)
            info = sanc_map.get(cnpj)
            if info is None:
                continue
            regs, earliest_start, earliest_fs, _latest_ls = info
            new_red_cnt = int(red_cnt or 0) + (0 if bool(had_sanc) else 1)
            if not bool(had_sanc):
                newly_flagged += 1
            updates.append(
                (
                    str(regs),
                    str(earliest_start) if earliest_start else (
                        str(earliest_fs) if earliest_fs else None
                    ),
                    new_red_cnt,
                    cnpj,
                )
            )

        if updates:
            f_cols = {
                str(r[0])
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'features' AND table_name = 'supplier_corporate_flags'"
                ).fetchall()
            }
            for regs, ref_date, new_cnt, cnpj in updates:
                if "sanction_first_seen_date" in f_cols:
                    conn.execute(
                        """
                        UPDATE features.supplier_corporate_flags
                        SET
                            has_official_sanction = TRUE,
                            sanction_registries = ?,
                            sanction_first_seen_date = COALESCE(sanction_first_seen_date, ?),
                            red_flags_count = ?
                        WHERE cnpj = ?
                        """,
                        [regs, ref_date, new_cnt, cnpj],
                    )
                else:
                    conn.execute(
                        """
                        UPDATE features.supplier_corporate_flags
                        SET
                            has_official_sanction = TRUE,
                            sanction_registries = ?,
                            red_flags_count = ?
                        WHERE cnpj = ?
                        """,
                        [regs, new_cnt, cnpj],
                    )

        if _table_exists(conn, "features", "supplier_sanctions_summary"):
            sum_cols = {
                str(r[0])
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'features' AND table_name = 'supplier_sanctions_summary'"
                ).fetchall()
            }
            if "latest_last_seen_date" in sum_cols:
                for cnpj, info in sanc_map.items():
                    latest_ls = info[3]
                    if latest_ls:
                        conn.execute(
                            """
                            UPDATE features.supplier_sanctions_summary
                            SET latest_last_seen_date = GREATEST(
                                COALESCE(latest_last_seen_date, ?), ?
                            )
                            WHERE cnpj = ?
                            """,
                            [str(latest_ls), str(latest_ls), cnpj],
                        )
    return newly_flagged


def refresh_published_snapshot(
    settings: Settings,
    *,
    sanctions_connector: SanctionsConnector | None = None,
    osint_connector: OSINTMediaConnector | None = None,
    legislature_connector: LegislatureConnector | None = None,
    skip_network: bool = False,
) -> CloudRefreshSummary:
    """Safely refresh volatile public sources on a temp copy of `radar_emendas_web.duckdb`."""
    target_path = settings.published_duckdb_path
    if not target_path.exists():
        raise FileNotFoundError(
            f"Published snapshot not found at {target_path}. Run `export-snapshot` first."
        )

    sources_updated: list[str] = []
    warnings: list[str] = []
    sanctions_staged = 0
    newly_flagged = 0
    osint_count = 0
    parl_count = 0

    with tempfile.TemporaryDirectory(prefix="radar_refresh_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str)
        tmp_data = tmp_root / "data"
        tmp_settings = Settings(data_dir=tmp_data, models_dir=tmp_root / "models")
        tmp_settings.ensure_directories()

        tmp_snapshot = tmp_root / "radar_emendas_web.tmp.duckdb"
        shutil.copy2(target_path, tmp_snapshot)

        # 1. Official Sanctions (OpenSanctions BR)
        try:
            s_conn = sanctions_connector or SanctionsConnector(
                timeout_seconds=max(settings.http_timeout_seconds, 90.0)
            )
            if not skip_network:
                s_conn.fetch(tmp_settings.raw_dir, force=True)
                s_res = build_sanctions_staging(tmp_settings)
                sanctions_staged = int(s_res.get("staging.official_sanctions", 0))
                if sanctions_staged > 0:
                    newly_flagged = _apply_sanctions_delta(tmp_snapshot, tmp_settings.duckdb_path)
                    sources_updated.append("sanctions_opensanctions_br")
        except Exception as exc:
            msg = f"Sanctions refresh skipped due to error: {exc}"
            logger.warning(msg)
            warnings.append(msg)

        # 2. OSINT Media Clipping (Google News RSS)
        try:
            snap_settings = Settings(
                data_dir=tmp_root / "snap_view",
                models_dir=tmp_root / "models",
            )
            snap_settings.published_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_snapshot, snap_settings.published_duckdb_path)
            if not skip_network:
                if osint_connector is None:
                    targets = select_priority_osint_targets(
                        snap_settings, max_suppliers=16, max_municipalities=16
                    )
                    o_conn = OSINTMediaConnector(targets=targets, throttle_seconds=0.35)
                else:
                    o_conn = osint_connector
                o_conn.fetch(tmp_settings.raw_dir, force=True)
                o_res = build_osint_marts(tmp_settings)
                osint_count = int(o_res.get("marts.fct_osint_media_mentions", 0))
                if osint_count > 0:
                    with DuckDBManager(tmp_snapshot).connect() as conn:
                        conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
                        conn.execute(
                            "CREATE OR REPLACE TABLE marts.fct_osint_media_mentions "
                            "AS SELECT * FROM read_parquet(?)",
                            [str(tmp_settings.marts_dir / "fct_osint_media_mentions.parquet")],
                        )
                    sources_updated.append("osint_google_news_rss")
        except Exception as exc:
            msg = f"OSINT refresh skipped due to error: {exc}"
            logger.warning(msg)
            warnings.append(msg)

        # 3. Parliamentarians Registry (Camara dos Deputados & Senado Federal)
        try:
            if not skip_network:
                l_conn = legislature_connector or LegislatureConnector(
                    timeout_seconds=max(settings.http_timeout_seconds, 90.0)
                )
                l_conn.fetch(tmp_settings.raw_dir, force=True)
                leg_res = stage_legislature(tmp_settings.raw_dir, tmp_settings.staging_dir)
                parl_count = int(leg_res.get("parliamentarians", 0))
                if parl_count > 0:
                    parl_pq = tmp_settings.staging_dir / "parliamentarians.parquet"
                    with DuckDBManager(tmp_snapshot).connect() as conn:
                        conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
                        conn.execute(
                            "CREATE OR REPLACE TABLE marts.dim_parliamentarians "
                            "AS SELECT * FROM read_parquet(?)",
                            [str(parl_pq)],
                        )
                    sources_updated.append("legislature_camara_senado")
        except Exception as exc:
            msg = f"Legislature refresh skipped due to error: {exc}"
            logger.warning(msg)
            warnings.append(msg)

        # 4. Update metadata timestamp & run integrity sanity guards
        refreshed_at = datetime.now(UTC)
        with DuckDBManager(tmp_snapshot).connect() as conn:
            if _table_exists(conn, "marts", "dim_municipalities"):
                muni_cnt = int(
                    conn.execute("SELECT COUNT(*) FROM marts.dim_municipalities").fetchone()[0]
                )
                if muni_cnt < 1:
                    raise RuntimeError("Integrity check failed: dim_municipalities is empty.")
            if _table_exists(conn, "marts", "dim_published_metadata"):
                conn.execute(
                    "UPDATE marts.dim_published_metadata SET exported_at = ?",
                    [refreshed_at],
                )
            conn.execute("CHECKPOINT")

        size_bytes = tmp_snapshot.stat().st_size
        if size_bytes > MAX_SNAPSHOT_BYTES:
            raise RuntimeError(
                f"Refreshed snapshot exceeded 80 MB guard ({size_bytes / (1024**2):.2f} MB)."
            )
        shutil.move(str(tmp_snapshot), str(target_path))

    size_mb = round(target_path.stat().st_size / (1024 * 1024), 2)
    logger.info(
        "Cloud refresh complete: %s (%.2f MB, updated=%s, warnings=%d)",
        target_path,
        size_mb,
        sources_updated,
        len(warnings),
    )
    return CloudRefreshSummary(
        snapshot_path=str(target_path),
        refreshed_at=refreshed_at.isoformat(),
        size_mb=size_mb,
        sanctions_staged_count=sanctions_staged,
        newly_flagged_suppliers_count=newly_flagged,
        osint_mentions_count=osint_count,
        parliamentarians_count=parl_count,
        sources_updated=sources_updated,
        warnings=warnings,
    )
