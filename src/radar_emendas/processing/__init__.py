"""Processing layer: DuckDB lifecycle, normalization, staging, and analytical marts."""

from radar_emendas.processing.database import MEDALLION_SCHEMAS, DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.quality import (
    CheckStatus,
    DataQualityReport,
    QualityCheckResult,
    run_data_quality_checks,
)
from radar_emendas.processing.staging import run_staging_pipeline

__all__ = [
    "CheckStatus",
    "DataQualityReport",
    "DuckDBManager",
    "MEDALLION_SCHEMAS",
    "QualityCheckResult",
    "build_wave1_marts",
    "run_data_quality_checks",
    "run_staging_pipeline",
]
