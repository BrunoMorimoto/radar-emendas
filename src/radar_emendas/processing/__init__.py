"""Processing layer: DuckDB lifecycle, normalization, staging, and analytical marts."""

from radar_emendas.processing.database import MEDALLION_SCHEMAS, DuckDBManager
from radar_emendas.processing.marts import build_wave1_marts
from radar_emendas.processing.marts_wave2 import build_wave2_marts
from radar_emendas.processing.marts_wave3 import build_wave3_marts
from radar_emendas.processing.marts_wave4 import build_wave4_marts
from radar_emendas.processing.quality import (
    CheckStatus,
    DataQualityReport,
    QualityCheckResult,
    run_data_quality_checks,
)
from radar_emendas.processing.staging import run_staging_pipeline
from radar_emendas.processing.staging_wave2 import run_wave2_staging_pipeline
from radar_emendas.processing.staging_wave3 import run_wave3_staging_pipeline
from radar_emendas.processing.staging_wave4 import run_wave4_staging_pipeline

__all__ = [
    "CheckStatus",
    "DataQualityReport",
    "DuckDBManager",
    "MEDALLION_SCHEMAS",
    "QualityCheckResult",
    "build_wave1_marts",
    "build_wave2_marts",
    "build_wave3_marts",
    "build_wave4_marts",
    "run_data_quality_checks",
    "run_staging_pipeline",
    "run_wave2_staging_pipeline",
    "run_wave3_staging_pipeline",
    "run_wave4_staging_pipeline",
]
