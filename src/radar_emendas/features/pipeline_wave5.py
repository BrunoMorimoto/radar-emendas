"""Wave 5A investigative pipeline orchestrator (Sanctions, Corporate Red Flags & Efficiency)."""

from __future__ import annotations

import logging

from radar_emendas.config import Settings
from radar_emendas.features.corporate_flags import build_supplier_corporate_flags
from radar_emendas.features.efficiency import build_municipality_efficiency_matrix
from radar_emendas.processing.osint_wave5 import build_osint_marts
from radar_emendas.processing.sanctions_wave5 import (
    build_sanctions_marts,
    build_sanctions_staging,
)

logger = logging.getLogger(__name__)


def run_wave5_investigation_pipeline(settings: Settings) -> dict[str, dict[str, int]]:
    """Run Wave 5A/5B sanctions, RFB/QSA red flags, efficiency matrix, and OSINT clipping."""
    staging_counts = build_sanctions_staging(settings)
    mart_counts = build_sanctions_marts(settings)
    osint_counts = build_osint_marts(settings)
    mart_counts.update(osint_counts)
    corp_counts = build_supplier_corporate_flags(settings)
    eff_counts = build_municipality_efficiency_matrix(settings)
    features_counts = {**corp_counts, **eff_counts}
    if "features.supplier_sanctions_summary" in mart_counts:
        features_counts["features.supplier_sanctions_summary"] = mart_counts.pop(
            "features.supplier_sanctions_summary"
        )
    logger.info(
        "Wave 5A pipeline complete: staging=%s, marts=%s, features=%s",
        staging_counts,
        mart_counts,
        features_counts,
    )
    return {
        "staging": staging_counts,
        "marts": mart_counts,
        "features": features_counts,
    }
