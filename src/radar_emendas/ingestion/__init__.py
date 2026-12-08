"""Public data source connectors for Wave 1 ingestion."""

from radar_emendas.ingestion.base import (
    BaseConnector,
    IngestionArtifact,
    compute_sha256,
    record_ingestion_artifacts,
)
from radar_emendas.ingestion.cgu import CGUConnector
from radar_emendas.ingestion.ibge import IBGEConnector
from radar_emendas.ingestion.legislature import LegislatureConnector
from radar_emendas.ingestion.outcomes import OutcomesConnector
from radar_emendas.ingestion.pncp import PNCPConnector
from radar_emendas.ingestion.rfb import RFBCNPJConnector
from radar_emendas.ingestion.transferegov import (
    TransferegovConnector,
    TransferegovWorkplansConnector,
)
from radar_emendas.ingestion.tse import TSEConnector
from radar_emendas.ingestion.tse_campaign import TSECampaignConnector

__all__ = [
    "BaseConnector",
    "CGUConnector",
    "IBGEConnector",
    "IngestionArtifact",
    "LegislatureConnector",
    "OutcomesConnector",
    "PNCPConnector",
    "RFBCNPJConnector",
    "TSECampaignConnector",
    "TSEConnector",
    "TransferegovConnector",
    "TransferegovWorkplansConnector",
    "compute_sha256",
    "record_ingestion_artifacts",
]
