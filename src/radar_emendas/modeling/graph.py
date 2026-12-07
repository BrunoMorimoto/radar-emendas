"""Graph analytics contracts for public-money and corporate-ownership networks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal[
    "parliamentarian",
    "amendment",
    "beneficiary_entity",
    "contract",
    "supplier_cnpj",
    "partner_qsa",
    "campaign_donor",
]


class EntityEdge(BaseModel):
    """Directed, weighted edge with explicit entity-resolution confidence."""

    source_id: str
    source_type: EntityType
    target_id: str
    target_type: EntityType
    relation: str
    weight_brl: float = Field(default=0.0, ge=0.0)
    match_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score < 1.0 when linked via masked QSA CPF + normalized name.",
    )


class NetworkRiskSummary(BaseModel):
    """Subgraph centrality and triangulation indicators for a supplier or beneficiary."""

    entity_id: str
    community_id: int
    pagerank: float = Field(ge=0.0)
    distinct_parliamentarians: int = Field(ge=0)
    distinct_states: int = Field(ge=0)
    shortest_path_to_campaign_donor: int | None = Field(default=None, ge=1)
