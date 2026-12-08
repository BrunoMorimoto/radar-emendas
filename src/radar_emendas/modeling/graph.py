"""Graph analytics contracts and igraph network metrics for corporate/campaign networks."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Literal

import igraph as ig
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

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


def build_induced_graph(edges: list[EntityEdge]) -> ig.Graph:
    """Build a directed weighted `igraph.Graph` from `EntityEdge` records."""
    graph = ig.Graph(directed=True)
    if not edges:
        return graph

    node_types: dict[str, EntityType] = {}
    for edge in edges:
        node_types.setdefault(edge.source_id, edge.source_type)
        node_types.setdefault(edge.target_id, edge.target_type)

    ordered_ids = list(node_types.keys())
    id_to_idx = {node_id: idx for idx, node_id in enumerate(ordered_ids)}

    graph.add_vertices(len(ordered_ids))
    graph.vs["name"] = ordered_ids
    graph.vs["entity_id"] = ordered_ids
    graph.vs["entity_type"] = [node_types[node_id] for node_id in ordered_ids]

    edge_tuples = [(id_to_idx[e.source_id], id_to_idx[e.target_id]) for e in edges]
    weights = [max(math.log1p(e.weight_brl) * e.match_confidence, 1e-6) for e in edges]

    graph.add_edges(edge_tuples)
    graph.es["relation"] = [e.relation for e in edges]
    graph.es["weight_brl"] = [e.weight_brl for e in edges]
    graph.es["match_confidence"] = [e.match_confidence for e in edges]
    graph.es["weight"] = weights
    return graph


def compute_network_metrics(
    edges: list[EntityEdge],
    *,
    entity_states: Mapping[str, set[str]] | None = None,
) -> list[NetworkRiskSummary]:
    """Compute PageRank, Louvain communities, and campaign-donor proximity via `igraph`."""
    if not edges:
        return []

    graph = build_induced_graph(edges)
    weights = list(graph.es["weight"])
    pageranks = graph.pagerank(directed=True, weights=weights)

    undirected = graph.as_undirected(combine_edges={"weight": "sum"})
    communities = undirected.community_multilevel(weights=undirected.es["weight"])
    membership = communities.membership

    parl_neighbors: dict[str, set[str]] = defaultdict(set)
    donor_indices: list[int] = []
    for v_idx, v in enumerate(graph.vs):
        if v["entity_type"] == "campaign_donor":
            donor_indices.append(v_idx)

    for edge in edges:
        if edge.source_type == "parliamentarian":
            parl_neighbors[edge.target_id].add(edge.source_id)

    # Precompute shortest undirected distances from all nodes to any campaign_donor
    min_donor_dist: dict[int, int] = {}
    if donor_indices:
        dist_matrix = undirected.distances(target=donor_indices)
        for v_idx, row_dists in enumerate(dist_matrix):
            finite = [int(d) for d in row_dists if math.isfinite(d) and d >= 1]
            if finite:
                min_donor_dist[v_idx] = min(finite)

    state_map = entity_states or {}
    summaries: list[NetworkRiskSummary] = []
    for v_idx, v in enumerate(graph.vs):
        if v["entity_type"] not in {"supplier_cnpj", "beneficiary_entity"}:
            continue
        ent_id = str(v["entity_id"])
        summaries.append(
            NetworkRiskSummary(
                entity_id=ent_id,
                community_id=int(membership[v_idx]),
                pagerank=round(float(pageranks[v_idx]), 8),
                distinct_parliamentarians=len(parl_neighbors.get(ent_id, set())),
                distinct_states=len(state_map.get(ent_id, set())),
                shortest_path_to_campaign_donor=min_donor_dist.get(v_idx),
            )
        )
    summaries.sort(key=lambda item: item.pagerank, reverse=True)
    return summaries
