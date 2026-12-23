"""Machine learning, anomaly detection, graph, NLP, and causal inference modules."""

from __future__ import annotations

import importlib
from typing import Any

_SYMBOL_TO_MODULE: dict[str, str] = {
    "compute_stratified_modified_zscore": "radar_emendas.modeling.anomaly",
    "CATEStratumResult": "radar_emendas.modeling.causal",
    "CloseElectionRDDSpec": "radar_emendas.modeling.causal",
    "EventStudyPoint": "radar_emendas.modeling.causal",
    "EventStudyResult": "radar_emendas.modeling.causal",
    "EventStudySpec": "radar_emendas.modeling.causal",
    "RDDResult": "radar_emendas.modeling.causal",
    "estimate_close_election_rdd": "radar_emendas.modeling.causal",
    "estimate_event_study_did": "radar_emendas.modeling.causal",
    "estimate_stratified_cate": "radar_emendas.modeling.causal",
    "EntityEdge": "radar_emendas.modeling.graph",
    "NetworkRiskSummary": "radar_emendas.modeling.graph",
    "WorkplanSpecificityScore": "radar_emendas.modeling.nlp",
    "max_cnae_cosine_similarity": "radar_emendas.modeling.nlp",
}

__all__ = [
    "CATEStratumResult",
    "CloseElectionRDDSpec",
    "EntityEdge",
    "EventStudyPoint",
    "EventStudyResult",
    "EventStudySpec",
    "NetworkRiskSummary",
    "RDDResult",
    "WorkplanSpecificityScore",
    "compute_stratified_modified_zscore",
    "estimate_close_election_rdd",
    "estimate_event_study_did",
    "estimate_stratified_cate",
    "max_cnae_cosine_similarity",
]


def __getattr__(name: str) -> Any:
    module_name = _SYMBOL_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    return getattr(module, name)
