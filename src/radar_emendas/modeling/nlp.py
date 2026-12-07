"""NLP utilities and contracts for workplan specificity and CNAE semantic matching."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field


class WorkplanSpecificityScore(BaseModel):
    """Structured rubric evaluating how concrete a Transferegov workplan is."""

    amendment_id: str
    has_measurable_target: bool
    has_specific_location: bool
    has_unit_cost_breakdown: bool
    has_timeline: bool
    generic_phrase_detected: bool
    specificity_score: float = Field(ge=0.0, le=5.0)
    inferred_theme: str


def max_cnae_cosine_similarity(
    contract_embedding: np.ndarray,
    cnae_embeddings: list[np.ndarray],
) -> float:
    """Return the highest cosine similarity across primary and all secondary CNAEs.

    Evaluating all registered CNAEs prevents false positives when a supplier
    executes a legitimate contract under a secondary economic activity.
    """
    if not cnae_embeddings:
        raise ValueError("cnae_embeddings must contain at least one embedding vector.")

    contract_norm = float(np.linalg.norm(contract_embedding))
    if contract_norm == 0.0:
        return 0.0

    best_similarity = -1.0
    for cnae_vec in cnae_embeddings:
        cnae_norm = float(np.linalg.norm(cnae_vec))
        if cnae_norm == 0.0:
            similarity = 0.0
        else:
            similarity = float(np.dot(contract_embedding, cnae_vec) / (contract_norm * cnae_norm))
        best_similarity = max(best_similarity, similarity)
    return best_similarity
