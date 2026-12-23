"""Feature engineering transformations and Wave 1 scoring pipeline."""

from __future__ import annotations

import importlib
from typing import Any

_SYMBOL_TO_MODULE: dict[str, str] = {
    "assign_population_tier": "radar_emendas.features.builder",
    "build_municipality_year_features": "radar_emendas.features.builder",
    "compute_electoral_disconnect": "radar_emendas.features.builder",
    "compute_per_capita_features": "radar_emendas.features.builder",
    "run_wave1_scoring_pipeline": "radar_emendas.features.pipeline",
    "run_wave2_nlp_pipeline": "radar_emendas.features.pipeline_wave2",
    "run_wave3_graph_pipeline": "radar_emendas.features.pipeline_wave3",
    "run_wave4_causal_pipeline": "radar_emendas.features.pipeline_wave4",
    "run_wave5_investigation_pipeline": "radar_emendas.features.pipeline_wave5",
}

__all__ = [
    "assign_population_tier",
    "build_municipality_year_features",
    "compute_electoral_disconnect",
    "compute_per_capita_features",
    "run_wave1_scoring_pipeline",
    "run_wave2_nlp_pipeline",
    "run_wave3_graph_pipeline",
    "run_wave4_causal_pipeline",
    "run_wave5_investigation_pipeline",
]


def __getattr__(name: str) -> Any:
    module_name = _SYMBOL_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    return getattr(module, name)
