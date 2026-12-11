"""Feature engineering transformations and Wave 1 scoring pipeline."""

from radar_emendas.features.builder import (
    assign_population_tier,
    build_municipality_year_features,
    compute_electoral_disconnect,
    compute_per_capita_features,
)
from radar_emendas.features.pipeline import run_wave1_scoring_pipeline
from radar_emendas.features.pipeline_wave2 import run_wave2_nlp_pipeline
from radar_emendas.features.pipeline_wave3 import run_wave3_graph_pipeline
from radar_emendas.features.pipeline_wave4 import run_wave4_causal_pipeline
from radar_emendas.features.pipeline_wave5 import run_wave5_investigation_pipeline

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
