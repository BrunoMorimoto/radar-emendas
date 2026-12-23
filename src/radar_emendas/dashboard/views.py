"""Backward-compatible facade re-exporting modular per-tab Streamlit cockpit views."""

from radar_emendas.dashboard.tabs import (
    render_architecture_and_models_tab,
    render_causal_tab,
    render_municipalities_tab,
    render_parliamentarian_dossier_panel,
    render_prescriptive_tab,
    render_quality_tab,
    render_simulator_tab,
    render_suppliers_tab,
)

__all__ = [
    "render_architecture_and_models_tab",
    "render_causal_tab",
    "render_municipalities_tab",
    "render_parliamentarian_dossier_panel",
    "render_prescriptive_tab",
    "render_quality_tab",
    "render_simulator_tab",
    "render_suppliers_tab",
]
