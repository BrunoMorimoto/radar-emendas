"""Modular per-tab view renderers for the Radar Emendas Streamlit cockpit."""

from radar_emendas.dashboard.tabs.architecture import (
    render_architecture_and_models_tab,
    render_quality_tab,
)
from radar_emendas.dashboard.tabs.causal import render_causal_tab
from radar_emendas.dashboard.tabs.municipalities import render_municipalities_tab
from radar_emendas.dashboard.tabs.parliamentarians import render_parliamentarian_dossier_panel
from radar_emendas.dashboard.tabs.prescriptive import (
    render_prescriptive_tab,
    render_simulator_tab,
)
from radar_emendas.dashboard.tabs.suppliers import render_suppliers_tab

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
