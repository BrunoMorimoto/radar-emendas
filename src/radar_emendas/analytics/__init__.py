"""Analytical services consumed by CLI, Streamlit dashboard, and future APIs."""

from radar_emendas.analytics.metrics import (
    ProjectStatus,
    Wave1FilterOptions,
    Wave1Overview,
    build_audit_plan_from_duckdb,
    get_funding_by_uf,
    get_project_status,
    get_top_atypical_municipalities,
    get_top_electoral_disconnect,
    get_wave1_filter_options,
    get_wave1_overview,
)

__all__ = [
    "ProjectStatus",
    "Wave1FilterOptions",
    "Wave1Overview",
    "build_audit_plan_from_duckdb",
    "get_funding_by_uf",
    "get_project_status",
    "get_top_atypical_municipalities",
    "get_top_electoral_disconnect",
    "get_wave1_filter_options",
    "get_wave1_overview",
]
