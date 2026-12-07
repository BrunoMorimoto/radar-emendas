"""Decoupled analytical services consumed by CLI, Streamlit, and future FastAPI."""

from radar_emendas.analytics.metrics import ProjectStatus, get_project_status

__all__ = ["ProjectStatus", "get_project_status"]
