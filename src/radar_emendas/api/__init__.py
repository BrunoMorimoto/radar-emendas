"""FastAPI REST layer exposing decoupled analytical services."""

from radar_emendas.api.app import app, create_app

__all__ = ["app", "create_app"]
