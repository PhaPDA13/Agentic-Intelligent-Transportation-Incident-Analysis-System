"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

from fastapi import FastAPI

from app.core.config import Settings, get_settings

from .routes import router
from .services import IncidentService


def create_app(
    settings: Settings | None = None,
    service: IncidentService | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(title=cfg.api_title, version=cfg.api_version)
    app.state.incident_service = service or IncidentService(cfg)
    app.include_router(router)
    return app


app = create_app()
