"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.core.evidence import EvidenceError
from app.db.incident_store import IncidentConflict, SessionMissing

from .camera_manager import CameraManager
from .control import router as control_router
from .routes import router
from .services import IncidentService


def create_app(
    settings: Settings | None = None,
    service: IncidentService | None = None,
) -> FastAPI:
    cfg = settings or (service.settings if service else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await app.state.camera_manager.close()
            if service is None:
                app.state.incident_service.close()

    app = FastAPI(title=cfg.api_title, version=cfg.api_version, lifespan=lifespan)
    app.state.ws_ticket = secrets.token_urlsafe(32)

    @app.exception_handler(EvidenceError)
    async def evidence_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @app.exception_handler(IncidentConflict)
    async def event_conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(SessionMissing)
    async def session_missing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    app.state.incident_service = service or IncidentService(cfg)
    app.state.camera_manager = CameraManager(app.state.incident_service)
    app.include_router(control_router)
    app.include_router(router)
    return app


app = create_app()
