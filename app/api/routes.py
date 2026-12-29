"""FastAPI HTTP and WebSocket routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from app.schemas import (
    AnomalyEventIn,
    CopilotAnswerOut,
    CopilotAskIn,
    HealthOut,
    IncidentListOut,
    IncidentRecordOut,
    IncidentStatsOut,
)

from .services import IncidentService

router = APIRouter()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"
_ALLOWED_KEYFRAME_ROOTS = (_PROJECT_ROOT / "data", _PROJECT_ROOT / "runs")
_ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def get_service(request: Request) -> IncidentService:
    return request.app.state.incident_service


@router.get("/", tags=["system"])
def root(service: IncidentService = Depends(get_service)) -> dict:
    return {
        "name": service.settings.api_title,
        "version": service.settings.api_version,
        "dashboard": "/dashboard",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "analyze": "/api/v1/incidents/analyze",
            "analyze_batch": "/api/v1/incidents/analyze-batch",
            "incidents": "/api/v1/incidents",
            "stats": "/api/v1/incidents/stats",
            "keyframes": "/api/v1/keyframes",
            "copilot": "/api/v1/copilot/ask",
            "alerts_ws": "/ws/alerts",
        },
    }


@router.get("/dashboard", include_in_schema=False)
def dashboard() -> FileResponse:
    if not _DASHBOARD_PATH.is_file():
        raise HTTPException(status_code=404, detail="Dashboard file not found.")
    return FileResponse(_DASHBOARD_PATH, media_type="text/html")


@router.get("/api/v1/keyframes", tags=["incidents"])
def get_keyframe(path: str = Query(..., min_length=1)) -> FileResponse:
    """Safely serve a local evidence keyframe image inside data/ or runs/."""
    candidate = Path(path)
    resolved = (candidate if candidate.is_absolute() else _PROJECT_ROOT / candidate).resolve()
    if resolved.suffix.casefold() not in _ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(status_code=403, detail="Only image files (.jpg/.jpeg/.png/.webp) are allowed.")
    if not any(resolved.is_relative_to(root.resolve()) for root in _ALLOWED_KEYFRAME_ROOTS):
        raise HTTPException(status_code=403, detail="Keyframe path outside allowed directories.")
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Keyframe image not found.")
    return FileResponse(resolved)


@router.get("/health", response_model=HealthOut, tags=["system"])
def health(service: IncidentService = Depends(get_service)) -> HealthOut:
    return HealthOut(
        status="ok",
        version=service.settings.api_version,
        database_url=service.settings.database_url,
        qdrant_location=service.qdrant_location,
        vlm_provider_mode=service.settings.vlm_provider,
    )


@router.post("/api/v1/incidents/analyze", response_model=IncidentRecordOut, tags=["incidents"])
async def analyze_incident(
    payload: AnomalyEventIn,
    service: IncidentService = Depends(get_service),
) -> dict:
    return await service.analyze_event(payload.model_dump())


@router.post("/api/v1/incidents/analyze-batch", response_model=list[IncidentRecordOut], tags=["incidents"])
async def analyze_incidents_batch(
    payload: list[AnomalyEventIn],
    service: IncidentService = Depends(get_service),
) -> list[dict]:
    return await service.analyze_batch([item.model_dump() for item in payload])


@router.get("/api/v1/incidents", response_model=IncidentListOut, tags=["incidents"])
def list_incidents(
    camera_id: str | None = Query(default=None),
    severity_level: int | None = Query(default=None, ge=1, le=3),
    anomaly_type: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: IncidentService = Depends(get_service),
) -> dict:
    return service.list_incidents(
        camera_id=camera_id,
        severity_level=severity_level,
        anomaly_type=anomaly_type,
        limit=limit,
        offset=offset,
    )


@router.get("/api/v1/incidents/stats", response_model=IncidentStatsOut, tags=["incidents"])
def incident_stats(
    camera_id: str | None = Query(default=None),
    service: IncidentService = Depends(get_service),
) -> dict:
    return service.get_stats(camera_id=camera_id)


@router.get("/api/v1/incidents/{event_id}", response_model=IncidentRecordOut, tags=["incidents"])
def get_incident(
    event_id: str,
    service: IncidentService = Depends(get_service),
) -> dict:
    record = service.get_incident(event_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Incident not found: {event_id}")
    return record


@router.post("/api/v1/copilot/ask", response_model=CopilotAnswerOut, tags=["copilot"])
def ask_copilot(
    payload: CopilotAskIn,
    service: IncidentService = Depends(get_service),
) -> dict:
    return service.ask_copilot(
        question=payload.question,
        camera_id=payload.camera_id,
        top_k=payload.top_k,
    )


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket) -> None:
    service: IncidentService = websocket.app.state.incident_service
    await service.broadcaster.connect(websocket)
    try:
        while True:
            text = await websocket.receive_text()
            if text.strip().casefold() == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        service.broadcaster.disconnect(websocket)
