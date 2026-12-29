"""FastAPI HTTP and WebSocket routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.schemas import (
    AnomalyEventIn,
    CopilotAnswerOut,
    CopilotAskIn,
    HealthOut,
    IncidentListOut,
    IncidentRecordOut,
    IncidentStatsOut,
    TrafficStatusIn,
    TrafficStatusListOut,
)

from .services import IncidentService

router = APIRouter()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"
_ALLOWED_KEYFRAME_ROOTS = (_PROJECT_ROOT / "data", _PROJECT_ROOT / "runs")
_ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_MAX_UPLOAD_FRAME_BYTES = 5 * 1024 * 1024


async def mjpeg_frame_generator(
    service: IncidentService,
    camera_id: str,
    poll_interval_s: float = 0.05,
    max_chunks: int | None = None,
) -> AsyncIterator[bytes]:
    """Yield multipart MJPEG chunks whenever a camera frame updates."""
    last_seq = -1
    sent = 0
    while max_chunks is None or sent < max_chunks:
        seq = service.get_camera_frame_seq(camera_id)
        frame = service.get_camera_frame(camera_id)
        if frame is not None and seq != last_seq:
            last_seq = seq
            sent += 1
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                + frame
                + b"\r\n"
            )
        await asyncio.sleep(poll_interval_s)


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
            "traffic_status": "/api/v1/traffic/status",
            "cameras": "/api/v1/cameras",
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


@router.post("/api/v1/traffic/status", response_model=TrafficStatusIn, tags=["traffic"])
async def update_traffic_status(
    payload: TrafficStatusIn,
    service: IncidentService = Depends(get_service),
) -> dict:
    return await service.publish_traffic_status(payload.model_dump())


@router.get("/api/v1/traffic/status", response_model=TrafficStatusListOut, tags=["traffic"])
def get_traffic_status(service: IncidentService = Depends(get_service)) -> dict:
    return service.list_traffic_status()


@router.get("/api/v1/cameras", tags=["cameras"])
def list_cameras(service: IncidentService = Depends(get_service)) -> dict:
    return service.list_cameras()


@router.post("/api/v1/cameras/{camera_id}/frame", tags=["cameras"])
async def upload_camera_frame(
    camera_id: str,
    request: Request,
    service: IncidentService = Depends(get_service),
) -> dict:
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty frame payload.")
    if len(body) > _MAX_UPLOAD_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Frame payload too large (max 5MB).")
    service.update_camera_frame(camera_id, body)
    return {"camera_id": camera_id, "bytes": len(body), "seq": service.get_camera_frame_seq(camera_id)}


@router.get("/api/v1/cameras/{camera_id}/snapshot", tags=["cameras"])
def get_camera_snapshot(
    camera_id: str,
    service: IncidentService = Depends(get_service),
) -> Response:
    frame = service.get_camera_frame(camera_id)
    if frame is None:
        raise HTTPException(status_code=404, detail=f"No live frame available for camera: {camera_id}")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/api/v1/cameras/{camera_id}/stream", tags=["cameras"])
async def stream_camera_mjpeg(
    camera_id: str,
    service: IncidentService = Depends(get_service),
) -> StreamingResponse:
    if service.get_camera_frame(camera_id) is None:
        raise HTTPException(status_code=404, detail=f"No live stream available for camera: {camera_id}")
    return StreamingResponse(
        mjpeg_frame_generator(service, camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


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
