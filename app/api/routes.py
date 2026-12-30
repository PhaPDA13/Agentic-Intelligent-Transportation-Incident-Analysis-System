"""FastAPI HTTP and WebSocket routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncIterator, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlalchemy.engine import make_url
from starlette.requests import ClientDisconnect

from app.core.evidence import MAX_IMAGE_BYTES, EvidenceError, check_image, read_image, resolve_image, save_upload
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
from app.schemas.incidents import Identifier

from .access import require_camera, require_viewer, viewer_allowed
from .services import IncidentService

router = APIRouter()

_viewer = [Depends(require_viewer)]
_DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"


async def _read_jpeg(request: Request) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdecimal() and int(content_length) > MAX_IMAGE_BYTES:
        raise EvidenceError("Frame exceeds 5 MiB.", 413)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_IMAGE_BYTES:
            raise EvidenceError("Frame exceeds 5 MiB.", 413)
        body.extend(chunk)
    if not body:
        raise EvidenceError("Empty frame payload.", 400)
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "image/jpeg":
        raise EvidenceError("Expected image/jpeg.", 415)
    return bytes(body)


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


async def get_service(request: Request) -> IncidentService:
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


@router.get("/dashboard", include_in_schema=False, dependencies=_viewer)
def dashboard(request: Request) -> FileResponse:
    if not _DASHBOARD_PATH.is_file():
        raise HTTPException(status_code=404, detail="Dashboard file not found.")
    response = FileResponse(_DASHBOARD_PATH, media_type="text/html", headers={"Cache-Control": "no-store"})
    response.set_cookie(
        "traffic_ws", request.app.state.ws_ticket, path="/ws", httponly=True, samesite="strict",
        secure=request.url.scheme == "https",
    )
    return response


@router.get("/dashboard-assets/{asset}", include_in_schema=False)
def dashboard_asset(asset: Literal["control.js", "control.css"]) -> FileResponse:
    return FileResponse(_DASHBOARD_PATH.with_name(asset), headers={"Cache-Control": "no-cache"},
                        media_type="text/javascript" if asset.endswith(".js") else "text/css")


@router.get("/api/v1/keyframes", tags=["incidents"], dependencies=_viewer)
def get_keyframe(
    path: str = Query(..., min_length=1),
    event_id: str | None = None,
    service: IncidentService = Depends(get_service),
) -> Response:
    record = service.get_incident(event_id) if event_id else None
    if not record or path not in record["keyframe_paths"]:
        raise HTTPException(403, "Image not associated with this incident.")
    image = read_image(resolve_image(path, registered=True))
    return Response(image.data, media_type=image.mime, headers={"Cache-Control": "no-store"})


@router.get("/health", response_model=HealthOut, tags=["system"])
def health(service: IncidentService = Depends(get_service)) -> HealthOut:
    return HealthOut(
        status="ok",
        version=service.settings.api_version,
        database_backend=make_url(service.settings.database_url).get_backend_name(),
        qdrant_mode="server" if service.settings.qdrant_url else "local",
        vlm_provider_mode=service.settings.vlm_provider,
    )


@router.post("/api/v1/incidents/analyze", response_model=IncidentRecordOut, tags=["incidents"])
async def analyze_incident(
    request: Request,
    payload: AnomalyEventIn,
    service: IncidentService = Depends(get_service),
) -> dict:
    require_camera(request, payload.camera_id)
    return await service.analyze_event(payload.model_dump())


@router.post("/api/v1/incidents/analyze-batch", response_model=list[IncidentRecordOut], tags=["incidents"])
async def analyze_incidents_batch(
    request: Request,
    payload: list[AnomalyEventIn],
    service: IncidentService = Depends(get_service),
) -> list[dict]:
    if not 1 <= len(payload) <= 20:
        raise HTTPException(422, "Expected between 1 and 20 events.")
    for item in payload:
        require_camera(request, item.camera_id)
    return await service.analyze_batch([item.model_dump() for item in payload])


@router.get("/api/v1/incidents", response_model=IncidentListOut, tags=["incidents"], dependencies=_viewer)
def list_incidents(
    camera_id: str | None = Query(default=None),
    severity_level: int | None = Query(default=None, ge=1, le=3),
    anomaly_type: str | None = Query(default=None),
    incident_type: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=300),
    session_id: int | None = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: IncidentService = Depends(get_service),
) -> dict:
    return service.list_incidents(
        camera_id=camera_id,
        severity_level=severity_level,
        anomaly_type=anomaly_type,
        incident_types=[incident_type] if incident_type else None,
        search=search,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )


@router.get("/api/v1/incidents/stats", response_model=IncidentStatsOut, tags=["incidents"], dependencies=_viewer)
def incident_stats(
    session_id: int | None = Query(default=None, ge=1),
    camera_id: str | None = Query(default=None),
    service: IncidentService = Depends(get_service),
) -> dict:
    return service.get_stats(camera_id=camera_id, session_id=session_id)


@router.get("/api/v1/incidents/{event_id}", response_model=IncidentRecordOut, tags=["incidents"], dependencies=_viewer)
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
    request: Request,
    payload: TrafficStatusIn,
    service: IncidentService = Depends(get_service),
) -> dict:
    require_camera(request, payload.camera_id)
    return await service.publish_traffic_status(payload.model_dump())


@router.get("/api/v1/traffic/status", response_model=TrafficStatusListOut, tags=["traffic"], dependencies=_viewer)
def get_traffic_status(service: IncidentService = Depends(get_service)) -> dict:
    return service.list_traffic_status()


@router.get("/api/v1/cameras", tags=["cameras"], dependencies=_viewer)
async def list_cameras(request: Request) -> dict:
    return request.app.state.camera_manager.cameras()


@router.post("/api/v1/cameras/{camera_id}/frame", response_model=None, tags=["cameras"])
async def upload_camera_frame(
    camera_id: Identifier,
    request: Request,
    service: IncidentService = Depends(get_service),
) -> dict | Response:
    require_camera(request, camera_id)
    try:
        body = await _read_jpeg(request)
    except ClientDisconnect:
        return Response(status_code=499)
    await asyncio.to_thread(check_image, body)
    service.update_camera_frame(camera_id, body)
    return {"camera_id": camera_id, "bytes": len(body), "seq": service.get_camera_frame_seq(camera_id)}


@router.post("/api/v1/cameras/{camera_id}/evidence/{event_id}", response_model=None, tags=["cameras"])
async def upload_evidence(camera_id: Identifier, event_id: Identifier, request: Request) -> dict | Response:
    require_camera(request, camera_id)
    try:
        body = await _read_jpeg(request)
    except ClientDisconnect:
        return Response(status_code=499)
    handle = await asyncio.to_thread(save_upload, camera_id, event_id, body)
    return {"path": handle}


@router.get("/api/v1/cameras/{camera_id}/snapshot", tags=["cameras"], dependencies=_viewer)
def get_camera_snapshot(
    camera_id: str,
    service: IncidentService = Depends(get_service),
) -> Response:
    frame = service.get_camera_frame(camera_id)
    if frame is None:
        raise HTTPException(status_code=404, detail=f"No live frame available for camera: {camera_id}")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/api/v1/cameras/{camera_id}/stream", tags=["cameras"], dependencies=_viewer)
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


@router.post("/api/v1/copilot/ask", response_model=CopilotAnswerOut, tags=["copilot"], dependencies=_viewer)
def ask_copilot(
    payload: CopilotAskIn,
    service: IncidentService = Depends(get_service),
) -> dict:
    return service.ask_copilot(
        question=payload.question,
        session_id=payload.session_id,
        camera_id=payload.camera_id,
        top_k=payload.top_k,
    )


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket) -> None:
    if not viewer_allowed(websocket):
        await websocket.close(code=1008)
        return
    service: IncidentService = websocket.app.state.incident_service
    await service.broadcaster.connect(websocket)
    try:
        while True:
            text = await websocket.receive_text()
            if text.strip().casefold() == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        pass
    finally:
        service.broadcaster.disconnect(websocket)
