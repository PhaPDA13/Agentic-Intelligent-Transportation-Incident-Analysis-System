"""Dashboard endpoints for authorized camera operators and monitoring sessions."""

import asyncio
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from starlette.requests import ClientDisconnect

from app.schemas.cameras import (
    CameraId, CameraProfile, SessionName, Source, stream_kind, video_dir, video_files,
)

from .access import operator_allowed, require_operator, require_viewer
from .camera_manager import CameraManager

router = APIRouter(prefix="/api/v1/control", tags=["control"])
_operator = [Depends(require_operator)]
MAX_VIDEO_BYTES = 512 * 1024 * 1024


async def manager(request: Request) -> CameraManager:
    return request.app.state.camera_manager


@router.get("", dependencies=[Depends(require_viewer)])
async def overview(request: Request, ctrl: CameraManager = Depends(manager)):
    operator = operator_allowed(request)
    cfg = ctrl.settings
    data = {
        "operator": operator,
        "cameras": ctrl.describe(operator),
        "sessions": await asyncio.to_thread(ctrl.service.incident_store.monitoring_sessions),
        "limit": cfg.camera_limit,
        "provider": cfg.vlm_provider,
    }
    if operator:
        data["videos"] = await asyncio.to_thread(video_files, cfg)
        data["streams"] = [{"name": name, "kind": stream_kind(url)} for name, url in cfg.camera_streams.items()]
        data["model"] = Path("models/best.pt").is_file()
    return data


@router.post("/sessions", dependencies=_operator)
def new_session(payload: SessionName, ctrl: CameraManager = Depends(manager)):
    return ctrl.service.incident_store.start_session(payload.name.strip())


@router.post("/preview", dependencies=_operator)
async def preview(payload: Source, ctrl: CameraManager = Depends(manager)):
    image = await ctrl.preview(payload)
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/videos", dependencies=_operator, status_code=201)
async def upload_video(request: Request, name: str = Query(min_length=5, max_length=200),
                       ctrl: CameraManager = Depends(manager)):
    if not name.lower().endswith(".mp4") or request.headers.get("content-type", "").split(";")[0] != "video/mp4":
        raise HTTPException(415, "Chỉ hỗ trợ tệp MP4.")
    size = request.headers.get("content-length", "")
    if size.isdecimal() and int(size) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Dung lượng tối đa là 512 MiB.")
    root = video_dir(ctrl.settings)
    root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w-]+", "_", name[:-4])[:60].strip("_") or "video"
    target = root / f"{slug}_{uuid4().hex[:12]}.mp4"
    staging = root / (uuid4().hex + ".part")
    total = 0
    header = bytearray()
    try:
        with staging.open("xb") as handle:
            async for piece in request.stream():
                total += len(piece)
                if total > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Dung lượng tối đa là 512 MiB.")
                if len(header) < 12:
                    header.extend(piece[:12 - len(header)])
                await asyncio.to_thread(handle.write, piece)
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise HTTPException(415, "Không nhận diện được định dạng MP4.")
        await ctrl.preview_file(staging)
        staging.rename(target)
    except ClientDisconnect:
        raise HTTPException(400, "Đã hủy tải video.") from None
    finally:
        staging.unlink(missing_ok=True)
    return {"name": target.name, "bytes": total}


@router.post("/cameras", dependencies=_operator, status_code=201)
async def create_camera(payload: CameraProfile, ctrl: CameraManager = Depends(manager)):
    await ctrl.save(payload, create=True)
    return {"camera_id": payload.camera_id}


@router.put("/cameras/{camera_id}", dependencies=_operator)
async def change_camera(camera_id: CameraId, payload: CameraProfile, ctrl: CameraManager = Depends(manager)):
    if payload.camera_id != camera_id:
        raise HTTPException(422, "Mã camera không thể thay đổi.")
    await ctrl.save(payload, create=False)
    return {"camera_id": camera_id}


@router.delete("/cameras/{camera_id}", dependencies=_operator)
async def remove_camera(camera_id: CameraId, ctrl: CameraManager = Depends(manager)):
    await ctrl.remove(camera_id)
    return {"camera_id": camera_id}


@router.post("/cameras/{camera_id}/{action}", dependencies=_operator)
async def control_camera(camera_id: CameraId, action: Literal["start", "pause", "resume", "stop", "restart"],
                         ctrl: CameraManager = Depends(manager)):
    return await ctrl.control(camera_id, action)
