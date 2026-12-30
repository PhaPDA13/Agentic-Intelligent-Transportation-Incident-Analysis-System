"""Bounded image decoding for camera previews, stored evidence and VLM input."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_EVIDENCE_BYTES = 12 * 1024 * 1024
MAX_IMAGES = 10
ID_PATTERN = r"^[a-zA-Z0-9_-]{1,128}$"
_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


class EvidenceError(ValueError):
    """Errors safe to expose to API clients."""

    def __init__(self, message: str, status: int = 422):
        self.status = status
        super().__init__(message)


@dataclass(frozen=True)
class EvidenceImage:
    mime: str
    data: bytes


def check_image(data: bytes, expected: str = "JPEG") -> EvidenceImage:
    if len(data) > MAX_IMAGE_BYTES:
        raise EvidenceError("Image exceeds 5 MiB.", 413)
    try:
        with Image.open(io.BytesIO(data), formats=[expected]) as image:
            if image.width * image.height > 16_000_000 or getattr(image, "is_animated", False):
                raise EvidenceError("Image dimensions or frame count exceed limit.", 413)
            image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, OverflowError) as exc:
        raise EvidenceError("Invalid image.", 415) from exc
    return EvidenceImage("image/" + expected.lower(), data)


def read_image(path: Path) -> EvidenceImage:
    fmt = _FORMATS.get(path.suffix.lower())
    if not fmt:
        raise EvidenceError("Unsupported image type.", 403)
    try:
        with path.open("rb") as stream:
            return check_image(stream.read(MAX_IMAGE_BYTES + 1), fmt)
    except OSError as exc:
        raise EvidenceError("Evidence image unavailable.", 404) from exc


def _upload_dir(camera_id: str, event_id: str) -> Path:
    if not all(re.fullmatch(ID_PATTERN, value) for value in (camera_id, event_id)):
        raise EvidenceError("Invalid camera or event ID.")
    # Prefix components to avoid platform-specific reserved device names.
    folder = ROOT / "runs" / "evidence" / f"cam-{camera_id}" / f"event-{event_id}"
    if folder.resolve() != folder:
        raise EvidenceError("Invalid evidence directory.", 403)
    return folder


def save_upload(camera_id: str, event_id: str, data: bytes) -> str:
    check_image(data)
    directory = _upload_dir(camera_id, event_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.jpg"
    with path.open("xb") as stream:
        stream.write(data)
    return path.relative_to(ROOT).as_posix()


def resolve_image(raw: str, *, camera_id: str = "", event_id: str = "", registered: bool = False) -> Path:
    """Accept server handles for ingestion. Legacy files must belong to a stored incident."""
    if not raw or "\x00" in raw or raw.startswith(("\\", "//")):
        raise EvidenceError("Invalid image path.", 403)
    candidate = Path(raw)
    if ".." in candidate.parts or candidate.suffix.lower() not in _FORMATS:
        raise EvidenceError("Invalid image path.", 403)
    absolute = ROOT / candidate
    if not any(absolute.is_relative_to(ROOT / name) for name in ("runs", "data")):
        raise EvidenceError("Image outside evidence directories.", 403)
    if not registered:
        folder = _upload_dir(camera_id, event_id)
        expected = (folder / absolute.name).relative_to(ROOT).as_posix()
        if raw != expected or not re.fullmatch(r"[a-f0-9]{32}\.jpg", absolute.name):
            raise EvidenceError("Expected a server image handle for this camera and event.", 403)
    try:
        if absolute.resolve() != absolute:
            raise EvidenceError("Invalid image path.", 403)
        if not absolute.is_file():
            raise EvidenceError("Evidence image unavailable.", 404)
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, EvidenceError):
            raise
        raise EvidenceError("Invalid image path.", 403) from exc
    return absolute


def load_uploads(event: dict) -> list[EvidenceImage]:
    handles = event.get("keyframe_paths", [])
    if len(handles) > MAX_IMAGES:
        raise EvidenceError("Too many evidence images.", 413)
    images = []
    size = 0
    for handle in handles:
        path = resolve_image(handle, camera_id=event["camera_id"], event_id=event["event_id"])
        image = read_image(path)
        size += len(image.data)
        if size > MAX_EVIDENCE_BYTES:
            raise EvidenceError("Combined evidence exceeds 12 MiB.", 413)
        images.append(image)
    return images
