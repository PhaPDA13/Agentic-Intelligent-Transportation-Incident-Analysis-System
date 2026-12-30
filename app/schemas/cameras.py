"""Camera profiles contain source identifiers only. Connection strings stay on the host."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import Settings

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Point = tuple[Unit, Unit]
CameraId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")]


def _turn(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    for axis in (0, 1):
        if max(a[axis], b[axis]) < min(c[axis], d[axis]) or max(c[axis], d[axis]) < min(a[axis], b[axis]):
            return False
    return _turn(a, b, c) * _turn(a, b, d) <= 0 and _turn(c, d, a) * _turn(c, d, b) <= 0


def _polygon(points: list[Point], rectangle: bool = False) -> None:
    n = len(points)
    if n < 3 or len(set(points)) != n:
        raise ValueError("Cần ít nhất 3 điểm khác nhau.")
    area = sum(_turn((0, 0), points[i - 1], p) for i, p in enumerate(points))
    if abs(area) < 0.001:
        raise ValueError("Vùng chọn quá nhỏ hoặc các điểm không đúng thứ tự.")
    for i, p in enumerate(points):
        if rectangle and _turn(points[i - 2], points[i - 1], p) < 1e-5:
            raise ValueError("Chọn bốn góc theo chiều kim đồng hồ, bắt đầu từ góc trên trái.")
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _intersects(points[i - 1], p, points[j - 1], points[j]):
                raise ValueError("Đường biên không được tự cắt.")


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kind: Literal["video", "webcam", "rtsp", "ip"]
    value: str = Field(min_length=1, max_length=255)


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    points: list[Point] = Field(min_length=4, max_length=4)
    width_m: float = Field(ge=0.1, le=10000, allow_inf_nan=False)
    length_m: float = Field(ge=0.1, le=10000, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_quad(self):
        _polygon(self.points, rectangle=True)
        return self


class CameraProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    camera_id: CameraId
    name: str = Field(min_length=1, max_length=100)
    source: Source
    loop: bool = False
    detection: bool = True
    collisions: bool = True
    congestion: bool = True
    stops: bool = True
    use_vlm: bool = False
    roi: list[Point] = Field(default_factory=list, max_length=32)
    calibration: Calibration | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90, allow_inf_nan=False)
    longitude: float | None = Field(default=None, ge=-180, le=180, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_geometry(self):
        if self.roi:
            _polygon(self.roi)
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Nhập đủ cả vĩ độ và kinh độ.")
        if self.source.kind != "video" and self.loop:
            raise ValueError("Chỉ có thể lặp lại tệp video.")
        if not self.detection:
            self.collisions = self.stops = self.congestion = self.use_vlm = False
        return self


class SessionName(BaseModel):
    name: str = Field(min_length=1, max_length=80, pattern=r"\S")


def video_dir(settings: Settings) -> Path:
    return Path(settings.videos_dir).resolve()


def video_files(settings: Settings) -> list[str]:
    root = video_dir(settings)
    if not root.is_dir():
        return []
    return sorted(
        f.name for f in root.iterdir()
        if f.suffix.lower() == ".mp4" and not f.is_symlink() and f.is_file() and f.resolve().parent == root
    )


def stream_kind(url: str) -> str:
    return "rtsp" if urlsplit(url).scheme in {"rtsp", "rtsps"} else "ip"


def resolve_source(source: Source, settings: Settings) -> str | int:
    key = source.value
    if source.kind == "webcam" and key in {str(i) for i in range(10)}:
        return int(key)
    if source.kind == "video" and key in video_files(settings):
        path = video_dir(settings) / key
        if path.resolve() == path:
            return str(path)
    url = settings.camera_streams.get(key)
    if url and source.kind == stream_kind(url):
        return url
    raise ValueError("Nguồn không khả dụng. Kiểm tra tệp hoặc cấu hình CAMERA_STREAMS.")
