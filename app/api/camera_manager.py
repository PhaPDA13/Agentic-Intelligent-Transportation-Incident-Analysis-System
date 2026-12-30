"""One process per managed camera, owned by a single FastAPI worker."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.cv_engine.camera_worker import capture_worker, preview_worker
from app.schemas.cameras import CameraProfile, Source, resolve_source

from .services import IncidentService

_CTX = multiprocessing.get_context("spawn")
ACTIVE = {"starting", "loading", "running", "paused", "reconnecting", "stopping"}


def _source(config, settings):
    try:
        return resolve_source(config, settings)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _finish(process, timeout):
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join(2)
    if process.is_alive():
        process.kill()
        process.join(2)
    process.close()


def _preview(source, kind):
    reader, writer = _CTX.Pipe(duplex=False)
    worker = _CTX.Process(target=preview_worker, args=(writer, source, kind), daemon=True)
    try:
        worker.start()
        writer.close()
        if reader.poll(14):
            return reader.recv_bytes(5 * 1024 * 1024)
    except (EOFError, OSError):
        pass
    finally:
        writer.close()
        reader.close()
        if worker.pid is not None:
            _finish(worker, 0.5)
    raise HTTPException(422, "Không đọc được hình ảnh. Kiểm tra nguồn, định dạng và quyền truy cập.")


@dataclass
class Run:
    worker: Any
    reader: Any
    stop: Any
    pause: Any
    state: str = "starting"
    message: str = ""
    monitor: asyncio.Task | None = None


class CameraManager:
    def __init__(self, service: IncidentService):
        self.service = service
        self.settings = service.settings
        self.profiles = {
            row["camera_id"]: CameraProfile.model_validate(row)
            for row in service.incident_store.camera_profiles()
        }
        self.runs: dict[str, Run] = {}
        self._guard = asyncio.Lock()
        self._previews = asyncio.Semaphore(2)
        self._analysis: set[asyncio.Task] = set()
        self._closing = False

    def state(self, key):
        return self.runs[key].state if key in self.runs else "stopped"

    async def preview(self, config: Source) -> bytes:
        source = _source(config, self.settings)
        if config.kind == "webcam" and any(
            c.source == config and self.state(c.camera_id) in ACTIVE for c in self.profiles.values()
        ):
            raise HTTPException(409, "Webcam đang được sử dụng. Hãy dừng camera trước khi xem thử.")
        async with self._previews:
            return await asyncio.to_thread(_preview, source, config.kind)

    async def preview_file(self, file: Path):
        async with self._previews:
            return await asyncio.to_thread(_preview, str(file), "video")

    def describe(self, operator: bool):
        result = []
        for key, profile in self.profiles.items():
            item = profile.model_dump() if operator else profile.model_dump(
                include={"camera_id", "name", "latitude", "longitude", "detection"}
            )
            item["state"] = self.state(key)
            item["message"] = self.runs[key].message if key in self.runs else ""
            result.append(item)
        return result

    def cameras(self):
        items = {cam["camera_id"]: cam for cam in self.service.list_cameras()["items"]}
        for key, profile in self.profiles.items():
            cam = items.setdefault(key, {
                "camera_id": key, "has_video": False, "is_live": False,
                "stream_url": f"/api/v1/cameras/{key}/stream",
                "snapshot_url": f"/api/v1/cameras/{key}/snapshot",
                "status": "off", "status_label": "Chưa phát",
            })
            cam.update(name=profile.name, managed=True, state=self.state(key),
                       detection=profile.detection,
                       message=self.runs[key].message if key in self.runs else "")
            cam["is_live"] = cam["is_live"] and self.state(key) == "running"
        return {"items": list(items.values())}

    async def save(self, profile: CameraProfile, *, create: bool):
        key = profile.camera_id
        async with self._guard:
            if self.state(key) in ACTIVE:
                raise HTTPException(409, "Dừng camera trước khi sửa.")
            if create and (key in self.service.latest_frames or key in self.service.latest_traffic_status
                           or key in self.settings.camera_tokens):
                raise HTTPException(409, "Mã này đã thuộc một camera gửi từ bên ngoài.")
            _source(profile.source, self.settings)
            await asyncio.to_thread(self.service.incident_store.save_camera, profile.model_dump(), create=create)
            self.profiles[key] = profile
            self.runs.pop(key, None)
            self._clear(key)

    async def remove(self, key: str):
        async with self._guard:
            if key not in self.profiles:
                raise HTTPException(404, "Không tìm thấy cấu hình camera.")
            if self.state(key) in ACTIVE:
                raise HTTPException(409, "Dừng camera trước khi gỡ.")
            await asyncio.to_thread(self.service.incident_store.remove_camera, key)
            self.profiles.pop(key)
            self.runs.pop(key, None)
            self._clear(key)

    def _clear(self, key):
        self.service.latest_frames.pop(key, None)
        self.service.latest_traffic_status.pop(key, None)
        self.service.latest_frame_ts.pop(key, None)
        # Keep frame sequence numbers monotone across restarts.

    async def control(self, key: str, action: str):
        async with self._guard:
            if key not in self.profiles:
                raise HTTPException(404, "Không tìm thấy cấu hình camera.")
            if self._closing:
                raise HTTPException(503, "Máy chủ đang dừng.")
            profile = self.profiles[key]
            run = self.runs.get(key)
            if action in ("stop", "restart") and run and run.state in ACTIVE:
                await self._stop(run)
            if action in ("start", "restart"):
                if self.state(key) in ACTIVE:
                    raise HTTPException(409, "Camera đang hoạt động.")
                if sum(r.state in ACTIVE for r in self.runs.values()) >= self.settings.camera_limit:
                    raise HTTPException(409, "Đã đạt giới hạn camera đồng thời.")
                if profile.detection and not Path("models/best.pt").is_file():
                    raise HTTPException(409, "Thiếu models/best.pt. Tắt nhận diện để chỉ xem video.")
                source = _source(profile.source, self.settings)
                if profile.source.kind == "webcam" and any(
                    other.source == profile.source and self.state(other.camera_id) in ACTIVE
                    for other in self.profiles.values()
                ):
                    raise HTTPException(409, "Webcam đang được sử dụng.")
                reader, writer = _CTX.Pipe(duplex=False)
                stop, pause = _CTX.Event(), _CTX.Event()
                worker = _CTX.Process(
                    target=capture_worker, args=(writer, stop, pause, profile, source), daemon=True
                )
                try:
                    worker.start()
                except Exception:
                    reader.close()
                    raise HTTPException(503, "Không khởi chạy được tiến trình camera.") from None
                finally:
                    writer.close()
                self._clear(key)
                run = self.runs[key] = Run(worker, reader, stop, pause)
                run.monitor = asyncio.create_task(self._monitor(profile, run))
            elif action == "pause" and run and run.state in {"running", "reconnecting"}:
                run.pause.set()
                run.state = "paused"
            elif action == "resume" and run and run.state == "paused":
                run.pause.clear()
                run.state = "starting"
            elif action != "stop":
                raise HTTPException(409, "Thao tác không phù hợp với trạng thái hiện tại.")
            return {"camera_id": key, "state": self.state(key)}

    async def _analyze(self, profile, run, event):
        try:
            await self.service.analyze_capture(event, use_vlm=profile.use_vlm)
        except Exception:
            run.message = "Không lưu được một sự kiện. Kiểm tra mô hình và cơ sở dữ liệu."

    async def _monitor(self, profile: CameraProfile, run: Run):
        key = profile.camera_id
        final = "error"
        try:
            while True:
                payload = await asyncio.to_thread(run.reader.recv_bytes, 6 * 1024 * 1024)
                if payload.startswith(b"\xff\xd8"):
                    if not run.pause.is_set() and not run.stop.is_set():
                        self.service.update_camera_frame(key, payload)
                        run.state = "running"
                    continue
                topic, value = json.loads(payload)
                if topic == "event":
                    # Bound pending VLM work without blocking capture on every inference.
                    while len(self._analysis) >= 12 and not run.stop.is_set():
                        await asyncio.wait(self._analysis, timeout=0.25, return_when=asyncio.FIRST_COMPLETED)
                    job = asyncio.create_task(self._analyze(profile, run, value))
                    self._analysis.add(job)
                    job.add_done_callback(self._analysis.discard)
                elif topic in ("ended", "error"):
                    final = topic
                    break
                elif not run.pause.is_set() and not run.stop.is_set():
                    if topic == "status":
                        await self.service.publish_traffic_status(value)
                    elif topic in ("loading", "reconnecting"):
                        run.state = topic
        except (EOFError, OSError, ValueError):
            pass
        finally:
            run.reader.close()
            await asyncio.to_thread(_finish, run.worker, 0.8)
            run.state = "stopped" if run.stop.is_set() else final
            if run.state == "error":
                run.message = "Không đọc được nguồn hoặc không khởi tạo được mô hình. Thử xem trước và kiểm tra lại."

    async def _stop(self, run: Run):
        run.state = "stopping"
        run.stop.set()
        run.pause.clear()
        if run.monitor:
            done, _ = await asyncio.wait({run.monitor}, timeout=3)
            if not done:
                # The monitor may finish and close its handle as the timeout expires.
                if not run.monitor.done():
                    try:
                        if run.worker.is_alive():
                            run.worker.terminate()
                    except (OSError, ValueError):
                        pass
                await run.monitor
        run.state = "stopped"

    async def close(self):
        async with self._guard:
            self._closing = True
            await asyncio.gather(*(self._stop(r) for r in self.runs.values() if r.state in ACTIVE))
        if self._analysis:
            await asyncio.gather(*self._analysis, return_exceptions=True)
