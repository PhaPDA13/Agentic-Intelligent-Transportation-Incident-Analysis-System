"""Isolated capture workers. Only the parent writes incidents or talks to the VLM."""

from __future__ import annotations

import json
import math
import os
import time

import cv2
import numpy as np

from app.core.evidence import save_upload
from app.schemas.cameras import CameraProfile

from .homography import HomographyTransformer
from .pipeline import CVPipeline, PipelineConfig, classify_traffic_status, draw_annotations
from .trigger import TriggerConfig


def _capture(source, kind):
    if kind in {"rtsp", "ip"}:
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6500,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6500,
        ])
    if kind == "video":
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    return cv2.VideoCapture(source)


def _jpeg(frame, max_width=1100):
    h, w = frame.shape[:2]
    ratio = min(max_width / w, 960 / h, 1)
    if ratio < 1:
        frame = cv2.resize(frame, (max(1, round(w * ratio)), max(1, round(h * ratio))))
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return encoded.tobytes()


def _limit_native_output():
    # Native video decoders can log full source URLs on connection failures.
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(3)
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            try:
                os.dup2(sink.fileno(), fd)
            except OSError:
                pass
    cv2.setNumThreads(1)


def preview_worker(conn, source, kind):
    _limit_native_output()
    try:
        cap = _capture(source, kind)
        try:
            ok, frame = cap.read()
            if ok:
                conn.send_bytes(_jpeg(frame, 1440))
        finally:
            cap.release()
    finally:
        conn.close()


def pixel_points(points, shape):
    height, width = shape[:2]
    return [(float(x * (width - 1)), float(y * (height - 1))) for x, y in points]


def build_pipeline(profile: CameraProfile, shape, detector=None) -> CVPipeline:
    roi = pixel_points(profile.roi, shape) or None
    transform = None
    if profile.calibration:
        c = profile.calibration
        transform = HomographyTransformer(
            pixel_points(c.points, shape),
            [(0, 0), (c.width_m, 0), (c.width_m, c.length_m), (0, c.length_m)],
            roi,
        )
    config = PipelineConfig(
        camera_id=profile.camera_id,
        save_annotated=False,
        calibration=transform,
        monitoring_roi=roi,
        trigger=TriggerConfig(check_stops=profile.stops, check_congestion=profile.congestion,
                              check_collisions=profile.collisions),
    )
    pipeline = CVPipeline(config, detector=detector)
    pipeline.trigger.image_sink = save_upload
    return pipeline


def _message(conn, kind, payload=None):
    conn.send_bytes(json.dumps([kind, payload], ensure_ascii=False).encode("utf-8"))


def _flush(conn, pipeline, *, end=False):
    if pipeline:
        for event in pipeline.trigger.take_completed(flush=end):
            _message(conn, "event", event.to_dict())


def capture_worker(conn, stop, pause, profile: CameraProfile, source):
    _limit_native_output()
    pipeline = None
    kind = profile.source.kind
    local_file = kind == "video"
    delay = 1
    shape = None
    try:
        if profile.detection:
            _message(conn, "loading")
            import torch
            torch.set_num_threads(min(3, os.cpu_count() or 1))
        while not stop.is_set():
            if pause.is_set():
                stop.wait(0.15)
                continue
            try:
                cap = _capture(source, kind)
            except cv2.error:
                if local_file:
                    raise
                _message(conn, "reconnecting")
                stop.wait(delay)
                delay = min(delay * 2, 30)
                continue
            index = 0
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or not 0.1 < fps <= 240:
                    fps = 25.0
                total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))) if local_file else 0
                started = last_frame = last_status = None
                while cap.isOpened() and not stop.is_set():
                    if pause.is_set():
                        if not local_file:
                            break
                        while pause.is_set() and not stop.wait(0.12):
                            pass
                        continue
                    tick = time.monotonic()
                    try:
                        ok, frame = cap.read()
                    except cv2.error:
                        if local_file:
                            raise
                        break
                    if not ok or frame is None or stop.is_set():
                        break
                    delay = 1
                    if shape is not None and shape != frame.shape[:2]:
                        _flush(conn, pipeline, end=True)
                        pipeline = None
                    shape = frame.shape[:2]
                    if profile.detection and pipeline is None:
                        _message(conn, "loading")
                        pipeline = build_pipeline(profile, shape)
                    if started is None:
                        started = time.monotonic()
                    ts = index / fps if local_file else time.monotonic() - started
                    count, speed, unit, code, label = 0, 0.0, "—", "off", "Chỉ xem"
                    if pipeline:
                        tracks, motion, density, events = pipeline.process_frame(frame, index, ts)
                        count, speed = density["count"], float(density["avg_speed"])
                        unit = pipeline.speed_estimator.speed_unit
                        code, label = classify_traffic_status(count, speed, bool(pipeline.homography),
                                                              pipeline.config.trigger)
                        _flush(conn, pipeline)
                    if last_frame is None or tick - last_frame >= 0.12 or index + 1 == total:
                        image = frame
                        if pipeline:
                            image = draw_annotations(frame, tracks, motion, events, density, speed_unit=unit)
                        if pipeline and profile.roi:
                            poly = np.asarray(pixel_points(profile.roi, shape), dtype=np.int32)
                            cv2.polylines(image, [poly], True, (120, 230, 85), 2, cv2.LINE_AA)
                        conn.send_bytes(_jpeg(image))
                        last_frame = tick
                    if last_status is None or tick - last_status >= 0.7 or index + 1 == total:
                        _message(conn, "status", {
                            "camera_id": profile.camera_id, "timestamp_s": round(ts, 2),
                            "frame_index": index, "total_frames": total, "fps": round(fps, 2),
                            "vehicle_count": int(count), "avg_speed": round(speed, 2),
                            "speed_unit": unit, "calibrated": bool(pipeline and pipeline.homography),
                            "status": code, "status_label": label,
                        })
                        last_status = tick
                    index += 1
                    if local_file:
                        stop.wait(max(0, 1 / fps - (time.monotonic() - tick)))
            finally:
                cap.release()
                _flush(conn, pipeline, end=True)
            if stop.is_set():
                break
            if local_file and (not index or not profile.loop):
                _message(conn, "ended" if index else "error")
                return
            if pipeline:
                pipeline.reset()
            if not local_file:
                if pause.is_set():
                    while pause.is_set() and not stop.wait(0.15):
                        pass
                else:
                    _message(conn, "reconnecting")
                    stop.wait(delay)
                    delay = min(delay * 2, 30)
    except Exception as exc:
        _message(conn, "error", type(exc).__name__)
    finally:
        conn.close()
