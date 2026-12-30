"""Anomaly trigger filter and keyframe buffering for downstream LangGraph agents."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from .homography import KinematicState


class AnomalyType(str, Enum):
    POTENTIAL_COLLISION = "potential_collision"
    STOPPED_VEHICLE = "stopped_vehicle"
    CONGESTION = "congestion"


@dataclass(frozen=True)
class TrackedSnapshot:
    """Minimal vehicle observation required by AnomalyTrigger (decoupled from YOLO)."""

    track_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass
class TriggerConfig:
    """Thresholds aligned with README.md anomaly rules."""

    # Stopped vehicle (stationary obstacle)
    stopped_seconds: float = 15.0
    stopped_speed_kmh: float = 2.0
    stopped_speed_px_s: float = 8.0

    # Local congestion
    congestion_min_vehicles: int = 8
    congestion_min_density_per_m2: float | None = None
    congestion_max_avg_speed_kmh: float = 12.0
    congestion_max_avg_speed_px_s: float = 35.0
    congestion_seconds: float = 3.0

    # Potential collision (bbox overlap + sudden deceleration toward stop)
    collision_iou_threshold: float = 0.20
    collision_decel_mps2: float = -4.0
    collision_decel_px_s2: float = -120.0
    collision_stop_speed_kmh: float = 8.0
    collision_stop_speed_px_s: float = 25.0

    # Keyframe buffering and alert throttling
    buffer_max_frames: int = 12
    pre_event_keyframes: int = 5
    post_event_keyframes: int = 3
    keyframe_stride: int = 1
    jpeg_quality: int = 85
    cooldown_seconds: float = 20.0
    check_stops: bool = True
    check_congestion: bool = True
    check_collisions: bool = True


@dataclass
class AnomalyEvent:
    """Structured event payload emitted by the CV engine for LangGraph ingestion."""

    event_id: str
    anomaly_type: str
    camera_id: str
    frame_index: int
    timestamp_s: float
    involved_track_ids: list[int]
    metrics: dict[str, Any]
    summary: str
    keyframe_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class _BufferedFrame:
    frame_index: int
    timestamp_s: float
    jpeg_bytes: bytes


@dataclass
class _PendingCapture:
    event: AnomalyEvent
    event_dir: Path
    remaining: int


class AnomalyTrigger:
    """Evaluates kinematic & spatial rules and packages keyframes on anomaly triggers."""

    def __init__(
        self,
        config: TriggerConfig | None = None,
        camera_id: str = "cam_01",
        keyframe_dir: str | Path | None = None,
        calibrated: bool = False,
    ) -> None:
        self.config = config or TriggerConfig()
        self.image_sink: Callable[[str, str, bytes], str] | None = None
        self.camera_id = camera_id
        self.keyframe_dir = Path(keyframe_dir) if keyframe_dir is not None else None
        self.calibrated = calibrated

        self._buffer: deque[_BufferedFrame] = deque(maxlen=max(1, self.config.buffer_max_frames))
        self._stopped_since: dict[int, float] = {}
        self._congestion_since: float | None = None
        self._last_trigger_ts: dict[str, float] = {}
        self._pending: list[_PendingCapture] = []
        self._ready: list[AnomalyEvent] = []
        self._current_frame: np.ndarray | None = None
        self._seen_buffer_count = 0

    def reset(self) -> None:
        self._buffer.clear()
        self._stopped_since.clear()
        self._congestion_since = None
        self._last_trigger_ts.clear()
        self._pending.clear()
        self._ready.clear()
        self._current_frame = None
        self._seen_buffer_count = 0

    def _encode_jpeg(self, frame: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)],
        )
        if not ok:
            raise RuntimeError("Failed to encode keyframe to JPEG.")
        return buf.tobytes()

    def _save_jpeg(self, target_dir: Path, label: str, bf: _BufferedFrame) -> str:
        if self.image_sink is not None:
            return self.image_sink(self.camera_id, target_dir.name, bf.jpeg_bytes)
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{label}_f{bf.frame_index:06d}.jpg"
        path.write_bytes(bf.jpeg_bytes)
        return str(path.as_posix())

    def _cooldown_ready(self, key: str, timestamp_s: float) -> bool:
        last = self._last_trigger_ts.get(key)
        return last is None or (timestamp_s - last) >= self.config.cooldown_seconds

    def _register_event(
        self,
        anomaly_type: AnomalyType,
        frame_index: int,
        timestamp_s: float,
        involved_track_ids: list[int],
        metrics: dict[str, Any],
        summary: str,
        cooldown_key: str,
    ) -> AnomalyEvent:
        self._last_trigger_ts[cooldown_key] = timestamp_s
        event_id = f"{self.camera_id}_{anomaly_type.value}_f{frame_index:06d}_{uuid.uuid4().hex[:6]}"
        event = AnomalyEvent(
            event_id=event_id,
            anomaly_type=anomaly_type.value,
            camera_id=self.camera_id,
            frame_index=frame_index,
            timestamp_s=round(timestamp_s, 3),
            involved_track_ids=involved_track_ids,
            metrics=metrics,
            summary=summary,
        )
        if self.keyframe_dir is not None:
            event_dir = self.keyframe_dir / event_id
            if self._current_frame is not None and (not self._buffer or self._buffer[-1].frame_index != frame_index):
                self._buffer.append(_BufferedFrame(frame_index, timestamp_s, self._encode_jpeg(self._current_frame)))
            pre_frames = list(self._buffer)[-max(1, self.config.pre_event_keyframes) :]
            for idx, bf in enumerate(pre_frames):
                label = "event" if idx == len(pre_frames) - 1 else f"pre{len(pre_frames) - 1 - idx:02d}"
                event.keyframe_paths.append(self._save_jpeg(event_dir, label, bf))
            if self.config.post_event_keyframes > 0:
                self._pending.append(
                    _PendingCapture(event=event, event_dir=event_dir, remaining=self.config.post_event_keyframes)
                )
        return event

    def _update_pending_captures(self, bf: _BufferedFrame) -> None:
        still_pending: list[_PendingCapture] = []
        for item in self._pending:
            post_idx = self.config.post_event_keyframes - item.remaining + 1
            item.event.keyframe_paths.append(self._save_jpeg(item.event_dir, f"post{post_idx:02d}", bf))
            item.remaining -= 1
            if item.remaining > 0:
                still_pending.append(item)
            else:
                self._ready.append(item.event)
        self._pending = still_pending

    def take_completed(self, *, flush: bool = False) -> list[AnomalyEvent]:
        """Deliver each capture once. At EOF keep the available frames of partial captures."""
        ready, self._ready = self._ready, []
        if flush:
            ready.extend(item.event for item in self._pending)
            self._pending.clear()
        return ready

    def evaluate(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_s: float,
        tracks: Sequence[TrackedSnapshot],
        kinematics: Mapping[int, KinematicState],
        density_info: Mapping[str, Any] | None = None,
        flow: Mapping[int, KinematicState] | None = None,
    ) -> list[AnomalyEvent]:
        """Buffer frame, append post-event keyframes, and evaluate all anomaly rules."""
        if not (self.config.check_stops or self.config.check_congestion or self.config.check_collisions):
            return []
        self._current_frame = frame
        self._seen_buffer_count += 1
        current_bf: _BufferedFrame | None = None
        if self.config.keyframe_stride <= 1 or (self._seen_buffer_count - 1) % self.config.keyframe_stride == 0:
            current_bf = _BufferedFrame(frame_index, timestamp_s, self._encode_jpeg(frame))
            self._buffer.append(current_bf)
            if self._pending:
                self._update_pending_captures(current_bf)
        elif self._pending:
            current_bf = _BufferedFrame(frame_index, timestamp_s, self._encode_jpeg(frame))
            self._update_pending_captures(current_bf)

        emitted: list[AnomalyEvent] = []
        if self.config.check_stops:
            emitted.extend(self._check_stopped_vehicles(frame_index, timestamp_s, tracks, kinematics))
        if self.config.check_congestion:
            emitted.extend(self._check_congestion(frame_index, timestamp_s, flow if flow is not None else kinematics, density_info))
        if self.config.check_collisions:
            emitted.extend(self._check_potential_collisions(frame_index, timestamp_s, tracks, kinematics))
        if self.keyframe_dir is None or self.config.post_event_keyframes <= 0:
            self._ready.extend(emitted)
        self._current_frame = None
        return emitted

    def _check_stopped_vehicles(
        self,
        frame_index: int,
        timestamp_s: float,
        tracks: Sequence[TrackedSnapshot],
        kinematics: Mapping[int, KinematicState],
    ) -> list[AnomalyEvent]:
        speed_thresh = self.config.stopped_speed_kmh if self.calibrated else self.config.stopped_speed_px_s
        unit = "km/h" if self.calibrated else "px/s"
        active_ids = {t.track_id for t in tracks}
        for tid in list(self._stopped_since):
            if tid not in active_ids:
                self._stopped_since.pop(tid, None)

        events: list[AnomalyEvent] = []
        for track in tracks:
            state = kinematics.get(track.track_id)
            if state is None:
                continue
            if state.speed <= speed_thresh:
                start_t = self._stopped_since.setdefault(track.track_id, timestamp_s)
                stopped_dur = timestamp_s - start_t
                cooldown_key = f"{AnomalyType.STOPPED_VEHICLE.value}:{track.track_id}"
                if stopped_dur >= self.config.stopped_seconds and self._cooldown_ready(cooldown_key, timestamp_s):
                    events.append(
                        self._register_event(
                            anomaly_type=AnomalyType.STOPPED_VEHICLE,
                            frame_index=frame_index,
                            timestamp_s=timestamp_s,
                            involved_track_ids=[track.track_id],
                            metrics={
                                "class_name": track.class_name,
                                "stopped_duration_s": round(stopped_dur, 2),
                                "speed": round(state.speed, 2),
                                "speed_unit": unit,
                                "calibrated": self.calibrated,
                            },
                            summary=(
                                f"Track #{track.track_id} ({track.class_name}) stationary for "
                                f"{stopped_dur:.1f}s (speed {state.speed:.1f} {unit})."
                            ),
                            cooldown_key=cooldown_key,
                        )
                    )
            else:
                self._stopped_since.pop(track.track_id, None)
        return events

    def _check_congestion(
        self,
        frame_index: int,
        timestamp_s: float,
        kinematics: Mapping[int, KinematicState],
        density_info: Mapping[str, Any] | None,
    ) -> list[AnomalyEvent]:
        if not kinematics:
            self._congestion_since = None
            return []

        unit = "km/h" if self.calibrated else "px/s"
        max_avg_speed = (
            self.config.congestion_max_avg_speed_kmh
            if self.calibrated
            else self.config.congestion_max_avg_speed_px_s
        )
        avg_speed = sum(s.speed for s in kinematics.values()) / len(kinematics)
        count = int(density_info["count"]) if density_info and "count" in density_info else len(kinematics)
        v_per_m2 = density_info.get("vehicles_per_m2") if density_info else None

        dense = count >= self.config.congestion_min_vehicles
        if self.config.congestion_min_density_per_m2 is not None and v_per_m2 is not None:
            dense = v_per_m2 >= self.config.congestion_min_density_per_m2

        if dense and avg_speed <= max_avg_speed:
            start_t = self._congestion_since
            if start_t is None:
                self._congestion_since = timestamp_s
                return []
            duration = timestamp_s - start_t
            cooldown_key = AnomalyType.CONGESTION.value
            if duration >= self.config.congestion_seconds and self._cooldown_ready(cooldown_key, timestamp_s):
                return [
                    self._register_event(
                        anomaly_type=AnomalyType.CONGESTION,
                        frame_index=frame_index,
                        timestamp_s=timestamp_s,
                        involved_track_ids=sorted(kinematics.keys()),
                        metrics={
                            "vehicle_count": count,
                            "vehicles_per_m2": round(float(v_per_m2), 4) if v_per_m2 is not None else None,
                            "avg_speed": round(avg_speed, 2),
                            "speed_unit": unit,
                            "duration_s": round(duration, 2),
                            "calibrated": self.calibrated,
                        },
                        summary=(
                            f"Congestion detected: {count} vehicles, avg speed {avg_speed:.1f} {unit} "
                            f"sustained for {duration:.1f}s."
                        ),
                        cooldown_key=cooldown_key,
                    )
                ]
        else:
            self._congestion_since = None
        return []

    def _check_potential_collisions(
        self,
        frame_index: int,
        timestamp_s: float,
        tracks: Sequence[TrackedSnapshot],
        kinematics: Mapping[int, KinematicState],
    ) -> list[AnomalyEvent]:
        decel_thresh = self.config.collision_decel_mps2 if self.calibrated else self.config.collision_decel_px_s2
        stop_thresh = self.config.collision_stop_speed_kmh if self.calibrated else self.config.collision_stop_speed_px_s
        unit = "km/h" if self.calibrated else "px/s"
        accel_unit = "m/s^2" if self.calibrated else "px/s^2"

        events: list[AnomalyEvent] = []
        n = len(tracks)
        for i in range(n):
            a = tracks[i]
            sa = kinematics.get(a.track_id)
            if sa is None:
                continue
            for j in range(i + 1, n):
                b = tracks[j]
                sb = kinematics.get(b.track_id)
                if sb is None:
                    continue
                iou = bbox_iou(a.bbox_xyxy, b.bbox_xyxy)
                if iou < self.config.collision_iou_threshold:
                    continue
                a_drop = sa.acceleration is not None and sa.acceleration <= decel_thresh and sa.speed <= stop_thresh
                b_drop = sb.acceleration is not None and sb.acceleration <= decel_thresh and sb.speed <= stop_thresh
                if not (a_drop or b_drop):
                    continue
                pair = sorted((a.track_id, b.track_id))
                cooldown_key = f"{AnomalyType.POTENTIAL_COLLISION.value}:{pair[0]}-{pair[1]}"
                if not self._cooldown_ready(cooldown_key, timestamp_s):
                    continue
                events.append(
                    self._register_event(
                        anomaly_type=AnomalyType.POTENTIAL_COLLISION,
                        frame_index=frame_index,
                        timestamp_s=timestamp_s,
                        involved_track_ids=pair,
                        metrics={
                            "iou": round(iou, 3),
                            "speeds": {str(a.track_id): round(sa.speed, 2), str(b.track_id): round(sb.speed, 2)},
                            "speed_unit": unit,
                            "accelerations": {
                                str(a.track_id): round(sa.acceleration, 2) if sa.acceleration is not None else None,
                                str(b.track_id): round(sb.acceleration, 2) if sb.acceleration is not None else None,
                            },
                            "accel_unit": accel_unit,
                            "classes": {str(a.track_id): a.class_name, str(b.track_id): b.class_name},
                            "calibrated": self.calibrated,
                        },
                        summary=(
                            f"Potential collision between #{pair[0]} and #{pair[1]} "
                            f"(IoU={iou:.2f}, sudden deceleration toward stop)."
                        ),
                        cooldown_key=cooldown_key,
                    )
                )
        return events
