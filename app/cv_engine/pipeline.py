"""End-to-end CV Engine pipeline (detect -> track -> kinematics -> anomaly trigger)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import cv2
import numpy as np

from .detector import TrackedObject, VehicleDetector
from .homography import HomographyTransformer, KinematicState, SpeedEstimator
from .trigger import AnomalyEvent, AnomalyTrigger, TriggerConfig


class DetectorProtocol(Protocol):
    def detect(self, frame: np.ndarray) -> list[TrackedObject]: ...
    def detect_and_track(self, frame: np.ndarray) -> list[TrackedObject]: ...
    def reset_tracker(self) -> None: ...


@dataclass
class PipelineConfig:
    model_path: str | Path = "models/best.pt"
    camera_id: str = "cam_01"
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    device: str | int | None = None
    tracker: str = "bytetrack.yaml"
    homography_config: str | Path | None = None
    output_dir: str | Path = "runs/cv_engine"
    save_annotated: bool = True
    detect_only: bool = False
    max_frames: int | None = None
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    calibration: HomographyTransformer | None = None
    monitoring_roi: list[tuple[float, float]] | None = None


def _color_for_class(class_name: str) -> tuple[int, int, int]:
    palette = {
        "motorcycle": (0, 215, 255),
        "motorbike": (0, 215, 255),
        "car": (80, 200, 120),
        "truck": (255, 144, 30),
        "bus": (200, 100, 255),
    }
    return palette.get(class_name.casefold(), (255, 255, 0))


def draw_annotations(
    frame: np.ndarray,
    tracks: Sequence[TrackedObject],
    kinematics: Mapping[int, KinematicState],
    events: Sequence[AnomalyEvent],
    density_info: Mapping[str, Any] | None = None,
    speed_unit: str = "px/s",
    detect_only: bool = False,
) -> np.ndarray:
    """Return a copy of frame annotated with bounding boxes, IDs, speeds, and alerts."""
    canvas = frame.copy()
    alert_ids = {tid for event in events for tid in event.involved_track_ids}

    for obj in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in obj.bbox_xyxy)
        color = (0, 0, 255) if (not detect_only and obj.track_id in alert_ids) else _color_for_class(obj.class_name)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        state = None if detect_only else kinematics.get(obj.track_id)
        if state is not None:
            label = f"#{obj.track_id} {obj.class_name} {state.speed:.1f} {state.speed_unit}"
        elif obj.track_id >= 0 and not detect_only:
            label = f"#{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
        else:
            label = f"{obj.class_name} {obj.confidence:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, top - th - 6), (x1 + tw + 6, top), color, -1)
        cv2.putText(canvas, label, (x1 + 3, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

    count = int(density_info["count"]) if density_info and "count" in density_info else len(tracks)
    if detect_only:
        hud = f"Vehicles: {count} | Mode: detect-only"
    else:
        display_unit = next(iter(kinematics.values())).speed_unit if kinematics else speed_unit
        avg_speed = (density_info or {}).get("avg_speed")
        if avg_speed is None:
            avg_speed = sum(s.speed for s in kinematics.values()) / len(kinematics) if kinematics else 0.0
        hud = f"Vehicles: {count} | Avg speed: {avg_speed:.1f} {display_unit}"
    cv2.rectangle(canvas, (10, 10), (420, 40), (20, 20, 20), -1)
    cv2.putText(canvas, hud, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)

    if events:
        banner = f"ALERT: {', '.join(sorted({e.anomaly_type for e in events}))}"
        cv2.rectangle(canvas, (10, 46), (10 + max(260, len(banner) * 11), 76), (0, 0, 200), -1)
        cv2.putText(canvas, banner, (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


def classify_traffic_status(
    vehicle_count: int,
    avg_speed: float,
    calibrated: bool,
    trigger_cfg: TriggerConfig,
) -> tuple[str, str]:
    """Classify current frame flow into clear / moderate / congested."""
    max_speed = (
        trigger_cfg.congestion_max_avg_speed_kmh
        if calibrated
        else trigger_cfg.congestion_max_avg_speed_px_s
    )
    min_cong = max(1, trigger_cfg.congestion_min_vehicles)
    if vehicle_count >= min_cong and avg_speed <= max_speed:
        return "congested", "Ùn tắc"
    if vehicle_count >= max(3, min_cong // 2) or (vehicle_count >= 2 and avg_speed <= max_speed * 1.5):
        return "moderate", "Đông chậm"
    return "clear", "Thông thoáng"


class CVPipeline:
    """Coordinates vehicle detection/tracking, kinematics, and anomaly triggering."""

    def __init__(
        self,
        config: PipelineConfig,
        detector: DetectorProtocol | None = None,
    ) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.keyframe_dir = self.output_dir / "keyframes"

        self.roi = np.asarray(config.monitoring_roi, dtype=np.float32) if config.monitoring_roi else None
        self.homography = config.calibration or (
            HomographyTransformer.from_yaml(config.homography_config)
            if config.homography_config is not None
            else None
        )
        self.speed_estimator = SpeedEstimator(homography=self.homography)
        self.trigger = AnomalyTrigger(
            config=config.trigger,
            camera_id=config.camera_id,
            keyframe_dir=self.keyframe_dir,
            calibrated=self.homography is not None,
        )
        self.detector: DetectorProtocol = (
            detector
            if detector is not None
            else VehicleDetector(
                model_path=config.model_path,
                conf=config.conf,
                iou=config.iou,
                imgsz=config.imgsz,
                device=config.device,
                tracker=config.tracker,
            )
        )

    def reset(self) -> None:
        self.detector.reset_tracker()
        self.speed_estimator.reset()
        self.trigger.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_s: float,
    ) -> tuple[list[TrackedObject], dict[int, KinematicState], dict[str, Any], list[AnomalyEvent]]:
        if self.config.detect_only:
            detections = self.detector.detect(frame)
            return detections, {}, {"count": len(detections)}, []
        tracks = self.detector.detect_and_track(frame)
        if self.roi is not None:
            tracks = [obj for obj in tracks if cv2.pointPolygonTest(self.roi, obj.bottom_center, False) >= 0]
        track_points = {obj.track_id: obj.bottom_center for obj in tracks}
        kinematics = self.speed_estimator.update(track_points, timestamp_s)
        density_info = self.speed_estimator.frame_density(track_points)
        flow = {
            tid: state for tid, state in kinematics.items()
            if self.homography is None or self.homography.contains_pixel(track_points[tid])
        }
        density_info["avg_speed"] = sum(s.speed for s in flow.values()) / len(flow) if flow else 0.0
        snapshots = [obj.to_snapshot() for obj in tracks]
        events = self.trigger.evaluate(
            frame=frame,
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            tracks=snapshots,
            kinematics=kinematics,
            density_info=density_info,
            flow=flow,
        )
        return tracks, kinematics, density_info, events

    def _write_outputs(
        self,
        source: str,
        frames_processed: int,
        unique_track_ids: set[int],
        total_detections: int,
        events: list[AnomalyEvent],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        events_path = self.output_dir / "events.json"
        events_payload = [event.to_dict() for event in events]
        events_path.write_text(json.dumps(events_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        tracker_backend = None if self.config.detect_only else getattr(self.detector, "tracker_backend", None)
        summary: dict[str, Any] = {
            "camera_id": self.config.camera_id,
            "source": source,
            "mode": "detect_only" if self.config.detect_only else "track_and_trigger",
            "tracker_backend": tracker_backend,
            "calibrated": self.homography is not None,
            "speed_unit": None if self.config.detect_only else self.speed_estimator.speed_unit,
            "frames_processed": frames_processed,
            "total_detections": total_detections,
            "unique_track_ids": None if self.config.detect_only else len(unique_track_ids),
            "events_triggered": len(events),
            "events_path": str(events_path.as_posix()),
        }
        if extra:
            summary.update(extra)

        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return summary

    def process_video(
        self,
        video_path: str | Path,
        fps_override: float | None = None,
        on_event: Callable[[AnomalyEvent], None] | None = None,
        on_status: Callable[[dict[str, Any]], None] | None = None,
        on_frame: Callable[[np.ndarray, int, float], None] | None = None,
        status_interval_s: float = 1.0,
        realtime: bool = False,
    ) -> dict[str, Any]:
        source = Path(video_path)
        if not source.exists():
            raise FileNotFoundError(f"Video not found: {source}")

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {source}")

        self.reset()
        fps = fps_override or float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if self.config.max_frames is not None and (total_frames == 0 or self.config.max_frames < total_frames):
            total_frames = self.config.max_frames
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer: cv2.VideoWriter | None = None
        annotated_path: Path | None = None
        if self.config.save_annotated:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            annotated_path = self.output_dir / f"{source.stem}_annotated.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (width, height))

        events: list[AnomalyEvent] = []
        unique_ids: set[int] = set()
        total_detections = 0
        frame_idx = 0
        last_status_ts = -1e9
        try:
            while True:
                if self.config.max_frames is not None and frame_idx >= self.config.max_frames:
                    break
                frame_start = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp_s = frame_idx / fps
                tracks, kinematics, density_info, frame_events = self.process_frame(frame, frame_idx, timestamp_s)
                total_detections += len(tracks)
                if not self.config.detect_only:
                    unique_ids.update(obj.track_id for obj in tracks if obj.track_id >= 0)
                events.extend(frame_events)
                for ev in self.trigger.take_completed():
                    if on_event is not None:
                        on_event(ev)
                if on_status is not None and (timestamp_s - last_status_ts) >= max(0.2, status_interval_s):
                    last_status_ts = timestamp_s
                    count = int(density_info["count"]) if "count" in density_info else len(tracks)
                    avg_speed = float(density_info.get("avg_speed", 0.0))
                    status_code, status_label = classify_traffic_status(
                        vehicle_count=count,
                        avg_speed=avg_speed,
                        calibrated=self.homography is not None,
                        trigger_cfg=self.config.trigger,
                    )
                    on_status(
                        {
                            "camera_id": self.config.camera_id,
                            "frame_index": frame_idx,
                            "total_frames": total_frames,
                            "timestamp_s": round(timestamp_s, 2),
                            "vehicle_count": count,
                            "avg_speed": round(avg_speed, 2),
                            "speed_unit": self.speed_estimator.speed_unit,
                            "status": status_code,
                            "status_label": status_label,
                            "fps": round(fps, 2),
                            "calibrated": self.homography is not None,
                        }
                    )
                annotated: np.ndarray | None = None
                if writer is not None or on_frame is not None:
                    annotated = draw_annotations(
                        frame,
                        tracks,
                        kinematics,
                        frame_events,
                        density_info,
                        speed_unit=self.speed_estimator.speed_unit,
                        detect_only=self.config.detect_only,
                    )
                if on_frame is not None and annotated is not None:
                    on_frame(annotated, frame_idx, timestamp_s)
                if writer is not None and annotated is not None:
                    writer.write(annotated)
                frame_idx += 1
                if realtime and fps > 0:
                    remaining = (1.0 / fps) - (time.monotonic() - frame_start)
                    if remaining > 0:
                        time.sleep(remaining)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if on_event is not None:
                for ev in self.trigger.take_completed(flush=True):
                    on_event(ev)

        extra = {"fps": fps}
        if annotated_path is not None:
            extra["annotated_output"] = str(annotated_path.as_posix())
        return self._write_outputs(str(source.as_posix()), frame_idx, unique_ids, total_detections, events, extra)

    def process_images(
        self,
        image_dir: str | Path,
        fps: float = 1.0,
        pattern: str = "*.jpg",
    ) -> dict[str, Any]:
        source = Path(image_dir)
        if not source.is_dir():
            raise NotADirectoryError(f"Image directory not found: {source}")
        if fps <= 0:
            raise ValueError("fps must be positive.")

        files = sorted(source.glob(pattern))
        if self.config.max_frames is not None:
            files = files[: self.config.max_frames]
        if not files:
            raise FileNotFoundError(f"No images matching {pattern!r} in {source}")

        self.reset()
        annotated_dir: Path | None = None
        if self.config.save_annotated:
            annotated_dir = self.output_dir / "annotated"
            annotated_dir.mkdir(parents=True, exist_ok=True)

        events: list[AnomalyEvent] = []
        unique_ids: set[int] = set()
        total_detections = 0
        frames_processed = 0
        for frame_idx, path in enumerate(files):
            frame = cv2.imread(str(path))
            if frame is None:
                raise RuntimeError(f"Failed to read image: {path}")
            timestamp_s = frame_idx / fps
            tracks, kinematics, density_info, frame_events = self.process_frame(frame, frame_idx, timestamp_s)
            total_detections += len(tracks)
            if not self.config.detect_only:
                unique_ids.update(obj.track_id for obj in tracks if obj.track_id >= 0)
            events.extend(frame_events)
            self.trigger.take_completed()
            if annotated_dir is not None:
                annotated = draw_annotations(
                    frame,
                    tracks,
                    kinematics,
                    frame_events,
                    density_info,
                    speed_unit=self.speed_estimator.speed_unit,
                    detect_only=self.config.detect_only,
                )
                cv2.imwrite(str(annotated_dir / path.name), annotated)
            frames_processed += 1

        extra = {"fps": fps, "pattern": pattern}
        if annotated_dir is not None:
            extra["annotated_output"] = str(annotated_dir.as_posix())
        return self._write_outputs(str(source.as_posix()), frames_processed, unique_ids, total_detections, events, extra)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CV Engine on a video file or image folder.")
    parser.add_argument("--source", type=Path, required=True, help="Video file path or image directory.")
    parser.add_argument(
        "--model",
        type=str,
        default=PipelineConfig.model_path,
        help="Path to YOLO weights (default: models/best.pt).",
    )
    parser.add_argument("--camera-id", type=str, default="cam_01")
    parser.add_argument("--homography", type=Path, default=None, help="Optional YAML homography config.")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fps", type=float, default=None, help="FPS override for video or FPS for image folders.")
    parser.add_argument("--pattern", type=str, default="*.jpg", help="Glob pattern when --source is a folder.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/cv_engine"))
    parser.add_argument("--detect-only", action="store_true", help="Run raw detection without tracking/triggers (for sparse images).")
    parser.add_argument("--no-annotate", action="store_true", help="Skip saving annotated video/images.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = PipelineConfig(
        model_path=args.model,
        camera_id=args.camera_id,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        tracker=args.tracker,
        homography_config=args.homography,
        output_dir=args.out,
        save_annotated=not args.no_annotate,
        detect_only=args.detect_only,
        max_frames=args.max_frames,
    )
    pipeline = CVPipeline(config)
    if args.source.is_dir():
        summary = pipeline.process_images(args.source, fps=args.fps or 1.0, pattern=args.pattern)
    else:
        summary = pipeline.process_video(args.source, fps_override=args.fps)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
