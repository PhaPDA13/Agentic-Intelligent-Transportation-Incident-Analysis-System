"""YOLOv11 + ByteTrack vehicle detector and tracker wrapper."""

from __future__ import annotations

import importlib.util
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .homography import Point2D
from .trigger import TrackedSnapshot


@dataclass(frozen=True)
class TrackedObject:
    """Single detected and tracked vehicle in a frame."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @property
    def bottom_center(self) -> Point2D:
        x1, _, x2, y2 = self.bbox_xyxy
        return (x1 + x2) / 2.0, y2

    def to_snapshot(self) -> TrackedSnapshot:
        return TrackedSnapshot(
            track_id=self.track_id,
            class_name=self.class_name,
            bbox_xyxy=self.bbox_xyxy,
            confidence=self.confidence,
        )


class VehicleDetector:
    """Runs YOLOv11 detection with ByteTrack/BoT-SORT tracking.

    Uses Ultralytics' built-in tracker when ``lap`` is installed, and falls back
    to ``supervision.ByteTrack`` so the pipeline runs offline out of the box.
    """

    def __init__(
        self,
        model_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        device: str | int | None = None,
        classes: Sequence[int] | None = None,
        tracker: str = "bytetrack.yaml",
        verbose: bool = False,
    ) -> None:
        model_str = str(model_path)
        path_obj = Path(model_str)
        if (path_obj.is_absolute() or "/" in model_str or "\\" in model_str) and not path_obj.exists():
            raise FileNotFoundError(f"Model weights not found: {model_str}")

        from ultralytics import YOLO

        self.model_path = model_str
        self.model = YOLO(model_str)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.classes = list(classes) if classes is not None else None
        self.tracker = tracker
        self.verbose = verbose

        self._sv_tracker = None
        if importlib.util.find_spec("lap") is not None:
            self.tracker_backend = "ultralytics"
        else:
            import supervision as sv

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                self._sv_tracker = sv.ByteTrack()
            self.tracker_backend = "supervision"

    @property
    def class_names(self) -> dict[int, str]:
        names = getattr(self.model, "names", {})
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {i: str(v) for i, v in enumerate(names)}

    def reset_tracker(self) -> None:
        """Reset tracker state before starting a new video stream."""
        if self.tracker_backend == "ultralytics":
            if getattr(self.model, "predictor", None) is not None:
                self.model.predictor = None
        elif self._sv_tracker is not None:
            self._sv_tracker.reset()

    def detect(self, frame: np.ndarray) -> list[TrackedObject]:
        """Run raw detection without tracking (useful for sparse/non-contiguous images).

        Returned objects use ``track_id=-1`` to indicate they are untracked detections.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.classes,
            verbose=self.verbose,
        )
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)
        conf_list = boxes.conf.cpu().numpy()
        names = results[0].names if isinstance(results[0].names, dict) else self.class_names

        detections: list[TrackedObject] = []
        for bbox, cls_id, conf in zip(xyxy_list, cls_list, conf_list):
            x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            detections.append(
                TrackedObject(
                    track_id=-1,
                    class_id=int(cls_id),
                    class_name=str(names.get(int(cls_id), str(cls_id))),
                    confidence=float(conf),
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return detections

    def detect_and_track(self, frame: np.ndarray) -> list[TrackedObject]:
        """Run detection + tracking on one BGR frame and return tracked vehicles."""
        if self.tracker_backend == "ultralytics":
            results = self.model.track(
                source=frame,
                persist=True,
                tracker=self.tracker,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                classes=self.classes,
                verbose=self.verbose,
            )
            if not results:
                return []
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0 or boxes.id is None:
                return []
            xyxy_list = boxes.xyxy.cpu().numpy()
            cls_list = boxes.cls.cpu().numpy().astype(int)
            conf_list = boxes.conf.cpu().numpy()
            id_list = boxes.id.cpu().numpy().astype(int)
            names = results[0].names if isinstance(results[0].names, dict) else self.class_names
        else:
            import supervision as sv

            results = self.model.predict(
                source=frame,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                classes=self.classes,
                verbose=self.verbose,
            )
            if not results:
                return []
            detections = sv.Detections.from_ultralytics(results[0])
            tracked_det = self._sv_tracker.update_with_detections(detections)
            if len(tracked_det) == 0 or tracked_det.tracker_id is None:
                return []
            xyxy_list = tracked_det.xyxy
            cls_list = tracked_det.class_id.astype(int)
            conf_list = tracked_det.confidence
            id_list = tracked_det.tracker_id.astype(int)
            names = results[0].names if isinstance(results[0].names, dict) else self.class_names

        tracked: list[TrackedObject] = []
        for bbox, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
            x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            tracked.append(
                TrackedObject(
                    track_id=int(track_id),
                    class_id=int(cls_id),
                    class_name=str(names.get(int(cls_id), str(cls_id))),
                    confidence=float(conf),
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return tracked
