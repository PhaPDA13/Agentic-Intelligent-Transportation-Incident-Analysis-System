"""2D homography projection and per-track speed/density estimation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

Point2D = tuple[float, float]


@dataclass(frozen=True)
class KinematicState:
    """Estimated motion state for a tracked object at one timestamp."""

    track_id: int
    position: Point2D
    speed: float
    speed_unit: str
    acceleration: float | None
    displacement_from_start: float
    dwell_time_s: float


class HomographyTransformer:
    """Maps image pixel coordinates (u, v) to ground-plane meters (x, y)."""

    def __init__(
        self,
        src_points: Sequence[Point2D],
        dst_points: Sequence[Point2D],
        roi_polygon_px: Sequence[Point2D] | None = None,
    ) -> None:
        src = np.asarray(src_points, dtype=np.float64)
        dst = np.asarray(dst_points, dtype=np.float64)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
            raise ValueError("src_points and dst_points must both have shape (N>=4, 2).")

        if src.shape[0] == 4:
            matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
            matrix = matrix.astype(np.float64)
        else:
            matrix, _ = cv2.findHomography(src, dst)

        if matrix is None or not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("Could not compute a valid invertible homography matrix.")

        self.matrix: np.ndarray = matrix
        self.inv_matrix: np.ndarray = np.linalg.inv(matrix)
        self.src_points: np.ndarray = src
        self.dst_points: np.ndarray = dst
        self.roi_polygon_px: np.ndarray | None = (
            np.asarray(roi_polygon_px, dtype=np.float32) if roi_polygon_px else None
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HomographyTransformer":
        return cls(
            src_points=data["src_points"],
            dst_points=data["dst_points"],
            roi_polygon_px=data.get("roi_polygon_px"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HomographyTransformer":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping in homography config: {path}")
        return cls.from_dict(raw)

    def to_world(self, point_px: Point2D) -> Point2D:
        pts = np.array([[[point_px[0], point_px[1]]]], dtype=np.float64)
        projected = cv2.perspectiveTransform(pts, self.matrix)[0, 0]
        return float(projected[0]), float(projected[1])

    def to_image(self, point_world: Point2D) -> Point2D:
        pts = np.array([[[point_world[0], point_world[1]]]], dtype=np.float64)
        projected = cv2.perspectiveTransform(pts, self.inv_matrix)[0, 0]
        return float(projected[0]), float(projected[1])

    def contains_pixel(self, point_px: Point2D) -> bool:
        if self.roi_polygon_px is None:
            return True
        return cv2.pointPolygonTest(self.roi_polygon_px, (float(point_px[0]), float(point_px[1])), False) >= 0

    def roi_area_m2(self) -> float | None:
        if self.roi_polygon_px is None or len(self.roi_polygon_px) < 3:
            return None
        world_pts = np.array([self.to_world((float(x), float(y))) for x, y in self.roi_polygon_px], dtype=np.float32)
        return float(abs(cv2.contourArea(world_pts)))


class SpeedEstimator:
    """Tracks position history and estimates smoothed speed, acceleration, and frame density."""

    def __init__(
        self,
        homography: HomographyTransformer | None = None,
        window_size: int = 8,
        max_idle_s: float = 5.0,
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2.")
        self.homography = homography
        self.window_size = window_size
        self.max_idle_s = max_idle_s
        self.speed_unit = "km/h" if homography is not None else "px/s"
        self._history: dict[int, deque[tuple[float, float, float]]] = {}
        self._last_speed: dict[int, tuple[float, float]] = {}
        self._anchor: dict[int, tuple[float, float, float]] = {}

    def reset(self) -> None:
        self._history.clear()
        self._last_speed.clear()
        self._anchor.clear()

    def _project(self, bottom_center_px: Point2D) -> Point2D:
        if self.homography is not None:
            return self.homography.to_world(bottom_center_px)
        return float(bottom_center_px[0]), float(bottom_center_px[1])

    def update(
        self,
        track_points: Mapping[int, Point2D],
        timestamp_s: float,
    ) -> dict[int, KinematicState]:
        """Update track histories with bottom-center pixel positions and return kinematics."""
        states: dict[int, KinematicState] = {}

        for track_id, px in track_points.items():
            x, y = self._project(px)
            history = self._history.setdefault(track_id, deque(maxlen=self.window_size))
            if history and timestamp_s <= history[-1][0]:
                # Keep history strictly increasing in time; skip duplicate/out-of-order samples.
                t0, ax, ay = self._anchor[track_id]
                prev_speed = self._last_speed.get(track_id, (timestamp_s, 0.0))[1]
                states[track_id] = KinematicState(
                    track_id=track_id,
                    position=(x, y),
                    speed=prev_speed,
                    speed_unit=self.speed_unit,
                    acceleration=None,
                    displacement_from_start=float(np.hypot(x - ax, y - ay)),
                    dwell_time_s=max(0.0, timestamp_s - t0),
                )
                continue

            history.append((timestamp_s, x, y))
            if track_id not in self._anchor:
                self._anchor[track_id] = (timestamp_s, x, y)

            t_start, x_start, y_start = history[0]
            dt = timestamp_s - t_start
            if dt > 1e-6:
                dist = float(np.hypot(x - x_start, y - y_start))
                raw_speed = dist / dt
                speed = raw_speed * 3.6 if self.homography is not None else raw_speed
            else:
                speed = 0.0

            acceleration: float | None = None
            prev = self._last_speed.get(track_id)
            if prev is not None:
                prev_t, prev_speed = prev
                dt_prev = timestamp_s - prev_t
                if dt_prev > 1e-6:
                    if self.homography is not None:
                        # m/s^2 for calibrated speed (delta km/h -> m/s)
                        acceleration = ((speed - prev_speed) / 3.6) / dt_prev
                    else:
                        # px/s^2 for uncalibrated fallback
                        acceleration = (speed - prev_speed) / dt_prev

            self._last_speed[track_id] = (timestamp_s, speed)
            t0, ax, ay = self._anchor[track_id]
            states[track_id] = KinematicState(
                track_id=track_id,
                position=(x, y),
                speed=speed,
                speed_unit=self.speed_unit,
                acceleration=acceleration,
                displacement_from_start=float(np.hypot(x - ax, y - ay)),
                dwell_time_s=max(0.0, timestamp_s - t0),
            )

        self._prune_stale(timestamp_s)
        return states

    def _prune_stale(self, timestamp_s: float) -> None:
        stale_ids = [
            tid
            for tid, hist in self._history.items()
            if not hist or (timestamp_s - hist[-1][0]) > self.max_idle_s
        ]
        for tid in stale_ids:
            self._history.pop(tid, None)
            self._last_speed.pop(tid, None)
            self._anchor.pop(tid, None)

    def frame_density(self, track_points: Mapping[int, Point2D]) -> dict[str, float | int | None]:
        """Return vehicle count inside ROI and density (vehicles/m^2 when ROI is calibrated)."""
        if self.homography is not None and self.homography.roi_polygon_px is not None:
            in_roi = sum(1 for px in track_points.values() if self.homography.contains_pixel(px))
            area = self.homography.roi_area_m2()
            density = (in_roi / area) if area and area > 0 else None
            return {"count": in_roi, "roi_area_m2": round(area, 2) if area else None, "vehicles_per_m2": density}
        return {"count": len(track_points), "roi_area_m2": None, "vehicles_per_m2": None}
