"""Unit tests for app.cv_engine (runs without YOLO weights or GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.cv_engine import (
    AnomalyTrigger,
    AnomalyType,
    CVPipeline,
    HomographyTransformer,
    PipelineConfig,
    SpeedEstimator,
    TrackedObject,
    TrackedSnapshot,
    TriggerConfig,
)
from app.cv_engine.pipeline import classify_traffic_status


def _dummy_frame(color: tuple[int, int, int] = (40, 40, 40)) -> np.ndarray:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:] = color
    return frame


class _MockDetector:
    def __init__(self, sequence: list[list[TrackedObject]]) -> None:
        self._sequence = sequence
        self._index = 0

    def reset_tracker(self) -> None:
        self._index = 0

    def detect(self, frame: np.ndarray) -> list[TrackedObject]:
        items = self.detect_and_track(frame)
        return [
            TrackedObject(-1, o.class_id, o.class_name, o.confidence, o.bbox_xyxy)
            for o in items
        ]

    def detect_and_track(self, frame: np.ndarray) -> list[TrackedObject]:
        if self._index >= len(self._sequence):
            return []
        items = self._sequence[self._index]
        self._index += 1
        return items


def test_homography_round_trip_and_roi_area() -> None:
    src = [(0, 0), (100, 0), (100, 200), (0, 200)]
    dst = [(0, 0), (10, 0), (10, 20), (0, 20)]
    tf = HomographyTransformer(src, dst, roi_polygon_px=src)

    wx, wy = tf.to_world((50, 100))
    assert wx == pytest.approx(5.0, abs=1e-4)
    assert wy == pytest.approx(10.0, abs=1e-4)

    ix, iy = tf.to_image((wx, wy))
    assert ix == pytest.approx(50.0, abs=1e-3)
    assert iy == pytest.approx(100.0, abs=1e-3)

    assert tf.contains_pixel((50, 100))
    assert not tf.contains_pixel((150, 100))
    assert tf.roi_area_m2() == pytest.approx(200.0, abs=1e-3)


def test_homography_rejects_invalid_points() -> None:
    with pytest.raises(ValueError):
        HomographyTransformer([(0, 0), (1, 1)], [(0, 0), (1, 1)])


def test_speed_estimator_calibrated_kmh_and_uncalibrated_px_s() -> None:
    tf = HomographyTransformer(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [(0, 0), (10, 0), (10, 10), (0, 10)],
    )
    cal = SpeedEstimator(homography=tf, window_size=4)
    # Moving 10 px/s along x == 1 m/s == 3.6 km/h
    cal.update({1: (0.0, 50.0)}, 0.0)
    s1 = cal.update({1: (10.0, 50.0)}, 1.0)[1]
    assert s1.speed_unit == "km/h"
    assert s1.speed == pytest.approx(3.6, abs=1e-3)
    assert s1.acceleration == pytest.approx(1.0, abs=1e-3)

    uncal = SpeedEstimator(homography=None, window_size=4)
    uncal.update({7: (10.0, 10.0)}, 0.0)
    s7 = uncal.update({7: (40.0, 50.0)}, 2.0)[7]
    assert s7.speed_unit == "px/s"
    assert s7.speed == pytest.approx(25.0, abs=1e-3)


def test_trigger_stopped_vehicle_with_keyframes_and_cooldown(tmp_path: Path) -> None:
    cfg = TriggerConfig(
        stopped_seconds=4.0,
        stopped_speed_px_s=5.0,
        pre_event_keyframes=3,
        post_event_keyframes=2,
        cooldown_seconds=10.0,
    )
    trigger = AnomalyTrigger(config=cfg, camera_id="cam_test", keyframe_dir=tmp_path / "kf", calibrated=False)
    estimator = SpeedEstimator(homography=None)
    track = TrackedSnapshot(track_id=5, class_name="car", bbox_xyxy=(20, 20, 80, 60), confidence=0.9)

    all_events = []
    for i in range(8):
        ts = float(i)
        kin = estimator.update({5: (50.0, 60.0)}, ts)
        all_events.extend(trigger.evaluate(_dummy_frame(), i, ts, [track], kin))

    assert len(all_events) == 1
    event = all_events[0]
    assert event.anomaly_type == AnomalyType.STOPPED_VEHICLE.value
    assert event.involved_track_ids == [5]
    # 3 pre/event + 2 post keyframes
    assert len(event.keyframe_paths) == 5
    for p in event.keyframe_paths:
        assert Path(p).exists()


def test_trigger_congestion() -> None:
    cfg = TriggerConfig(
        congestion_min_vehicles=3,
        congestion_max_avg_speed_px_s=10.0,
        congestion_seconds=2.0,
        cooldown_seconds=10.0,
    )
    trigger = AnomalyTrigger(config=cfg, camera_id="cam_c", keyframe_dir=None, calibrated=False)
    estimator = SpeedEstimator(homography=None)

    tracks = [
        TrackedSnapshot(track_id=1, class_name="car", bbox_xyxy=(0, 0, 20, 20), confidence=0.9),
        TrackedSnapshot(track_id=2, class_name="motorcycle", bbox_xyxy=(30, 0, 45, 20), confidence=0.9),
        TrackedSnapshot(track_id=3, class_name="truck", bbox_xyxy=(60, 0, 100, 40), confidence=0.9),
    ]
    events = []
    for i in range(4):
        ts = float(i)
        pts = {1: (10.0 + i, 20.0), 2: (37.0 + i, 20.0), 3: (80.0 + i, 40.0)}
        kin = estimator.update(pts, ts)
        events.extend(trigger.evaluate(_dummy_frame(), i, ts, tracks, kin, {"count": 3}))

    assert len(events) == 1
    assert events[0].anomaly_type == AnomalyType.CONGESTION.value
    assert events[0].metrics["vehicle_count"] == 3


def test_trigger_potential_collision() -> None:
    cfg = TriggerConfig(
        collision_iou_threshold=0.2,
        collision_decel_mps2=-3.0,
        collision_stop_speed_kmh=15.0,
    )
    tf = HomographyTransformer(
        [(0, 0), (100, 0), (100, 100), (0, 100)],
        [(0, 0), (10, 0), (10, 10), (0, 10)],
    )
    trigger = AnomalyTrigger(config=cfg, camera_id="cam_col", keyframe_dir=None, calibrated=True)
    estimator = SpeedEstimator(homography=tf, window_size=2)

    # Frame 0 -> 1: track 1 moving fast (10 m/s = 36 km/h)
    # Frame 1 -> 2: track 1 stops suddenly (0 km/h) while overlapping track 2
    seq = [
        (0.0, [
            TrackedSnapshot(1, "car", (0, 0, 20, 20), 0.9),
            TrackedSnapshot(2, "car", (100, 0, 120, 20), 0.9),
        ]),
        (1.0, [
            TrackedSnapshot(1, "car", (100, 0, 120, 20), 0.9),
            TrackedSnapshot(2, "car", (105, 0, 125, 20), 0.9),
        ]),
        (2.0, [
            TrackedSnapshot(1, "car", (100, 0, 120, 20), 0.9),
            TrackedSnapshot(2, "car", (105, 0, 125, 20), 0.9),
        ]),
    ]
    events = []
    for idx, (ts, tracks) in enumerate(seq):
        pts = {t.track_id: ((t.bbox_xyxy[0] + t.bbox_xyxy[2]) / 2.0, t.bbox_xyxy[3]) for t in tracks}
        kin = estimator.update(pts, ts)
        events.extend(trigger.evaluate(_dummy_frame(), idx, ts, tracks, kin))

    assert len(events) == 1
    assert events[0].anomaly_type == AnomalyType.POTENTIAL_COLLISION.value
    assert events[0].involved_track_ids == [1, 2]


def test_pipeline_process_images_writes_json_and_annotations(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(4):
        cv2.imwrite(str(img_dir / f"frame_{i:03d}.jpg"), _dummy_frame((30 + i * 10, 40, 50)))

    obj = TrackedObject(track_id=1, class_id=1, class_name="car", confidence=0.88, bbox_xyxy=(40, 40, 120, 100))
    mock_det = _MockDetector([[obj] for _ in range(4)])
    out_dir = tmp_path / "out"
    config = PipelineConfig(
        output_dir=out_dir,
        save_annotated=True,
        trigger=TriggerConfig(stopped_seconds=2.0, stopped_speed_px_s=5.0, post_event_keyframes=1),
    )
    pipeline = CVPipeline(config, detector=mock_det)
    summary = pipeline.process_images(img_dir, fps=1.0)

    assert summary["frames_processed"] == 4
    assert summary["unique_track_ids"] == 1
    assert summary["events_triggered"] == 1
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "annotated" / "frame_000.jpg").exists()

    events_data = json.loads((out_dir / "events.json").read_text(encoding="utf-8"))
    assert len(events_data) == 1
    assert events_data[0]["anomaly_type"] == "stopped_vehicle"
    assert len(events_data[0]["keyframe_paths"]) >= 2


def test_pipeline_detect_only_skips_tracker_and_triggers(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs_raw"
    img_dir.mkdir()
    for i in range(3):
        cv2.imwrite(str(img_dir / f"frame_{i:03d}.jpg"), _dummy_frame((60, 60, 60)))

    obj = TrackedObject(track_id=1, class_id=0, class_name="motorcycle", confidence=0.95, bbox_xyxy=(20, 20, 70, 90))
    mock_det = _MockDetector([[obj, obj], [], [obj]])
    out_dir = tmp_path / "out_raw"
    config = PipelineConfig(
        output_dir=out_dir,
        save_annotated=True,
        detect_only=True,
        trigger=TriggerConfig(stopped_seconds=0.0, stopped_speed_px_s=999.0),
    )
    pipeline = CVPipeline(config, detector=mock_det)
    summary = pipeline.process_images(img_dir, fps=1.0)

    assert summary["mode"] == "detect_only"
    assert summary["frames_processed"] == 3
    assert summary["total_detections"] == 3
    assert summary["unique_track_ids"] is None
    assert summary["events_triggered"] == 0
    assert (out_dir / "annotated" / "frame_000.jpg").exists()


def test_classify_traffic_status_and_video_callbacks(tmp_path: Path) -> None:
    cfg = TriggerConfig(congestion_min_vehicles=8, congestion_max_avg_speed_kmh=12.0, stopped_seconds=2.0, stopped_speed_px_s=5.0)
    assert classify_traffic_status(1, 30.0, True, cfg) == ("clear", "Thông thoáng")
    assert classify_traffic_status(5, 22.0, True, cfg) == ("moderate", "Đông chậm")
    assert classify_traffic_status(9, 8.0, True, cfg) == ("congested", "Ùn tắc")

    vid_path = tmp_path / "mini.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (320, 180))
    for i in range(4):
        writer.write(_dummy_frame((30 + i * 5, 40, 50)))
    writer.release()

    obj = TrackedObject(track_id=1, class_id=1, class_name="car", confidence=0.9, bbox_xyxy=(40, 40, 120, 100))
    pipeline = CVPipeline(
        PipelineConfig(output_dir=tmp_path / "out_vid", save_annotated=False, trigger=cfg),
        detector=_MockDetector([[obj] for _ in range(4)]),
    )
    events_seen = []
    statuses_seen = []
    frames_seen = []
    pipeline.process_video(
        vid_path,
        on_event=events_seen.append,
        on_status=statuses_seen.append,
        on_frame=lambda img, idx, ts: frames_seen.append((img.shape, idx)),
        status_interval_s=1.0,
    )

    assert len(events_seen) == 1
    assert events_seen[0].anomaly_type == "stopped_vehicle"
    assert len(statuses_seen) >= 3
    assert statuses_seen[0]["status"] == "clear"
    assert statuses_seen[0]["total_frames"] == 4
    assert len(frames_seen) == 4

@pytest.mark.parametrize(("count", "expected"), [(10, 8), (7, 6), (6, 5)])
def test_live_callback_serializes_complete_evidence(tmp_path: Path, count: int, expected: int) -> None:
    video = tmp_path / "test.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 1, (320, 180))
    for _ in range(count):
        writer.write(_dummy_frame())
    writer.release()
    car = TrackedObject(1, 1, "car", 0.9, (10, 20, 40, 60))
    pipe = CVPipeline(
        PipelineConfig(output_dir=tmp_path, save_annotated=False, trigger=TriggerConfig(stopped_seconds=5)),
        detector=_MockDetector([[car]] * count),
    )
    sent = []
    pipe.process_video(video, on_event=lambda ev: sent.append(ev.to_dict()))
    assert len(sent) == 1
    assert len(sent[0]["keyframe_paths"]) == expected
    assert sent == json.loads((tmp_path / "events.json").read_text(encoding="utf-8"))


def test_roi_count_speed_and_congestion_share_track_ids(tmp_path: Path) -> None:
    points = [[0, 0], [100, 0], [100, 100], [0, 100]]
    config = tmp_path / "roi.yaml"
    config.write_text(json.dumps({
        "src_points": points, "roi_polygon_px": points,
        "dst_points": [[0, 0], [10, 0], [10, 10], [0, 10]],
    }))
    sequence = [
        [
            TrackedObject(1, 1, "car", 0.9, (10, 0, 30, 20)),
            TrackedObject(2, 1, "car", 0.9, (50, 0, 70, 20)),
            TrackedObject(3, 1, "car", 0.9, (120 + i*120, 0, 140 + i*120, 20)),
        ] for i in range(4)
    ]
    pipe = CVPipeline(PipelineConfig(
        output_dir=tmp_path, homography_config=config,
        trigger=TriggerConfig(congestion_min_vehicles=2, congestion_seconds=2),
    ), detector=_MockDetector(sequence))
    events = []
    for i in range(4):
        _, _, density, triggered = pipe.process_frame(_dummy_frame(), i, float(i))
        assert density["count"] == 2
        assert density["avg_speed"] == 0.0
        events.extend(triggered)
    assert len(events) == 1
    assert events[0].involved_track_ids == [1, 2]
    assert events[0].metrics["avg_speed"] == 0
