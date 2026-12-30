"""End-to-end camera tests use temporary files and never access a real webcam or network feed."""

import asyncio
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.cv_engine.camera_worker import build_pipeline
from app.cv_engine.detector import TrackedObject
from app.schemas.cameras import CameraProfile

ROOT = "/api/v1/control"
CAM = ROOT + "/cameras"
HEADERS = {"X-Traffic-Control": "1"}
SOURCE = {"kind": "video", "value": "clip.mp4"}
PROFILE = {"name": "Cổng A", "camera_id": "cam_A", "source": SOURCE, "detection": False, "loop": True}


def client_for(root, **kw):
    from app.api.main import create_app

    settings = Settings(database_url="sqlite:///" + (root / "db.sqlite").as_posix(),
                        qdrant_local_path=":memory:", vlm_provider="mock", videos_dir=str(root), **kw)
    return TestClient(create_app(settings), client=("127.0.0.1", 4560), base_url="http://localhost")


def make_clip(root):
    file = root / SOURCE["value"]
    writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), 15, (160, 96))
    assert writer.isOpened()
    try:
        for i in range(18):
            writer.write(np.full((96, 160, 3), (i * 12, 15, 170), dtype=np.uint8))
    finally:
        writer.release()
    return file.read_bytes()


def test_operator_only_changes(tmp_path):
    private = {"gate": "rtsp://private:secret@camera.invalid/live"}
    viewer = ("viewer", "read")
    operator = ("operator", "admin")
    with client_for(tmp_path, viewer_token="read", operator_token="admin", camera_streams=private) as c:
        assert c.get(ROOT).status_code == 401
        assert c.get("/dashboard", auth=operator).status_code == 200
        assert c.get("/dashboard-assets/control.js").status_code == 200
        assert c.get("/dashboard-assets/control.css").status_code == 200
        profile = dict(PROFILE, source={"kind": "rtsp", "value": "gate"}, loop=False)
        assert c.post(CAM, json=profile, auth=operator).status_code == 403
        assert c.post(CAM, json=profile, headers=HEADERS, auth=viewer).status_code == 403
        assert c.post(CAM, json=profile, auth=operator,
                      headers={**HEADERS, "Origin": "https://other.invalid"}).status_code == 403
        assert c.post(CAM, json=profile, headers=HEADERS, auth=operator).status_code == 201
        for auth in [viewer, operator]:
            response = c.get(ROOT, auth=auth)
            assert "secret" not in response.text
            data = response.json()
            assert data["operator"] is (auth == operator)
            assert ("source" in data["cameras"][0]) is (auth == operator)
            assert ("streams" in data) is (auth == operator)
            assert ("videos" in data) is (auth == operator)
        assert c.post(CAM + "/cam_A/start", auth=viewer, headers=HEADERS).status_code == 403


def test_source_constraints_and_upload(tmp_path):
    with client_for(tmp_path) as c:
        c.headers.update(HEADERS)
        for kind, value in [("rtsp", "rtsp://invalid"), ("ip", "https://invalid"), ("video", "../clip.mp4"),
                            ("video", ".env"), ("webcam", "-1")]:
            assert c.post(ROOT + "/preview", json={"kind": kind, "value": value}).status_code == 422
        url = ROOT + "/videos?name=clip.mp4"
        headers = {"Content-Type": "video/mp4"}
        assert c.post(url, headers=headers, content=b"wrong").status_code == 415
        video = make_clip(tmp_path)
        p = c.post(ROOT + "/preview", json=SOURCE)
        assert p.status_code == 200 and p.content[:2] == b"\xff\xd8"
        result = c.post(url, headers=headers, content=video)
        assert result.status_code == 201, result.text
        name = result.json()["name"]
        assert name != "clip.mp4" and (tmp_path / name).read_bytes() == video
        assert name in c.get(ROOT).json()["videos"]
        assert not list(tmp_path.glob("*.part"))


def wait_until(c, key, condition):
    limit = time.monotonic() + 20
    while time.monotonic() < limit:
        cam = next(x for x in c.get("/api/v1/cameras").json()["items"] if x["camera_id"] == key)
        assert cam["state"] != "error", cam
        if condition(cam):
            return cam
        time.sleep(0.08)
    pytest.fail(str(cam))


def test_camera_lifecycle_and_persistence(tmp_path):
    make_clip(tmp_path)
    base = CAM + "/cam_A"
    with client_for(tmp_path, camera_limit=1) as c:
        c.headers.update(HEADERS)
        assert c.post(CAM, json=PROFILE).status_code == 201
        assert c.post(CAM, json=PROFILE).status_code == 409
        assert c.post(CAM, json=dict(PROFILE, camera_id="cam_B")).status_code == 201
        assert c.post("/api/v1/cameras/cam_A/frame", content=b"").status_code == 409
        assert c.post(base + "/start").status_code == 200
        assert c.post(base + "/start").status_code == 409
        assert c.post(CAM + "/cam_B/start").status_code == 409
        wait_until(c, "cam_A", lambda cam: cam["is_live"])
        assert c.get("/api/v1/cameras/cam_A/snapshot").content[:2] == b"\xff\xd8"
        assert c.put(base, json=PROFILE).status_code == 409
        assert c.post(base + "/pause").json()["state"] == "paused"
        wait_until(c, "cam_A", lambda cam: not cam["is_live"] and cam["state"] == "paused")
        assert c.post(base + "/resume").status_code == 200
        wait_until(c, "cam_A", lambda cam: cam["is_live"])
        assert c.post(base + "/restart").status_code == 200
        wait_until(c, "cam_A", lambda cam: cam["is_live"])
        assert c.post(base + "/stop").json()["state"] == "stopped"
        assert c.put(base, json=dict(PROFILE, name="Cổng mới", loop=False)).status_code == 200
        assert c.post(base + "/start").status_code == 200
        ended = wait_until(c, "cam_A", lambda cam: cam["state"] == "ended")
        assert ended["has_video"] and not ended["is_live"]
    with client_for(tmp_path) as c:
        first = c.get(ROOT).json()["cameras"][0]
        assert first["state"] == "stopped" and first["name"] == "Cổng mới" and not first["loop"]


def test_new_session_separates_list_stats_and_copilot(tmp_path):
    with client_for(tmp_path) as c:
        c.headers.update(HEADERS)
        service = c.app.state.incident_service
        service._get_graph = Mock(side_effect=AssertionError("VLM not allowed"))

        def record(event_id):
            event = {"event_id": event_id, "camera_id": "cam_A", "anomaly_type": "congestion",
                     "summary": "Traffic", "timestamp_s": 10}
            saved = asyncio.run(service.analyze_capture(event, use_vlm=False))
            assert saved["vlm_provider_used"] == "cv_only"

        record("before")
        one = c.post(ROOT + "/sessions", json={"name": "Ca sáng"}).json()["id"]
        record("during")
        two = c.post(ROOT + "/sessions", json={"name": "Ca chiều"}).json()["id"]
        three = c.post(ROOT + "/sessions", json={"name": "Ca tối"}).json()["id"]
        record("after")
        for key, ids in [(one, {"during"}), (two, set()), (three, {"after"}), (None, {"before","during","after"})]:
            params = {"session_id": key} if key else {}
            rows = c.get("/api/v1/incidents", params=params).json()
            assert {r["event_id"] for r in rows["items"]} == ids
            assert c.get("/api/v1/incidents/stats", params=params).json()["total"] == len(ids)
            payload = dict(params, question="Thống kê sự kiện")
            assert c.post("/api/v1/copilot/ask", json=payload).json()["matched_count"] == len(ids)
        assert c.get("/api/v1/incidents?session_id=999").status_code == 404
        service._get_graph.assert_not_called()


def test_calibration_roi_and_alert_switches():
    pts = [[0, 0], [1, 0], [1, 1], [0, 1]]
    calibration = {"points": pts, "length_m": 30, "width_m": 10}
    for invalid in [{"latitude": 10}, {"roi": pts[:2]}, {"roi": [pts[i] for i in (0,2,1,3)]},
                    {"calibration": dict(calibration, points=pts[::-1])}, {"camera_id": "../../"}]:
        with pytest.raises(ValidationError):
            CameraProfile.model_validate({**PROFILE, **invalid})
    profile = CameraProfile.model_validate(dict(PROFILE, calibration=calibration, detection=True, stops=False,
                                                 congestion=False, collisions=False,
                                                 roi=[[0,0], [0.5,0], [0.5,1], [0,1]]))
    detector = Mock()
    detector.detect_and_track.return_value = [
        TrackedObject(i, 1, "car", 0.95, (x, 1., x + 10., 10.)) for i, x in enumerate([5., 75.], 1)
    ]
    pipeline = build_pipeline(profile, (101, 101), detector)
    assert pipeline.speed_estimator.speed_unit == "km/h"
    config = pipeline.config.trigger
    assert not any([config.check_stops, config.check_collisions, config.check_congestion])
    frame = np.zeros((101, 101, 3), dtype=np.uint8)
    tracks, _, density, events = pipeline.process_frame(frame, 0, 0)
    assert len(tracks) == density["count"] == 1 and not events
    assert tracks[0].track_id == 1


def test_stopped_vehicle_evidence_remains_after_removing_profile(tmp_path, monkeypatch):
    from app.core import evidence

    monkeypatch.setattr(evidence, "ROOT", tmp_path)
    make_clip(tmp_path)
    profile = CameraProfile.model_validate(dict(PROFILE, detection=True, collisions=False, congestion=False))
    detector = Mock()
    detector.detect_and_track.return_value = [TrackedObject(1, 1, "car", .96, (5., 8., 30., 20.))]
    frame = np.full((96, 160, 3), 100, dtype=np.uint8)
    pipeline = build_pipeline(profile, frame.shape, detector)
    pipeline.config.trigger.stopped_seconds = 1
    for i in range(6):
        pipeline.process_frame(frame, i, float(i))
    [event] = pipeline.trigger.take_completed(flush=True)
    assert event.anomaly_type == "stopped_vehicle" and event.keyframe_paths
    with client_for(tmp_path) as c:
        c.headers.update(HEADERS)
        assert c.post(CAM, json=profile.model_dump()).status_code == 201
        service = c.app.state.incident_service
        result = asyncio.run(service.analyze_capture(event.to_dict(), use_vlm=False))
        assert result["incident_type"] == "stopped_vehicle"
        assert c.delete(CAM + "/cam_A").status_code == 200
        assert not c.get(ROOT).json()["cameras"]
        assert (tmp_path / SOURCE["value"]).exists()
        params = {"event_id": event.event_id, "path": result["keyframe_paths"][0]}
        assert c.get("/api/v1/keyframes", params=params).content[:2] == b"\xff\xd8"
        assert c.get("/api/v1/incidents?camera_id=cam_A").json()["total"] == 1
        assert c.delete(CAM + "/cam_A").status_code == 404


def test_two_sources_operate_independently(tmp_path):
    make_clip(tmp_path)
    with client_for(tmp_path) as c:
        c.headers.update(HEADERS)
        for key in ["cam_A", "cam_B"]:
            assert c.post(CAM, json=dict(PROFILE, camera_id=key)).status_code == 201
            assert c.post(CAM + "/" + key + "/start").status_code == 200
        for key in ["cam_A", "cam_B"]:
            wait_until(c, key, lambda cam: cam["is_live"])
        assert c.delete(CAM + "/cam_B").status_code == 409
        assert c.post(CAM + "/cam_A/pause").json()["state"] == "paused"
        assert c.post(CAM + "/cam_A/stop").json()["state"] == "stopped"
        wait_until(c, "cam_B", lambda cam: cam["is_live"] and cam["state"] == "running")
        # The second child must be cleaned up by FastAPI shutdown.
        manager = c.app.state.camera_manager
    assert manager.state("cam_B") == "stopped"


def test_reconnection_backoff_then_recovery(monkeypatch):
    import json
    import threading
    from app.cv_engine import camera_worker

    stop = threading.Event()
    pauses = []
    sent = []
    cap = Mock()
    cap.get.return_value = 20
    cap.read.return_value = True, np.zeros((48, 64, 3), dtype=np.uint8)
    capture = Mock(side_effect=[cv2.error("unavailable"), cv2.error("unavailable"), cap])
    monkeypatch.setattr(camera_worker, "_capture", capture)
    monkeypatch.setattr(camera_worker, "_limit_native_output", lambda: None)
    monkeypatch.setattr(stop, "wait", pauses.append)

    def receive(data):
        if data.startswith(b"\xff\xd8"):
            sent.append("frame")
            stop.set()
        else:
            sent.append(json.loads(data)[0])

    profile = CameraProfile.model_validate(dict(PROFILE, source={"kind": "rtsp", "value": "north"}, loop=False))
    pipe = Mock()
    pipe.send_bytes.side_effect = receive
    camera_worker.capture_worker(pipe, stop, threading.Event(), profile, "test")
    assert sent == ["reconnecting", "reconnecting", "frame", "status"]
    assert pauses == [1, 2]
    cap.release.assert_called_once()
    pipe.close.assert_called_once()
