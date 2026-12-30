"""Tests for Phase 3 backend: config, SQLAlchemy store, broadcaster, service, and FastAPI routes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.agents.providers import MockVLMProvider
from app.api.services import IncidentService, infer_filters_from_question
from app.api.ws import AlertBroadcaster
from app.core.config import Settings, load_dotenv_file
from app.db.incident_store import IncidentStore
from app.db.qdrant_store import QdrantLawStore

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"


class _FakeWebSocket:
    def __init__(self, fail: bool = False) -> None:
        self.accepted = False
        self.messages: list[str] = []
        self._fail = fail

    async def accept(self) -> None:
        self.accepted = True

    async def send_text(self, data: str) -> None:
        if self._fail:
            raise RuntimeError("client disconnected")
        self.messages.append(data)


def _build_test_service(vlm_override: dict | None = None) -> IncidentService:
    settings = Settings(
        database_url="sqlite:///:memory:",
        vlm_provider="mock",
        qdrant_local_path=":memory:",
        knowledge_base_dir=str(KB_DIR),
    )
    law_store = QdrantLawStore(collection_name="test_api_laws", local_path=":memory:")
    law_store.index_directory(KB_DIR)
    return IncidentService(
        settings=settings,
        incident_store=IncidentStore("sqlite:///:memory:"),
        law_retriever=law_store,
        vlm_provider=MockVLMProvider(response_override=vlm_override),
    )


def test_load_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('TEST_TRAFFIC_KEY="hello"\n# comment\nTEST_EXISTING=override\n', encoding="utf-8")
    monkeypatch.delenv("TEST_TRAFFIC_KEY", raising=False)
    monkeypatch.setenv("TEST_EXISTING", "keep_me")

    load_dotenv_file(env_file)
    assert __import__("os").environ["TEST_TRAFFIC_KEY"] == "hello"
    assert __import__("os").environ["TEST_EXISTING"] == "keep_me"


def test_incident_store_upsert_filter_and_stats() -> None:
    store = IncidentStore("sqlite:///:memory:")
    base_result = {
        "event_id": "ev_001",
        "camera_id": "cam_a",
        "anomaly_type": "congestion",
        "frame_index": 10,
        "timestamp_s": 5.0,
        "severity_level": 2,
        "severity_label": "medium",
        "routing_action": "dispatch_report",
        "routing_reason": "Ùn tắc cục bộ",
        "vlm_provider_used": "mock",
        "scene_analysis": {"summary": "Đông xe"},
        "retrieved_laws": [{"section": "Ùn tắc", "source": "kb.md", "score": 0.4}],
        "report": {"recommended_actions": ["Tăng pha xanh"]},
        "keyframe_paths": ["kf1.jpg"],
    }
    created = store.save_workflow_result(base_result)
    assert created["event_id"] == "ev_001"
    assert created["summary"] == "Đông xe"

    # Upsert updates same event_id instead of duplicating
    updated_payload = {**base_result, "severity_level": 3, "severity_label": "high"}
    store.save_workflow_result(updated_payload)

    store.save_workflow_result({**base_result, "event_id": "ev_002", "camera_id": "cam_b", "anomaly_type": "potential_collision", "severity_level": 3, "severity_label": "high"})

    total, high_items = store.list_incidents(severity_level=3)
    assert total == 2
    assert {item["event_id"] for item in high_items} == {"ev_001", "ev_002"}

    stats = store.stats()
    assert stats["total"] == 2
    assert stats["by_severity"] == {"high": 2}
    assert stats["by_camera"] == {"cam_a": 1, "cam_b": 1}


def test_alert_broadcaster_prunes_disconnected_clients() -> None:
    async def _run() -> None:
        broadcaster = AlertBroadcaster()
        good = _FakeWebSocket()
        bad = _FakeWebSocket(fail=True)
        await broadcaster.connect(good)
        await broadcaster.connect(bad)
        assert broadcaster.active_count == 2

        delivered = await broadcaster.broadcast({"type": "incident_alert", "event_id": "x"})
        assert delivered == 1
        assert broadcaster.active_count == 1
        assert json.loads(good.messages[0])["event_id"] == "x"

    asyncio.run(_run())


def test_infer_filters_from_vietnamese_question() -> None:
    assert infer_filters_from_question("Thống kê các vụ va chạm nghiêm trọng") == ("potential_collision", 3)
    assert infer_filters_from_question("Tình hình ùn tắc cục bộ") == ("congestion", None)
    assert infer_filters_from_question("Xe dừng đỗ giữa đường mức nhẹ") == ("stopped_vehicle", 1)


def test_incident_service_end_to_end_and_copilot() -> None:
    async def _run() -> None:
        service = _build_test_service()
        ws = _FakeWebSocket()
        await service.broadcaster.connect(ws)

        collision_event = {
            "event_id": "cam1_col_01",
            "anomaly_type": "potential_collision",
            "camera_id": "cam_01",
            "timestamp_s": 12.0,
            "involved_track_ids": [1, 2],
            "metrics": {"iou": 0.35},
            "keyframe_paths": [],
        }
        congestion_event = {
            "event_id": "cam1_cong_02",
            "anomaly_type": "congestion",
            "camera_id": "cam_01",
            "timestamp_s": 25.0,
            "involved_track_ids": [3, 4, 5],
            "metrics": {"vehicle_count": 10},
            "keyframe_paths": [],
        }

        rec1 = await service.analyze_event(collision_event)
        rec2 = await service.analyze_event(congestion_event)

        assert rec1["severity_level"] == 3
        assert rec2["severity_level"] == 2
        assert len(ws.messages) == 2
        assert service.get_stats()["total"] == 2

        copilot = service.ask_copilot("Thống kê các sự cố va chạm tại camera này", camera_id="cam_01")
        assert copilot["matched_count"] == 1
        assert copilot["matching_incidents"][0]["event_id"] == "cam1_col_01"
        assert copilot["legal_references"]
        assert "potential_collision" in copilot["legal_references"][0]["section"]
        assert "loại=" not in copilot["answer"]
        assert ".md" not in copilot["answer"]
        assert "[high]" not in copilot["answer"]

        # Level 1 false positive should be persisted but NOT broadcast as WebSocket alert
        low_service = _build_test_service(
            vlm_override={
                "incident_type": "false_positive",
                "summary": "Che khuất camera",
                "false_positive_risk": "high",
                "priority_vehicle_blocked": False,
                "lane_blocked": False,
                "recommended_keywords": ["stopped_vehicle"],
            }
        )
        ws_low = _FakeWebSocket()
        await low_service.broadcaster.connect(ws_low)
        rec_low = await low_service.analyze_event(
            {"event_id": "cam1_fp_03", "anomaly_type": "stopped_vehicle", "camera_id": "cam_01"}
        )
        assert rec_low["severity_level"] == 1
        assert rec_low["routing_action"] == "log_only"
        assert len(ws_low.messages) == 0

    asyncio.run(_run())


def test_fastapi_endpoints_and_websocket() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from app.api.main import create_app

    service = _build_test_service()
    app = create_app(settings=service.settings, service=service)
    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["docs"] == "/docs"
    assert root.json()["dashboard"] == "/dashboard"

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "Agentic Traffic Ops" in dash.text

    # Safe keyframe endpoint blocks traversal & non-image files
    assert client.get("/api/v1/keyframes", params={"path": "../../.env"}).status_code == 403
    assert client.get("/api/v1/keyframes", params={"path": "data/knowledge_base/traffic_laws_and_protocols.md"}).status_code == 403
    assert client.get("/api/v1/keyframes", params={"path": "runs/nonexistent_frame.jpg"}).status_code == 403

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post(
        "/api/v1/incidents/analyze",
        json={
            "event_id": "api_col_1",
            "anomaly_type": "potential_collision",
            "camera_id": "cam_api",
            "timestamp_s": 9.5,
            "involved_track_ids": [1, 2],
            "metrics": {"iou": 0.4},
            "keyframe_paths": [],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["severity_level"] == 3

    listed = client.get("/api/v1/incidents", params={"severity_level": 3})
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    single = client.get("/api/v1/incidents/api_col_1")
    assert single.status_code == 200
    assert single.json()["camera_id"] == "cam_api"

    assert client.get("/api/v1/incidents/missing").status_code == 404

    stats = client.get("/api/v1/incidents/stats")
    assert stats.status_code == 200
    assert stats.json()["total"] == 1

    copilot = client.post("/api/v1/copilot/ask", json={"question": "Có vụ va chạm nào không?"})
    assert copilot.status_code == 200
    assert copilot.json()["matched_count"] == 1

    with client.websocket_connect("ws://localhost/ws/alerts") as ws:
        status_resp = client.post(
            "/api/v1/traffic/status",
            json={
                "camera_id": "cam_api",
                "frame_index": 24,
                "total_frames": 100,
                "timestamp_s": 2.0,
                "vehicle_count": 6,
                "avg_speed": 11.5,
                "speed_unit": "km/h",
                "status": "moderate",
                "status_label": "Đông chậm",
                "fps": 12.5,
                "calibrated": True,
            },
        )
        assert status_resp.status_code == 200
        pushed = json.loads(ws.receive_text())
        assert pushed["type"] == "traffic_status"
        assert pushed["data"]["status_label"] == "Đông chậm"

        ws.send_text("ping")
        assert ws.receive_text() == "pong"

    latest_status = client.get("/api/v1/traffic/status")
    assert latest_status.status_code == 200
    assert latest_status.json()["items"][0]["camera_id"] == "cam_api"

    # Multi-camera frame upload, snapshot, listing, and MJPEG generator
    from app.api.routes import mjpeg_frame_generator

    assert client.get("/api/v1/cameras/cam_missing/snapshot").status_code == 404
    assert client.post("/api/v1/cameras/cam_api/frame", content=b"", headers={"Content-Type": "image/jpeg"}).status_code == 400
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (10, 8)).save(buffer, format="JPEG")
    fake_jpeg = buffer.getvalue()
    up = client.post("/api/v1/cameras/cam_api/frame", content=fake_jpeg, headers={"Content-Type": "image/jpeg"})
    assert up.status_code == 200
    assert up.json()["seq"] == 1

    cams = client.get("/api/v1/cameras")
    assert cams.status_code == 200
    cam_item = next(c for c in cams.json()["items"] if c["camera_id"] == "cam_api")
    assert cam_item["has_video"] is True
    assert cam_item["is_live"] is True
    assert cam_item["stream_url"] == "/api/v1/cameras/cam_api/stream"

    snap = client.get("/api/v1/cameras/cam_api/snapshot")
    assert snap.status_code == 200
    assert snap.content == fake_jpeg

    async def _read_one_chunk() -> bytes:
        gen = mjpeg_frame_generator(service, "cam_api", poll_interval_s=0.01, max_chunks=1)
        return await gen.__anext__()

    chunk = asyncio.run(_read_one_chunk())
    assert chunk.startswith(b"--frame\r\n")
    assert fake_jpeg in chunk


def test_upload_camera_frame_handles_client_disconnect() -> None:
    pytest.importorskip("fastapi")

    from app.api.routes import upload_camera_frame

    from starlette.requests import Request
    from app.api.main import create_app

    async def disconnect():
        return {"type": "http.disconnect"}

    service = _build_test_service()
    request = Request({
        "type": "http", "method": "POST", "app": create_app(service=service),
        "headers": [(b"host", b"localhost")], "client": ("127.0.0.1", 1234),
    }, receive=disconnect)
    resp = asyncio.run(upload_camera_frame("cam_drop", request, service=service))
    assert resp.status_code == 499
    assert service.get_camera_frame("cam_drop") is None
