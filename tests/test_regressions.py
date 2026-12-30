"""Cross-component checks for ingestion, legacy records and live delivery."""

import asyncio
import io
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from app.agents import (
    FallbackVLMProvider, GeminiVLMProvider, MockVLMProvider, QwenVLProvider,
    make_scene_analyst_node, severity_router_node,
)
from app.api.services import IncidentService, infer_filters_from_question
from app.core import evidence
from app.core.config import Settings
from app.db.incident_store import IncidentConflict, IncidentStore
from app.db.qdrant_store import QdrantLawStore


def jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "JPEG")
    return buffer.getvalue()


def service(**options):
    return IncidentService(Settings(
        database_url="sqlite:///:memory:", qdrant_local_path=":memory:", vlm_provider="mock", **options
    ))


def event(name="one", camera="cam_1", kind="congestion"):
    return dict(event_id=name, camera_id=camera, anomaly_type=kind)


def test_authorization_evidence_and_batch_validation(monkeypatch, tmp_path):
    from app.api.main import create_app

    monkeypatch.setattr(evidence, "ROOT", tmp_path.resolve())
    svc = service(viewer_token="view", camera_tokens={"cam_1": "a", "cam_2": "b"})
    viewer = {"Authorization": "Bearer view"}
    writer = {"Authorization": "Bearer a"}
    upload = "/api/v1/cameras/cam_1/evidence/one"
    analyze = "/api/v1/incidents/analyze"
    with TestClient(create_app(service=svc)) as client:
        assert client.get("/dashboard").status_code == 401
        assert client.get("/api/v1/cameras", headers=writer).status_code == 401
        assert client.post(analyze, json=event(), headers=viewer).status_code == 403
        assert client.post(analyze, json=event(camera="cam_2"), headers=writer).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/alerts"):
                pass
        assert client.get("/dashboard", auth=("viewer", "view")).status_code == 200
        with client.websocket_connect("/ws/alerts") as ws:
            ws.send_text("ping")
            assert ws.receive_text() == "pong"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/alerts", headers={"origin": "https://external.invalid"}):
                pass
        headers = {**writer, "Content-Type": "image/jpeg"}
        assert client.post(upload, content=b"bad", headers=headers).status_code == 415
        body = jpeg()
        res = client.post(upload, content=body, headers=headers)
        assert res.status_code == 200
        handle = res.json()["path"]
        payload = dict(event(), keyframe_paths=[handle])
        for bad in ["data/other.jpg", "runs/a.txt", "../nothing.jpg"]:
            resp = client.post(analyze, headers=writer, json=dict(payload, keyframe_paths=[bad]))
            assert resp.status_code == 403
        assert client.post(analyze, headers={"Authorization": "Bearer b"},
                           json=dict(payload, camera_id="cam_2")).status_code == 403
        assert client.post(analyze+"-batch", headers=writer,
                           json=[payload, dict(payload, event_id="other")]).status_code == 403
        assert svc.get_stats()["total"] == 0
        assert client.post(analyze, headers=writer, json=payload).status_code == 200
        assert client.post(analyze, headers={"Authorization": "Bearer b"},
                           json=event(camera="cam_2")).status_code == 409
        assert client.get("/api/v1/keyframes", headers=viewer, params={"path": handle}).status_code == 403
        res = client.get("/api/v1/keyframes", headers=viewer, params={"event_id": "one", "path": handle})
        assert res.content == body
        monkeypatch.setattr(evidence, "MAX_EVIDENCE_BYTES", len(body) - 1)
        assert client.post(analyze, headers=writer, json=payload).status_code == 413
    svc.close()


def test_remote_without_keys_is_denied_and_health_has_no_credentials():
    from app.api.main import create_app

    cfg = Settings(database_url="postgresql+psycopg://test:private@localhost/db", qdrant_url="http://test:private@localhost")
    svc = IncidentService(cfg, incident_store=IncidentStore("sqlite:///:memory:"))
    with TestClient(create_app(service=svc)) as client:
        res = client.get("/health")
        assert res.status_code == 200 and "private" not in res.text
        assert res.json()["database_backend"] == "postgresql"
        assert client.get("/api/v1/incidents").status_code == 401
        assert client.post("/api/v1/traffic/status", json={"camera_id": "cam_1"}).status_code == 403
    svc.close()


def test_bounded_frame_stream(monkeypatch):
    from app.api import routes
    from starlette.requests import Request

    monkeypatch.setattr(routes, "MAX_IMAGE_BYTES", 5)
    chunks = iter([b"123", b"456"])

    async def receive():
        return {"type": "http.request", "body": next(chunks), "more_body": True}

    request = Request({"type": "http", "headers": []}, receive)
    with pytest.raises(evidence.EvidenceError) as error:
        asyncio.run(routes._read_jpeg(request))
    assert error.value.status == 413


def test_slow_analysis_does_not_block_status_or_event_loop():
    started, resume = threading.Event(), threading.Event()

    class SlowProvider(MockVLMProvider):
        def analyze_scene(self, *args, **kwargs):
            started.set()
            assert resume.wait(3)
            return super().analyze_scene(*args, **kwargs)

    async def check():
        svc = service()
        svc._vlm_provider = SlowProvider()
        job = asyncio.create_task(svc.analyze_event(event()))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await svc.publish_traffic_status({"camera_id": "cam_1"})
            assert not job.done()
        finally:
            resume.set()
            await job
            svc.close()
    asyncio.run(check())


@pytest.mark.parametrize("content", [
    b"not json",
    b'{"candidates":[{"content":{"parts":[null]}}]}',
    b'{"candidates":[{"content":{"parts":[{"text":"{}"}]}}]}',
])
def test_malformed_provider_uses_fallback(content):
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=content))) as client:
        provider = FallbackVLMProvider(GeminiVLMProvider("test", client=client), MockVLMProvider())
        assert provider.analyze_scene("test").provider == "mock"
        qwen = QwenVLProvider(client=client)
        assert make_scene_analyst_node(qwen)({"anomaly_type": "congestion"})["vlm_provider_used"] == "cv_only_fallback"


def test_scene_fields_and_reclassification():
    scene = {"incident_type": "stopped_vehicle", "priority_vehicle_blocked": "false", "lane_blocked": "false"}
    state = {"anomaly_type": "potential_collision"}
    state.update(make_scene_analyst_node(MockVLMProvider(scene))(state))
    assert state["scene_analysis"]["lane_blocked"] is False
    assert severity_router_node(state)["severity_level"] == 1
    bad = MockVLMProvider({**scene, "recommended_keywords": 5})
    assert make_scene_analyst_node(bad)(state)["vlm_provider_used"] == "cv_only_fallback"


def test_copilot_classification_search_and_legacy_consistency():
    svc = service()
    db = svc.incident_store
    legacy = json.dumps({"incident_type": "false_positive", "summary": "Che khuất"})
    db.save_workflow_result(dict(
        event(kind="potential_collision"), severity_level=3, severity_label="high",
        scene_analysis={"summary": legacy, "incident_type": "unknown"},
        report={"recommended_actions": ["old action"]},
    ))
    rec = svc.get_incident("one")
    assert rec["summary"] == "Che khuất" and rec["severity_level"] == 1
    assert rec["routing_action"] == "log_only" and rec["recommended_actions"] == []
    assert svc.get_stats()["by_severity"] == {"low": 1}
    assert svc.list_incidents(severity_level=3)["total"] == 0
    assert svc.list_incidents(incident_types=["false_positive"])["total"] == 1
    assert svc.ask_copilot("Có vụ va chạm nào không?")["matched_count"] == 0
    with db.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT severity_level FROM incidents").scalar() == 3
    with pytest.raises(IncidentConflict):
        db.save_workflow_result(event(camera="cam_2"))
    db.save_workflow_result(dict(event("two"), scene_analysis={"summary": "Ùn tắc"}))
    db.save_workflow_result(event("three", kind="stopped_vehicle"))
    assert db.list_incidents(search="ùn TẮC")[0] == 1
    assert db.list_incidents(limit=1, offset=2)[1][0]["event_id"] == "one"
    assert svc.ask_copilot("Có vụ dừng đỗ hay ùn tắc nào không?")["matched_count"] == 2
    assert infer_filters_from_question("Tình hình hôm nay nhé?") == (None, None)
    resp = svc.ask_copilot("Quy định xử lý khi cản trở xe cứu thương", top_k=1)
    assert resp["matching_incidents"] == []
    assert "priority_vehicle" in resp["legal_references"][0]["section"]
    assert "ưu tiên" in resp["answer"]
    svc.close()


def test_qdrant_refresh_delete_and_simultaneous_local_use(tmp_path):
    path = tmp_path / "index"
    doc = tmp_path / "kb.md"
    doc.write_text("## First (test)\ninitial\n## Retired\nother", encoding="utf-8")
    first = QdrantLawStore(local_path=path)
    try:
        assert first.index_directory(tmp_path) == 2
        doc.write_text("## First (test)\nupdated", encoding="utf-8")
        hits = first.search("test")
        assert len(hits) == 1 and "updated" in hits[0].text
        with pytest.warns(RuntimeWarning, match="in use"):
            other = QdrantLawStore(local_path=path)
        assert other.index_directory(tmp_path) == 1
        other.close()
    finally:
        first.close()
    reopened = QdrantLawStore(local_path=path)
    try:
        doc.write_text("## New\nreplaced", encoding="utf-8")
        reopened.index_directory(tmp_path)
        assert [d.section for d in reopened.search("new")] == ["New"]
    finally:
        reopened.close()
    # A failed concurrent open must not leave a SQLite handle behind on Windows.
    path.rename(tmp_path / "closed-index")


def test_provider_receives_all_eight_captures():
    seen = []

    def receive(request):
        payload = json.loads(request.content)
        seen.extend(part for part in payload["contents"][0]["parts"] if "inline_data" in part)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": json.dumps({"incident_type": "congestion"})}]}}]
        })

    with httpx.Client(transport=httpx.MockTransport(receive)) as client:
        GeminiVLMProvider("test", client=client).analyze_scene("test", [evidence.check_image(jpeg())] * 8)
    assert len(seen) == 8


def test_failed_vlm_keeps_camera_metadata_unverified():
    svc = service()
    svc._vlm_provider = MockVLMProvider({"incident_type": "unknown"})
    summary = json.dumps({"incident_type": "false_positive", "summary": "not verified"})
    try:
        result = asyncio.run(svc.analyze_event(dict(event(kind="potential_collision"), summary=summary)))
        assert result["severity_label"] == "high" and result["vlm_provider_used"] == "cv_only_fallback"
        assert result["incident_type"] == "potential_collision"
        assert svc.get_stats()["by_severity"] == {"high": 1}
        assert svc.list_incidents(incident_types=["false_positive"])["total"] == 0
    finally:
        svc.close()


def test_lookup_scope_and_unavailable_knowledge_base(monkeypatch):
    svc = service()

    def unavailable():
        raise RuntimeError("private connection details")

    monkeypatch.setattr(svc, "_get_retriever", unavailable)
    try:
        record = asyncio.run(svc.analyze_event(event()))
        assert record["errors"] == ["law_retriever_error: RuntimeError"]
        assert svc.ask_copilot("Thống kê sự cố")["matched_count"] == 1
        assert svc.ask_copilot("Ùn tắc")["matched_count"] == 1
        unknown = svc.ask_copilot("Thời tiết ngày mai?", camera_id="cam_1")
        assert unknown["matched_count"] == 0 and unknown["legal_references"] == []
        protocol = svc.ask_copilot("Quy trình xử lý ùn tắc?")
        assert "không thể truy cập" in protocol["answer"] and protocol["matched_count"] == 0
    finally:
        svc.close()


def test_registered_missing_keyframe_and_unregistered_file(monkeypatch, tmp_path):
    from app.api.main import create_app

    monkeypatch.setattr(evidence, "ROOT", tmp_path.resolve())
    svc = service(viewer_token="view")
    path = "runs/missing.jpg"
    svc.incident_store.save_workflow_result(dict(event(), keyframe_paths=[path]))
    with TestClient(create_app(service=svc), headers={"Authorization": "Bearer view"}) as client:
        url = "/api/v1/keyframes"
        assert client.get(url, params={"event_id": "one", "path": path}).status_code == 404
        assert client.get(url, params={"event_id": "two", "path": path}).status_code == 403
    svc.close()


def test_distinct_role_credentials_and_camera_transport(monkeypatch, tmp_path):
    from scripts.run_full_pipeline import run_full_pipeline

    with pytest.raises(ValueError, match="distinct token"):
        Settings(viewer_token="secret", camera_tokens={"cam_1": "secret"})
    with pytest.raises(ValueError, match="distinct token"):
        Settings(camera_tokens={"cam_1": "secret", "cam_2": "secret"})
    monkeypatch.setenv("CAMERA_TOKEN", "secret")
    with pytest.raises(ValueError, match="HTTPS"):
        run_full_pipeline(tmp_path / "in.mp4", tmp_path / "model.pt", tmp_path, api_url="http://remote.invalid")


def test_live_sender_uploads_before_analysis_and_coalesces_status(monkeypatch, tmp_path):
    from scripts.run_full_pipeline import _stream_to_api
    from app.cv_engine.trigger import AnomalyEvent

    started, resume = threading.Event(), threading.Event()
    statuses, evidence_sent, events = [], [], []
    paths = []
    for i in range(8):
        path = tmp_path / f"frame-{i}.jpg"
        Image.new("RGB", (8, 8), (30 * i, 0, 0)).save(path)
        paths.append(path)

    def receive(request):
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.url.path.endswith("/status"):
            statuses.append(json.loads(request.content)["frame_index"])
            started.set()
            assert resume.wait(3)
            return httpx.Response(200)
        if request.url.path.endswith("/evidence/one"):
            evidence_sent.append(request.content)
            return httpx.Response(200, json={"path": f"handle-{len(evidence_sent)}"})
        assert request.url.path.endswith("/incidents/analyze")
        events.append(json.loads(request.content))
        return httpx.Response(200, json={"event_id": "one", "severity_label": "medium", "vlm_provider_used": "mock"})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(receive), **kw))

    class Pipeline:
        def process_video(self, source, on_event, on_status, **kwargs):
            try:
                on_status(dict(camera_id="cam_1", frame_index=0))
                assert started.wait(3)
                for i in range(1, 10):
                    on_status(dict(camera_id="cam_1", frame_index=i))
                on_event(AnomalyEvent(**event(), frame_index=5, timestamp_s=1, involved_track_ids=[],
                                      metrics={}, summary="", keyframe_paths=[str(p) for p in paths]))
            finally:
                resume.set()
            return {}

    _, counters = _stream_to_api(Pipeline(), tmp_path / "input.mp4", "cam_1", "https://test.invalid",
                                 camera_token="test-token")
    assert statuses == [0, 9] and counters["status_updates_sent"] == 2
    assert counters["events_sent"] == 1
    assert evidence_sent == [p.read_bytes() for p in paths]
    assert events[0]["keyframe_paths"] == [f"handle-{i}" for i in range(1, 9)]
