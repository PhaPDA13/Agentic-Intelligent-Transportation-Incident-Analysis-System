"""Unit tests for app.agents and app.db.qdrant_store (no API key or network needed)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import pytest

from app.agents import (
    FallbackVLMProvider,
    GeminiVLMProvider,
    MockVLMProvider,
    QwenVLProvider,
    log_low_risk_node,
    make_law_retriever_node,
    make_scene_analyst_node,
    parse_json_object,
    report_generator_node,
    route_by_severity,
    severity_router_node,
)
from app.agents.graph import build_incident_graph, event_to_initial_state
from app.db.qdrant_store import (
    QdrantLawStore,
    RetrievedDocument,
    SimpleHashEmbedder,
    load_knowledge_base_chunks,
)

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"


class _InMemoryCosineRetriever:
    """Minimal retriever mirroring QdrantLawStore cosine search for offline tests."""

    def __init__(self, kb_dir: Path) -> None:
        self.embedder = SimpleHashEmbedder(dim=384)
        self.chunks = load_knowledge_base_chunks(kb_dir)
        self.vectors = self.embedder.embed_batch([c.text for c in self.chunks])

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        q = self.embedder.embed(query)
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(a * b for a, b in zip(q, vec))
            scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedDocument(
                score=float(score),
                source=chunk.source,
                title=chunk.title,
                section=chunk.section,
                category=chunk.category,
                text=chunk.text,
            )
            for score, chunk in scored[:top_k]
        ]


def test_knowledge_base_chunks_and_embedder_ranking() -> None:
    chunks = load_knowledge_base_chunks(KB_DIR)
    assert len(chunks) >= 5
    categories = {c.category for c in chunks}
    assert {"stopped_vehicle", "congestion", "potential_collision", "priority_vehicle"} <= categories

    embedder = SimpleHashEmbedder(dim=384)
    vec = embedder.embed("xe cứu thương bị cản trở tại giao lộ")
    assert len(vec) == 384
    assert math.sqrt(sum(v * v for v in vec)) == pytest.approx(1.0, abs=1e-5)

    retriever = _InMemoryCosineRetriever(KB_DIR)
    hits = retriever.search("tai nạn va chạm giao thông potential_collision", top_k=2)
    assert hits[0].category == "potential_collision"

    hits_prio = retriever.search("xe cứu thương bị cản trở priority_vehicle", top_k=2)
    assert hits_prio[0].category == "priority_vehicle"


def test_parse_json_object_variants() -> None:
    assert parse_json_object('{"incident_type": "collision"}')["incident_type"] == "collision"
    fenced = 'Here is output:\n```json\n{"incident_type": "congestion", "lane_blocked": true}\n```'
    parsed = parse_json_object(fenced)
    assert parsed["incident_type"] == "congestion"
    assert parsed["lane_blocked"] is True

    prose = parse_json_object("Không có JSON ở đây")
    assert prose["incident_type"] == "unknown"
    assert "Không có JSON" in prose["summary"]

    # Literal unescaped newline inside a string (seen in real Gemini output)
    with_newline = '{\n  "incident_type": "false_positive",\n  "summary": "Báo nhầm",\n  "recommended_keywords": ["lỗi chồng hình\n giao thông"]\n}'
    parsed_nl = parse_json_object(with_newline)
    assert parsed_nl["incident_type"] == "false_positive"
    assert parsed_nl["summary"] == "Báo nhầm"


def test_gemini_provider_payload_and_fallback_to_qwen_on_429(tmp_path: Path) -> None:
    img = tmp_path / "frame.jpg"
    from PIL import Image
    Image.new("RGB", (8, 8)).save(img)

    gemini_called = {"count": 0}
    qwen_called = {"count": 0}

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        gemini_called["count"] += 1
        assert "generateContent" in str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        assert any("inline_data" in p for p in body["contents"][0]["parts"])
        return httpx.Response(429, text="quota exceeded")

    def qwen_handler(request: httpx.Request) -> httpx.Response:
        qwen_called["count"] += 1
        assert str(request.url).endswith("/chat/completions")
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen2.5vl:7b"
        content = body["messages"][-1]["content"]
        assert any(part.get("type") == "image_url" for part in content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "incident_type": "collision",
                                    "summary": "Va chạm nhẹ hai ô tô",
                                    "false_positive_risk": "low",
                                    "priority_vehicle_blocked": False,
                                    "lane_blocked": True,
                                    "recommended_keywords": ["potential_collision"],
                                }
                            )
                        }
                    }
                ]
            },
        )

    gemini = GeminiVLMProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(gemini_handler)),
    )
    qwen = QwenVLProvider(
        base_url="http://localhost:11434/v1",
        model="qwen2.5vl:7b",
        client=httpx.Client(transport=httpx.MockTransport(qwen_handler)),
    )
    provider = FallbackVLMProvider(primary=gemini, fallback=qwen)
    resp = provider.analyze_scene("Analyze potential_collision", [str(img)])

    assert gemini_called["count"] == 1
    assert qwen_called["count"] == 1
    assert resp.provider == "qwen"
    assert resp.model == "qwen2.5vl:7b"
    assert resp.fallback_reason is not None and "429" in resp.fallback_reason


def test_fallback_goes_directly_to_qwen_without_gemini_key() -> None:
    def qwen_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"incident_type": "congestion"}'}}]})

    qwen = QwenVLProvider(client=httpx.Client(transport=httpx.MockTransport(qwen_handler)))
    provider = FallbackVLMProvider(primary=None, fallback=qwen)
    resp = provider.analyze_scene("Analyze congestion")
    assert resp.provider == "qwen"
    assert "not configured" in (resp.fallback_reason or "")


def test_nodes_routing_low_medium_high() -> None:
    retriever = _InMemoryCosineRetriever(KB_DIR)
    law_node = make_law_retriever_node(retriever, top_k=2)

    # Level 1 (false positive / non-blocking) -> log_low_risk
    low_event = {
        "event_id": "cam1_stopped_f1",
        "anomaly_type": "stopped_vehicle",
        "camera_id": "cam_01",
        "timestamp_s": 20.0,
        "involved_track_ids": [3],
        "metrics": {"stopped_duration_s": 16.0},
        "keyframe_paths": [],
    }
    low_state = event_to_initial_state(low_event)
    low_state.update(
        make_scene_analyst_node(
            MockVLMProvider(
                {
                    "incident_type": "false_positive",
                    "summary": "Xe chỉ che khuất góc nhìn tạm thời",
                    "false_positive_risk": "high",
                    "priority_vehicle_blocked": False,
                    "lane_blocked": False,
                    "recommended_keywords": ["stopped_vehicle"],
                }
            )
        )(low_state)
    )
    low_state.update(law_node(low_state))
    low_state.update(severity_router_node(low_state))
    assert low_state["severity_level"] == 1
    assert route_by_severity(low_state) == "low"
    low_state.update(log_low_risk_node(low_state))
    assert low_state["log_entry"]["action"] == "log_only"

    # Level 2 (congestion) -> report_generator
    med_event = {
        "event_id": "cam1_cong_f2",
        "anomaly_type": "congestion",
        "camera_id": "cam_01",
        "timestamp_s": 40.0,
        "involved_track_ids": [1, 2, 3, 4],
        "metrics": {"vehicle_count": 10},
        "keyframe_paths": [],
    }
    med_state = event_to_initial_state(med_event)
    med_state.update(make_scene_analyst_node(MockVLMProvider())(med_state))
    med_state.update(law_node(med_state))
    med_state.update(severity_router_node(med_state))
    assert med_state["severity_level"] == 2
    assert route_by_severity(med_state) == "report"
    med_state.update(report_generator_node(med_state))
    assert med_state["report"]["legal_and_protocol_references"]
    assert med_state["report"]["severity_label"] == "medium"

    # Level 3 (collision) -> report_generator (high)
    high_event = {
        "event_id": "cam1_col_f3",
        "anomaly_type": "potential_collision",
        "camera_id": "cam_01",
        "timestamp_s": 60.0,
        "involved_track_ids": [5, 6],
        "metrics": {"iou": 0.35},
        "keyframe_paths": ["kf1.jpg"],
    }
    high_state = event_to_initial_state(high_event)
    high_state.update(make_scene_analyst_node(MockVLMProvider())(high_state))
    high_state.update(law_node(high_state))
    high_state.update(severity_router_node(high_state))
    assert high_state["severity_level"] == 3
    assert route_by_severity(high_state) == "report"
    high_state.update(report_generator_node(high_state))
    assert high_state["report"]["evidence_keyframes"] == ["kf1.jpg"]
    assert high_state["report"]["legal_and_protocol_references"][0]["source"] == "traffic_laws_and_protocols.md"


def test_qdrant_store_integration() -> None:
    pytest.importorskip("qdrant_client")
    store = QdrantLawStore(collection_name="test_laws", local_path=":memory:")
    count = store.index_directory(KB_DIR)
    assert count >= 5
    assert store.count() == count
    hits = store.search("va chạm giao thông potential_collision", top_k=2)
    assert hits and hits[0].category == "potential_collision"


def test_langgraph_workflow_integration() -> None:
    pytest.importorskip("langgraph")
    retriever = _InMemoryCosineRetriever(KB_DIR)
    compiled = build_incident_graph(vlm_provider=MockVLMProvider(), retriever=retriever, top_k=2)
    result = compiled.invoke(
        event_to_initial_state(
            {
                "event_id": "cam1_col_int",
                "anomaly_type": "potential_collision",
                "camera_id": "cam_01",
                "timestamp_s": 12.5,
                "involved_track_ids": [1, 2],
                "metrics": {"iou": 0.4},
                "keyframe_paths": [],
            }
        )
    )
    assert result["severity_level"] == 3
    assert result["report"]["event_id"] == "cam1_col_int"
