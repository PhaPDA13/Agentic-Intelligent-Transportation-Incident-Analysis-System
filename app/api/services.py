"""Application service wiring CV events, LangGraph, Qdrant RAG, SQL DB, and WebSockets."""

from __future__ import annotations

import time
from typing import Any

from app.agents.graph import build_incident_graph, event_to_initial_state
from app.agents.providers import VLMProvider, build_vlm_provider_from_env
from app.core.config import Settings
from app.db.incident_store import IncidentStore
from app.db.qdrant_store import LawRetriever, QdrantLawStore, normalize_text

from .ws import AlertBroadcaster

_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "potential_collision": ("va cham", "tai nan", "collision", "accident", "tong xe"),
    "congestion": ("un tac", "tac duong", "ket xe", "congestion", "jam", "dong xe"),
    "stopped_vehicle": ("dung do", "xe dung", "chet may", "hong may", "stopped", "vat can"),
}

_SEVERITY_KEYWORDS: dict[int, tuple[str, ...]] = {
    3: ("nghiem trong", "khan cap", "cap 3", "high", "critical"),
    2: ("trung binh", "cap 2", "medium"),
    1: ("nhe", "canh bao gia", "cap 1", "low"),
}


def infer_filters_from_question(question: str) -> tuple[str | None, int | None]:
    """Extract simple anomaly_type and severity_level filters from a Vietnamese/English query."""
    norm = normalize_text(question)
    anomaly_type: str | None = None
    for candidate, keywords in _TYPE_KEYWORDS.items():
        if any(kw in norm for kw in keywords):
            anomaly_type = candidate
            break

    severity_level: int | None = None
    for level, keywords in _SEVERITY_KEYWORDS.items():
        if any(kw in norm for kw in keywords):
            severity_level = level
            break

    return anomaly_type, severity_level


class IncidentService:
    """Orchestrates LangGraph analysis, persistence, real-time alerts, and Copilot queries."""

    def __init__(
        self,
        settings: Settings,
        incident_store: IncidentStore | None = None,
        law_retriever: LawRetriever | None = None,
        vlm_provider: VLMProvider | None = None,
        broadcaster: AlertBroadcaster | None = None,
    ) -> None:
        self.settings = settings
        self.incident_store = incident_store or IncidentStore(settings.database_url)
        self.broadcaster = broadcaster or AlertBroadcaster()
        self._law_retriever = law_retriever
        self._vlm_provider = vlm_provider
        self._compiled_graph = None
        self.latest_traffic_status: dict[str, dict[str, Any]] = {}
        self.latest_frames: dict[str, bytes] = {}
        self.latest_frame_seq: dict[str, int] = {}
        self.latest_frame_ts: dict[str, float] = {}

    @property
    def qdrant_location(self) -> str:
        if self._law_retriever is not None:
            return str(getattr(self._law_retriever, "location", "custom"))
        return self.settings.qdrant_url or self.settings.qdrant_local_path

    def _get_retriever(self) -> LawRetriever:
        if self._law_retriever is None:
            store = QdrantLawStore(
                collection_name=self.settings.qdrant_collection,
                url=self.settings.qdrant_url,
                api_key=self.settings.qdrant_api_key,
                local_path=None if self.settings.qdrant_url else self.settings.qdrant_local_path,
            )
            if store.count() == 0:
                store.index_directory(self.settings.knowledge_base_dir)
            self._law_retriever = store
        return self._law_retriever

    def _get_graph(self):
        if self._compiled_graph is None:
            provider = self._vlm_provider or build_vlm_provider_from_env(self.settings.vlm_provider)
            retriever = self._get_retriever()
            self._compiled_graph = build_incident_graph(
                vlm_provider=provider,
                retriever=retriever,
                top_k=self.settings.rag_top_k,
            )
        return self._compiled_graph

    async def analyze_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Run one CV event through LangGraph, save to DB, and broadcast Level 2/3 alerts."""
        graph = self._get_graph()
        result = dict(graph.invoke(event_to_initial_state(event)))
        record = self.incident_store.save_workflow_result(result)
        if record["severity_level"] >= 2:
            await self.broadcaster.broadcast({"type": "incident_alert", "data": record})
        return record

    async def analyze_batch(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for event in events:
            records.append(await self.analyze_event(event))
        return records

    async def publish_traffic_status(self, status: dict[str, Any]) -> dict[str, Any]:
        """Cache latest camera traffic snapshot and broadcast to WebSocket clients."""
        camera_id = str(status.get("camera_id", "default"))
        self.latest_traffic_status[camera_id] = status
        await self.broadcaster.broadcast({"type": "traffic_status", "data": status})
        return status

    def update_camera_frame(self, camera_id: str, jpeg_bytes: bytes) -> None:
        self.latest_frames[camera_id] = jpeg_bytes
        self.latest_frame_seq[camera_id] = self.latest_frame_seq.get(camera_id, 0) + 1
        self.latest_frame_ts[camera_id] = time.time()

    def get_camera_frame(self, camera_id: str) -> bytes | None:
        return self.latest_frames.get(camera_id)

    def get_camera_frame_seq(self, camera_id: str) -> int:
        return self.latest_frame_seq.get(camera_id, 0)

    def list_cameras(self) -> dict[str, Any]:
        camera_ids = sorted(set(self.latest_traffic_status) | set(self.latest_frames))
        now = time.time()
        items: list[dict[str, Any]] = []
        for cam_id in camera_ids:
            status = self.latest_traffic_status.get(cam_id, {})
            frame_ts = self.latest_frame_ts.get(cam_id)
            has_video = cam_id in self.latest_frames
            is_live = frame_ts is not None and (now - frame_ts) < 15.0
            items.append(
                {
                    "camera_id": cam_id,
                    "has_video": has_video,
                    "is_live": is_live,
                    "stream_url": f"/api/v1/cameras/{cam_id}/stream",
                    "snapshot_url": f"/api/v1/cameras/{cam_id}/snapshot",
                    "status": status.get("status", "clear"),
                    "status_label": status.get("status_label", "Đang kết nối" if has_video else "Chưa có dữ liệu"),
                    "vehicle_count": status.get("vehicle_count", 0),
                    "avg_speed": status.get("avg_speed", 0.0),
                    "speed_unit": status.get("speed_unit", "px/s"),
                    "timestamp_s": status.get("timestamp_s", 0.0),
                    "frame_index": status.get("frame_index", 0),
                    "total_frames": status.get("total_frames", 0),
                }
            )
        return {"items": items}

    def list_traffic_status(self) -> dict[str, Any]:
        return {"items": list(self.latest_traffic_status.values())}

    def list_incidents(
        self,
        camera_id: str | None = None,
        severity_level: int | None = None,
        anomaly_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        total, items = self.incident_store.list_incidents(
            camera_id=camera_id,
            severity_level=severity_level,
            anomaly_type=anomaly_type,
            limit=limit,
            offset=offset,
        )
        return {"total": total, "items": items}

    def get_incident(self, event_id: str) -> dict[str, Any] | None:
        return self.incident_store.get_by_event_id(event_id)

    def get_stats(self, camera_id: str | None = None) -> dict[str, Any]:
        return self.incident_store.stats(camera_id=camera_id)

    def ask_copilot(self, question: str, camera_id: str | None = None, top_k: int = 3) -> dict[str, Any]:
        """MVP Traffic Copilot combining structured incident DB queries with Qdrant law RAG."""
        anomaly_type, severity_level = infer_filters_from_question(question)
        total, matching = self.incident_store.list_incidents(
            camera_id=camera_id,
            severity_level=severity_level,
            anomaly_type=anomaly_type,
            limit=5,
            offset=0,
        )
        retriever = self._get_retriever()
        docs = retriever.search(question, top_k=top_k)
        legal_refs = [
            {"section": d.section, "source": d.source, "score": round(float(d.score), 4)}
            for d in docs
        ]

        filter_desc = []
        if camera_id:
            filter_desc.append(f"camera={camera_id}")
        if anomaly_type:
            filter_desc.append(f"loại={anomaly_type}")
        if severity_level is not None:
            filter_desc.append(f"cấp={severity_level}")
        scope = f" ({', '.join(filter_desc)})" if filter_desc else ""

        lines = [f"Tìm thấy {total} sự cố khớp truy vấn{scope}."]
        if matching:
            lines.append("Các sự cố gần nhất:")
            for item in matching[:3]:
                lines.append(
                    f"- {item['event_id']} [{item['severity_label']}] tại {item['camera_id']}: {item['summary']}"
                )
        if legal_refs:
            lines.append(
                f"Tài liệu luật/quy trình liên quan nhất: {legal_refs[0]['section']} ({legal_refs[0]['source']})."
            )

        return {
            "question": question,
            "answer": "\n".join(lines),
            "matched_count": total,
            "matching_incidents": matching,
            "legal_references": legal_refs,
        }
