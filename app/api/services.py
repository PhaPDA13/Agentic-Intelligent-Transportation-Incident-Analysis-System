"""Application service wiring CV events, LangGraph, Qdrant RAG, SQL DB, and WebSockets."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Any, Callable

from app.agents.graph import build_incident_graph, event_to_initial_state
from app.agents.nodes import report_generator_node, severity_router_node
from app.agents.providers import VLMProvider, build_vlm_provider_from_env
from app.core.config import Settings
from app.core.evidence import MAX_EVIDENCE_BYTES, EvidenceError, load_uploads
from app.db.incident_store import IncidentStore
from app.db.qdrant_store import LawRetriever, QdrantLawStore, RetrievedDocument, normalize_text

from .ws import AlertBroadcaster

_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "priority_vehicle_blocked": ("xe uu tien", "xe cuu thuong", "xe cuu hoa", "priority vehicle", "ambulance"),
    "false_positive": ("canh bao gia", "bao nham", "false positive"),
    "flooding": ("ngap lut", "ngap nuoc", "ngap duong", "flooding"),
    "traffic_signal_wrong_way": ("vuot den do", "nguoc chieu"),
    "potential_collision": ("va cham", "tai nan", "collision", "accident", "tong xe"),
    "congestion": ("un tac", "tac duong", "ket xe", "congestion", "jam", "dong xe"),
    "stopped_vehicle": ("dung do", "xe dung", "chet may", "hong may", "stopped", "vat can"),
}

_SEVERITY_KEYWORDS: dict[int, tuple[str, ...]] = {
    3: ("nghiem trong", "khan cap", "cap 3", "high", "critical"),
    2: ("trung binh", "cap 2", "medium"),
    1: ("muc nhe", "cap 1", "low"),
}


def _matches(norm: str, keywords: tuple[str, ...]) -> bool:
    return any(f" {kw} " in f" {norm} " for kw in keywords)


def _words(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", normalize_text(question)))


def _question_filters(question: str) -> tuple[list[str], int | None]:
    norm = _words(question)
    types = [kind for kind, keywords in _TYPE_KEYWORDS.items() if _matches(norm, keywords)]
    level = next((lvl for lvl, keywords in _SEVERITY_KEYWORDS.items() if _matches(norm, keywords)), None)
    if level is None and re.search(r"\bnhẹ\b", question.casefold()):
        level = 1
    return types, level


def infer_filters_from_question(question: str) -> tuple[str | None, int | None]:
    """Compatibility helper for callers expecting a single category."""
    types, level = _question_filters(question)
    return (types[0] if types else None), level


class _LazyLawRetriever:
    """Let the graph's retrieval node handle startup failures as well as search failures."""

    def __init__(self, get_store: Callable[[], LawRetriever]) -> None:
        self.get_store = get_store

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDocument]:
        return self.get_store().search(query, top_k=top_k)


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
        self._init_lock = RLock()
        self._slots = asyncio.Semaphore(2)
        self._owns_retriever = law_retriever is None
        self.latest_traffic_status: dict[str, dict[str, Any]] = {}
        self.latest_frames: dict[str, bytes] = {}
        self.latest_frame_seq: dict[str, int] = {}
        self.latest_frame_ts: dict[str, float] = {}

    def close(self) -> None:
        if self._owns_retriever and isinstance(self._law_retriever, QdrantLawStore):
            self._law_retriever.close()
        self.incident_store.engine.dispose()

    def _get_retriever(self) -> LawRetriever:
        with self._init_lock:
            if self._law_retriever is None:
                store = QdrantLawStore(
                    collection_name=self.settings.qdrant_collection,
                    url=self.settings.qdrant_url,
                    api_key=self.settings.qdrant_api_key,
                    local_path=None if self.settings.qdrant_url else self.settings.qdrant_local_path,
                )
                try:
                    store.index_directory(self.settings.knowledge_base_dir)
                except Exception:
                    store.close()
                    raise
                self._law_retriever = store
            return self._law_retriever

    def _get_graph(self):
        with self._init_lock:
            if self._compiled_graph is None:
                provider = self._vlm_provider or build_vlm_provider_from_env(self.settings.vlm_provider)
                self._compiled_graph = build_incident_graph(
                    vlm_provider=provider,
                    retriever=_LazyLawRetriever(self._get_retriever),
                    top_k=self.settings.rag_top_k,
                )
            return self._compiled_graph

    @staticmethod
    def _prepare(events: list[dict[str, Any]]) -> list[dict]:
        # Validate the entire batch before invoking a provider or inserting any records.
        states = []
        total = 0
        for event in events:
            images = load_uploads(event)
            total += sum(len(image.data) for image in images)
            if total > MAX_EVIDENCE_BYTES * 2:
                raise EvidenceError("Batch evidence exceeds 24 MiB.", 413)
            state = event_to_initial_state(event)
            state["evidence_images"] = images
            states.append(state)
        return states

    def _analyze(self, state: dict) -> dict[str, Any]:
        result = dict(self._get_graph().invoke(state))
        return self.incident_store.save_workflow_result(result)

    async def analyze_capture(self, event: dict, *, use_vlm: bool) -> dict:
        if use_vlm:
            return await self.analyze_event(event)
        # A local-only profile never initializes an external model or vector service.
        state = event_to_initial_state(event)
        state.update(
            vlm_provider_used="cv_only",
            scene_analysis={"incident_type": "unknown", "probable_cause": "cv_only",
                            "summary": event.get("summary", "")},
        )
        state.update(severity_router_node(state))
        state.update(report_generator_node(state))
        record = await asyncio.to_thread(self.incident_store.save_workflow_result, state)
        if record["severity_level"] >= 2:
            await self.broadcaster.broadcast({"type": "incident_alert", "data": record})
        return record

    async def analyze_event(self, event: dict[str, Any]) -> dict[str, Any]:
        return (await self.analyze_batch([event]))[0]

    async def analyze_batch(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        records = []
        async with self._slots:
            states = await asyncio.to_thread(self._prepare, events)
            for state in states:
                record = await asyncio.to_thread(self._analyze, state)
                if record["severity_level"] >= 2:
                    await self.broadcaster.broadcast({"type": "incident_alert", "data": record})
                records.append(record)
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
        incident_types: list[str] | None = None,
        search: str | None = None,
        session_id: int | None = None,
    ) -> dict[str, Any]:
        total, items = self.incident_store.list_incidents(
            camera_id=camera_id,
            severity_level=severity_level,
            anomaly_type=anomaly_type,
            limit=limit,
            offset=offset,
            incident_types=incident_types,
            search=search,
            session_id=session_id,
        )
        return {"total": total, "items": items}

    def get_incident(self, event_id: str) -> dict[str, Any] | None:
        return self.incident_store.get_by_event_id(event_id)

    def get_stats(self, camera_id: str | None = None, session_id: int | None = None) -> dict[str, Any]:
        return self.incident_store.stats(camera_id=camera_id, session_id=session_id)

    def ask_copilot(
        self, question: str, camera_id: str | None = None, top_k: int = 3, session_id: int | None = None,
    ) -> dict[str, Any]:
        """Traffic Copilot combining structured incident DB queries with Qdrant law RAG."""
        types, severity_level = _question_filters(question)
        norm = _words(question)
        cam = re.search(r"\bcam(?:era)?[_-][a-z0-9_-]+\b", question, flags=re.IGNORECASE)
        if camera_id is None and cam:
            camera_id = cam.group()
        protocol = _matches(norm, ("quy dinh", "quy trinh", "xu ly", "muc phat", "luat", "phan cap"))
        general = _matches(norm, (
            "su co", "su kien", "canh bao", "giao thong", "thong ke", "tinh hinh",
            "bao cao", "phan cap", "incident", "incidents", "alerts",
        ))
        if not (types or severity_level or general or cam):
            return {
                "question": question,
                "answer": "Mình có thể tra cứu sự cố giao thông và quy trình xử lý. "
                          "Bạn có thể hỏi “Hôm nay có bao nhiêu vụ ùn tắc?”",
                "matched_count": 0,
                "matching_incidents": [],
                "legal_references": [],
            }
        since = None
        period = ""
        now = datetime.now(timezone(timedelta(hours=7)))
        if "hom nay" in norm:
            since = now.replace(hour=0, minute=0, second=0, microsecond=0)
            period = "hôm nay"
        elif "tuan qua" in norm or "7 ngay qua" in norm:
            since = now - timedelta(days=7)
            period = "7 ngày qua"
        categories = {
            "priority_vehicle_blocked": "priority_vehicle",
            "flooding": "weather_flooding",
            "false_positive": "severity_protocol",
        }
        priorities = [categories.get(t, t) for t in types]
        if protocol and not priorities:
            priorities = ["severity_protocol"]
        docs = []
        retrieval_failed = False
        if priorities:
            try:
                hits = self._get_retriever().search(" ".join([question, *priorities]), top_k=max(32, top_k))
                docs = [doc for doc in hits if doc.category in priorities][:top_k]
            except Exception:
                retrieval_failed = True
        effective_types = list(types)
        if "potential_collision" in types:
            effective_types.append("collision")
        total, matching = 0, []
        if not protocol:
            total, matching = self.incident_store.list_incidents(
                camera_id=camera_id,
                severity_level=severity_level,
                incident_types=effective_types,
                session_id=session_id,
                since=since.astimezone(timezone.utc).isoformat() if since else None,
                limit=5,
            )
        legal_refs = [
            {"section": d.section, "source": d.source, "score": round(float(d.score), 4)}
            for d in docs
        ]

        type_vn = {
            "priority_vehicle_blocked": "cản trở xe ưu tiên",
            "false_positive": "cảnh báo giả",
            "flooding": "ngập nước",
            "traffic_signal_wrong_way": "vi phạm tín hiệu hoặc đi ngược chiều",
            "potential_collision": "va chạm",
            "congestion": "ùn tắc giao thông",
            "stopped_vehicle": "xe dừng đỗ bất thường",
        }
        sev_vn = {
            3: "nghiêm trọng",
            2: "trung bình",
            1: "nhẹ",
        }
        label_vn = {
            "high": "Cần xử lý ngay",
            "medium": "Cần theo dõi",
            "low": "An toàn / Báo nhầm",
        }

        def _clean_section(text: str) -> str:
            return re.sub(r"\s*\([a-z0-9_]+\)\s*$", "", str(text or ""), flags=re.IGNORECASE).strip()

        subject = " hoặc ".join(type_vn[t] for t in types) or "sự kiện"
        scope_parts = [period] if period else []
        if severity_level is not None:
            scope_parts.append(f"mức {sev_vn.get(severity_level, severity_level)}")
        if camera_id:
            scope_parts.append(f"tại camera {camera_id}")
        scope_text = f" ({', '.join(scope_parts)})" if scope_parts else ""

        if protocol:
            guidance = []
            for doc in docs:
                for line in doc.text.splitlines():
                    if doc.category == "severity_protocol" and line.startswith("- **Cấp "):
                        if severity_level is None or line.startswith(f"- **Cấp {severity_level} "):
                            guidance.append(line[2:].replace("**", ""))
                        continue
                    if line.startswith(("- **Quy trình ứng phó", "- **Nguyên tắc an toàn", "- **Lưu ý xác minh")):
                        guidance.append(line.split("**", 2)[-1].strip())
                        break
            if retrieval_failed:
                answer = "Tạm thời không thể truy cập kho tài liệu. Vui lòng thử lại sau."
            else:
                answer = "\n".join(guidance) or "Chưa tìm thấy hướng dẫn cụ thể trong kho tài liệu."
        elif total == 0:
            answer = f"Hiện chưa ghi nhận {subject} nào phù hợp câu hỏi của bạn{scope_text}."
        else:
            lines = [f"Hệ thống ghi nhận {total} trường hợp liên quan đến {subject}{scope_text}."]
            if matching:
                lines.append("Xem nhanh các sự kiện gần nhất ở thẻ bên dưới:")
                for item in matching[:2]:
                    raw_summary = str(item.get("summary") or "").strip()
                    short = raw_summary if len(raw_summary) <= 140 else raw_summary[:137] + "..."
                    if short.startswith("{"):
                        short = "Đã lưu phân tích — bấm vào thẻ để xem chi tiết."
                    if item["vlm_provider_used"] in ("cv_only", "cv_only_fallback"):
                        short = f"Chưa xác minh bằng VLM. {short}"
                    elif item["vlm_provider_used"].startswith("mock"):
                        short = f"Phân tích giả lập. {short}"
                    lines.append(
                        f"• Camera {item['camera_id']} (giây {float(item.get('timestamp_s') or 0):.1f}, "
                        f"{label_vn.get(item['severity_label'], item['severity_label'])}): {short}"
                    )
            answer = "\n".join(lines)

        if legal_refs and (priorities or protocol):
            answer += f"\n\nQuy định liên quan nhất: {_clean_section(legal_refs[0]['section'])}."

        return {
            "question": question,
            "answer": answer,
            "matched_count": total,
            "matching_incidents": matching,
            "legal_references": legal_refs,
        }
