"""LangGraph node implementations for incident reasoning and routing."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from app.db.qdrant_store import LawRetriever

from .providers import ProviderError, VLMProvider
from .state import AgentState

SCENE_SYSTEM_PROMPT = (
    "Bạn là chuyên gia phân tích hiện trường giao thông. "
    "Hãy kết hợp chuỗi ảnh keyframes với dữ liệu động học từ hệ thống CV để đánh giá sự cố, "
    "lưu ý loại trừ cảnh báo giả do che khuất góc nhìn camera. "
    "Chỉ trả về MỘT JSON object hợp lệ (không kèm giải thích ngoài JSON)."
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw text or fenced markdown, with a safe prose fallback."""
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_RE.search(stripped)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return {
        "incident_type": "unknown",
        "summary": stripped,
        "probable_cause": "unparsed_vlm_output",
        "false_positive_risk": "medium",
        "priority_vehicle_blocked": False,
        "lane_blocked": False,
        "weather_or_visibility": "unknown",
        "recommended_keywords": [],
    }


def _build_scene_prompt(state: AgentState) -> str:
    event = state.get("event", {})
    payload = {
        "event_id": state.get("event_id", event.get("event_id", "")),
        "anomaly_type": state.get("anomaly_type", event.get("anomaly_type", "")),
        "camera_id": state.get("camera_id", event.get("camera_id", "")),
        "timestamp_s": state.get("timestamp_s", event.get("timestamp_s", 0.0)),
        "involved_track_ids": state.get("involved_track_ids", event.get("involved_track_ids", [])),
        "metrics": state.get("metrics", event.get("metrics", {})),
        "cv_summary": event.get("summary", ""),
    }
    return (
        "Phân tích sự cố giao thông dưới đây và trả về JSON với đúng các trường:\n"
        "{\n"
        '  "incident_type": "collision | stopped_vehicle | congestion | flooding | priority_vehicle_blocked | false_positive",\n'
        '  "summary": "mô tả ngắn gọn hiện trường bằng tiếng Việt",\n'
        '  "probable_cause": "nguyên nhân khả dĩ",\n'
        '  "false_positive_risk": "low | medium | high",\n'
        '  "priority_vehicle_blocked": true/false,\n'
        '  "lane_blocked": true/false,\n'
        '  "weather_or_visibility": "mô tả thời tiết/tầm nhìn",\n'
        '  "recommended_keywords": ["từ khóa tra cứu luật/quy trình"]\n'
        "}\n\n"
        f"Dữ liệu sự kiện từ CV Engine:\n{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )


def make_scene_analyst_node(provider: VLMProvider) -> Callable[[AgentState], dict[str, Any]]:
    """Node 1: Analyze keyframes + CV metadata with VLM (Gemini -> Qwen fallback)."""

    def scene_analyst(state: AgentState) -> dict[str, Any]:
        errors = list(state.get("errors", []))
        event = state.get("event", {})
        image_paths = list(state.get("keyframe_paths") or event.get("keyframe_paths") or [])
        prompt = _build_scene_prompt(state)

        try:
            response = provider.analyze_scene(prompt=prompt, image_paths=image_paths, system_prompt=SCENE_SYSTEM_PROMPT)
            analysis = parse_json_object(response.text)
            used = f"{response.provider}:{response.model}"
            if response.fallback_reason:
                errors.append(f"vlm_fallback: {response.fallback_reason}")
        except ProviderError as exc:
            errors.append(f"scene_analyst_error: {exc}")
            analysis = {
                "incident_type": state.get("anomaly_type", event.get("anomaly_type", "unknown")),
                "summary": event.get("summary") or "Không gọi được VLM; tạm giữ đánh giá từ CV Engine.",
                "probable_cause": "vlm_unavailable",
                "false_positive_risk": "medium",
                "priority_vehicle_blocked": False,
                "lane_blocked": state.get("anomaly_type") in ("potential_collision", "stopped_vehicle"),
                "weather_or_visibility": "unknown",
                "recommended_keywords": [str(state.get("anomaly_type", event.get("anomaly_type", "")))],
            }
            used = "cv_only_fallback"

        return {
            "scene_analysis": analysis,
            "vlm_provider_used": used,
            "errors": errors,
        }

    return scene_analyst


def make_law_retriever_node(retriever: LawRetriever, top_k: int = 3) -> Callable[[AgentState], dict[str, Any]]:
    """Node 2: Query Qdrant RAG for relevant Vietnamese traffic laws and response protocols."""

    def law_retriever(state: AgentState) -> dict[str, Any]:
        errors = list(state.get("errors", []))
        scene = state.get("scene_analysis", {})
        anomaly_type = str(state.get("anomaly_type") or state.get("event", {}).get("anomaly_type") or "")
        keywords = scene.get("recommended_keywords") or []
        parts = [
            anomaly_type,
            str(scene.get("incident_type", "")),
            str(scene.get("summary", "")),
            " ".join(str(k) for k in keywords if k),
        ]
        if scene.get("priority_vehicle_blocked"):
            parts.append("xe ưu tiên cứu thương cản trở priority_vehicle")
        query = " ".join(p for p in parts if p.strip()).strip() or "quy trình xử lý sự cố giao thông"

        try:
            docs = retriever.search(query, top_k=top_k)
            retrieved = [doc.to_dict() for doc in docs]
        except Exception as exc:
            errors.append(f"law_retriever_error: {exc}")
            retrieved = []

        return {
            "rag_query": query,
            "retrieved_laws": retrieved,
            "errors": errors,
        }

    return law_retriever


def severity_router_node(state: AgentState) -> dict[str, Any]:
    """Node 3: Classify incident severity into level 1 (low), 2 (medium), or 3 (high)."""
    scene = state.get("scene_analysis", {})
    anomaly_type = str(state.get("anomaly_type") or state.get("event", {}).get("anomaly_type") or "").casefold()
    incident_type = str(scene.get("incident_type", "")).casefold()
    fp_risk = str(scene.get("false_positive_risk", "medium")).casefold()
    priority_blocked = bool(scene.get("priority_vehicle_blocked", False))
    lane_blocked = bool(scene.get("lane_blocked", False))

    if priority_blocked or incident_type == "priority_vehicle_blocked":
        level, label, action = 3, "high", "dispatch_report"
        reason = "Xe ưu tiên bị cản trở — kích hoạt cảnh báo khẩn cấp."
    elif incident_type == "false_positive" or (fp_risk == "high" and not lane_blocked):
        level, label, action = 1, "low", "log_only"
        reason = "Nguy cơ cảnh báo giả cao hoặc không cản trở giao thông — chỉ ghi log."
    elif incident_type == "collision" or (anomaly_type == "potential_collision" and fp_risk != "high"):
        level, label, action = 3, "high", "dispatch_report"
        reason = "Phát hiện nguy cơ va chạm/tai nạn giao thông — kích hoạt cảnh báo khẩn cấp."
    elif incident_type == "flooding":
        level, label, action = 2, "medium", "dispatch_report"
        reason = "Phát hiện ngập nước/thời tiết bất lợi — cần cảnh báo và theo dõi điều tiết."
    elif anomaly_type == "congestion" or incident_type == "congestion":
        level, label, action = 2, "medium", "dispatch_report"
        reason = "Ùn tắc cục bộ — đề xuất điều chỉnh chu kỳ đèn tín hiệu và phân luồng."
    elif anomaly_type == "stopped_vehicle" or incident_type == "stopped_vehicle":
        if lane_blocked:
            level, label, action = 2, "medium", "dispatch_report"
            reason = "Phương tiện dừng đỗ gây cản trở làn đường — cần xác minh và điều tiết."
        else:
            level, label, action = 1, "low", "log_only"
            reason = "Phương tiện dừng tạm thời không chắn làn — ghi log theo dõi."
    else:
        level, label, action = 2, "medium", "dispatch_report"
        reason = "Sự cố cần kiểm tra thủ công bởi cán bộ điều hành."

    return {
        "severity_level": level,
        "severity_label": label,
        "routing_action": action,
        "routing_reason": reason,
    }


def route_by_severity(state: AgentState) -> Literal["low", "report"]:
    """Conditional edge router matching README.md architecture."""
    if state.get("routing_action") == "log_only" or int(state.get("severity_level", 2)) <= 1:
        return "low"
    return "report"


def log_low_risk_node(state: AgentState) -> dict[str, Any]:
    """Low-risk branch: emit a compact audit record instead of an emergency alert."""
    event = state.get("event", {})
    entry = {
        "event_id": state.get("event_id", event.get("event_id", "")),
        "camera_id": state.get("camera_id", event.get("camera_id", "")),
        "anomaly_type": state.get("anomaly_type", event.get("anomaly_type", "")),
        "severity_level": state.get("severity_level", 1),
        "severity_label": state.get("severity_label", "low"),
        "action": "log_only",
        "reason": state.get("routing_reason", ""),
        "vlm_provider_used": state.get("vlm_provider_used", ""),
        "logged_at": datetime.now(timezone.utc).isoformat(),
    }
    return {"log_entry": entry}


def _recommended_dispatch(level: int, anomaly_type: str, scene: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    if scene.get("priority_vehicle_blocked"):
        actions.extend([
            "Ưu tiên mở pha đèn xanh cho hướng xe ưu tiên.",
            "Điều phối CSGT giải tỏa điểm nghẽn ngay lập tức.",
        ])
    elif level >= 3:
        actions.extend([
            "Phát cảnh báo khẩn cấp lên bảng điều hành và lực lượng CSGT gần nhất.",
            "Sẵn sàng kích hoạt cấp cứu 115 nếu xác nhận có thương vong qua hình ảnh.",
            "Lưu trữ toàn bộ chuỗi keyframes làm bằng chứng và trích xuất biển số (OCR).",
        ])
    elif anomaly_type == "congestion":
        actions.extend([
            "Đề xuất kéo dài pha xanh theo hướng lưu lượng ùn ứ.",
            "Hiển thị cảnh báo ùn tắc và hướng dẫn phân luồng từ xa.",
        ])
    else:
        actions.extend([
            "Kiểm tra xác minh qua camera live và cử lực lượng điều tiết nếu kéo dài.",
            "Chuẩn bị điều phối xe cứu hộ nếu phát hiện phương tiện hỏng máy.",
        ])
    return actions


def report_generator_node(state: AgentState) -> dict[str, Any]:
    """Node 4: Assemble structured incident report and dispatch recommendations."""
    event = state.get("event", {})
    scene = state.get("scene_analysis", {})
    laws = state.get("retrieved_laws", [])
    level = int(state.get("severity_level", 2))
    anomaly_type = str(state.get("anomaly_type") or event.get("anomaly_type") or "")

    report = {
        "event_id": state.get("event_id", event.get("event_id", "")),
        "camera_id": state.get("camera_id", event.get("camera_id", "")),
        "timestamp_s": state.get("timestamp_s", event.get("timestamp_s", 0.0)),
        "anomaly_type": anomaly_type,
        "severity_level": level,
        "severity_label": state.get("severity_label", "medium"),
        "routing_reason": state.get("routing_reason", ""),
        "vlm_provider_used": state.get("vlm_provider_used", ""),
        "involved_track_ids": state.get("involved_track_ids", event.get("involved_track_ids", [])),
        "cv_metrics": state.get("metrics", event.get("metrics", {})),
        "scene_analysis": scene,
        "legal_and_protocol_references": [
            {"section": doc.get("section"), "source": doc.get("source"), "score": round(float(doc.get("score", 0.0)), 4)}
            for doc in laws
        ],
        "recommended_actions": _recommended_dispatch(level, anomaly_type, scene),
        "evidence_keyframes": list(state.get("keyframe_paths") or event.get("keyframe_paths") or []),
        "errors": list(state.get("errors", [])),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return {"report": report}
