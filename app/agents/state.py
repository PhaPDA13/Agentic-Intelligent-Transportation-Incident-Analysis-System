"""State definition for the LangGraph incident reasoning workflow."""

from __future__ import annotations

from typing import Any, TypedDict

from app.core.evidence import EvidenceImage


class AgentState(TypedDict, total=False):
    # Input payload emitted by app.cv_engine (AnomalyEvent.to_dict())
    event: dict[str, Any]
    event_id: str
    anomaly_type: str
    camera_id: str
    timestamp_s: float
    frame_index: int
    involved_track_ids: list[int]
    metrics: dict[str, Any]
    keyframe_paths: list[str]
    evidence_images: list[EvidenceImage]

    # Node 1: Scene Analyst (VLM)
    scene_analysis: dict[str, Any]
    vlm_provider_used: str

    # Node 2: Traffic Law & Protocol Retriever (Qdrant RAG)
    rag_query: str
    retrieved_laws: list[dict[str, Any]]

    # Node 3: Severity & Impact Router
    severity_level: int  # 1 = low, 2 = medium, 3 = high/critical
    severity_label: str  # "low" | "medium" | "high"
    routing_action: str  # "log_only" | "dispatch_report"
    routing_reason: str

    # Node 4: Output (either audit log or full incident report)
    log_entry: dict[str, Any]
    report: dict[str, Any]

    # Non-fatal warnings/errors collected across nodes
    errors: list[str]
