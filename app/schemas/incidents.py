"""Pydantic schemas for incidents, health, and Traffic Copilot endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field

from app.core.evidence import ID_PATTERN, MAX_IMAGES

Identifier = Annotated[str, Field(pattern=ID_PATTERN)]


class AnomalyEventIn(BaseModel):
    """Input event payload matching app.cv_engine.trigger.AnomalyEvent.to_dict()."""

    event_id: Identifier
    anomaly_type: str = Field(..., min_length=1, max_length=64)
    camera_id: Identifier
    frame_index: int = 0
    timestamp_s: float = 0.0
    involved_track_ids: list[int] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    keyframe_paths: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)


class LegalReferenceOut(BaseModel):
    section: str
    source: str
    score: float


class IncidentRecordOut(BaseModel):
    event_id: str
    camera_id: str
    anomaly_type: str
    incident_type: str
    recovered_legacy: bool = False
    frame_index: int
    timestamp_s: float
    severity_level: int
    severity_label: str
    routing_action: str
    routing_reason: str
    vlm_provider_used: str
    summary: str
    involved_track_ids: list[int] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    scene_analysis: dict[str, Any] = Field(default_factory=dict)
    legal_references: list[LegalReferenceOut] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    keyframe_paths: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str


class IncidentListOut(BaseModel):
    total: int
    items: list[IncidentRecordOut]


class IncidentStatsOut(BaseModel):
    total: int
    by_severity: dict[str, int]
    by_type: dict[str, int]
    by_camera: dict[str, int]


class CopilotAskIn(BaseModel):
    session_id: int | None = Field(default=None, ge=1)
    question: str = Field(..., min_length=1)
    camera_id: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class CopilotAnswerOut(BaseModel):
    question: str
    answer: str
    matched_count: int
    matching_incidents: list[IncidentRecordOut] = Field(default_factory=list)
    legal_references: list[LegalReferenceOut] = Field(default_factory=list)


class HealthOut(BaseModel):
    status: str
    version: str
    database_backend: str
    qdrant_mode: str
    vlm_provider_mode: str


class TrafficStatusIn(BaseModel):
    """Live per-camera traffic snapshot streamed by CVPipeline."""

    camera_id: Identifier
    frame_index: int = 0
    total_frames: int = 0
    timestamp_s: float = 0.0
    vehicle_count: int = 0
    avg_speed: float = 0.0
    speed_unit: str = "px/s"
    status: str = "clear"  # clear | moderate | congested
    status_label: str = "Thông thoáng"
    fps: float = 0.0
    calibrated: bool = False


class TrafficStatusListOut(BaseModel):
    items: list[TrafficStatusIn]
