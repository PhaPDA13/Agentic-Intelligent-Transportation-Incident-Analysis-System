"""SQLAlchemy incident repository (SQLite locally, PostgreSQL via DATABASE_URL)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Float, Integer, JSON, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Base(DeclarativeBase):
    pass


class IncidentModel(Base):
    __tablename__ = "incidents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    anomaly_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    timestamp_s: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    severity_level: Mapped[int] = mapped_column(Integer, index=True, default=2, nullable=False)
    severity_label: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    routing_action: Mapped[str] = mapped_column(String(32), default="dispatch_report", nullable=False)
    routing_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    vlm_provider_used: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    involved_track_ids: Mapped[list[int]] = mapped_column(JSON, default=list, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    scene_analysis: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    legal_references: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    recommended_actions: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    keyframe_paths: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    errors: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), default=_utc_now_iso, nullable=False)
    updated_at: Mapped[str] = mapped_column(String(64), default=_utc_now_iso, nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "anomaly_type": self.anomaly_type,
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "severity_level": self.severity_level,
            "severity_label": self.severity_label,
            "routing_action": self.routing_action,
            "routing_reason": self.routing_reason,
            "vlm_provider_used": self.vlm_provider_used,
            "summary": self.summary,
            "involved_track_ids": list(self.involved_track_ids or []),
            "metrics": dict(self.metrics or {}),
            "scene_analysis": dict(self.scene_analysis or {}),
            "legal_references": list(self.legal_references or []),
            "recommended_actions": list(self.recommended_actions or []),
            "keyframe_paths": list(self.keyframe_paths or []),
            "errors": list(self.errors or []),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _ensure_sqlite_dir(database_url: str) -> None:
    if database_url.startswith("sqlite:///") and not database_url.endswith(":memory:"):
        db_path = Path(database_url.removeprefix("sqlite:///"))
        if db_path.parent and str(db_path.parent) not in ("", "."):
            db_path.parent.mkdir(parents=True, exist_ok=True)


class IncidentStore:
    """CRUD and aggregation helper backed by SQLAlchemy (SQLite or PostgreSQL)."""

    def __init__(self, database_url: str = "sqlite:///data/incidents.db") -> None:
        self.database_url = database_url
        _ensure_sqlite_dir(database_url)
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        engine_kwargs: dict[str, Any] = {"connect_args": connect_args, "future": True}
        if database_url.startswith("sqlite") and database_url.endswith(":memory:"):
            engine_kwargs["poolclass"] = StaticPool
        self.engine = create_engine(database_url, **engine_kwargs)
        self._session_factory = sessionmaker(bind=self.engine, class_=Session, expire_on_commit=False)
        Base.metadata.create_all(self.engine)

    def save_workflow_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Insert or update an analyzed incident from LangGraph output."""
        event = result.get("event") or {}
        report = result.get("report") or {}
        scene = result.get("scene_analysis") or {}
        laws = result.get("retrieved_laws") or []
        event_id = str(result.get("event_id") or event.get("event_id") or "")
        if not event_id:
            raise ValueError("Workflow result is missing event_id.")

        legal_refs = [
            {
                "section": str(doc.get("section", "")),
                "source": str(doc.get("source", "")),
                "score": round(float(doc.get("score", 0.0)), 4),
            }
            for doc in laws
        ]
        summary = str(scene.get("summary") or event.get("summary") or "")
        now = _utc_now_iso()

        values: dict[str, Any] = {
            "camera_id": str(result.get("camera_id") or event.get("camera_id") or ""),
            "anomaly_type": str(result.get("anomaly_type") or event.get("anomaly_type") or ""),
            "frame_index": int(result.get("frame_index", event.get("frame_index", 0))),
            "timestamp_s": float(result.get("timestamp_s", event.get("timestamp_s", 0.0))),
            "severity_level": int(result.get("severity_level", 2)),
            "severity_label": str(result.get("severity_label", "medium")),
            "routing_action": str(result.get("routing_action", "dispatch_report")),
            "routing_reason": str(result.get("routing_reason", "")),
            "vlm_provider_used": str(result.get("vlm_provider_used", "")),
            "summary": summary,
            "involved_track_ids": list(result.get("involved_track_ids") or event.get("involved_track_ids") or []),
            "metrics": dict(result.get("metrics") or event.get("metrics") or {}),
            "scene_analysis": dict(scene),
            "legal_references": legal_refs,
            "recommended_actions": list(report.get("recommended_actions") or []),
            "keyframe_paths": list(result.get("keyframe_paths") or event.get("keyframe_paths") or []),
            "errors": list(result.get("errors") or []),
            "updated_at": now,
        }

        with self._session_factory() as session:
            existing = session.scalar(select(IncidentModel).where(IncidentModel.event_id == event_id))
            if existing is None:
                row = IncidentModel(event_id=event_id, created_at=now, **values)
                session.add(row)
            else:
                for key, val in values.items():
                    setattr(existing, key, val)
                row = existing
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def get_by_event_id(self, event_id: str) -> dict[str, Any] | None:
        with self._session_factory() as session:
            row = session.scalar(select(IncidentModel).where(IncidentModel.event_id == event_id))
            return row.to_dict() if row is not None else None

    def list_incidents(
        self,
        camera_id: str | None = None,
        severity_level: int | None = None,
        anomaly_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        conditions = []
        if camera_id:
            conditions.append(IncidentModel.camera_id == camera_id)
        if severity_level is not None:
            conditions.append(IncidentModel.severity_level == severity_level)
        if anomaly_type:
            conditions.append(IncidentModel.anomaly_type == anomaly_type)

        with self._session_factory() as session:
            count_stmt = select(func.count(IncidentModel.id))
            query_stmt = select(IncidentModel).order_by(IncidentModel.id.desc())
            if conditions:
                count_stmt = count_stmt.where(*conditions)
                query_stmt = query_stmt.where(*conditions)
            total = int(session.scalar(count_stmt) or 0)
            rows = session.scalars(query_stmt.limit(limit).offset(offset)).all()
            return total, [row.to_dict() for row in rows]

    def stats(self, camera_id: str | None = None) -> dict[str, Any]:
        stmt = select(IncidentModel.severity_label, IncidentModel.anomaly_type, IncidentModel.camera_id)
        if camera_id:
            stmt = stmt.where(IncidentModel.camera_id == camera_id)
        with self._session_factory() as session:
            rows = session.execute(stmt).all()

        by_severity = Counter(r[0] for r in rows)
        by_type = Counter(r[1] for r in rows)
        by_camera = Counter(r[2] for r in rows)
        return {
            "total": len(rows),
            "by_severity": dict(by_severity),
            "by_type": dict(by_type),
            "by_camera": dict(by_camera),
        }
