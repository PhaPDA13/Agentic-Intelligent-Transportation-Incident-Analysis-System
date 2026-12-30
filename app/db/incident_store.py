"""SQLAlchemy incident repository (SQLite locally, PostgreSQL via DATABASE_URL)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

from sqlalchemy import Float, Integer, JSON, String, Text, case, create_engine, event as sql_event, func, or_, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.nodes import report_generator_node, severity_router_node
from app.agents.scene import SceneAnalysis, parse_json_object

_SEVERITY_LABELS = {1: "low", 2: "medium", 3: "high"}


class IncidentConflict(ValueError):
    pass


def _legacy_scene(summary: str, scene: dict) -> dict | None:
    if scene.get("probable_cause") in ("vlm_unavailable", "cv_only"):
        return None  # This summary is camera metadata, not a model response.
    if not summary.lstrip().startswith("{") or scene.get("incident_type") not in (None, "unknown"):
        return None
    try:
        parsed = SceneAnalysis.model_validate(parse_json_object(summary))
    except ValueError:
        return None
    if not parsed.summary or parsed.incident_type == "unknown":
        return None
    return parsed.model_dump()


def _incident_type(scene: dict, anomaly: str) -> str:
    if scene.get("priority_vehicle_blocked") is True:
        return "priority_vehicle_blocked"
    kind = scene.get("incident_type")
    return kind if kind and kind != "unknown" else anomaly


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Base(DeclarativeBase):
    pass


class CameraConfigModel(Base):
    __tablename__ = "camera_profiles"
    camera_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)


class MonitoringSession(Base):
    __tablename__ = "monitoring_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    after_id: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[str] = mapped_column(String(64), default=_utc_now_iso)


class SessionMissing(ValueError):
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
        record = {
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "anomaly_type": self.anomaly_type,
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "severity_level": self.severity_level,
            "severity_label": _SEVERITY_LABELS[self.severity_level],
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
        # Repair legacy VLM output only in this detached response, preserving the original row.
        scene = _legacy_scene(self.summary, record["scene_analysis"])
        if scene:
            record.update(scene_analysis=scene, summary=scene["summary"], recovered_legacy=True)
            record.update(severity_router_node(record))
            record["recommended_actions"] = (
                report_generator_node(record)["report"]["recommended_actions"]
                if record["severity_level"] > 1 else []
            )
        record["incident_type"] = _incident_type(record["scene_analysis"], self.anomaly_type)
        return record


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
        self._lock = RLock()
        if self.engine.name == "sqlite":
            @sql_event.listens_for(self.engine, "connect")
            def _unicode_lower(connection, _):
                connection.create_function("lower", 1, lambda x: x.casefold() if x else x)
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
        severity = int(result.get("severity_level", 2))
        if severity not in _SEVERITY_LABELS:
            raise ValueError("Expected an incident severity between 1 and 3.")
        now = _utc_now_iso()

        values: dict[str, Any] = {
            "camera_id": str(result.get("camera_id") or event.get("camera_id") or ""),
            "anomaly_type": str(result.get("anomaly_type") or event.get("anomaly_type") or ""),
            "frame_index": int(result.get("frame_index", event.get("frame_index", 0))),
            "timestamp_s": float(result.get("timestamp_s", event.get("timestamp_s", 0.0))),
            "severity_level": severity,
            "severity_label": _SEVERITY_LABELS[severity],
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

        with self._lock, self._session_factory() as session:
            existing = session.scalar(select(IncidentModel).where(IncidentModel.event_id == event_id))
            if existing is None:
                row = IncidentModel(event_id=event_id, created_at=now, **values)
                session.add(row)
            else:
                if existing.camera_id != values["camera_id"]:
                    raise IncidentConflict("Event ID already belongs to another camera.")
                for key, val in values.items():
                    setattr(existing, key, val)
                row = existing
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def get_by_event_id(self, event_id: str) -> dict[str, Any] | None:
        with self._lock, self._session_factory() as session:
            row = session.scalar(select(IncidentModel).where(IncidentModel.event_id == event_id))
            return row.to_dict() if row is not None else None

    @staticmethod
    def _classification(session: Session):
        """Use SQL for pagination. Only legacy JSON-in-summary rows need Python parsing."""
        row = IncidentModel
        scene_type = row.scene_analysis["incident_type"].as_string()
        kind = case(
            (row.scene_analysis["priority_vehicle_blocked"].as_boolean().is_(True), "priority_vehicle_blocked"),
            (scene_type.in_(["", "unknown"]), row.anomaly_type),
            else_=func.coalesce(scene_type, row.anomaly_type),
        )
        level = row.severity_level
        # Keep recovery consistent with to_dict without migrating the user's database.
        recovered = []
        for item in session.scalars(select(row).where(func.ltrim(row.summary).startswith("{"))):
            record = item.to_dict()
            if record.get("recovered_legacy"):
                recovered.append((item.id, record))
        if recovered:
            level = case({i: d["severity_level"] for i, d in recovered}, value=row.id, else_=level)
            kind = case({i: d["incident_type"] for i, d in recovered}, value=row.id, else_=kind)
        return level, kind

    def camera_profiles(self) -> list[dict]:
        with self._lock, self._session_factory() as session:
            return list(session.scalars(select(CameraConfigModel.config).order_by(CameraConfigModel.camera_id)))

    def save_camera(self, config: dict, *, create: bool) -> None:
        with self._lock, self._session_factory() as session:
            key = config["camera_id"]
            row = session.get(CameraConfigModel, key)
            if create and row:
                raise IncidentConflict("Mã camera đã tồn tại.")
            if not create and row is None:
                raise IncidentConflict("Không tìm thấy camera cần chỉnh sửa.")
            session.merge(CameraConfigModel(camera_id=key, config=config))
            session.commit()

    def remove_camera(self, key: str) -> None:
        """Forget only the profile. Incidents, source files and evidence remain available."""
        with self._lock, self._session_factory() as session:
            row = session.get(CameraConfigModel, key)
            if row:
                session.delete(row)
                session.commit()

    def monitoring_sessions(self) -> list[dict]:
        with self._lock, self._session_factory() as db:
            return [
                {"id": s.id, "name": s.name, "created_at": s.created_at}
                for s in db.scalars(select(MonitoringSession).order_by(MonitoringSession.id.desc()))
            ]

    def start_session(self, name: str) -> dict:
        # Use insertion boundaries, so identical timestamps and back-to-back empty sessions work.
        with self._lock, self._session_factory() as db:
            last = db.scalar(select(func.max(IncidentModel.id))) or 0
            row = MonitoringSession(name=name, after_id=last)
            db.add(row)
            db.commit()
            return {"id": row.id, "name": row.name, "created_at": row.created_at}

    @staticmethod
    def _session_bounds(db: Session, session_id: int | None) -> list:
        if session_id is None:
            return []
        row = db.get(MonitoringSession, session_id)
        if row is None:
            raise SessionMissing("Phiên giám sát không tồn tại.")
        end = db.scalar(select(MonitoringSession.after_id).where(
            MonitoringSession.id > session_id
        ).order_by(MonitoringSession.id).limit(1))
        bounds = [IncidentModel.id > row.after_id]
        if end is not None:
            bounds.append(IncidentModel.id <= end)
        return bounds

    def list_incidents(
        self,
        camera_id: str | None = None,
        severity_level: int | None = None,
        anomaly_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
        incident_types: list[str] | None = None,
        search: str | None = None,
        since: str | None = None,
        session_id: int | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        row = IncidentModel
        conditions = []
        if camera_id:
            conditions.append(row.camera_id == camera_id)
        if anomaly_type:
            conditions.append(row.anomaly_type == anomaly_type)
        if since:
            conditions.append(row.created_at >= since)
        with self._lock, self._session_factory() as session:
            conditions.extend(self._session_bounds(session, session_id))
            if severity_level is not None or incident_types or search:
                level, kind = self._classification(session)
                if severity_level is not None:
                    conditions.append(level == severity_level)
                if incident_types:
                    conditions.append(kind.in_(incident_types))
                if search and search.strip():
                    conditions.append(or_(*(
                        func.lower(column).contains(search.strip().casefold(), autoescape=True)
                        for column in (row.event_id, row.camera_id, row.summary, row.anomaly_type, kind)
                    )))
            total = session.scalar(select(func.count(row.id)).where(*conditions))
            query = select(row).where(*conditions).order_by(row.id.desc()).limit(limit).offset(offset)
            return int(total or 0), [item.to_dict() for item in session.scalars(query)]

    def stats(self, camera_id: str | None = None, session_id: int | None = None) -> dict[str, Any]:
        with self._lock, self._session_factory() as session:
            level, kind = self._classification(session)
            projection = select(
                level.label("level"), kind.label("kind"), IncidentModel.camera_id
            )
            for condition in self._session_bounds(session, session_id):
                projection = projection.where(condition)
            if camera_id:
                projection = projection.where(IncidentModel.camera_id == camera_id)
            p = projection.subquery().c
            stmt = select(p.level, p.kind, p.camera_id, func.count()).group_by(p.level, p.kind, p.camera_id)
            rows = session.execute(stmt).all()
        by_severity, by_type, by_camera = Counter(), Counter(), Counter()
        for level, kind, camera, count in rows:
            by_severity[_SEVERITY_LABELS[level]] += count
            by_type[kind] += count
            by_camera[camera] += count
        return {
            "total": sum(by_camera.values()),
            "by_severity": dict(by_severity),
            "by_type": dict(by_type),
            "by_camera": dict(by_camera),
        }
