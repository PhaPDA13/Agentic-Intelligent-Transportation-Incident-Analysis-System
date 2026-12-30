"""Run the full pipeline: CV Engine -> LangGraph + Qdrant -> SQLite / Live Multi-Camera Dashboard.

Batch mode (writes directly to local SQLite DB):
    .venv\\Scripts\\python.exe scripts/run_full_pipeline.py ^
        --source data/videos/demo.mp4 --out runs/cv_engine/demo

Live streaming mode (pushes annotated MJPEG video + traffic status + async alerts to Dashboard):
    .venv\\Scripts\\python.exe scripts/run_full_pipeline.py ^
        --source data/videos/demo.mp4 --camera-id cam_01 ^
        --api-url http://127.0.0.1:8000 --realtime --loop ^
        --out runs/cv_engine/cam_01
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import cv2
import httpx
import numpy as np
from sqlalchemy.engine import make_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.graph import build_incident_graph, event_to_initial_state  # noqa: E402
from app.agents.providers import build_vlm_provider_from_env  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.evidence import ID_PATTERN  # noqa: E402
from app.cv_engine.pipeline import CVPipeline, PipelineConfig  # noqa: E402
from app.cv_engine.trigger import AnomalyEvent, TriggerConfig  # noqa: E402
from app.db.incident_store import IncidentStore  # noqa: E402
from app.db.qdrant_store import QdrantLawStore  # noqa: E402


def _encode_preview_jpeg(frame: np.ndarray, max_width: int = 960, quality: int = 75) -> bytes | None:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, max(1, int(round(h * scale)))))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def _stream_to_api(
    pipeline: CVPipeline,
    source: Path,
    camera_id: str,
    api_url: str,
    status_interval_s: float = 1.0,
    stream_fps: float = 8.0,
    jpeg_quality: int = 75,
    max_frame_width: int = 960,
    fps_override: float | None = None,
    realtime: bool = False,
    loop: bool = False,
    camera_token: str = "",
) -> tuple[dict[str, Any], dict[str, int]]:
    base = api_url.rstrip("/")
    counters = {
        "status_updates_sent": 0,
        "status_updates_failed": 0,
        "frames_sent": 0,
        "frames_dropped": 0,
        "events_sent": 0,
        "events_failed": 0,
    }
    headers = {"Authorization": f"Bearer {camera_token}"} if camera_token else {}
    status_client = httpx.Client(timeout=5.0, headers=headers)
    frame_client = httpx.Client(timeout=5.0, headers=headers)
    event_client = httpx.Client(timeout=160.0, headers=headers)
    status_pool = ThreadPoolExecutor(max_workers=1)
    status_lock = threading.Lock()
    pending_status = None
    status_active = False
    event_pool = ThreadPoolExecutor(max_workers=1)
    frame_pool = ThreadPoolExecutor(max_workers=1)
    frame_lock = threading.Lock()
    frame_in_flight = {"active": False}
    last_frame_push = {"ts": 0.0}
    min_frame_interval = 1.0 / max(1.0, stream_fps)

    def _drain_status() -> None:
        nonlocal pending_status, status_active
        while True:
            with status_lock:
                if pending_status is None:
                    status_active = False
                    return
                payload, pending_status = pending_status, None
            try:
                status_client.post(f"{base}/api/v1/traffic/status", json=payload).raise_for_status()
                counters["status_updates_sent"] += 1
            except httpx.HTTPError:
                counters["status_updates_failed"] += 1

    def _on_status(status_payload: dict[str, Any]) -> None:
        nonlocal pending_status, status_active
        with status_lock:
            pending_status = status_payload
            if not status_active:
                status_active = True
                status_pool.submit(_drain_status)

    def _upload_frame(jpeg_bytes: bytes) -> None:
        try:
            resp = frame_client.post(
                f"{base}/api/v1/cameras/{camera_id}/frame",
                content=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
            )
            resp.raise_for_status()
            counters["frames_sent"] += 1
        except httpx.HTTPError:
            counters["frames_dropped"] += 1
        finally:
            with frame_lock:
                frame_in_flight["active"] = False

    def _on_frame(annotated: np.ndarray, _frame_idx: int, _ts: float) -> None:
        now = time.monotonic()
        if (now - last_frame_push["ts"]) < min_frame_interval:
            return
        with frame_lock:
            if frame_in_flight["active"]:
                counters["frames_dropped"] += 1
                return
            frame_in_flight["active"] = True
        jpeg = _encode_preview_jpeg(annotated, max_width=max_frame_width, quality=jpeg_quality)
        if jpeg is None:
            with frame_lock:
                frame_in_flight["active"] = False
            return
        last_frame_push["ts"] = now
        frame_pool.submit(_upload_frame, jpeg)

    def _send_event(payload: dict[str, Any]) -> None:
        try:
            handles = []
            for path in payload["keyframe_paths"]:
                uploaded = event_client.post(
                    f"{base}/api/v1/cameras/{camera_id}/evidence/{payload['event_id']}",
                    content=Path(path).read_bytes(), headers={"Content-Type": "image/jpeg"},
                ).raise_for_status()
                handles.append(uploaded.json()["path"])
            payload["keyframe_paths"] = handles
            resp = event_client.post(f"{base}/api/v1/incidents/analyze", json=payload).raise_for_status()
            data = resp.json()
            print(
                f"[LIVE] {data['event_id']} -> {data['severity_label']} ({data['vlm_provider_used']})",
                flush=True,
            )
            counters["events_sent"] += 1
        except (httpx.HTTPError, OSError, ValueError, TypeError, KeyError) as exc:
            counters["events_failed"] += 1
            reason = f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            print(f"[LIVE ERROR] {payload['event_id']} ({reason})", flush=True)

    def _on_event(event: AnomalyEvent) -> None:
        event_pool.submit(_send_event, event.to_dict())

    cv_summary: dict[str, Any] = {}
    try:
        while True:
            cv_summary = pipeline.process_video(
                source,
                fps_override=fps_override,
                on_event=_on_event,
                on_status=_on_status,
                on_frame=_on_frame,
                status_interval_s=status_interval_s,
                realtime=realtime,
            )
            if not loop:
                break
            print(f"[LOOP] Restarting {camera_id} stream ({source.name})...", flush=True)
    except KeyboardInterrupt:
        print(f"[STOP] Interrupted {camera_id} stream.", flush=True)
    finally:
        status_pool.shutdown(wait=True)
        frame_pool.shutdown(wait=True)
        event_pool.shutdown(wait=True)
        status_client.close()
        frame_client.close()
        event_client.close()

    return cv_summary, counters


def run_full_pipeline(
    source: Path,
    model_path: Path,
    output_dir: Path,
    camera_id: str = "cam_01",
    homography_path: Path | None = None,
    provider_mode: str | None = None,
    database_url: str | None = None,
    qdrant_path: str | None = None,
    api_url: str | None = None,
    status_interval_s: float = 1.0,
    stream_fps: float = 8.0,
    realtime: bool = False,
    loop: bool = False,
    save_annotated: bool = True,
    max_frames: int | None = None,
    fps_override: float | None = None,
    conf: float = 0.25,
    trigger_config: TriggerConfig | None = None,
) -> dict:
    settings = get_settings()
    if not re.fullmatch(ID_PATTERN, camera_id) or len(camera_id) > 80:
        raise ValueError("Camera ID must contain 1–80 ASCII letters, digits, underscores or hyphens.")
    if api_url:
        url = httpx.URL(api_url)
        if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("Use an HTTP(S) API base URL without credentials, query or fragment.")
        camera_token = os.getenv("CAMERA_TOKEN", "").strip() or settings.camera_tokens.get(camera_id, "")
        if camera_token and url.scheme != "https" and url.host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Use HTTPS when sending a camera token to a remote server.")
        if source.is_dir():
            raise ValueError("Live mode requires a video file.")
        if provider_mode:
            raise ValueError("Live mode uses VLM_PROVIDER on the API server. Remove --provider.")
    cv_config = PipelineConfig(
        model_path=model_path,
        camera_id=camera_id,
        conf=conf,
        homography_config=homography_path,
        output_dir=output_dir,
        save_annotated=save_annotated,
        max_frames=max_frames,
        trigger=trigger_config or TriggerConfig(),
    )
    pipeline = CVPipeline(cv_config)

    if api_url and not source.is_dir():
        cv_summary, live_counters = _stream_to_api(
            pipeline=pipeline,
            source=source,
            camera_id=camera_id,
            api_url=api_url,
            camera_token=camera_token,
            status_interval_s=status_interval_s,
            stream_fps=stream_fps,
            fps_override=fps_override,
            realtime=realtime,
            loop=loop,
        )
        report = {
            "mode": "live_stream",
            "api_url": api_url.rstrip("/"),
            "cv_summary": cv_summary,
            "live_counters": live_counters,
            "dashboard_url": f"{api_url.rstrip('/')}/dashboard",
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "full_pipeline_summary.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return report

    if source.is_dir():
        cv_summary = pipeline.process_images(source, fps=fps_override or 1.0)
    else:
        cv_summary = pipeline.process_video(source, fps_override=fps_override)

    events_path = Path(cv_summary["events_path"])
    events = json.loads(events_path.read_text(encoding="utf-8"))

    saved_records: list[dict] = []
    db_url = database_url or settings.database_url
    selected_provider = provider_mode or settings.vlm_provider

    if events:
        law_store = QdrantLawStore(
            collection_name=settings.qdrant_collection,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            local_path=None if settings.qdrant_url else (qdrant_path or settings.qdrant_local_path),
        )
        try:
            law_store.index_directory(settings.knowledge_base_dir)
            provider = build_vlm_provider_from_env(selected_provider)
            graph = build_incident_graph(vlm_provider=provider, retriever=law_store, top_k=settings.rag_top_k)
            incident_store = IncidentStore(db_url)
            try:
                for event in events:
                    result = dict(graph.invoke(event_to_initial_state(event)))
                    saved_records.append(incident_store.save_workflow_result(result))
            finally:
                incident_store.engine.dispose()
        finally:
            law_store.close()

    report = {
        "mode": "batch",
        "cv_summary": cv_summary,
        "provider_mode": selected_provider,
        "qdrant_mode": "server" if settings.qdrant_url else "local",
        "database_backend": make_url(db_url).get_backend_name(),
        "incidents_analyzed_and_saved": len(saved_records),
        "severity_counts": {
            "high": sum(1 for r in saved_records if r["severity_level"] == 3),
            "medium": sum(1 for r in saved_records if r["severity_level"] == 2),
            "low": sum(1 for r in saved_records if r["severity_level"] == 1),
        },
        "dashboard_url": "http://127.0.0.1:8000/dashboard",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "full_pipeline_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CV Engine -> LangGraph + Qdrant -> SQLite / Live Dashboard.")
    parser.add_argument("--source", type=Path, required=True, help="Video file (.mp4) or image folder.")
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"), help="YOLO weights path.")
    parser.add_argument("--camera-id", type=str, default="cam_01")
    parser.add_argument("--homography", type=Path, default=None, help="Optional camera YAML from calibrate_homography.py.")
    parser.add_argument("--api-url", type=str, default=None, help="Stream live video/status/alerts to FastAPI (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--status-interval", type=float, default=1.0, help="Seconds of video between live status pushes.")
    parser.add_argument("--stream-fps", type=float, default=8.0, help="Max MJPEG upload FPS per camera.")
    parser.add_argument("--realtime", action="store_true", help="Pace video playback near 1x FPS for live demos.")
    parser.add_argument("--loop", action="store_true", help="Loop video continuously while live streaming (Ctrl+C to stop).")
    parser.add_argument("--no-save-video", action="store_true", help="Skip saving annotated MP4 to disk (faster for live multi-cam).")
    parser.add_argument("--cooldown", type=float, default=30.0, help="Per-incident cooldown seconds to avoid alert spam.")
    parser.add_argument("--stopped-seconds", type=float, default=15.0, help="Seconds a vehicle must stay stopped to trigger.")
    parser.add_argument("--provider", type=str, default=None, choices=("auto", "gemini", "qwen", "mock"), help="Batch only. Live mode uses the API server provider.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/cv_engine/demo"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.model.exists():
        raise SystemExit(f"Model weights not found: {args.model}. Put best.pt in models/best.pt or pass --model.")
    trigger_cfg = TriggerConfig(
        cooldown_seconds=args.cooldown,
        stopped_seconds=args.stopped_seconds,
    )
    report = run_full_pipeline(
        source=args.source,
        model_path=args.model,
        output_dir=args.out,
        camera_id=args.camera_id,
        homography_path=args.homography,
        provider_mode=args.provider,
        api_url=args.api_url,
        status_interval_s=args.status_interval,
        stream_fps=args.stream_fps,
        realtime=args.realtime,
        loop=args.loop,
        save_annotated=not args.no_save_video,
        max_frames=args.max_frames,
        fps_override=args.fps,
        conf=args.conf,
        trigger_config=trigger_cfg,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
