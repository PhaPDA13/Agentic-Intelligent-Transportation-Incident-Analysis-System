"""Run the full local pipeline: CV Engine -> LangGraph + Qdrant -> SQLite DB (Dashboard).

Usage:
    .venv\\Scripts\\python.exe scripts/run_full_pipeline.py ^
        --source data/videos/demo.mp4 ^
        --homography configs/cameras/cam_01.yaml ^
        --out runs/cv_engine/demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agents.graph import build_incident_graph, event_to_initial_state  # noqa: E402
from app.agents.providers import build_vlm_provider_from_env  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.cv_engine.pipeline import CVPipeline, PipelineConfig  # noqa: E402
from app.cv_engine.trigger import TriggerConfig  # noqa: E402
from app.db.incident_store import IncidentStore  # noqa: E402
from app.db.qdrant_store import QdrantLawStore  # noqa: E402


def run_full_pipeline(
    source: Path,
    model_path: Path,
    output_dir: Path,
    camera_id: str = "cam_01",
    homography_path: Path | None = None,
    provider_mode: str | None = None,
    database_url: str | None = None,
    qdrant_path: str | None = None,
    max_frames: int | None = None,
    fps_override: float | None = None,
    conf: float = 0.25,
    trigger_config: TriggerConfig | None = None,
) -> dict:
    settings = get_settings()
    cv_config = PipelineConfig(
        model_path=model_path,
        camera_id=camera_id,
        conf=conf,
        homography_config=homography_path,
        output_dir=output_dir,
        save_annotated=True,
        max_frames=max_frames,
        trigger=trigger_config or TriggerConfig(),
    )
    pipeline = CVPipeline(cv_config)
    if source.is_dir():
        cv_summary = pipeline.process_images(source, fps=fps_override or 1.0)
    else:
        cv_summary = pipeline.process_video(source, fps_override=fps_override)

    events_path = Path(cv_summary["events_path"])
    events = json.loads(events_path.read_text(encoding="utf-8"))

    saved_records: list[dict] = []
    qdrant_loc = settings.qdrant_url or qdrant_path or settings.qdrant_local_path
    db_url = database_url or settings.database_url
    selected_provider = provider_mode or settings.vlm_provider

    if events:
        law_store = QdrantLawStore(
            collection_name=settings.qdrant_collection,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            local_path=None if settings.qdrant_url else (qdrant_path or settings.qdrant_local_path),
        )
        if law_store.count() == 0:
            law_store.index_directory(settings.knowledge_base_dir)
        provider = build_vlm_provider_from_env(selected_provider)
        graph = build_incident_graph(vlm_provider=provider, retriever=law_store, top_k=settings.rag_top_k)
        incident_store = IncidentStore(db_url)

        for event in events:
            result = dict(graph.invoke(event_to_initial_state(event)))
            saved_records.append(incident_store.save_workflow_result(result))

    report = {
        "cv_summary": cv_summary,
        "provider_mode": selected_provider,
        "qdrant_location": qdrant_loc,
        "database_url": db_url,
        "incidents_analyzed_and_saved": len(saved_records),
        "severity_counts": {
            "high": sum(1 for r in saved_records if r["severity_level"] == 3),
            "medium": sum(1 for r in saved_records if r["severity_level"] == 2),
            "low": sum(1 for r in saved_records if r["severity_level"] == 1),
        },
        "dashboard_url": "http://127.0.0.1:8000/dashboard",
    }
    report_path = output_dir / "full_pipeline_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CV Engine -> LangGraph + Qdrant -> SQLite Dashboard DB.")
    parser.add_argument("--source", type=Path, required=True, help="Video file (.mp4) or image folder.")
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"), help="YOLO weights path.")
    parser.add_argument("--camera-id", type=str, default="cam_01")
    parser.add_argument("--homography", type=Path, default=None, help="Optional camera YAML from calibrate_homography.py.")
    parser.add_argument("--provider", type=str, default=None, choices=("auto", "gemini", "qwen", "mock"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/cv_engine/demo"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.model.exists():
        raise SystemExit(f"Model weights not found: {args.model}. Put best.pt in models/best.pt or pass --model.")
    report = run_full_pipeline(
        source=args.source,
        model_path=args.model,
        output_dir=args.out,
        camera_id=args.camera_id,
        homography_path=args.homography,
        provider_mode=args.provider,
        max_frames=args.max_frames,
        fps_override=args.fps,
        conf=args.conf,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
