"""LangGraph StateGraph builder and CLI runner for incident analysis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

from app.core.config import get_settings
from app.db.qdrant_store import LawRetriever, QdrantLawStore

from .nodes import (
    log_low_risk_node,
    make_law_retriever_node,
    make_scene_analyst_node,
    report_generator_node,
    route_by_severity,
    severity_router_node,
)
from .providers import VLMProvider, build_vlm_provider_from_env
from .state import AgentState


def event_to_initial_state(event: dict[str, Any]) -> AgentState:
    """Convert a CVPipeline AnomalyEvent dict into an initial AgentState."""
    return {
        "event": event,
        "event_id": str(event.get("event_id", "")),
        "anomaly_type": str(event.get("anomaly_type", "")),
        "camera_id": str(event.get("camera_id", "")),
        "timestamp_s": float(event.get("timestamp_s", 0.0)),
        "frame_index": int(event.get("frame_index", 0)),
        "involved_track_ids": list(event.get("involved_track_ids", [])),
        "metrics": dict(event.get("metrics", {})),
        "keyframe_paths": list(event.get("keyframe_paths", [])),
        "errors": [],
    }


def build_incident_graph(
    vlm_provider: VLMProvider,
    retriever: LawRetriever,
    top_k: int = 3,
):
    """Build and compile the LangGraph StateGraph for traffic incident reasoning."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise ImportError(
            "langgraph is required to compile the incident workflow. "
            "Install it with: pip install langgraph"
        ) from exc

    graph = StateGraph(AgentState)
    graph.add_node("scene_analyst", make_scene_analyst_node(vlm_provider))
    graph.add_node("law_retriever", make_law_retriever_node(retriever, top_k=top_k))
    graph.add_node("severity_router", severity_router_node)
    graph.add_node("log_low_risk", log_low_risk_node)
    graph.add_node("report_generator", report_generator_node)

    graph.add_edge(START, "scene_analyst")
    graph.add_edge("scene_analyst", "law_retriever")
    graph.add_edge("law_retriever", "severity_router")
    graph.add_conditional_edges(
        "severity_router",
        route_by_severity,
        {"low": "log_low_risk", "report": "report_generator"},
    )
    graph.add_edge("log_low_risk", END)
    graph.add_edge("report_generator", END)
    return graph.compile()


def run_event_workflow(
    event: dict[str, Any],
    vlm_provider: VLMProvider,
    retriever: LawRetriever,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run one AnomalyEvent dict through the compiled LangGraph workflow."""
    compiled = build_incident_graph(vlm_provider=vlm_provider, retriever=retriever, top_k=top_k)
    return dict(compiled.invoke(event_to_initial_state(event)))


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Analyze CV Engine events.json with LangGraph + Qdrant RAG.")
    parser.add_argument("--events", type=Path, required=True, help="Path to events.json emitted by CVPipeline.")
    parser.add_argument("--kb-dir", type=Path, default=Path(settings.knowledge_base_dir))
    parser.add_argument("--qdrant-url", type=str, default=settings.qdrant_url)
    parser.add_argument("--qdrant-path", type=str, default=settings.qdrant_local_path)
    parser.add_argument("--collection", type=str, default=settings.qdrant_collection)
    parser.add_argument("--provider", type=str, default=None, choices=("auto", "gemini", "qwen", "mock"))
    parser.add_argument("--top-k", type=int, default=settings.rag_top_k)
    parser.add_argument("--out", type=Path, default=Path("runs/agents/results.json"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    events = json.loads(args.events.read_text(encoding="utf-8"))
    if not isinstance(events, list):
        raise ValueError(f"Expected JSON array in {args.events}")

    store = QdrantLawStore(
        collection_name=args.collection,
        url=args.qdrant_url,
        api_key=os.getenv("QDRANT_API_KEY") or None,
        local_path=None if args.qdrant_url else args.qdrant_path,
    )
    try:
        indexed = store.index_directory(args.kb_dir)
        provider = build_vlm_provider_from_env(args.provider)
        compiled = build_incident_graph(vlm_provider=provider, retriever=store, top_k=args.top_k)

        results = [dict(compiled.invoke(event_to_initial_state(ev))) for ev in events]
    finally:
        store.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "events_analyzed": len(results),
                "knowledge_chunks_indexed": indexed,
                "qdrant_mode": "server" if args.qdrant_url else "local",
                "provider_mode": args.provider or os.getenv("VLM_PROVIDER", "auto"),
                "output": str(args.out.as_posix()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
