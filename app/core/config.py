"""Environment-driven application settings (with lightweight .env loading)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


def load_dotenv_file(path: str | Path = ".env") -> None:
    """Populate os.environ from a .env file without overriding existing variables."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    api_title: str = "Agentic Traffic Incident Analysis API"
    api_version: str = "0.1.0"
    database_url: str = field(default="sqlite:///data/incidents.db", repr=False)
    vlm_provider: str = "auto"
    qdrant_url: str | None = field(default=None, repr=False)
    qdrant_api_key: str | None = field(default=None, repr=False)
    qdrant_local_path: str = "data/qdrant_db"
    qdrant_collection: str = "traffic_laws"
    knowledge_base_dir: str = "data/knowledge_base"
    rag_top_k: int = 3
    viewer_token: str = field(default="", repr=False)
    operator_token: str = field(default="", repr=False)
    camera_streams: dict[str, str] = field(default_factory=dict, repr=False)
    videos_dir: str = "data/videos"
    camera_limit: int = 4
    camera_tokens: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        tokens = list(self.camera_tokens.values())
        if self.operator_token:
            tokens.append(self.operator_token)
        if self.viewer_token in tokens or len(set(tokens)) != len(tokens):
            raise ValueError("Use a distinct token for the operator, viewer and each camera.")


def _camera_tokens(raw: str) -> dict[str, str]:
    from .evidence import ID_PATTERN

    try:
        tokens = json.loads(raw or "{}")
    except ValueError as exc:
        raise ValueError("CAMERA_TOKENS must be a JSON object.") from exc
    if not isinstance(tokens, dict) or any(
        not re.fullmatch(ID_PATTERN, key) or not isinstance(value, str) or not re.fullmatch(r"[!-~]+", value)
        for key, value in tokens.items()
    ):
        raise ValueError("CAMERA_TOKENS must map camera IDs to printable ASCII tokens without spaces.")
    return tokens


def _camera_streams(raw: str) -> dict[str, str]:
    try:
        sources = json.loads(raw or "{}")
        if isinstance(sources, dict) and all(
            re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)
            and isinstance(url, str) and urlsplit(url).scheme in {"rtsp", "rtsps", "http", "https"}
            and urlsplit(url).hostname and not any(c.isspace() for c in url)
            for name, url in sources.items()
        ):
            return sources
    except ValueError:
        pass
    raise ValueError("CAMERA_STREAMS must map source names to RTSP or HTTP(S) endpoints.")


def get_settings(env_file: str | Path = ".env") -> Settings:
    load_dotenv_file(env_file)
    top_k_raw = os.getenv("RAG_TOP_K", "3").strip()
    try:
        top_k = max(1, int(top_k_raw))
    except ValueError:
        top_k = 3
    return Settings(
        api_title=os.getenv("API_TITLE", "Agentic Traffic Incident Analysis API"),
        api_version=os.getenv("API_VERSION", "0.1.0"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///data/incidents.db").strip() or "sqlite:///data/incidents.db",
        vlm_provider=os.getenv("VLM_PROVIDER", "auto").strip() or "auto",
        qdrant_url=os.getenv("QDRANT_URL", "").strip() or None,
        qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip() or None,
        qdrant_local_path=os.getenv("QDRANT_LOCAL_PATH", "data/qdrant_db").strip() or "data/qdrant_db",
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "traffic_laws").strip() or "traffic_laws",
        knowledge_base_dir=os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base").strip() or "data/knowledge_base",
        rag_top_k=top_k,
        operator_token=os.getenv("OPERATOR_TOKEN", "").strip(),
        camera_streams=_camera_streams(os.getenv("CAMERA_STREAMS", "").strip()),
        videos_dir=os.getenv("VIDEOS_DIR", "data/videos").strip() or "data/videos",
        camera_limit=max(1, min(16, int(os.getenv("CAMERA_LIMIT", "4")))),
        viewer_token=os.getenv("VIEWER_TOKEN", "").strip(),
        camera_tokens=_camera_tokens(os.getenv("CAMERA_TOKENS", "").strip()),
    )
