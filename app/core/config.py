"""Environment-driven application settings (with lightweight .env loading)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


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
    database_url: str = "sqlite:///data/incidents.db"
    vlm_provider: str = "auto"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_local_path: str = "data/qdrant_db"
    qdrant_collection: str = "traffic_laws"
    knowledge_base_dir: str = "data/knowledge_base"
    rag_top_k: int = 3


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
    )
