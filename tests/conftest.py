"""Isolate tests that import the default ASGI application from the local .env."""

import pytest


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("QDRANT_LOCAL_PATH", ":memory:")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("VLM_PROVIDER", "mock")
    for key in ("GEMINI_API_KEY", "QWEN_API_KEY", "QDRANT_API_KEY", "CAMERA_TOKEN", "VIEWER_TOKEN", "CAMERA_TOKENS"):
        monkeypatch.setenv(key, "")
