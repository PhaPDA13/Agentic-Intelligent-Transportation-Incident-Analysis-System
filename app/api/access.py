"""Separate read-only dashboard access from per-camera event ingestion."""

import base64
import secrets
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.requests import HTTPConnection


def _same_origin(conn: HTTPConnection) -> bool:
    origin = conn.headers.get("origin")
    if not origin:
        return True
    scheme = "https" if conn.url.scheme in ("https", "wss") else "http"
    return origin == f"{scheme}://{conn.headers.get('host')}"


def _local(conn: HTTPConnection) -> bool:
    settings = conn.app.state.incident_service.settings
    if settings.viewer_token or settings.camera_tokens or not conn.client:
        return False
    try:
        host = urlsplit("//" + conn.headers.get("host", "")).hostname
    except ValueError:
        return False
    return conn.client.host in ("127.0.0.1", "::1") and host in ("localhost", "127.0.0.1", "::1")


def _matches(received: str, expected: str) -> bool:
    return bool(expected) and secrets.compare_digest(received.encode(), expected.encode())


def viewer_allowed(conn: HTTPConnection) -> bool:
    if not _same_origin(conn):
        return False
    if _local(conn):
        return True
    token = conn.app.state.incident_service.settings.viewer_token
    if not token:
        return False
    if conn.scope["type"] == "websocket" and _matches(
        conn.cookies.get("traffic_ws", ""), conn.app.state.ws_ticket
    ):
        return True
    scheme, _, value = conn.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            user, _, value = base64.b64decode(value, validate=True).decode().partition(":")
        except ValueError:
            return False
        return user == "viewer" and _matches(value, token)
    return scheme.lower() == "bearer" and _matches(value, token)


async def require_viewer(conn: HTTPConnection) -> None:
    if not viewer_allowed(conn):
        raise HTTPException(401, "Viewer authorization required.", headers={"WWW-Authenticate": 'Basic realm="Traffic"'})


def require_camera(conn: HTTPConnection, camera_id: str) -> None:
    if _same_origin(conn):
        if _local(conn):
            return
        expected = conn.app.state.incident_service.settings.camera_tokens.get(camera_id, "")
        scheme, _, value = conn.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and _matches(value, expected):
            return
    raise HTTPException(403, "Camera authorization required.")
