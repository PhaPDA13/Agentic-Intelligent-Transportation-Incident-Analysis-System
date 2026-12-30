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
    if settings.operator_token or settings.viewer_token or settings.camera_tokens or not conn.client:
        return False
    try:
        host = urlsplit("//" + conn.headers.get("host", "")).hostname
    except ValueError:
        return False
    return conn.client.host in ("127.0.0.1", "::1") and host in ("localhost", "127.0.0.1", "::1")


def _matches(received: str, expected: str) -> bool:
    return bool(expected) and secrets.compare_digest(received.encode(), expected.encode())


def _authorized(conn: HTTPConnection, *, operator: bool = False) -> bool:
    if not _same_origin(conn):
        return False
    if _local(conn):
        return True
    cfg = conn.app.state.incident_service.settings
    token = cfg.operator_token if operator else cfg.viewer_token
    if not operator and conn.scope["type"] == "websocket" and _matches(
        conn.cookies.get("traffic_ws", ""), conn.app.state.ws_ticket
    ):
        return True
    scheme, _, value = conn.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            user, _, value = base64.b64decode(value, validate=True).decode().partition(":")
        except ValueError:
            return False
        return user == ("operator" if operator else "viewer") and _matches(value, token)
    return scheme.lower() == "bearer" and _matches(value, token)


def operator_allowed(conn: HTTPConnection) -> bool:
    return _authorized(conn, operator=True)


def viewer_allowed(conn: HTTPConnection) -> bool:
    return operator_allowed(conn) or _authorized(conn)


async def require_operator(conn: HTTPConnection) -> None:
    if not operator_allowed(conn) or conn.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Operator authorization required.")
    if conn.scope.get("method") != "GET" and conn.headers.get("x-traffic-control") != "1":
        raise HTTPException(403, "Missing X-Traffic-Control header.")


async def require_viewer(conn: HTTPConnection) -> None:
    if not viewer_allowed(conn):
        raise HTTPException(401, "Viewer authorization required.", headers={"WWW-Authenticate": 'Basic realm="Traffic"'})


def require_camera(conn: HTTPConnection, camera_id: str) -> None:
    if camera_id in conn.app.state.camera_manager.profiles:
        raise HTTPException(409, "Camera is managed by the server.")
    if _same_origin(conn):
        if _local(conn):
            return
        expected = conn.app.state.incident_service.settings.camera_tokens.get(camera_id, "")
        scheme, _, value = conn.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and _matches(value, expected):
            return
    raise HTTPException(403, "Camera authorization required.")
