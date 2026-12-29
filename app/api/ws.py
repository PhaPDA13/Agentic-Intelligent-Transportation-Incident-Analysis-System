"""WebSocket connection manager for real-time incident alerts."""

from __future__ import annotations

import json
from typing import Any, Protocol


class WebSocketLike(Protocol):
    async def accept(self) -> None: ...
    async def send_text(self, data: str) -> None: ...


class AlertBroadcaster:
    """Tracks connected WebSocket dashboard clients and broadcasts JSON alerts."""

    def __init__(self) -> None:
        self._connections: list[WebSocketLike] = []

    @property
    def active_count(self) -> int:
        return len(self._connections)

    async def connect(self, websocket: WebSocketLike) -> None:
        await websocket.accept()
        self._connections.append(websocket)

    def disconnect(self, websocket: WebSocketLike) -> None:
        if websocket in self._connections:
            self._connections.remove(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> int:
        """Broadcast JSON payload to all live clients; returns count delivered."""
        if not self._connections:
            return 0
        message = json.dumps(payload, ensure_ascii=False)
        stale: list[WebSocketLike] = []
        delivered = 0
        for ws in list(self._connections):
            try:
                await ws.send_text(message)
                delivered += 1
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)
        return delivered
