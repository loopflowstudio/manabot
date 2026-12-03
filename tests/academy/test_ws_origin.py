"""Verify Academy /ws/play rejects cross-site browser origins."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from managym.academy.server import app


def test_play_websocket_rejects_cross_site_origin() -> None:
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            "/ws/play", headers={"origin": "https://evil.example"}
        ):
            pass
    assert exc_info.value.code == 1008


def test_play_websocket_allows_loopback_and_missing_origin() -> None:
    client = TestClient(app)
    with client.websocket_connect(
        "/ws/play", headers={"origin": "http://127.0.0.1:5173"}
    ):
        pass
    with client.websocket_connect("/ws/play"):
        pass
