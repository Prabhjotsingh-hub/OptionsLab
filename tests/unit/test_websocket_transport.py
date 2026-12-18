"""Unit tests for WebSocketClientTransport hardening and AST isolation (Stage 7.4.6)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from market_data.providers.base_ws import (
    WebSocketClientTransport,
    WebSocketDisconnectError,
    WebSocketHandshakeError,
)


class _FakeConn:
    def __init__(self) -> None:
        self.sent: list[bytes | str] = []
        self.incoming: list[object] = []
        self.closed_calls: list[tuple[int, str]] = []
        self._close_code: int | None = None

    @property
    def close_code(self) -> int | None:
        return self._close_code

    def send(self, message: bytes | str) -> None:
        self.sent.append(message)

    def recv(self, timeout: float | None = None) -> bytes | str:
        _ = timeout
        if not self.incoming:
            raise TimeoutError("no frame")
        nxt = self.incoming.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        assert isinstance(nxt, (bytes, str))
        return nxt

    def close(self, code: int = 1000, reason: str = "") -> None:
        self._close_code = code
        self.closed_calls.append((code, reason))


def test_websockets_import_strictly_isolated_to_base_ws() -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    for pkg in ("core", "market_data"):
        pkg_dir = repo_root / pkg
        for py_file in pkg_dir.rglob("*.py"):
            rel = py_file.relative_to(repo_root)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            allowed = rel == Path("market_data/providers/base_ws.py")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] == "websockets":
                            assert allowed, f"Unexpected 'websockets' import in {rel}"
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and node.module.split(".")[0] == "websockets"
                ):
                    assert allowed, f"Unexpected 'websockets' import in {rel}"


def test_wss_url_header_validation_and_secret_redaction() -> None:
    conn = _FakeConn()
    transport = WebSocketClientTransport(
        provider_id="upstox",
        connect_fn=lambda _url, **_kw: conn,
        max_message_bytes=2048,
    )

    for bad_url in (
        "ws://insecure.example.com/feed",
        "wss://user:pass@example.com/feed",
        "wss://example.com/feed#frag",
        "wss://example.com/feed%23frag",
        "wss://example.com/bad path",
        "   ",
    ):
        with pytest.raises(DomainValidationError):
            transport.connect(bad_url)

    secret_tok = "top_secret_ws_query_token_999"
    transport.connect(
        f"wss://feed.example.com/v3?token={secret_tok}",
        headers={"Authorization": "Bearer super_secret_jwt"},
    )
    assert transport.is_connected is True
    assert secret_tok not in repr(transport)
    assert "super_secret_jwt" not in str(transport)
    transport.close()
    assert transport.is_closed is True
    transport.close()  # idempotent


def test_transport_error_translation_and_frame_limits() -> None:
    def _reject_401(_url: str, **_kw: Any) -> _FakeConn:
        raise WebSocketHandshakeError(401, "Unauthorized")

    t_auth = WebSocketClientTransport(provider_id="angelone", connect_fn=_reject_401)
    with pytest.raises(ProviderAuthenticationError, match="401"):
        t_auth.connect("wss://smartapisocket.angelone.in/smart-stream")

    conn = _FakeConn()
    t = WebSocketClientTransport(
        provider_id="angelone",
        connect_fn=lambda _u, **_kw: conn,
        max_message_bytes=1024,
    )
    t.connect("wss://smartapisocket.angelone.in/smart-stream")

    # Timeout translation
    with pytest.raises(ProviderTimeoutError):
        t.recv(timeout=0.05)

    # Oversized frame rejected
    conn.incoming.append(b"x" * 1025)
    with pytest.raises(ProviderUnavailableError, match="max_message_bytes"):
        t.recv(timeout=0.05)

    # Close code 1008 -> ProviderAuthenticationError; 1006 -> ProviderUnavailableError
    conn.incoming.append(WebSocketDisconnectError(code=1008, reason="policy"))
    with pytest.raises(ProviderAuthenticationError, match="1008"):
        t.recv(timeout=0.05)

    conn.incoming.append(WebSocketDisconnectError(code=1006, reason="abnormal"))
    with pytest.raises(ProviderUnavailableError, match="1006"):
        t.recv(timeout=0.05)
    t.close()

    # Re-connecting closes previous socket cleanly without leaking descriptors
    conn_a = _FakeConn()
    conn_b = _FakeConn()
    seq = [conn_a, conn_b]
    t2 = WebSocketClientTransport(provider_id="upstox", connect_fn=lambda _u, **_kw: seq.pop(0))
    t2.connect("wss://feed.example.com/1")
    t2.connect("wss://feed.example.com/2")
    assert len(conn_a.closed_calls) == 1
    assert t2.is_connected is True
    t2.close()
