"""Hardened synchronous WebSocket client transport abstraction for live feeds.

Strict architectural isolation: ONLY this module may import `websockets`. Upstream
stream adapters and managers operate strictly via `WebSocketClientConnection` and
`WebSocketClientTransport`.
"""

from __future__ import annotations

import contextlib
import ssl
import threading
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Protocol, Self, runtime_checkable
from urllib.parse import unquote, urlsplit

import websockets.exceptions
from websockets.sync.client import connect as ws_sync_connect

from config.logging_config import redact_sensitive_text
from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from core.validators import validate_non_blank_text
from market_data.providers.auth import _validate_header_token_component, validate_http_header_name

_AUTH_CLOSE_CODES = frozenset({401, 403, 1008, 4401, 4403})
_DEFAULT_MAX_MESSAGE_BYTES = 4 * 1024 * 1024
_DEFAULT_MAX_CLIENT_QUEUE = 64


class WebSocketHandshakeError(Exception):
    """Raised by WebSocket connect callables or mocks when HTTP upgrade is rejected."""

    def __init__(self, status_code: int, message: str = "WebSocket handshake rejected") -> None:
        super().__init__(message)
        self.status_code = status_code


class WebSocketDisconnectError(Exception):
    """Raised by WebSocket connections or mocks when a socket closes unexpectedly."""

    def __init__(self, code: int | None = None, reason: str = "") -> None:
        super().__init__(reason or f"WebSocket closed (code={code})")
        self.code = code
        self.reason = reason


@runtime_checkable
class WebSocketClientConnection(Protocol):
    """Minimal synchronous WebSocket connection contract satisfied by `websockets` or mocks."""

    def send(self, message: bytes | str) -> None:
        """Send a UTF-8 text or binary WebSocket frame."""
        ...

    def recv(self, timeout: float | None = None) -> bytes | str:
        """Receive the next WebSocket frame or raise TimeoutError / connection error."""
        ...

    def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the underlying WebSocket connection."""
        ...

    @property
    def close_code(self) -> int | None:
        """Return WebSocket close status code if closed, else None."""
        ...


type WebSocketConnectCallable = Callable[..., WebSocketClientConnection]


def _validate_wss_url(raw_url: object, field_name: str = "ws_url") -> str:
    """Validate an authoritative `wss://` endpoint URL without logging query tokens."""
    cleaned = validate_non_blank_text(raw_url, field_name)
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")) or any(ch.isspace() for ch in cleaned):
        raise DomainValidationError(
            f"{field_name} contains illegal whitespace or control characters."
        )
    if "#" in cleaned:
        raise DomainValidationError(f"{field_name} must not contain URI fragments.")

    probe = cleaned
    for _ in range(3):
        decoded = unquote(probe)
        if "#" in decoded:
            raise DomainValidationError(f"{field_name} must not contain encoded URI fragments.")
        if decoded == probe:
            break
        probe = decoded

    parts = urlsplit(cleaned)
    if parts.scheme.lower() != "wss":
        raise DomainValidationError(
            f"{field_name} must use the secure 'wss' scheme, got '{parts.scheme}'."
        )
    if not parts.netloc or parts.hostname is None:
        raise DomainValidationError(f"{field_name} must include a valid hostname.")
    if parts.username is not None or parts.password is not None:
        raise DomainValidationError(f"{field_name} must not contain embedded userinfo.")
    return cleaned


def _validate_ws_headers(
    headers: Mapping[str, str] | None,
    field_name: str = "headers",
) -> dict[str, str]:
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        raise DomainValidationError(f"{field_name} must be a mapping or None.")
    validated: dict[str, str] = {}
    seen_lower: dict[str, str] = {}
    for raw_key, raw_val in headers.items():
        clean_key = validate_http_header_name(raw_key, f"{field_name}.key")
        clean_val = _validate_header_token_component(raw_val, f"{field_name}[{clean_key}]")
        lower_key = clean_key.lower()
        if lower_key in seen_lower and seen_lower[lower_key] != clean_key:
            raise DomainValidationError(
                f"Duplicate case-insensitive header name '{clean_key}' in {field_name}."
            )
        seen_lower[lower_key] = clean_key
        validated[clean_key] = clean_val
    return validated


def _validate_positive_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainValidationError(f"{field_name} must be a positive number.")
    flt = float(value)
    if flt != flt or flt <= 0.0 or flt == float("inf"):
        raise DomainValidationError(f"{field_name} must be finite and > 0.")
    return flt


def _default_ws_connect(
    uri: str,
    *,
    additional_headers: Mapping[str, str] | None = None,
    open_timeout: float = 10.0,
    close_timeout: float = 5.0,
    ping_interval: float | None = None,
    ping_timeout: float | None = None,
    max_size: int = _DEFAULT_MAX_MESSAGE_BYTES,
    max_queue: int = _DEFAULT_MAX_CLIENT_QUEUE,
    ssl_context: ssl.SSLContext | None = None,
) -> WebSocketClientConnection:
    verified_ssl = ssl_context if ssl_context is not None else ssl.create_default_context()
    return ws_sync_connect(
        uri,
        additional_headers=additional_headers,
        open_timeout=open_timeout,
        close_timeout=close_timeout,
        ping_interval=ping_interval,
        ping_timeout=ping_timeout,
        max_size=max_size,
        max_queue=max_queue,
        proxy=None,
        ssl=verified_ssl,
    )


class WebSocketClientTransport:
    """Thread-safe hardened WebSocket transport encapsulating `websockets` sync I/O."""

    def __init__(
        self,
        *,
        provider_id: str,
        connect_fn: WebSocketConnectCallable | None = None,
        open_timeout_seconds: float = 10.0,
        close_timeout_seconds: float = 5.0,
        protocol_ping_interval_seconds: float | None = 20.0,
        protocol_ping_timeout_seconds: float | None = 20.0,
        max_message_bytes: int = _DEFAULT_MAX_MESSAGE_BYTES,
        max_client_queue: int = _DEFAULT_MAX_CLIENT_QUEUE,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        if connect_fn is not None and not callable(connect_fn):
            raise DomainValidationError("connect_fn must be callable or None.")
        self._connect_fn: WebSocketConnectCallable = (
            connect_fn if connect_fn is not None else _default_ws_connect
        )
        self._open_timeout = _validate_positive_float(open_timeout_seconds, "open_timeout_seconds")
        self._close_timeout = _validate_positive_float(
            close_timeout_seconds, "close_timeout_seconds"
        )
        self._ping_interval = (
            _validate_positive_float(
                protocol_ping_interval_seconds, "protocol_ping_interval_seconds"
            )
            if protocol_ping_interval_seconds is not None
            else None
        )
        self._ping_timeout = (
            _validate_positive_float(protocol_ping_timeout_seconds, "protocol_ping_timeout_seconds")
            if protocol_ping_timeout_seconds is not None
            else None
        )
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, int)
            or max_message_bytes < 1024
        ):
            raise DomainValidationError("max_message_bytes must be an int >= 1024.")
        if (
            isinstance(max_client_queue, bool)
            or not isinstance(max_client_queue, int)
            or max_client_queue < 1
        ):
            raise DomainValidationError("max_client_queue must be a positive int.")
        if ssl_context is not None and not isinstance(ssl_context, ssl.SSLContext):
            raise DomainValidationError("ssl_context must be an ssl.SSLContext instance or None.")

        self._max_message_bytes = max_message_bytes
        self._max_client_queue = max_client_queue
        self._ssl_context = ssl_context

        self._lifecycle_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._conn: WebSocketClientConnection | None = None
        self._closed = False
        self._safe_host_label = ""

    @property
    def provider_id(self) -> str:
        """Return configured provider identifier."""
        return self._provider_id

    @property
    def is_connected(self) -> bool:
        """Return True when an active WebSocket connection handle is open."""
        with self._lifecycle_lock:
            return self._conn is not None and not self._closed

    @property
    def is_closed(self) -> bool:
        """Return True once permanent transport closure has been initiated."""
        with self._lifecycle_lock:
            return self._closed

    def connect(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Open a hardened TLS `wss://` WebSocket connection."""
        clean_url = _validate_wss_url(url, "ws_url")
        clean_headers = _validate_ws_headers(headers, "ws_headers")

        with self._lifecycle_lock:
            if self._closed:
                raise ProviderUnavailableError(
                    f"WebSocket transport for '{self._provider_id}' is permanently closed."
                )
            if self._conn is not None:
                self._conn.close(code=1000, reason="reconnecting")
                self._conn = None

        try:
            conn = self._connect_fn(
                clean_url,
                additional_headers=clean_headers or None,
                open_timeout=self._open_timeout,
                close_timeout=self._close_timeout,
                ping_interval=self._ping_interval,
                ping_timeout=self._ping_timeout,
                max_size=self._max_message_bytes,
                max_queue=self._max_client_queue,
                ssl_context=self._ssl_context,
            )
        except TimeoutError:
            raise ProviderTimeoutError(
                f"WebSocket handshake to '{self._provider_id}' timed out."
            ) from None
        except WebSocketHandshakeError as exc:
            if exc.status_code in (401, 403):
                raise ProviderAuthenticationError(
                    f"WebSocket handshake rejected by '{self._provider_id}' "
                    f"(HTTP {exc.status_code})."
                ) from None
            raise ProviderUnavailableError(
                f"WebSocket handshake rejected by '{self._provider_id}' (HTTP {exc.status_code})."
            ) from None
        except websockets.exceptions.InvalidStatus as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (401, 403):
                raise ProviderAuthenticationError(
                    f"WebSocket handshake rejected by '{self._provider_id}' (HTTP {status})."
                ) from None
            raise ProviderUnavailableError(
                f"WebSocket handshake rejected by '{self._provider_id}' (HTTP {status})."
            ) from None
        except Exception as exc:
            safe_msg = redact_sensitive_text(type(exc).__name__)
            raise ProviderUnavailableError(
                f"WebSocket connection to '{self._provider_id}' failed ({safe_msg})."
            ) from None

        displaced_conn: WebSocketClientConnection | None = None
        with self._lifecycle_lock:
            if self._closed:
                conn.close(code=1000, reason="closed_during_connect")
                raise ProviderUnavailableError(
                    f"WebSocket transport for '{self._provider_id}' closed during connect."
                )
            displaced_conn = self._conn
            self._conn = conn
            self._safe_host_label = urlsplit(clean_url).netloc
        if displaced_conn is not None:
            with contextlib.suppress(Exception):
                displaced_conn.close(code=1000, reason="superseded")

    def _active_connection(self) -> WebSocketClientConnection:
        with self._lifecycle_lock:
            if self._closed or self._conn is None:
                raise ProviderUnavailableError(
                    f"WebSocket connection for '{self._provider_id}' is not open."
                )
            return self._conn

    def send(self, payload: bytes | str) -> None:
        """Thread-safely send a text or binary frame over the open WebSocket."""
        if not isinstance(payload, (bytes, str)):
            raise DomainValidationError("WebSocket frame payload must be bytes or str.")
        conn = self._active_connection()
        with self._send_lock:
            try:
                conn.send(payload)
            except (websockets.exceptions.ConnectionClosed, WebSocketDisconnectError) as exc:
                self._handle_closed_exception(exc)
            except TimeoutError:
                raise ProviderTimeoutError(
                    f"WebSocket send to '{self._provider_id}' timed out."
                ) from None
            except Exception as exc:
                safe_type = redact_sensitive_text(type(exc).__name__)
                raise ProviderUnavailableError(
                    f"WebSocket send error on '{self._provider_id}' ({safe_type})."
                ) from None

    def recv(self, timeout: float | None = None) -> bytes | str:
        """Receive the next WebSocket frame, translating timeouts and close codes."""
        if timeout is not None:
            timeout = _validate_positive_float(timeout, "timeout")
        conn = self._active_connection()
        try:
            frame = conn.recv(timeout=timeout)
        except TimeoutError:
            raise ProviderTimeoutError(
                f"WebSocket receive on '{self._provider_id}' timed out."
            ) from None
        except (websockets.exceptions.ConnectionClosed, WebSocketDisconnectError) as exc:
            self._handle_closed_exception(exc)
        except Exception as exc:
            safe_type = redact_sensitive_text(type(exc).__name__)
            raise ProviderUnavailableError(
                f"WebSocket receive error on '{self._provider_id}' ({safe_type})."
            ) from None

        if len(frame) > self._max_message_bytes:
            raise ProviderUnavailableError(
                f"WebSocket frame on '{self._provider_id}' exceeded max_message_bytes "
                f"({self._max_message_bytes})."
            )
        return frame

    def _handle_closed_exception(
        self, exc: websockets.exceptions.ConnectionClosed | WebSocketDisconnectError
    ) -> None:
        rcvd = getattr(exc, "rcvd", None)
        code = getattr(rcvd, "code", None)
        if code is None:
            code = getattr(exc, "code", None)
        if isinstance(code, int) and code in _AUTH_CLOSE_CODES:
            raise ProviderAuthenticationError(
                f"WebSocket connection closed by '{self._provider_id}' with auth status ({code})."
            ) from None
        raise ProviderUnavailableError(
            f"WebSocket connection closed by '{self._provider_id}' (code={code})."
        ) from None

    def disconnect(self, *, code: int = 1000, reason: str = "client_disconnect") -> None:
        """Close the active socket cleanly while permitting future reconnects."""
        with self._lifecycle_lock:
            conn = self._conn
            self._conn = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close(code=code, reason=reason)

    def close(self) -> None:
        """Permanently close the transport idempotently."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            conn = self._conn
            self._conn = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close(code=1000, reason="transport_closed")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"WebSocketClientTransport(provider_id={self._provider_id!r}, "
            f"host={self._safe_host_label!r}, connected={self.is_connected}, "
            f"closed={self.is_closed})"
        )

    def __str__(self) -> str:
        return self.__repr__()
