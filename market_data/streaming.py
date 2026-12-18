"""Provider-agnostic real-time WebSocket streaming domain contracts and runtime manager.

Strictly decoupled from `core/` analytics calculations and synchronous REST `MarketDataService`
calls. Enforces bounded buffering with explicit backpressure accounting, bounded exponential-
backoff reconnection, auth-failure circuit breaking, heartbeat monitoring, registry-backed
instrument validation, and deterministic thread cleanup on shutdown.
"""

from __future__ import annotations

import contextlib
import queue
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from config.logging_config import redact_sensitive_text
from core.enums import DataLatencyClass, TradingSessionStatus
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuoteConsistencyError,
    SymbolNotFoundError,
)
from core.models.market import MarketQuote
from core.validators import (
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)
from market_data.instruments import (
    InstrumentRegistry,
    InstrumentStatus,
    UnsupportedInstrumentError,
)
from market_data.policies import StalenessPolicy
from market_data.providers.base_ws import (
    WebSocketClientTransport,
    WebSocketConnectCallable,
)


class StreamQueueOverflowError(MarketDataError):
    """Raised when bounded stream tick buffer is full under BackpressurePolicy.RAISE_OVERFLOW."""


class StreamSubscriptionMode(StrEnum):
    """Canonical streaming feed granularity modes across WebSocket market-data providers."""

    LTP = "LTP"
    QUOTE = "QUOTE"
    FULL = "FULL"
    FULL_D30 = "FULL_D30"
    OPTION_GREEKS = "OPTION_GREEKS"


class BackpressurePolicy(StrEnum):
    """Explicit bounded buffer overflow behavior for incoming stream ticks."""

    DROP_OLDEST = "DROP_OLDEST"
    DROP_NEWEST = "DROP_NEWEST"
    RAISE_OVERFLOW = "RAISE_OVERFLOW"


class StreamConnectionState(StrEnum):
    """Lifecycle states for a managed WebSocket market-data stream."""

    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    RECONNECTING = "RECONNECTING"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


class StreamEventKind(StrEnum):
    """Observable event classifications emitted by the streaming subsystem."""

    TICK = "TICK"
    CONNECTED = "CONNECTED"
    RECONNECTING = "RECONNECTING"
    DISCONNECTED = "DISCONNECTED"
    SUBSCRIBED = "SUBSCRIBED"
    UNSUBSCRIBED = "UNSUBSCRIBED"
    DROPPED = "DROPPED"
    HEARTBEAT_TIMEOUT = "HEARTBEAT_TIMEOUT"
    ERROR = "ERROR"


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _validate_strict_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _validate_strict_int(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainValidationError(f"{field_name} must be an integer, not {type(value).__name__}.")
    if value < minimum:
        raise DomainValidationError(f"{field_name} must be >= {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise DomainValidationError(f"{field_name} must be <= {maximum}, got {value}.")
    return value


class StreamReconnectPolicy(BaseModel):
    """Bounded exponential-backoff reconnection policy (infinite retry loops forbidden)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_reconnect_attempts: int = 5
    initial_backoff_seconds: Decimal = Decimal("0.25")
    max_backoff_seconds: Decimal = Decimal("30")
    backoff_multiplier: Decimal = Decimal("2")
    jitter_ratio: Decimal = Decimal("0")

    @field_validator("max_reconnect_attempts", mode="before")
    @classmethod
    def _validate_max_attempts(cls, value: object) -> int:
        return _validate_strict_int(value, "max_reconnect_attempts", minimum=0, maximum=50)

    @field_validator("initial_backoff_seconds", "max_backoff_seconds", mode="before")
    @classmethod
    def _validate_backoffs(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("backoff_multiplier", mode="before")
    @classmethod
    def _validate_multiplier(cls, value: object) -> Decimal:
        dec = validate_positive_decimal(value, "backoff_multiplier")
        if dec < Decimal("1"):
            raise DomainValidationError("backoff_multiplier must be >= 1.")
        return dec

    @field_validator("jitter_ratio", mode="before")
    @classmethod
    def _validate_jitter(cls, value: object) -> Decimal:
        dec = validate_non_negative_decimal(value, "jitter_ratio")
        if dec > Decimal("0.5"):
            raise DomainValidationError("jitter_ratio must be <= 0.5.")
        return dec

    @model_validator(mode="after")
    def _validate_bounds(self) -> StreamReconnectPolicy:
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise DomainValidationError(
                "max_backoff_seconds cannot be less than initial_backoff_seconds."
            )
        return self

    def delay_for_attempt(self, attempt: int) -> float:
        """Compute deterministic or jittered sleep seconds for 1-based reconnect `attempt`."""
        att = _validate_strict_int(attempt, "attempt", minimum=1)
        raw = self.initial_backoff_seconds * (self.backoff_multiplier ** (att - 1))
        capped = min(raw, self.max_backoff_seconds)
        base_sec = float(capped)
        if self.jitter_ratio == Decimal("0"):
            return base_sec
        spread = float(self.jitter_ratio)
        factor = 1.0 + random.uniform(-spread, spread)
        return max(0.0, base_sec * factor)


class StreamQueueConfig(BaseModel):
    """Explicit bounded buffer configuration for incoming tick and status delivery."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_queue_size: int = 4096
    backpressure_policy: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST
    max_status_queue_size: int = 1024

    @field_validator("max_queue_size", mode="before")
    @classmethod
    def _validate_queue_size(cls, value: object) -> int:
        return _validate_strict_int(value, "max_queue_size", minimum=1, maximum=100_000)

    @field_validator("max_status_queue_size", mode="before")
    @classmethod
    def _validate_status_queue_size(cls, value: object) -> int:
        return _validate_strict_int(value, "max_status_queue_size", minimum=1, maximum=50_000)

    @field_validator("backpressure_policy", mode="before")
    @classmethod
    def _validate_policy(cls, value: object) -> BackpressurePolicy:
        if isinstance(value, BackpressurePolicy):
            return value
        if isinstance(value, str):
            try:
                return BackpressurePolicy(value.strip().upper())
            except ValueError as exc:
                raise DomainValidationError(f"Unsupported backpressure_policy '{value}'.") from exc
        raise DomainValidationError(
            "backpressure_policy must be a BackpressurePolicy enum or string."
        )


class StreamHeartbeatConfig(BaseModel):
    """Heartbeat ping interval and missed-heartbeat liveness timeout configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    interval_seconds: Decimal = Decimal("30")
    timeout_seconds: Decimal = Decimal("45")
    send_ping_on_idle: bool = True

    @field_validator("interval_seconds", "timeout_seconds", mode="before")
    @classmethod
    def _validate_positive_durations(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("send_ping_on_idle", mode="before")
    @classmethod
    def _validate_flag(cls, value: object) -> bool:
        return _validate_strict_bool(value, "send_ping_on_idle")

    @model_validator(mode="after")
    def _validate_timeout_relation(self) -> StreamHeartbeatConfig:
        if self.timeout_seconds < self.interval_seconds:
            raise DomainValidationError(
                "StreamHeartbeatConfig.timeout_seconds cannot be less than interval_seconds."
            )
        return self


class StreamCapabilities(BaseModel):
    """Explicit capability and vendor-limit declaration for a WebSocket stream adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str
    display_name: str
    supported_modes: tuple[StreamSubscriptionMode, ...]
    supports_heartbeats: bool
    supports_option_greeks: bool
    supports_depth: bool
    max_subscriptions_per_connection: int
    max_concurrent_connections: int
    lossless_delivery: bool = False
    single_mode_per_instrument: bool = True

    @field_validator("provider_id", "display_name", mode="before")
    @classmethod
    def _validate_texts(cls, value: object, info: Any) -> str:
        return validate_non_blank_text(value, str(info.field_name))

    @field_validator("supported_modes", mode="before")
    @classmethod
    def _validate_modes(cls, value: object) -> tuple[StreamSubscriptionMode, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
            raise DomainValidationError(
                "supported_modes must be a non-empty sequence of StreamSubscriptionMode."
            )
        out: list[StreamSubscriptionMode] = []
        for item in value:
            if isinstance(item, StreamSubscriptionMode):
                mode = item
            elif isinstance(item, str):
                try:
                    mode = StreamSubscriptionMode(item.strip().upper())
                except ValueError as exc:
                    raise DomainValidationError(f"Unsupported stream mode {item!r}.") from exc
            else:
                raise DomainValidationError("supported_modes items must be StreamSubscriptionMode.")
            if mode not in out:
                out.append(mode)
        return tuple(out)

    @field_validator(
        "supports_heartbeats",
        "supports_option_greeks",
        "supports_depth",
        "lossless_delivery",
        "single_mode_per_instrument",
        mode="before",
    )
    @classmethod
    def _validate_bools(cls, value: object, info: Any) -> bool:
        return _validate_strict_bool(value, str(info.field_name))

    @field_validator(
        "max_subscriptions_per_connection", "max_concurrent_connections", mode="before"
    )
    @classmethod
    def _validate_caps(cls, value: object, info: Any) -> int:
        return _validate_strict_int(value, str(info.field_name), minimum=1)


class StreamSubscriptionSpec(BaseModel):
    """Canonical registry-verified subscription entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_key: str
    mode: StreamSubscriptionMode
    asset_id: str
    symbol: str
    exchange: str
    segment: str
    exchange_token: str | None = None
    currency: str | None = None

    @field_validator("instrument_key", "asset_id", "symbol", "exchange", "segment", mode="before")
    @classmethod
    def _validate_req_strings(cls, value: object, info: Any) -> str:
        return validate_non_blank_text(value, str(info.field_name))

    @field_validator("exchange_token", mode="before")
    @classmethod
    def _validate_token(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "exchange_token")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_currency_code(value, "currency")


class StreamTickEvent(BaseModel):
    """Canonical real-time normalized tick event with strict provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_kind: StreamEventKind = StreamEventKind.TICK
    provider_id: str
    instrument_key: str
    asset_id: str
    symbol: str
    mode: StreamSubscriptionMode
    quote: MarketQuote
    received_at: datetime
    open_interest: Decimal | None = None
    volume: Decimal | None = None
    average_traded_price: Decimal | None = None
    previous_close: Decimal | None = None
    open_price: Decimal | None = None
    high_price: Decimal | None = None
    low_price: Decimal | None = None
    last_traded_quantity: Decimal | None = None
    sequence_number: int | None = None
    provider_implied_volatility: Decimal | None = None
    provider_delta: Decimal | None = None
    provider_gamma: Decimal | None = None
    provider_theta: Decimal | None = None
    provider_vega: Decimal | None = None
    provider_rho: Decimal | None = None
    latency_class: DataLatencyClass = DataLatencyClass.REAL_TIME
    session_status: TradingSessionStatus = TradingSessionStatus.UNKNOWN

    @field_validator("provider_id", "instrument_key", "asset_id", "symbol", mode="before")
    @classmethod
    def _validate_texts(cls, value: object, info: Any) -> str:
        return validate_non_blank_text(value, str(info.field_name))

    @field_validator("received_at", mode="before")
    @classmethod
    def _validate_received_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "received_at")

    @field_validator(
        "open_interest",
        "volume",
        "last_traded_quantity",
        "provider_implied_volatility",
        "provider_gamma",
        "provider_vega",
        mode="before",
    )
    @classmethod
    def _validate_non_neg(cls, value: object, info: Any) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, str(info.field_name))

    @field_validator(
        "average_traded_price",
        "previous_close",
        "open_price",
        "high_price",
        "low_price",
        mode="before",
    )
    @classmethod
    def _validate_positive_prices(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("sequence_number", mode="before")
    @classmethod
    def _validate_seq(cls, value: object) -> int | None:
        if value is None:
            return None
        return _validate_strict_int(value, "sequence_number", minimum=0)

    @model_validator(mode="after")
    def _validate_tick_consistency(self) -> StreamTickEvent:
        if self.event_kind != StreamEventKind.TICK:
            raise DomainValidationError("StreamTickEvent.event_kind must be TICK.")
        if self.quote.source != self.provider_id:
            raise DomainValidationError(
                f"quote.source '{self.quote.source}' must match provider_id '{self.provider_id}'."
            )
        if self.quote.instrument_id != self.asset_id:
            raise DomainValidationError(
                f"quote.instrument_id '{self.quote.instrument_id}' must match "
                f"asset_id '{self.asset_id}'."
            )
        if (
            self.high_price is not None
            and self.low_price is not None
            and self.high_price < self.low_price
        ):
            raise DomainValidationError(
                f"StreamTickEvent high_price ({self.high_price}) cannot be below "
                f"low_price ({self.low_price})."
            )
        return self


class StreamStatusEvent(BaseModel):
    """Observable lifecycle, error, heartbeat, or backpressure notification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_kind: StreamEventKind
    provider_id: str
    state: StreamConnectionState
    timestamp: datetime
    message: str
    attempt: int | None = None
    instrument_keys: tuple[str, ...] = ()
    dropped_total: int | None = None

    @field_validator("provider_id", "message", mode="before")
    @classmethod
    def _validate_texts(cls, value: object, info: Any) -> str:
        cleaned = validate_non_blank_text(value, str(info.field_name))
        if info.field_name == "message":
            return redact_sensitive_text(cleaned)
        return cleaned

    @field_validator("timestamp", mode="before")
    @classmethod
    def _validate_ts(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "timestamp")


class StreamMetricsSnapshot(BaseModel):
    """Immutable observability snapshot of bounded buffers, counters, and connection health."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str
    state: StreamConnectionState
    active_subscriptions: int
    queue_size: int
    queue_capacity: int
    ticks_received: int
    ticks_delivered: int
    ticks_dropped: int
    malformed_messages: int
    stale_ticks_rejected: int = 0
    reconnect_attempts: int
    missed_heartbeats: int
    last_tick_at: datetime | None = None
    last_heartbeat_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class StreamHandshake:
    """Authorized WebSocket handshake endpoint URL and secret-backed request headers."""

    url: str
    headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class StreamAdapterFrameResult:
    """Normalized outcome of handling a text control/heartbeat frame from a provider socket."""

    ticks: tuple[StreamTickEvent, ...] = ()
    is_heartbeat_pong: bool = False
    error_message: str | None = None
    auth_failed: bool = False


@runtime_checkable
class WebSocketStreamAdapter(Protocol):
    """Provider-specific protocol encoding subscriptions and decoding WebSocket frames."""

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this streaming provider."""
        ...

    @property
    def capabilities(self) -> StreamCapabilities:
        """Return explicit capabilities and documented subscription limits."""
        ...

    def prepare_handshake(self) -> StreamHandshake:
        """Authorize/prepare endpoint URL and secret-backed WebSocket upgrade headers."""
        ...

    def build_subscribe_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
        *,
        is_mode_change: bool = False,
    ) -> Sequence[bytes | str]:
        """Build provider control frame(s) to subscribe (or switch mode) for `specs`."""
        ...

    def build_unsubscribe_payloads(
        self,
        specs: Sequence[StreamSubscriptionSpec],
    ) -> Sequence[bytes | str]:
        """Build provider control frame(s) to unsubscribe from `specs`."""
        ...

    def build_heartbeat_payload(self) -> bytes | str | None:
        """Return application-level heartbeat payload (e.g., `'ping'`), or `None` if WS-only."""
        ...

    def handle_text_message(
        self,
        raw_text: str,
        *,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
        received_at: datetime,
    ) -> StreamAdapterFrameResult:
        """Process a UTF-8 WebSocket text message (pong, error, status, or text tick)."""
        ...

    def decode_binary_message(
        self,
        raw_bytes: bytes,
        *,
        registry: InstrumentRegistry,
        active_specs: Mapping[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec],
        received_at: datetime,
    ) -> tuple[StreamTickEvent, ...]:
        """Decode a binary WebSocket packet into normalized `StreamTickEvent` instances."""
        ...

    def on_auth_failure(self) -> None:
        """Invalidate session credentials cleanly after WebSocket auth rejection/expiry."""
        ...


class _BoundedTickBuffer:
    """Thread-safe bounded tick FIFO queue enforcing explicit BackpressurePolicy."""

    def __init__(self, config: StreamQueueConfig) -> None:
        self._config = config
        self._cond = threading.Condition()
        self._items: deque[StreamTickEvent] = deque()
        self._ticks_received: int = 0
        self._ticks_delivered: int = 0
        self._ticks_dropped: int = 0
        self._closed: bool = False

    def open(self) -> None:
        """Mark buffer active for waitable consumers."""
        with self._cond:
            self._closed = False

    def close(self) -> None:
        """Wake any consumer waiting in `pop()` without discarding queued ticks."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def capacity(self) -> int:
        return self._config.max_queue_size

    def size(self) -> int:
        with self._cond:
            return len(self._items)

    def counters(self) -> tuple[int, int, int, int]:
        with self._cond:
            return (
                len(self._items),
                self._ticks_received,
                self._ticks_delivered,
                self._ticks_dropped,
            )

    def push(self, tick: StreamTickEvent) -> tuple[bool, int]:
        """Enqueue `tick` cleanly, returning `(was_dropped, total_dropped)` or raising."""
        with self._cond:
            self._ticks_received += 1
            if len(self._items) < self._config.max_queue_size:
                self._items.append(tick)
                self._cond.notify(1)
                return False, self._ticks_dropped

            policy = self._config.backpressure_policy
            if policy == BackpressurePolicy.DROP_OLDEST:
                self._items.popleft()
                self._items.append(tick)
                self._ticks_dropped += 1
                self._cond.notify(1)
                return True, self._ticks_dropped

            if policy == BackpressurePolicy.DROP_NEWEST:
                self._ticks_dropped += 1
                return True, self._ticks_dropped

            # BackpressurePolicy.RAISE_OVERFLOW
            self._ticks_dropped += 1
            total = self._ticks_dropped
        raise StreamQueueOverflowError(
            f"Streaming tick buffer exceeded max_queue_size={self._config.max_queue_size} "
            f"(ticks_dropped={total})."
        )

    def pop(self, timeout: float | None = None) -> StreamTickEvent | None:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._cond:
            while not self._items:
                if self._closed:
                    return None
                if timeout is not None and timeout <= 0.0:
                    return None
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return None
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            item = self._items.popleft()
            self._ticks_delivered += 1
            return item

    def drain(self, max_items: int | None = None) -> tuple[StreamTickEvent, ...]:
        limit = (
            _validate_strict_int(max_items, "max_items", minimum=1)
            if max_items is not None
            else None
        )
        with self._cond:
            if not self._items:
                return ()
            out: list[StreamTickEvent] = []
            while self._items and (limit is None or len(out) < limit):
                out.append(self._items.popleft())
                self._ticks_delivered += 1
            return tuple(out)


def _join_and_clear_worker(
    worker: threading.Thread | None,
    *,
    timeout: float,
) -> None:
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=timeout)


class WebSocketMarketDataStreamer:
    """Thread-safe lifecycle, subscription, heartbeat, reconnect, and queue manager."""

    def __init__(
        self,
        *,
        adapter: WebSocketStreamAdapter,
        registry: InstrumentRegistry,
        transport: WebSocketClientTransport | None = None,
        connect_fn: WebSocketConnectCallable | None = None,
        queue_config: StreamQueueConfig | None = None,
        reconnect_policy: StreamReconnectPolicy | None = None,
        heartbeat_config: StreamHeartbeatConfig | None = None,
        staleness_policy: StalenessPolicy | None = None,
        default_currency: str | None = None,
        on_tick: Callable[[StreamTickEvent], None] | None = None,
        on_status: Callable[[StreamStatusEvent], None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if not isinstance(adapter, WebSocketStreamAdapter):
            raise DomainValidationError("adapter must conform to WebSocketStreamAdapter protocol.")
        if not isinstance(registry, InstrumentRegistry):
            raise DomainValidationError("registry must be an InstrumentRegistry instance.")
        if transport is not None and not isinstance(transport, WebSocketClientTransport):
            raise DomainValidationError(
                "transport must be a WebSocketClientTransport instance or None."
            )
        if transport is not None and connect_fn is not None:
            raise DomainValidationError("Specify either 'transport' or 'connect_fn', not both.")
        if queue_config is not None and not isinstance(queue_config, StreamQueueConfig):
            raise DomainValidationError(
                "queue_config must be a StreamQueueConfig instance or None."
            )
        if reconnect_policy is not None and not isinstance(reconnect_policy, StreamReconnectPolicy):
            raise DomainValidationError(
                "reconnect_policy must be a StreamReconnectPolicy instance or None."
            )
        if heartbeat_config is not None and not isinstance(heartbeat_config, StreamHeartbeatConfig):
            raise DomainValidationError(
                "heartbeat_config must be a StreamHeartbeatConfig instance or None."
            )
        if staleness_policy is not None and not isinstance(staleness_policy, StalenessPolicy):
            raise DomainValidationError("staleness_policy must be a StalenessPolicy or None.")
        if on_tick is not None and not callable(on_tick):
            raise DomainValidationError("on_tick must be callable or None.")
        if on_status is not None and not callable(on_status):
            raise DomainValidationError("on_status must be callable or None.")
        if not callable(clock_fn) or not callable(utc_now_fn):
            raise DomainValidationError("clock_fn and utc_now_fn must be callable.")

        self._adapter = adapter
        self._registry = registry
        self._provider_id = adapter.provider_id
        self._queue_config = queue_config if queue_config is not None else StreamQueueConfig()
        self._reconnect_policy = (
            reconnect_policy if reconnect_policy is not None else StreamReconnectPolicy()
        )
        self._heartbeat_config = (
            heartbeat_config if heartbeat_config is not None else StreamHeartbeatConfig()
        )
        self._staleness_policy = staleness_policy
        self._default_currency = (
            validate_currency_code(default_currency, "default_currency")
            if default_currency is not None
            else None
        )
        self._on_tick = on_tick
        self._on_status = on_status
        self._clock_fn = clock_fn
        self._utc_now_fn = utc_now_fn

        if transport is not None:
            if transport.provider_id != self._provider_id:
                raise DomainValidationError(
                    f"transport.provider_id '{transport.provider_id}' does not match "
                    f"adapter.provider_id '{self._provider_id}'."
                )
            self._transport = transport
        else:
            # Protocol-level ping/pong stays active; app-level ping runs via heartbeat_config
            self._transport = WebSocketClientTransport(
                provider_id=self._provider_id,
                connect_fn=connect_fn,
            )

        self._tick_buffer = _BoundedTickBuffer(self._queue_config)
        self._status_lock = threading.Lock()
        self._status_queue: deque[StreamStatusEvent] = deque(
            maxlen=self._queue_config.max_status_queue_size
        )
        self._lifecycle_lock = threading.RLock()
        self._sub_lock = threading.RLock()
        self._subscriptions: dict[tuple[str, StreamSubscriptionMode], StreamSubscriptionSpec] = {}

        self._state: StreamConnectionState = StreamConnectionState.DISCONNECTED
        self._stop_event = threading.Event()
        self._connected_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._metrics_lock = threading.Lock()
        self._malformed_messages: int = 0
        self._stale_ticks_rejected: int = 0
        self._reconnect_attempts: int = 0
        self._missed_heartbeats: int = 0
        self._last_tick_at: datetime | None = None
        self._last_heartbeat_at: datetime | None = None

    @property
    def provider_id(self) -> str:
        """Return underlying streaming provider identifier."""
        return self._provider_id

    @property
    def capabilities(self) -> StreamCapabilities:
        """Return adapter capability declaration."""
        return self._adapter.capabilities

    @property
    def state(self) -> StreamConnectionState:
        """Return current connection lifecycle state."""
        with self._lifecycle_lock:
            return self._state

    @property
    def is_connected(self) -> bool:
        """Return True when live WebSocket stream is connected."""
        with self._lifecycle_lock:
            return self._state == StreamConnectionState.CONNECTED

    @property
    def active_subscriptions(self) -> tuple[StreamSubscriptionSpec, ...]:
        """Return immutable snapshot of registered subscriptions."""
        with self._sub_lock:
            return tuple(self._subscriptions.values())

    def metrics(self) -> StreamMetricsSnapshot:
        """Return an immutable point-in-time metrics snapshot."""
        q_size, received, delivered, dropped = self._tick_buffer.counters()
        with self._sub_lock:
            sub_count = len(self._subscriptions)
        with self._metrics_lock:
            malformed = self._malformed_messages
            stale_rej = self._stale_ticks_rejected
            reconnects = self._reconnect_attempts
            missed_hb = self._missed_heartbeats
            last_tick = self._last_tick_at
            last_hb = self._last_heartbeat_at
        return StreamMetricsSnapshot(
            provider_id=self._provider_id,
            state=self.state,
            active_subscriptions=sub_count,
            queue_size=q_size,
            queue_capacity=self._tick_buffer.capacity,
            ticks_received=received,
            ticks_delivered=delivered,
            ticks_dropped=dropped,
            malformed_messages=malformed,
            stale_ticks_rejected=stale_rej,
            reconnect_attempts=reconnects,
            missed_heartbeats=missed_hb,
            last_tick_at=last_tick,
            last_heartbeat_at=last_hb,
        )

    def _emit_status(
        self,
        kind: StreamEventKind,
        message: str,
        *,
        state: StreamConnectionState | None = None,
        attempt: int | None = None,
        instrument_keys: Sequence[str] = (),
        dropped_total: int | None = None,
    ) -> StreamStatusEvent:
        cur_state = state if state is not None else self.state
        ev = StreamStatusEvent(
            event_kind=kind,
            provider_id=self._provider_id,
            state=cur_state,
            timestamp=validate_utc_timestamp(self._utc_now_fn(), "timestamp"),
            message=redact_sensitive_text(message),
            attempt=attempt,
            instrument_keys=tuple(instrument_keys),
            dropped_total=dropped_total,
        )
        with self._status_lock:
            self._status_queue.append(ev)
        if self._on_status is not None:
            with contextlib.suppress(Exception):  # pragma: no cover - isolate callback errors
                self._on_status(ev)
        return ev

    def _set_state(self, new_state: StreamConnectionState) -> None:
        with self._lifecycle_lock:
            self._state = new_state
            if new_state == StreamConnectionState.CONNECTED:
                self._connected_event.set()
            else:
                self._connected_event.clear()

    def _resolve_subscription_spec(
        self,
        instrument: str,
        mode: StreamSubscriptionMode,
    ) -> StreamSubscriptionSpec:
        if not isinstance(mode, StreamSubscriptionMode):
            raise DomainValidationError("mode must be a StreamSubscriptionMode enum member.")
        if mode not in self._adapter.capabilities.supported_modes:
            raise UnsupportedInstrumentError(
                f"Provider '{self._provider_id}' does not support stream mode '{mode.value}'."
            )
        cleaned = validate_non_blank_text(instrument, "instrument")
        if "|" in cleaned:
            rec = self._registry.get_by_instrument_key(cleaned)
        else:
            rec = self._registry.get_by_trading_symbol(cleaned)

        if rec.status != InstrumentStatus.ACTIVE:
            raise SymbolNotFoundError(
                f"Instrument '{rec.instrument_key}' is not ACTIVE (status={rec.status.value})."
            )
        if rec.currency is None and self._default_currency is None:
            raise ProviderDataNormalizationError(
                f"Instrument '{rec.instrument_key}' lacks currency and no "
                "default_currency was provided."
            )
        return StreamSubscriptionSpec(
            instrument_key=rec.instrument_key,
            mode=mode,
            asset_id=rec.instrument_key,
            symbol=rec.trading_symbol,
            exchange=rec.exchange,
            segment=rec.segment,
            exchange_token=rec.exchange_token,
            currency=rec.currency or self._default_currency,
        )

    def _send_control_payloads(self, payloads: Sequence[bytes | str]) -> None:
        for frame in payloads:
            self._transport.send(frame)

    def connect(self, *, timeout: float | None = 10.0) -> None:
        """Open initial WebSocket connection and start reader/heartbeat worker thread."""
        with self._lifecycle_lock:
            if self._state == StreamConnectionState.CLOSED:
                raise ProviderUnavailableError(
                    f"Streamer '{self._provider_id}' has been permanently closed."
                )
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._connected_event.clear()
            self._tick_buffer.open()
            self._set_state(StreamConnectionState.CONNECTING)

        connect_err_holder: queue.SimpleQueue[Exception | None] = queue.SimpleQueue()

        def _runner() -> None:
            self._run_worker_loop(initial_signal=connect_err_holder)

        worker = threading.Thread(
            target=_runner,
            name=f"optionslab-ws-{self._provider_id}",
            daemon=True,
        )
        with self._lifecycle_lock:
            self._worker_thread = worker
        worker.start()

        try:
            first_err = connect_err_holder.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise ProviderTimeoutError(
                f"Timed out waiting for WebSocket initial connection on '{self._provider_id}'."
            ) from None
        if first_err is not None:
            with self._lifecycle_lock:
                self._stop_event.set()
                failed_worker = self._worker_thread
            self._transport.disconnect(code=1000, reason="connect_failed")
            _join_and_clear_worker(failed_worker, timeout=5.0)
            with self._lifecycle_lock:
                self._worker_thread = None
            raise first_err

    def _open_and_restore(self) -> None:
        handshake = self._adapter.prepare_handshake()
        self._transport.connect(handshake.url, headers=handshake.headers)
        with self._metrics_lock:
            self._last_heartbeat_at = validate_utc_timestamp(self._utc_now_fn(), "heartbeat_at")

        with self._sub_lock:
            specs = tuple(self._subscriptions.values())
            if specs:
                payloads = self._adapter.build_subscribe_payloads(specs, is_mode_change=False)
                self._send_control_payloads(payloads)
            self._set_state(StreamConnectionState.CONNECTED)

        self._emit_status(
            StreamEventKind.CONNECTED,
            f"WebSocket connected for '{self._provider_id}'.",
            state=StreamConnectionState.CONNECTED,
            instrument_keys=[s.instrument_key for s in specs],
        )
        if specs:
            self._emit_status(
                StreamEventKind.SUBSCRIBED,
                f"Restored {len(specs)} subscription(s) after connect on '{self._provider_id}'.",
                state=StreamConnectionState.CONNECTED,
                instrument_keys=[s.instrument_key for s in specs],
            )

    def _handle_tick(self, tick: StreamTickEvent) -> bool:
        """Validate optional staleness, enqueue tick cleanly, and invoke callback."""
        if self._staleness_policy is not None:
            try:
                self._staleness_policy.validate_quote(
                    tick.quote, reference_timestamp=tick.received_at
                )
            except (MarketDataError, QuoteConsistencyError) as exc:
                with self._metrics_lock:
                    self._stale_ticks_rejected += 1
                self._emit_status(
                    StreamEventKind.ERROR,
                    f"Rejected stale tick for '{tick.instrument_key}': {exc}",
                )
                return True

        with self._metrics_lock:
            self._last_tick_at = tick.received_at
        try:
            dropped, total_dropped = self._tick_buffer.push(tick)
        except StreamQueueOverflowError as exc:
            self._emit_status(
                StreamEventKind.DROPPED,
                str(exc),
                dropped_total=self._tick_buffer.counters()[3],
            )
            self._emit_status(
                StreamEventKind.ERROR,
                str(exc),
                state=StreamConnectionState.FAILED,
                dropped_total=self._tick_buffer.counters()[3],
            )
            return False

        if dropped:
            self._emit_status(
                StreamEventKind.DROPPED,
                f"Backpressure dropped tick for '{tick.instrument_key}' under "
                f"{self._queue_config.backpressure_policy.value}.",
                dropped_total=total_dropped,
            )
            if self._queue_config.backpressure_policy == BackpressurePolicy.DROP_NEWEST:
                return True

        if self._on_tick is not None:
            self._on_tick(tick)
        return True

    def _run_session_loop(self, *, on_healthy: Callable[[], None]) -> None:
        hb_interval = float(self._heartbeat_config.interval_seconds)
        hb_timeout = float(self._heartbeat_config.timeout_seconds)
        session_start = self._clock_fn()
        last_ping_sent = session_start
        last_pong_or_activity = session_start
        healthy_marked = False

        while not self._stop_event.is_set():
            now_mono = self._clock_fn()
            if not healthy_marked and (now_mono - session_start) >= 5.0:
                healthy_marked = True
                on_healthy()
            recv_wait = min(0.1, max(0.01, hb_interval / 2.0))
            if self._adapter.capabilities.supports_heartbeats:
                hb_payload = self._adapter.build_heartbeat_payload()
                if (
                    hb_payload is not None
                    and self._heartbeat_config.send_ping_on_idle
                    and (now_mono - last_ping_sent) >= hb_interval
                ):
                    self._transport.send(hb_payload)
                    last_ping_sent = now_mono

                if (now_mono - last_pong_or_activity) > hb_timeout:
                    with self._metrics_lock:
                        self._missed_heartbeats += 1
                    self._emit_status(
                        StreamEventKind.HEARTBEAT_TIMEOUT,
                        f"Missed WebSocket heartbeat beyond {hb_timeout}s on "
                        f"'{self._provider_id}'.",
                    )
                    raise ProviderTimeoutError(
                        f"Missed WebSocket heartbeat on '{self._provider_id}'."
                    )

            try:
                frame = self._transport.recv(timeout=recv_wait)
            except ProviderTimeoutError:
                continue

            received_at = validate_utc_timestamp(self._utc_now_fn(), "received_at")
            last_pong_or_activity = self._clock_fn()
            with self._metrics_lock:
                self._last_heartbeat_at = received_at

            with self._sub_lock:
                active_map = dict(self._subscriptions)

            try:
                if isinstance(frame, str):
                    res = self._adapter.handle_text_message(
                        frame,
                        registry=self._registry,
                        active_specs=active_map,
                        received_at=received_at,
                    )
                    if res.auth_failed:
                        self._adapter.on_auth_failure()
                        raise ProviderAuthenticationError(
                            res.error_message
                            or f"Provider '{self._provider_id}' stream authentication failed."
                        )
                    if res.error_message is not None:
                        with self._metrics_lock:
                            self._malformed_messages += 1
                        self._emit_status(StreamEventKind.ERROR, res.error_message)
                    for tick in res.ticks:
                        if not healthy_marked:
                            healthy_marked = True
                            on_healthy()
                        if not self._handle_tick(tick):
                            raise StreamQueueOverflowError("Tick queue overflow aborted stream.")
                else:
                    ticks = self._adapter.decode_binary_message(
                        frame,
                        registry=self._registry,
                        active_specs=active_map,
                        received_at=received_at,
                    )
                    for tick in ticks:
                        if not healthy_marked:
                            healthy_marked = True
                            on_healthy()
                        if not self._handle_tick(tick):
                            raise StreamQueueOverflowError("Tick queue overflow aborted stream.")
            except (ProviderDataNormalizationError, DomainValidationError) as exc:
                with self._metrics_lock:
                    self._malformed_messages += 1
                self._emit_status(
                    StreamEventKind.ERROR,
                    f"Malformed stream message discarded on '{self._provider_id}': {exc}",
                )

    def _run_worker_loop(
        self,
        *,
        initial_signal: queue.SimpleQueue[Exception | None],
    ) -> None:
        signaled_initial = False
        attempt = 0

        def _reset_attempts() -> None:
            nonlocal attempt
            attempt = 0

        try:
            while not self._stop_event.is_set():
                try:
                    self._open_and_restore()
                    if not signaled_initial:
                        initial_signal.put(None)
                        signaled_initial = True
                    self._run_session_loop(on_healthy=_reset_attempts)
                    break
                except ProviderAuthenticationError as exc:
                    self._adapter.on_auth_failure()
                    self._transport.disconnect(code=1008, reason="auth_failure")
                    self._set_state(StreamConnectionState.FAILED)
                    self._emit_status(
                        StreamEventKind.ERROR,
                        str(exc),
                        state=StreamConnectionState.FAILED,
                    )
                    if not signaled_initial:
                        initial_signal.put(exc)
                        signaled_initial = True
                    return
                except StreamQueueOverflowError as exc:
                    self._transport.disconnect(code=1000, reason="queue_overflow")
                    self._set_state(StreamConnectionState.FAILED)
                    if not signaled_initial:
                        initial_signal.put(exc)
                        signaled_initial = True
                    return
                except MarketDataError as exc:
                    self._transport.disconnect(code=1011, reason="stream_error")
                    if self._stop_event.is_set():
                        break
                    if not signaled_initial:
                        self._set_state(StreamConnectionState.FAILED)
                        initial_signal.put(exc)
                        signaled_initial = True
                        return
                    attempt += 1
                    if attempt > self._reconnect_policy.max_reconnect_attempts:
                        self._set_state(StreamConnectionState.FAILED)
                        self._emit_status(
                            StreamEventKind.ERROR,
                            f"Exceeded max_reconnect_attempts="
                            f"{self._reconnect_policy.max_reconnect_attempts} on "
                            f"'{self._provider_id}': {exc}",
                            state=StreamConnectionState.FAILED,
                            attempt=attempt - 1,
                        )
                        return
                    with self._metrics_lock:
                        self._reconnect_attempts += 1
                    delay = self._reconnect_policy.delay_for_attempt(attempt)
                    self._set_state(StreamConnectionState.RECONNECTING)
                    self._emit_status(
                        StreamEventKind.RECONNECTING,
                        f"Reconnecting '{self._provider_id}' (attempt {attempt}/"
                        f"{self._reconnect_policy.max_reconnect_attempts}) after {delay:.3f}s.",
                        state=StreamConnectionState.RECONNECTING,
                        attempt=attempt,
                    )
                    if self._stop_event.wait(delay):
                        break
                except Exception as exc:  # pragma: no cover - defensive loop boundary
                    self._transport.disconnect(code=1011, reason="unexpected_error")
                    self._set_state(StreamConnectionState.FAILED)
                    err = ProviderUnavailableError(
                        f"Unexpected stream worker failure on '{self._provider_id}': "
                        f"{redact_sensitive_text(type(exc).__name__)}"
                    )
                    self._emit_status(
                        StreamEventKind.ERROR, str(err), state=StreamConnectionState.FAILED
                    )
                    if not signaled_initial:
                        initial_signal.put(err)
                        signaled_initial = True
                    return
        finally:
            self._transport.disconnect(code=1000, reason="worker_exit")
            with self._lifecycle_lock:
                if self._state not in (
                    StreamConnectionState.FAILED,
                    StreamConnectionState.CLOSED,
                ):
                    self._state = StreamConnectionState.DISCONNECTED
                    self._connected_event.clear()

    def subscribe(
        self,
        instruments: Sequence[str] | str,
        *,
        mode: StreamSubscriptionMode = StreamSubscriptionMode.LTP,
    ) -> tuple[StreamSubscriptionSpec, ...]:
        """Validate, deduplicate, and subscribe to real-time instruments cleanly."""
        raw_items = (instruments,) if isinstance(instruments, str) else tuple(instruments)
        if not raw_items:
            raise DomainValidationError("At least one instrument must be specified to subscribe.")
        resolved = [self._resolve_subscription_spec(item, mode) for item in raw_items]

        new_specs: list[StreamSubscriptionSpec] = []
        mode_change_specs: list[StreamSubscriptionSpec] = []
        with self._sub_lock:
            projected = dict(self._subscriptions)
            for spec in resolved:
                exact_key = (spec.instrument_key, spec.mode)
                if exact_key in projected:
                    continue
                if self._adapter.capabilities.single_mode_per_instrument:
                    existing_same_inst = [
                        k for k in projected if k[0] == spec.instrument_key and k[1] != spec.mode
                    ]
                    for old_k in existing_same_inst:
                        del projected[old_k]
                    if existing_same_inst:
                        mode_change_specs.append(spec)
                    else:
                        new_specs.append(spec)
                else:
                    new_specs.append(spec)
                projected[exact_key] = spec

            max_subs = self._adapter.capabilities.max_subscriptions_per_connection
            if len(projected) > max_subs:
                raise DomainValidationError(
                    f"Subscription count ({len(projected)}) exceeds "
                    f"'{self._provider_id}' limit ({max_subs})."
                )

            self._subscriptions = projected
            connected_now = self.is_connected
            if connected_now:
                if new_specs:
                    self._send_control_payloads(
                        self._adapter.build_subscribe_payloads(new_specs, is_mode_change=False)
                    )
                if mode_change_specs:
                    self._send_control_payloads(
                        self._adapter.build_subscribe_payloads(
                            mode_change_specs, is_mode_change=True
                        )
                    )

        if connected_now and (new_specs or mode_change_specs):
            self._emit_status(
                StreamEventKind.SUBSCRIBED,
                f"Subscribed to {len(new_specs) + len(mode_change_specs)} stream item(s).",
                instrument_keys=[s.instrument_key for s in (*new_specs, *mode_change_specs)],
            )
        return (*new_specs, *mode_change_specs)

    def unsubscribe(
        self,
        instruments: Sequence[str] | str,
        *,
        mode: StreamSubscriptionMode | None = None,
    ) -> tuple[StreamSubscriptionSpec, ...]:
        """Unsubscribe matching registered instruments without failing on absent ones."""
        raw_items = (instruments,) if isinstance(instruments, str) else tuple(instruments)
        if not raw_items:
            raise DomainValidationError("At least one instrument must be specified to unsubscribe.")
        target_keys: set[str] = set()
        for item in raw_items:
            cleaned = validate_non_blank_text(item, "instrument")
            if "|" in cleaned:
                target_keys.add(cleaned)
            else:
                try:
                    rec = self._registry.get_by_trading_symbol(cleaned)
                    target_keys.add(rec.instrument_key)
                except SymbolNotFoundError:
                    target_keys.add(cleaned)

        removed: list[StreamSubscriptionSpec] = []
        with self._sub_lock:
            to_delete = [
                key
                for key in self._subscriptions
                if key[0] in target_keys and (mode is None or key[1] == mode)
            ]
            for key in to_delete:
                removed.append(self._subscriptions.pop(key))
            connected_now = self.is_connected
            if removed and connected_now:
                self._send_control_payloads(self._adapter.build_unsubscribe_payloads(removed))

        if removed and connected_now:
            self._emit_status(
                StreamEventKind.UNSUBSCRIBED,
                f"Unsubscribed from {len(removed)} stream item(s).",
                instrument_keys=[s.instrument_key for s in removed],
            )
        return tuple(removed)

    def poll_tick(self, *, timeout: float | None = 0.0) -> StreamTickEvent | None:
        """Pop the next normalized tick from the bounded queue, or return None on timeout."""
        return self._tick_buffer.pop(timeout=timeout)

    def drain_ticks(self, *, max_items: int | None = None) -> tuple[StreamTickEvent, ...]:
        """Drain up to `max_items` queued ticks cleanly."""
        return self._tick_buffer.drain(max_items=max_items)

    def drain_status(self) -> tuple[StreamStatusEvent, ...]:
        """Drain all queued observable status/drop/error notifications."""
        with self._status_lock:
            out = tuple(self._status_queue)
            self._status_queue.clear()
            return out

    def stop(self, *, join_timeout: float = 5.0) -> None:
        """Stop background streaming worker cleanly without leaking threads."""
        with self._lifecycle_lock:
            if self._state in (StreamConnectionState.CLOSED, StreamConnectionState.CLOSING):
                worker = self._worker_thread
            else:
                self._state = StreamConnectionState.CLOSING
                self._stop_event.set()
                self._connected_event.clear()
                worker = self._worker_thread
        self._transport.disconnect(code=1000, reason="streamer_stopped")
        self._tick_buffer.close()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=join_timeout)
        with self._lifecycle_lock:
            self._worker_thread = None
            if self._state == StreamConnectionState.CLOSING:
                self._state = StreamConnectionState.DISCONNECTED
        self._emit_status(
            StreamEventKind.DISCONNECTED,
            f"Stopped WebSocket stream for '{self._provider_id}'.",
        )

    def close(self, *, join_timeout: float = 5.0) -> None:
        """Permanently stop worker thread and close WebSocket transport idempotently."""
        with self._lifecycle_lock:
            if self._state == StreamConnectionState.CLOSED:
                return
            self._state = StreamConnectionState.CLOSING
            self._stop_event.set()
            self._connected_event.clear()
            worker = self._worker_thread
        self._transport.close()
        self._tick_buffer.close()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=join_timeout)
        with self._lifecycle_lock:
            self._worker_thread = None
            self._state = StreamConnectionState.CLOSED
        self._emit_status(
            StreamEventKind.DISCONNECTED,
            f"Closed WebSocket stream for '{self._provider_id}'.",
            state=StreamConnectionState.CLOSED,
        )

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
            f"WebSocketMarketDataStreamer(provider_id={self._provider_id!r}, "
            f"state={self.state.value!r}, subscriptions={len(self.active_subscriptions)})"
        )

    def __str__(self) -> str:
        return self.__repr__()
