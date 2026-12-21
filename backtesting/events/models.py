"""Immutable validated event, batch-result, configuration, and trace models."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from backtesting.events._common import (
    MAX_EVENT_PAYLOAD_BYTES,
    MAX_REPLAY_EVENTS,
    MAX_SEQUENCE_ID,
    canonical_event_dumps,
    compute_event_sha256,
    freeze_payload_value,
    validate_backtest_id,
    validate_backtest_int,
    validate_backtest_optional_id,
    validate_backtest_utc,
)
from backtesting.events.enums import (
    DEFAULT_EVENT_PRIORITY_RANKS,
    BacktestEventKind,
    DuplicateEventPolicy,
    EventDispatchStatus,
    PastEventPolicy,
)
from backtesting.events.exceptions import (
    BacktestResourceLimitError,
    BacktestValidationError,
    CausalLeakageError,
)

__all__ = [
    "QueueBatchResult",
    "ReplayConfig",
    "ReplayTrace",
    "ReplayTraceEntry",
    "SimulationEvent",
]

_MIN_PRIORITY_RANK: int = 0
_MAX_PRIORITY_RANK: int = 10_000


def _empty_payload() -> Mapping[str, Any]:
    return MappingProxyType({})


def _validate_event_kind(value: object) -> BacktestEventKind:
    if isinstance(value, BacktestEventKind):
        return value
    if isinstance(value, str):
        cleaned = validate_backtest_id(value, "event_kind").upper()
        try:
            return BacktestEventKind(cleaned)
        except ValueError as exc:
            raise BacktestValidationError(f"Unsupported BacktestEventKind: '{value}'.") from exc
    raise BacktestValidationError("event_kind must be BacktestEventKind.")


def _validate_dup_policy(value: object) -> DuplicateEventPolicy:
    if isinstance(value, DuplicateEventPolicy):
        return value
    if isinstance(value, str):
        cleaned = validate_backtest_id(value, "duplicate_policy").upper()
        try:
            return DuplicateEventPolicy(cleaned)
        except ValueError as exc:
            raise BacktestValidationError(f"Unsupported DuplicateEventPolicy: '{value}'.") from exc
    raise BacktestValidationError("duplicate_policy must be DuplicateEventPolicy.")


def _validate_past_policy(value: object) -> PastEventPolicy:
    if isinstance(value, PastEventPolicy):
        return value
    if isinstance(value, str):
        cleaned = validate_backtest_id(value, "past_event_policy").upper()
        try:
            return PastEventPolicy(cleaned)
        except ValueError as exc:
            raise BacktestValidationError(f"Unsupported PastEventPolicy: '{value}'.") from exc
    raise BacktestValidationError("past_event_policy must be PastEventPolicy.")


def _validate_dispatch_status(value: object) -> EventDispatchStatus:
    if isinstance(value, EventDispatchStatus):
        return value
    if isinstance(value, str):
        cleaned = validate_backtest_id(value, "status").upper()
        try:
            return EventDispatchStatus(cleaned)
        except ValueError as exc:
            raise BacktestValidationError(f"Unsupported EventDispatchStatus: '{value}'.") from exc
    raise BacktestValidationError("status must be EventDispatchStatus.")


def _unfreeze_for_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(k): _unfreeze_for_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_unfreeze_for_json(v) for v in value]
    return value


class SimulationEvent(BaseModel):
    """Immutable simulation event ordered by `(timestamp_utc, priority_rank, sequence_id)`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    event_kind: BacktestEventKind
    event_timestamp_utc: datetime
    sequence_id: int
    priority_rank: int | None = None
    source_id: str = "system"
    underlying_id: str | None = None
    canonical_instrument_id: str | None = None
    available_at_utc: datetime | None = None
    payload: Mapping[str, Any] = Field(default_factory=_empty_payload)

    @field_validator("event_id", "source_id", mode="before")
    @classmethod
    def _val_req_ids(cls, value: object, info: Any) -> str:
        return validate_backtest_id(value, str(info.field_name))

    @field_validator("underlying_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _val_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_backtest_optional_id(value, str(info.field_name))

    @field_validator("event_kind", mode="before")
    @classmethod
    def _val_kind(cls, value: object) -> BacktestEventKind:
        return _validate_event_kind(value)

    @field_validator("event_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None and str(info.field_name) == "available_at_utc":
            return None
        return validate_backtest_utc(value, str(info.field_name))

    @field_validator("sequence_id", mode="before")
    @classmethod
    def _val_seq(cls, value: object) -> int:
        return validate_backtest_int(value, "sequence_id", minimum=0, maximum=MAX_SEQUENCE_ID)

    @field_validator("priority_rank", mode="before")
    @classmethod
    def _val_rank(cls, value: object) -> int | None:
        if value is None:
            return None
        return validate_backtest_int(
            value, "priority_rank", minimum=_MIN_PRIORITY_RANK, maximum=_MAX_PRIORITY_RANK
        )

    @field_validator("payload", mode="before")
    @classmethod
    def _val_payload(cls, value: object) -> Mapping[str, Any]:
        if value is None:
            return _empty_payload()
        if not isinstance(value, Mapping):
            raise BacktestValidationError("payload must be a mapping.")
        frozen = freeze_payload_value(value)
        if not isinstance(frozen, Mapping):
            raise BacktestValidationError("payload must resolve to a mapping.")
        encoded_bytes = len(canonical_event_dumps(frozen).encode("utf-8"))
        if encoded_bytes > MAX_EVENT_PAYLOAD_BYTES:
            raise BacktestResourceLimitError(
                f"Event payload size ({encoded_bytes} bytes) exceeds MAX_EVENT_PAYLOAD_BYTES "
                f"({MAX_EVENT_PAYLOAD_BYTES})."
            )
        return frozen

    @field_validator("payload", mode="after")
    @classmethod
    def _freeze_payload_after(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        frozen = freeze_payload_value(value)
        assert isinstance(frozen, Mapping)
        return frozen

    @field_serializer("payload")
    def _serialize_payload(self, value: Mapping[str, Any]) -> dict[str, Any]:
        raw = _unfreeze_for_json(value)
        assert isinstance(raw, dict)
        return raw

    @model_validator(mode="after")
    def _finalize_event_invariants(self) -> SimulationEvent:
        if self.priority_rank is None:
            object.__setattr__(self, "priority_rank", DEFAULT_EVENT_PRIORITY_RANKS[self.event_kind])
        if self.available_at_utc is not None and self.available_at_utc > self.event_timestamp_utc:
            raise CausalLeakageError(
                f"Event '{self.event_id}' available_at_utc ({self.available_at_utc.isoformat()}) "
                f"exceeds event_timestamp_utc ({self.event_timestamp_utc.isoformat()})."
            )
        return self

    @property
    def resolved_priority_rank(self) -> int:
        """Return concrete priority rank integer (defaulted or explicit)."""
        if self.priority_rank is not None:
            return self.priority_rank
        return DEFAULT_EVENT_PRIORITY_RANKS[self.event_kind]

    @property
    def ordering_key(self) -> tuple[datetime, int, int]:
        """Return deterministic key `(timestamp_utc, priority_rank, sequence_id)`."""
        return (self.event_timestamp_utc, self.resolved_priority_rank, self.sequence_id)

    def canonical_sha256(self) -> str:
        """Compute canonical SHA-256 digest of all normalized immutable event fields."""
        return compute_event_sha256(
            {
                "event_id": self.event_id,
                "event_kind": self.event_kind.value,
                "event_timestamp_utc": self.event_timestamp_utc,
                "priority_rank": self.resolved_priority_rank,
                "sequence_id": self.sequence_id,
                "source_id": self.source_id,
                "underlying_id": self.underlying_id,
                "canonical_instrument_id": self.canonical_instrument_id,
                "available_at_utc": self.available_at_utc,
                "payload": self.payload,
            }
        )


class QueueBatchResult(BaseModel):
    """Explicit outcome summary of an atomic `DeterministicEventQueue.push_batch()` call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    submitted_count: int
    enqueued_count: int
    skipped_duplicate_ids: tuple[str, ...] = ()
    classified_stale_past_ids: tuple[str, ...] = ()


class ReplayTraceEntry(BaseModel):
    """Immutable deterministic trace item emitted for each processed replay event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int
    event_id: str
    event_kind: BacktestEventKind
    event_timestamp_utc: datetime
    priority_rank: int
    sequence_id: int
    clock_before_utc: datetime
    clock_after_utc: datetime
    status: EventDispatchStatus
    event_sha256: str


class ReplayTrace(BaseModel):
    """Complete deterministic offline replay execution audit trace with canonical SHA-256."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    start_utc: datetime
    end_utc: datetime
    dispatched_count: int
    skipped_duplicate_count: int
    classified_stale_past_count: int
    skipped_beyond_end_count: int
    entries: tuple[ReplayTraceEntry, ...]
    trace_sha256: str


class ReplayConfig(BaseModel):
    """Validated configuration governing a deterministic offline replay run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    start_utc: datetime
    end_utc: datetime
    max_events: int = MAX_REPLAY_EVENTS
    duplicate_policy: DuplicateEventPolicy = DuplicateEventPolicy.REJECT
    past_event_policy: PastEventPolicy = PastEventPolicy.REJECT

    @field_validator("run_id", mode="before")
    @classmethod
    def _val_run_id(cls, value: object) -> str:
        return validate_backtest_id(value, "run_id")

    @field_validator("start_utc", "end_utc", mode="before")
    @classmethod
    def _val_window(cls, value: object, info: Any) -> datetime:
        return validate_backtest_utc(value, str(info.field_name))

    @field_validator("max_events", mode="before")
    @classmethod
    def _val_max_events(cls, value: object) -> int:
        return validate_backtest_int(value, "max_events", minimum=1, maximum=MAX_REPLAY_EVENTS)

    @field_validator("duplicate_policy", mode="before")
    @classmethod
    def _val_dup(cls, value: object) -> DuplicateEventPolicy:
        return _validate_dup_policy(value)

    @field_validator("past_event_policy", mode="before")
    @classmethod
    def _val_past(cls, value: object) -> PastEventPolicy:
        return _validate_past_policy(value)

    @model_validator(mode="after")
    def _val_window_order(self) -> ReplayConfig:
        if self.end_utc < self.start_utc:
            raise BacktestValidationError(
                f"ReplayConfig.end_utc ({self.end_utc.isoformat()}) cannot precede "
                f"start_utc ({self.start_utc.isoformat()})."
            )
        return self
