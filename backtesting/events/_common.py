"""Shared bounds, UTC/Decimal guards, payload freezing & canonical digests for Phase 10.4."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, Overflow, localcontext
from enum import Enum
from types import MappingProxyType
from typing import Any

from backtesting.events.exceptions import (
    BacktestResourceLimitError,
    BacktestValidationError,
)
from core.validators import validate_non_blank_text, validate_utc_timestamp

__all__ = [
    "MAX_CAUSAL_QUERY_LIMIT",
    "MAX_EVENT_BATCH_SIZE",
    "MAX_EVENT_ID_LENGTH",
    "MAX_EVENT_PAYLOAD_BYTES",
    "MAX_EVENT_QUEUE_SIZE",
    "MAX_LOOKBACK_WINDOW_SECONDS",
    "MAX_REPLAY_EVENTS",
    "MAX_SEQUENCE_ID",
    "canonical_event_dumps",
    "compute_event_sha256",
    "freeze_payload_value",
    "isolated_backtest_decimal_context",
    "validate_backtest_id",
    "validate_backtest_int",
    "validate_backtest_optional_id",
    "validate_backtest_utc",
]

MAX_EVENT_ID_LENGTH: int = 128
MAX_EVENT_QUEUE_SIZE: int = 100_000
MAX_EVENT_BATCH_SIZE: int = 25_000
MAX_EVENT_PAYLOAD_BYTES: int = 65_536
MAX_REPLAY_EVENTS: int = 250_000
MAX_CAUSAL_QUERY_LIMIT: int = 25_000
MAX_LOOKBACK_WINDOW_SECONDS: int = 10 * 366 * 86_400
MAX_SEQUENCE_ID: int = 1_000_000_000_000
_MAX_PAYLOAD_DEPTH: int = 12
_MIN_BACKTEST_UTC: datetime = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_BACKTEST_UTC: datetime = datetime(2100, 1, 1, tzinfo=UTC)


@contextmanager
def isolated_backtest_decimal_context() -> Iterator[None]:
    """Run backtest Decimal normalization isolated from caller decimal context traps."""
    with localcontext() as ctx:
        ctx.prec = 1_020
        ctx.rounding = ROUND_HALF_EVEN
        ctx.Emin = -999_999
        ctx.Emax = 999_999
        ctx.traps[InvalidOperation] = True
        ctx.traps[Overflow] = True
        yield


def validate_backtest_id(
    value: object, field_name: str, *, max_length: int = MAX_EVENT_ID_LENGTH
) -> str:
    """Validate bounded printable ASCII/identifier string without control characters."""
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise BacktestValidationError(str(exc)) from exc
    if len(cleaned) > max_length:
        raise BacktestResourceLimitError(
            f"{field_name} length ({len(cleaned)}) exceeds maximum ({max_length})."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise BacktestValidationError(f"{field_name} cannot contain control characters.")
    return cleaned


def validate_backtest_optional_id(
    value: object, field_name: str, *, max_length: int = MAX_EVENT_ID_LENGTH
) -> str | None:
    """Validate optional bounded identifier."""
    if value is None:
        return None
    return validate_backtest_id(value, field_name, max_length=max_length)


def validate_backtest_utc(value: object, field_name: str) -> datetime:
    """Validate timezone-aware UTC timestamp within bounded historical window [1970, 2100]."""
    try:
        ts = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise BacktestValidationError(str(exc)) from exc
    if ts < _MIN_BACKTEST_UTC or ts > _MAX_BACKTEST_UTC:
        raise BacktestValidationError(f"{field_name} outside supported bounds [1970, 2100].")
    return ts


def validate_backtest_int(
    value: object, field_name: str, *, minimum: int = 0, maximum: int = MAX_SEQUENCE_ID
) -> int:
    """Validate strict non-bool integer within `[minimum, maximum]`."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise BacktestValidationError(
            f"{field_name} must be an integer, not {type(value).__name__}."
        )
    if value < minimum:
        raise BacktestValidationError(f"{field_name} ({value}) cannot be less than {minimum}.")
    if value > maximum:
        raise BacktestResourceLimitError(f"{field_name} ({value}) exceeds maximum ({maximum}).")
    return value


def _to_canonical_json_obj(value: object, *, _depth: int = 0) -> object:
    if _depth > _MAX_PAYLOAD_DEPTH:
        raise BacktestResourceLimitError("Event payload exceeds maximum nesting depth.")
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        raise BacktestValidationError(
            "Binary float values are disallowed in pure-Decimal event payloads."
        )
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise BacktestValidationError("Non-finite Decimal disallowed in event payload.")
        with isolated_backtest_decimal_context():
            norm = value.normalize()
            return "0" if norm == Decimal("0") else str(norm)
    if isinstance(value, datetime):
        return validate_backtest_utc(value, "payload.datetime").isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        pairs = sorted(
            (
                validate_backtest_id(str(k), "payload_key", max_length=256),
                _to_canonical_json_obj(v, _depth=_depth + 1),
            )
            for k, v in value.items()
        )
        return dict(pairs)
    if isinstance(value, (list, tuple)):
        return [_to_canonical_json_obj(item, _depth=_depth + 1) for item in value]
    raise BacktestValidationError(
        f"Unsupported type '{type(value).__name__}' in deterministic event payload."
    )


def freeze_payload_value(value: object, *, _depth: int = 0) -> Any:
    """Validate and recursively deep-freeze event payload dictionaries and sequences."""
    if _depth > _MAX_PAYLOAD_DEPTH:
        raise BacktestResourceLimitError("Event payload exceeds maximum nesting depth.")
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        raise BacktestValidationError(
            "Binary float values are disallowed in pure-Decimal event payloads."
        )
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise BacktestValidationError("Non-finite Decimal disallowed in event payload.")
        return value
    if isinstance(value, datetime):
        return validate_backtest_utc(value, "payload.datetime")
    if isinstance(value, date):
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in sorted(value.items(), key=lambda pair: str(pair[0])):
            if not isinstance(k, str):
                raise BacktestValidationError("Event payload keys must be strings.")
            clean_k = validate_backtest_id(k, "payload_key", max_length=256)
            frozen[clean_k] = freeze_payload_value(v, _depth=_depth + 1)
        return MappingProxyType(frozen)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, memoryview)):
        return tuple(freeze_payload_value(item, _depth=_depth + 1) for item in value)
    raise BacktestValidationError(
        f"Unsupported payload value type '{type(value).__name__}' in SimulationEvent."
    )


def canonical_event_dumps(value: object) -> str:
    """Serialize validated event data into deterministic ASCII sorted JSON."""
    canonical = _to_canonical_json_obj(value)
    return json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def compute_event_sha256(value: object) -> str:
    """Compute canonical SHA-256 hex digest of normalized event structure."""
    encoded = canonical_event_dumps(value).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
