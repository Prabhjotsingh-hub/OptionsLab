"""Thread-safe bounded in-memory TTL/LRU cache for normalized market data."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from decimal import Decimal

from core.exceptions import DomainValidationError
from core.validators import validate_non_blank_text, validate_positive_decimal

_MISSING = object()


def _positive_decimal_to_finite_float(value: Decimal, field_name: str) -> float:
    """Convert a positive Decimal to a strictly positive finite float without underflow/overflow."""
    try:
        converted = float(value)
    except (OverflowError, ValueError) as exc:
        raise DomainValidationError(
            f"{field_name} ({value}) cannot be represented as a finite float."
        ) from exc
    if not math.isfinite(converted) or converted <= 0.0:
        raise DomainValidationError(
            f"{field_name} ({value}) must convert to a finite positive float; got {converted}."
        )
    return converted


def _read_finite_clock(clock_fn: Callable[[], float]) -> float:
    """Read and validate a finite numeric monotonic clock value."""
    raw = clock_fn()
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise DomainValidationError(
            f"clock_fn must return a finite float or int, not {type(raw).__name__}."
        )
    try:
        reading = float(raw)
    except (OverflowError, ValueError) as exc:
        raise DomainValidationError(
            "clock_fn returned a numeric timestamp that overflows finite float."
        ) from exc
    if not math.isfinite(reading):
        raise DomainValidationError(f"clock_fn returned non-finite timestamp: {raw!r}.")
    return reading


class InMemoryMarketDataCache[T]:
    """Thread-safe, bounded-capacity in-memory cache with exact TTL expiration and LRU eviction."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise DomainValidationError(
                f"max_entries must be an integer, not {type(max_entries).__name__}."
            )
        if max_entries < 1:
            raise DomainValidationError(f"max_entries must be >= 1; received {max_entries}.")
        if not callable(clock_fn):
            raise DomainValidationError("clock_fn must be callable.")
        self._max_entries = max_entries
        self._clock_fn = clock_fn
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, tuple[T, float]] = OrderedDict()

    @property
    def max_entries(self) -> int:
        """Return maximum number of entries retained before LRU eviction."""
        return self._max_entries

    def _purge_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, (_, exp) in self._entries.items() if now >= exp]
        for k in expired_keys:
            del self._entries[k]

    def get(self, key: str) -> T | None:
        """Return cached value if present and strictly before TTL expiration, else None."""
        cleaned_key = validate_non_blank_text(key, "key")
        with self._lock:
            item = self._entries.get(cleaned_key)
            if item is None:
                return None
            value, expires_at = item
            now = _read_finite_clock(self._clock_fn)
            if now >= expires_at:
                del self._entries[cleaned_key]
                return None
            self._entries.move_to_end(cleaned_key)
            return value

    def set(self, key: str, value: T, *, ttl_seconds: Decimal | int) -> None:
        """Store `value` under `key` with positive `ttl_seconds`, evicting LRU if full."""
        cleaned_key = validate_non_blank_text(key, "key")
        ttl_dec = validate_positive_decimal(ttl_seconds, "ttl_seconds")
        ttl_float = _positive_decimal_to_finite_float(ttl_dec, "ttl_seconds")
        with self._lock:
            now = _read_finite_clock(self._clock_fn)
            expires_at = now + ttl_float
            if not math.isfinite(expires_at):
                raise DomainValidationError(
                    f"Computed cache expiration timestamp is not finite (now={now}, ttl={ttl_dec})."
                )
            if cleaned_key in self._entries:
                self._entries[cleaned_key] = (value, expires_at)
                self._entries.move_to_end(cleaned_key)
                return
            self._purge_expired_locked(now)
            if len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
            self._entries[cleaned_key] = (value, expires_at)

    def invalidate(self, key: str) -> bool:
        """Remove `key` from cache if present; returns True iff an entry was removed."""
        cleaned_key = validate_non_blank_text(key, "key")
        with self._lock:
            return self._entries.pop(cleaned_key, _MISSING) is not _MISSING

    def clear(self) -> None:
        """Remove all entries from cache."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        """Return count of currently unexpired entries in cache."""
        with self._lock:
            self._purge_expired_locked(_read_finite_clock(self._clock_fn))
            return len(self._entries)
