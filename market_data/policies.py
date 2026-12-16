"""Immutable execution, rate-limit, timeout, and staleness policies for market data."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import DataQualityStatus
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuoteConsistencyError,
    SymbolNotFoundError,
)
from core.models.market import MarketQuote
from core.validators import (
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)

T = TypeVar("T")

_NON_RETRYABLE_MARKET_DATA_ERRORS: tuple[type[MarketDataError], ...] = (
    ProviderAuthenticationError,
    SymbolNotFoundError,
    ProviderDataNormalizationError,
)

_DEFAULT_RETRYABLE_ERRORS: tuple[type[MarketDataError], ...] = (
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

_MICROSECONDS_PER_SECOND = Decimal("1000000")


def _validate_strict_int(value: object, field_name: str, *, minimum: int = 1) -> int:
    """Validate an integer field while rejecting booleans and non-integers."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainValidationError(f"{field_name} must be an integer, not {type(value).__name__}.")
    if value < minimum:
        raise DomainValidationError(f"{field_name} must be >= {minimum}; received {value}.")
    return value


def _validate_strict_bool(value: object, field_name: str) -> bool:
    """Validate a strict boolean field without int coercion."""
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


class RetryPolicy(BaseModel):
    """Immutable bounded retry policy for transient market-data provider failures."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = 3
    initial_backoff_seconds: Decimal = Decimal("0.5")
    max_backoff_seconds: Decimal = Decimal("10")
    backoff_multiplier: Decimal = Decimal("2")
    respect_retry_after: bool = True
    retryable_exceptions: tuple[type[MarketDataError], ...] = _DEFAULT_RETRYABLE_ERRORS

    @field_validator("max_attempts", mode="before")
    @classmethod
    def _validate_attempts(cls, value: object) -> int:
        return _validate_strict_int(value, "max_attempts", minimum=1)

    @field_validator("initial_backoff_seconds", "max_backoff_seconds", mode="before")
    @classmethod
    def _validate_backoff(cls, value: object, info: Any) -> Decimal:
        return validate_non_negative_decimal(value, str(info.field_name))

    @field_validator("backoff_multiplier", mode="before")
    @classmethod
    def _validate_multiplier(cls, value: object) -> Decimal:
        dec = validate_positive_decimal(value, "backoff_multiplier")
        if dec < Decimal("1"):
            raise DomainValidationError(f"backoff_multiplier must be >= 1; received {dec}.")
        return dec

    @field_validator("respect_retry_after", mode="before")
    @classmethod
    def _validate_respect_retry_after(cls, value: object) -> bool:
        return _validate_strict_bool(value, "respect_retry_after")

    @field_validator("retryable_exceptions", mode="before")
    @classmethod
    def _validate_retryable_exceptions(
        cls,
        value: object,
    ) -> tuple[type[MarketDataError], ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise DomainValidationError(
                "retryable_exceptions must be a sequence of exception types."
            )
        items = tuple(value)
        for idx, exc_type in enumerate(items):
            if not isinstance(exc_type, type) or not issubclass(exc_type, MarketDataError):
                raise DomainValidationError(
                    f"retryable_exceptions[{idx}] must be a MarketDataError subclass."
                )
            if issubclass(exc_type, _NON_RETRYABLE_MARKET_DATA_ERRORS):
                raise DomainValidationError(
                    f"Non-retryable exception {exc_type.__name__} cannot be marked retryable."
                )
        return items

    @model_validator(mode="after")
    def _validate_bounds(self) -> RetryPolicy:
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise DomainValidationError("max_backoff_seconds must be >= initial_backoff_seconds.")
        return self

    def is_retryable(self, exc: BaseException) -> bool:
        """Return True iff `exc` is an explicitly permitted transient MarketDataError."""
        if isinstance(exc, _NON_RETRYABLE_MARKET_DATA_ERRORS):
            return False
        return isinstance(exc, self.retryable_exceptions)

    def compute_delay_seconds(
        self,
        attempt: int,
        exc: BaseException | None = None,
    ) -> Decimal:
        """Compute bounded exponential backoff delay (in seconds) after failed `attempt`."""
        attempt_idx = _validate_strict_int(attempt, "attempt", minimum=1)
        delay = min(
            self.initial_backoff_seconds * (self.backoff_multiplier ** (attempt_idx - 1)),
            self.max_backoff_seconds,
        )
        if (
            self.respect_retry_after
            and isinstance(exc, ProviderRateLimitError)
            and exc.retry_after_seconds is not None
            and exc.retry_after_seconds >= Decimal("0")
        ):
            delay = min(max(delay, exc.retry_after_seconds), self.max_backoff_seconds)
        return delay

    def execute(
        self,
        operation: Callable[[], T],
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> T:
        """Execute `operation` with bounded retries on classified transient failures."""
        for attempt in range(1, self.max_attempts + 1):
            try:
                return operation()
            except Exception as exc:
                if attempt >= self.max_attempts or not self.is_retryable(exc):
                    raise
                delay = self.compute_delay_seconds(attempt, exc)
                if delay > Decimal("0"):
                    sleep_fn(float(delay))
        raise AssertionError("Unreachable retry loop termination.")  # pragma: no cover


class TimeoutPolicy(BaseModel):
    """Immutable connection, read, and optional total timeout configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    connect_timeout_seconds: Decimal = Decimal("5")
    read_timeout_seconds: Decimal = Decimal("15")
    total_timeout_seconds: Decimal | None = None

    @field_validator("connect_timeout_seconds", "read_timeout_seconds", mode="before")
    @classmethod
    def _validate_positive_timeout(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("total_timeout_seconds", mode="before")
    @classmethod
    def _validate_total_timeout(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_positive_decimal(value, "total_timeout_seconds")

    @model_validator(mode="after")
    def _validate_timeout_bounds(self) -> TimeoutPolicy:
        if self.total_timeout_seconds is not None:
            if self.total_timeout_seconds < self.connect_timeout_seconds:
                raise DomainValidationError(
                    "total_timeout_seconds must be >= connect_timeout_seconds."
                )
            if self.total_timeout_seconds < self.read_timeout_seconds:
                raise DomainValidationError(
                    "total_timeout_seconds must be >= read_timeout_seconds."
                )
        return self


class RateLimitPolicy(BaseModel):
    """Immutable sliding-window rate-limit configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_requests: int
    window_seconds: Decimal

    @field_validator("max_requests", mode="before")
    @classmethod
    def _validate_max_requests(cls, value: object) -> int:
        return _validate_strict_int(value, "max_requests", minimum=1)

    @field_validator("window_seconds", mode="before")
    @classmethod
    def _validate_window_seconds(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "window_seconds")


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


class SlidingWindowRateLimiter:
    """Thread-safe monotonic-clock sliding-window rate limiter without busy waiting."""

    def __init__(
        self,
        policy: RateLimitPolicy,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(policy, RateLimitPolicy):
            raise DomainValidationError("policy must be a RateLimitPolicy instance.")
        if not callable(clock_fn):
            raise DomainValidationError("clock_fn must be callable.")
        if not callable(sleep_fn):
            raise DomainValidationError("sleep_fn must be callable.")
        self._policy = policy
        self._window = _positive_decimal_to_finite_float(policy.window_seconds, "window_seconds")
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    @property
    def policy(self) -> RateLimitPolicy:
        """Return the immutable RateLimitPolicy governing this limiter."""
        return self._policy

    def _prune(self, now: float) -> None:
        cutoff = now - self._window
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def try_acquire(self) -> bool:
        """Attempt non-blocking slot acquisition; returns True if permitted immediately."""
        with self._lock:
            now = _read_finite_clock(self._clock_fn)
            self._prune(now)
            if len(self._timestamps) < self._policy.max_requests:
                self._timestamps.append(now)
                return True
            return False

    def acquire(self) -> float:
        """Block until a request slot is available, returning total slept seconds."""
        total_slept = 0.0
        while True:
            wait = 0.0
            with self._lock:
                now = _read_finite_clock(self._clock_fn)
                self._prune(now)
                if len(self._timestamps) < self._policy.max_requests:
                    self._timestamps.append(now)
                    return total_slept
                wait = (self._timestamps[0] + self._window) - now
                if not math.isfinite(wait):
                    raise DomainValidationError("Computed rate-limit wait duration is not finite.")
            if wait > 0.0:
                self._sleep_fn(wait)
                total_slept += wait


class StalenessPolicy(BaseModel):
    """Immutable policy governing quote age, future timestamps, and quote quality."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_quote_age_seconds: Decimal
    allow_stale_quotes: bool = False
    allow_indicative_quotes: bool = False
    reject_future_quotes: bool = True

    @field_validator("max_quote_age_seconds", mode="before")
    @classmethod
    def _validate_max_age(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "max_quote_age_seconds")

    @field_validator(
        "allow_stale_quotes",
        "allow_indicative_quotes",
        "reject_future_quotes",
        mode="before",
    )
    @classmethod
    def _validate_bools(cls, value: object, info: Any) -> bool:
        return _validate_strict_bool(value, str(info.field_name))

    def evaluate_age_seconds(
        self,
        quote_timestamp: datetime,
        reference_timestamp: datetime,
    ) -> Decimal:
        """Return exact Decimal quote age in seconds (`reference_timestamp - quote_timestamp`)."""
        q_ts = validate_utc_timestamp(quote_timestamp, "quote_timestamp")
        ref_ts = validate_utc_timestamp(reference_timestamp, "reference_timestamp")
        delta = ref_ts - q_ts
        microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
        if microseconds < 0 and self.reject_future_quotes:
            raise QuoteConsistencyError(
                f"quote_timestamp ({q_ts.isoformat()}) is in the future relative to "
                f"reference_timestamp ({ref_ts.isoformat()})."
            )
        return Decimal(microseconds) / _MICROSECONDS_PER_SECOND

    def validate_quote(
        self,
        quote: MarketQuote,
        *,
        reference_timestamp: datetime,
    ) -> None:
        """Validate `quote` quality and age against `reference_timestamp`, raising on failure."""
        if not isinstance(quote, MarketQuote):
            raise DomainValidationError("quote must be a MarketQuote instance.")
        if quote.quality_status in (DataQualityStatus.SUSPECT, DataQualityStatus.PARTIAL):
            raise QuoteConsistencyError(
                f"MarketQuote quality_status '{quote.quality_status.value}' is disallowed."
            )
        if quote.quality_status == DataQualityStatus.STALE and not self.allow_stale_quotes:
            raise QuoteConsistencyError(
                "STALE MarketQuote is disallowed when allow_stale_quotes=False."
            )
        if (
            quote.quality_status == DataQualityStatus.INDICATIVE
            and not self.allow_indicative_quotes
        ):
            raise QuoteConsistencyError(
                "INDICATIVE MarketQuote is disallowed when allow_indicative_quotes=False."
            )
        age_seconds = self.evaluate_age_seconds(quote.quote_timestamp, reference_timestamp)
        if age_seconds > self.max_quote_age_seconds:
            raise QuoteConsistencyError(
                f"MarketQuote age ({age_seconds}s) exceeds max_quote_age_seconds "
                f"({self.max_quote_age_seconds}s)."
            )

    def is_acceptable(
        self,
        quote: MarketQuote,
        *,
        reference_timestamp: datetime,
    ) -> bool:
        """Return True iff `quote` satisfies quality, non-future, and max-age rules."""
        try:
            self.validate_quote(quote, reference_timestamp=reference_timestamp)
        except QuoteConsistencyError:
            return False
        return True
