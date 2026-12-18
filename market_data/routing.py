"""Multi-provider routing and read-only transient failover orchestration.

Strictly scoped to read-only market-data retrieval conforming to `MarketDataProvider`,
`ClosableMarketDataProvider`, and `TimeoutAwareMarketDataProvider`. Never combines quote fields
from multiple providers, never rewrites source provenance on fallback objects, never masks
stale cached data as fresh, and never allows retry loops across providers.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from types import TracebackType
from typing import Any, Self, TypeVar

from pydantic import BaseModel, ConfigDict, field_validator

from core.enums import AssetCategory, BarInterval
from core.exceptions import (
    ConfigurationError,
    CurrencyMismatchError,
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
from core.models.asset import UnderlyingAsset
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.validators import validate_non_blank_text, validate_strict_date, validate_utc_timestamp
from market_data.cache import _positive_decimal_to_finite_float, _read_finite_clock
from market_data.instruments import (
    AmbiguousInstrumentError,
    InstrumentRegistryStateError,
    UnsupportedInstrumentError,
)
from market_data.policies import TimeoutPolicy
from market_data.protocols import ClosableMarketDataProvider, MarketDataProvider
from market_data.service import (
    TimeoutAwareMarketDataProvider,
    _DeadlineAwareRLock,
    _get_provider_timeout_lock,
)

T = TypeVar("T")

_DEFAULT_FAILOVER_EXCEPTIONS: tuple[type[MarketDataError], ...] = (
    ProviderUnavailableError,
    ProviderTimeoutError,
    ProviderRateLimitError,
)

# Errors that must never trigger failover (caller bug, unsupported contract/input, corrupt payload).
_NEVER_FAILOVER_EXCEPTIONS: tuple[type[Exception], ...] = (
    DomainValidationError,
    UnsupportedInstrumentError,
    AmbiguousInstrumentError,
    InstrumentRegistryStateError,
    CurrencyMismatchError,
    QuoteConsistencyError,
    ProviderDataNormalizationError,
    ConfigurationError,
)


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _validate_strict_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


class FailoverPolicy(BaseModel):
    """Immutable read-only failover eligibility policy across ordered providers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    failover_exceptions: tuple[type[MarketDataError], ...] = _DEFAULT_FAILOVER_EXCEPTIONS
    skip_unsupported_capability: bool = True
    failover_on_symbol_not_found: bool = False
    failover_on_auth_error: bool = False

    @field_validator("failover_exceptions", mode="before")
    @classmethod
    def _validate_failover_exceptions(cls, value: object) -> tuple[type[MarketDataError], ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise DomainValidationError(
                "failover_exceptions must be a sequence of exception types."
            )
        if not value:
            raise DomainValidationError("failover_exceptions must not be empty.")
        out: list[type[MarketDataError]] = []
        for item in value:
            if not isinstance(item, type) or not issubclass(item, MarketDataError):
                raise DomainValidationError(
                    "Every failover_exceptions item must be a subclass of MarketDataError."
                )
            if issubclass(item, (SymbolNotFoundError, ProviderDataNormalizationError)):
                raise DomainValidationError(
                    f"{item.__name__} must not be included directly in failover_exceptions; "
                    "use dedicated explicit policy flags where allowed."
                )
            out.append(item)
        return tuple(out)

    @field_validator(
        "skip_unsupported_capability",
        "failover_on_symbol_not_found",
        "failover_on_auth_error",
        mode="before",
    )
    @classmethod
    def _validate_flags(cls, value: object, info: Any) -> bool:
        return _validate_strict_bool(value, str(info.field_name))

    def eligible_exception_types(self) -> tuple[type[MarketDataError], ...]:
        """Return effective tuple of MarketDataError classes eligible for read-only failover."""
        extras: list[type[MarketDataError]] = list(self.failover_exceptions)
        if self.failover_on_symbol_not_found and SymbolNotFoundError not in extras:
            extras.append(SymbolNotFoundError)
        if self.failover_on_auth_error and ProviderAuthenticationError not in extras:
            extras.append(ProviderAuthenticationError)
        return tuple(extras)


class FailoverEvent(BaseModel):
    """Secret-safe structured observability record for a routed market-data call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: str
    symbol: str | None = None
    primary_provider_id: str
    selected_provider_id: str
    attempted_providers: tuple[str, ...]
    failed_attempts: tuple[tuple[str, str], ...]
    did_failover: bool
    recorded_at: datetime


def _merge_capabilities(
    provider_id: str,
    providers: Sequence[MarketDataProvider],
) -> ProviderCapabilities:
    categories: list[AssetCategory] = []
    for cat in AssetCategory:
        if any(cat in p.capabilities.supported_asset_categories for p in providers):
            categories.append(cat)

    intervals: list[BarInterval] = []
    for bar_int in BarInterval:
        if any(bar_int in p.capabilities.supported_intervals for p in providers):
            intervals.append(bar_int)

    delayed_candidates = [
        p.capabilities.typical_delay_seconds
        for p in providers
        if p.capabilities.provides_delayed_quotes
        and p.capabilities.typical_delay_seconds is not None
    ]
    provides_delayed = any(p.capabilities.provides_delayed_quotes for p in providers)
    typical_delay = max(delayed_candidates) if (provides_delayed and delayed_candidates) else None

    rpm_values = [
        p.capabilities.max_requests_per_minute
        for p in providers
        if p.capabilities.max_requests_per_minute is not None
    ]
    return ProviderCapabilities(
        provider_id=provider_id,
        display_name=f"Routed Provider ({', '.join(p.provider_id for p in providers)})",
        supported_asset_categories=tuple(categories),
        supports_historical_ohlcv=any(p.capabilities.supports_historical_ohlcv for p in providers),
        supports_underlying_quotes=any(
            p.capabilities.supports_underlying_quotes for p in providers
        ),
        supports_option_chains=any(p.capabilities.supports_option_chains for p in providers),
        supports_real_time=any(p.capabilities.supports_real_time for p in providers),
        provides_delayed_quotes=provides_delayed,
        typical_delay_seconds=typical_delay,
        supported_intervals=tuple(intervals),
        requires_api_key=all(p.capabilities.requires_api_key for p in providers),
        max_requests_per_minute=min(rpm_values) if rpm_values else None,
    )


class FailoverMarketDataProvider:
    """Thread-safe ordered read-only failover router conforming to `MarketDataProvider`."""

    def __init__(
        self,
        providers: Sequence[MarketDataProvider],
        *,
        provider_id: str | None = None,
        policy: FailoverPolicy | None = None,
        default_timeout_policy: TimeoutPolicy | None = None,
        max_history: int = 256,
        on_failover: Callable[[FailoverEvent], None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if isinstance(providers, (str, bytes)) or not isinstance(providers, Sequence):
            raise DomainValidationError(
                "providers must be a sequence of MarketDataProvider objects."
            )
        if not providers:
            raise DomainValidationError(
                "FailoverMarketDataProvider requires at least one provider."
            )

        validated: list[MarketDataProvider] = []
        seen_ids: set[str] = set()
        for idx, prov in enumerate(providers):
            if isinstance(prov, FailoverMarketDataProvider):
                raise DomainValidationError(
                    "Nested FailoverMarketDataProvider instances are disallowed to prevent "
                    "multi-layer routing loops."
                )
            if not isinstance(prov, MarketDataProvider):
                raise DomainValidationError(
                    f"providers[{idx}] does not conform to MarketDataProvider protocol."
                )
            pid = validate_non_blank_text(prov.provider_id, f"providers[{idx}].provider_id")
            if pid in seen_ids:
                raise DomainValidationError(
                    f"Duplicate provider_id '{pid}' in FailoverMarketDataProvider."
                )
            seen_ids.add(pid)
            validated.append(prov)

        self._providers: tuple[MarketDataProvider, ...] = tuple(validated)
        default_id = "+".join(p.provider_id for p in self._providers)
        self._provider_id = (
            validate_non_blank_text(provider_id, "provider_id")
            if provider_id is not None
            else default_id
        )
        if policy is not None and not isinstance(policy, FailoverPolicy):
            raise DomainValidationError("policy must be a FailoverPolicy instance or None.")
        self._policy = policy if policy is not None else FailoverPolicy()
        if default_timeout_policy is not None and not isinstance(
            default_timeout_policy, TimeoutPolicy
        ):
            raise DomainValidationError(
                "default_timeout_policy must be a TimeoutPolicy instance or None."
            )
        self._default_timeout_policy = default_timeout_policy
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise DomainValidationError("max_history must be a positive integer.")
        if on_failover is not None and not callable(on_failover):
            raise DomainValidationError("on_failover must be callable or None.")
        if not callable(clock_fn) or not callable(utc_now_fn):
            raise DomainValidationError("clock_fn and utc_now_fn must be callable.")

        self._on_failover = on_failover
        self._clock_fn = clock_fn
        self._utc_now_fn = utc_now_fn
        self._capabilities = _merge_capabilities(self._provider_id, self._providers)

        self._thread_local = threading.local()
        self._history_lock = threading.Lock()
        self._history: deque[FailoverEvent] = deque(maxlen=max_history)
        self._lifecycle_lock = threading.Lock()
        self._closed = False

    @property
    def provider_id(self) -> str:
        """Return unique composite identifier for this routed provider."""
        return self._provider_id

    @property
    def providers(self) -> tuple[MarketDataProvider, ...]:
        """Return ordered providers in failover priority order."""
        return self._providers

    @property
    def policy(self) -> FailoverPolicy:
        """Return active FailoverPolicy."""
        return self._policy

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return union capability declaration across configured providers."""
        return self._capabilities

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been initiated on the router."""
        with self._lifecycle_lock:
            return self._closed

    @property
    def last_failover_event(self) -> FailoverEvent | None:
        """Return the most recent routing/failover event, if any."""
        with self._history_lock:
            return self._history[-1] if self._history else None

    def failover_events(self) -> tuple[FailoverEvent, ...]:
        """Return immutable snapshot of recorded failover/routing events."""
        with self._history_lock:
            return tuple(self._history)

    def clear_failover_history(self) -> None:
        """Clear recorded routing event history."""
        with self._history_lock:
            self._history.clear()

    def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
        """Store per-thread TimeoutPolicy budget spanning routing + failover attempts."""
        if not isinstance(policy, TimeoutPolicy):
            raise DomainValidationError("policy must be a TimeoutPolicy instance.")
        self._thread_local.timeout_policy = policy

    def _effective_timeout_policy(self) -> TimeoutPolicy | None:
        thread_policy: TimeoutPolicy | None = getattr(self._thread_local, "timeout_policy", None)
        return thread_policy if thread_policy is not None else self._default_timeout_policy

    def _record_event(self, event: FailoverEvent) -> None:
        with self._history_lock:
            self._history.append(event)
        if self._on_failover is not None and event.did_failover:
            self._on_failover(event)

    def _is_provider_eligible(
        self,
        provider: MarketDataProvider,
        *,
        operation: str,
        interval: BarInterval | None = None,
    ) -> bool:
        caps = provider.capabilities
        if operation == "get_underlying_quote":
            return caps.supports_underlying_quotes
        if operation == "get_historical_ohlcv":
            return caps.supports_historical_ohlcv and (
                interval is None or interval in caps.supported_intervals
            )
        if operation == "get_option_chain":
            return caps.supports_option_chains
        return True

    def _route_operation(
        self,
        *,
        operation: str,
        symbol: str | None,
        call_fn: Callable[[MarketDataProvider], T],
        interval: BarInterval | None = None,
    ) -> T:
        with self._lifecycle_lock:
            if self._closed:
                raise ProviderUnavailableError(f"Failover router '{self._provider_id}' is closed.")

        if self._policy.skip_unsupported_capability:
            candidates = [
                p
                for p in self._providers
                if self._is_provider_eligible(p, operation=operation, interval=interval)
            ]
        else:
            candidates = list(self._providers)

        if not candidates:
            raise ProviderUnavailableError(
                f"No configured provider in '{self._provider_id}' supports '{operation}'"
                + (f" ({interval.value})" if interval is not None else "")
                + "."
            )

        base_policy = self._effective_timeout_policy()
        total_budget = (
            _positive_decimal_to_finite_float(
                base_policy.total_timeout_seconds, "total_timeout_seconds"
            )
            if base_policy is not None and base_policy.total_timeout_seconds is not None
            else None
        )
        start_clock = _read_finite_clock(self._clock_fn)

        def _remaining_seconds() -> float | None:
            if total_budget is None:
                return None
            return total_budget - (_read_finite_clock(self._clock_fn) - start_clock)

        eligible_errors = self._policy.eligible_exception_types()
        attempted: list[str] = []
        failed_meta: list[tuple[str, str]] = []
        failures: list[Exception] = []
        tried_ids: set[str] = set()
        primary_id = candidates[0].provider_id

        for provider in candidates:
            if provider.provider_id in tried_ids:
                continue
            tried_ids.add(provider.provider_id)

            remaining = _remaining_seconds()
            if remaining is not None and remaining <= 0.0:
                timeout_exc = ProviderTimeoutError(
                    f"Routing for '{operation}' exceeded TimeoutPolicy.total_timeout_seconds."
                )
                if failures:
                    raise timeout_exc from failures[0]
                raise timeout_exc

            provider_lock: _DeadlineAwareRLock | None = (
                _get_provider_timeout_lock(provider)
                if isinstance(provider, TimeoutAwareMarketDataProvider)
                else None
            )
            if provider_lock is not None and not provider_lock.acquire_within_budget(
                _remaining_seconds
            ):
                timeout_exc = ProviderTimeoutError(
                    f"Routing for '{operation}' timed out waiting for provider lock on "
                    f"'{provider.provider_id}' within TimeoutPolicy.total_timeout_seconds."
                )
                if failures:
                    raise timeout_exc from failures[0]
                raise timeout_exc

            failed_this_attempt = False
            try:
                post_lock_remaining = _remaining_seconds()
                if post_lock_remaining is not None and post_lock_remaining <= 0.0:
                    timeout_exc = ProviderTimeoutError(
                        f"Routing for '{operation}' exceeded TimeoutPolicy.total_timeout_seconds."
                    )
                    if failures:
                        raise timeout_exc from failures[0]
                    raise timeout_exc

                attempted.append(provider.provider_id)
                if base_policy is not None and isinstance(provider, TimeoutAwareMarketDataProvider):
                    if post_lock_remaining is not None:
                        rem_dec = Decimal(str(post_lock_remaining))
                        narrowed = TimeoutPolicy(
                            connect_timeout_seconds=min(
                                base_policy.connect_timeout_seconds, rem_dec
                            ),
                            read_timeout_seconds=min(base_policy.read_timeout_seconds, rem_dec),
                            total_timeout_seconds=rem_dec,
                        )
                        provider.apply_timeout_policy(narrowed)
                    else:
                        provider.apply_timeout_policy(base_policy)

                try:
                    result = call_fn(provider)
                except _NEVER_FAILOVER_EXCEPTIONS:
                    raise
                except eligible_errors as exc:
                    failed_meta.append((provider.provider_id, type(exc).__name__))
                    failures.append(exc)
                    failed_this_attempt = True
            finally:
                if provider_lock is not None:
                    provider_lock.release()

            if failed_this_attempt:
                continue

            post_remaining = _remaining_seconds()
            if post_remaining is not None and post_remaining <= 0.0:
                timeout_exc = ProviderTimeoutError(
                    f"Routing for '{operation}' exceeded TimeoutPolicy.total_timeout_seconds."
                )
                if failures:
                    raise timeout_exc from failures[0]
                raise timeout_exc

            event = FailoverEvent(
                operation=operation,
                symbol=symbol,
                primary_provider_id=primary_id,
                selected_provider_id=provider.provider_id,
                attempted_providers=tuple(attempted),
                failed_attempts=tuple(failed_meta),
                did_failover=(provider.provider_id != primary_id or bool(failed_meta)),
                recorded_at=validate_utc_timestamp(self._utc_now_fn(), "recorded_at"),
            )
            self._record_event(event)
            return result

        # All eligible providers failed; preserve original primary failure context
        assert failures
        primary_failure = failures[0]
        if len(failures) > 1:
            raise primary_failure from failures[-1]
        raise primary_failure

    def health_check(self) -> ProviderHealthStatus:
        """Check provider health across configured providers and return first healthy snapshot."""
        return self._route_operation(
            operation="health_check",
            symbol=None,
            call_fn=lambda p: p.health_check(),
        )

    def get_underlying_asset(self, symbol: str) -> UnderlyingAsset:
        """Resolve `symbol` through primary/fallback providers preserving source identity."""
        clean_sym = validate_non_blank_text(symbol, "symbol")
        return self._route_operation(
            operation="get_underlying_asset",
            symbol=clean_sym,
            call_fn=lambda p: p.get_underlying_asset(clean_sym),
        )

    def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
        """Retrieve `UnderlyingQuote` with read-only failover and exact source provenance."""
        clean_sym = validate_non_blank_text(symbol, "symbol")
        return self._route_operation(
            operation="get_underlying_quote",
            symbol=clean_sym,
            call_fn=lambda p: p.get_underlying_quote(clean_sym),
        )

    def get_historical_ohlcv(
        self,
        symbol: str,
        *,
        interval: BarInterval,
        start: datetime,
        end: datetime,
    ) -> HistoricalOHLCVSeries:
        """Retrieve `HistoricalOHLCVSeries` skipping unsupported intervals cleanly."""
        clean_sym = validate_non_blank_text(symbol, "symbol")
        if not isinstance(interval, BarInterval):
            raise DomainValidationError("interval must be a BarInterval enum member.")
        start_utc = validate_utc_timestamp(start, "start")
        end_utc = validate_utc_timestamp(end, "end")
        if start_utc > end_utc:
            raise DomainValidationError("start timestamp cannot be after end timestamp.")
        return self._route_operation(
            operation="get_historical_ohlcv",
            symbol=clean_sym,
            interval=interval,
            call_fn=lambda p: p.get_historical_ohlcv(
                clean_sym, interval=interval, start=start_utc, end=end_utc
            ),
        )

    def get_option_chain(
        self,
        symbol: str,
        *,
        expiration_date: date | None = None,
    ) -> OptionChainSnapshot:
        """Retrieve `OptionChainSnapshot` from option-chain-capable providers only."""
        clean_sym = validate_non_blank_text(symbol, "symbol")
        exp = (
            validate_strict_date(expiration_date, "expiration_date")
            if expiration_date is not None
            else None
        )
        return self._route_operation(
            operation="get_option_chain",
            symbol=clean_sym,
            call_fn=lambda p: p.get_option_chain(clean_sym, expiration_date=exp),
        )

    def close(self) -> None:
        """Idempotently close all closable child providers."""
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
        first_error: Exception | None = None
        for provider in self._providers:
            if isinstance(provider, ClosableMarketDataProvider):
                try:
                    provider.close()
                except Exception as exc:  # pragma: no cover - defensive aggregation
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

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
        ids = [p.provider_id for p in self._providers]
        return (
            f"FailoverMarketDataProvider(provider_id={self._provider_id!r}, "
            f"providers={ids!r}, closed={self.is_closed})"
        )

    def __str__(self) -> str:
        return self.__repr__()
