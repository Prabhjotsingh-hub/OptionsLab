"""Thread-safe market-data retrieval, caching, policy orchestration, and analytics bridge."""

from __future__ import annotations

import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Protocol, TypeVar, runtime_checkable

from core import (
    BsmGreeksResult,
    BsmPricingResult,
    HistoricalPriceSeriesInput,
    HistoricalVarConfig,
    HistoricalVolatilityResult,
    ImpliedVolatilityConfig,
    ImpliedVolatilityResult,
    LegMarketContext,
    OptionPosition,
    ScenarioEvaluationResult,
    ScenarioGridResult,
    ScenarioGridSpec,
    ScenarioShockSpec,
    Strategy,
    StrategyGreeksSummary,
    VarEsResult,
    VolatilitySkewResult,
    VolatilitySmile,
    VolatilitySurface,
    build_volatility_smile,
    build_volatility_surface,
    calculate_bsm_contract_greeks,
    calculate_bsm_contract_price,
    calculate_historical_var_es,
    calculate_historical_volatility_from_observations,
    calculate_implied_volatility,
    calculate_strategy_greeks,
    calculate_volatility_skew,
    evaluate_strategy_scenario,
    evaluate_strategy_scenario_grid,
    validate_european_contract,
)
from core.enums import BarInterval, DataQualityStatus, OptionType, QuotePriceSource
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    MissingRiskMarketDataError,
    ProviderDataNormalizationError,
    ProviderTimeoutError,
    QuoteConsistencyError,
    RiskConsistencyError,
    RiskValidationError,
    UnsupportedContractError,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OptionChainEntry,
    OptionChainSnapshot,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.validators import (
    coerce_strict_decimal,
    normalize_trading_symbol,
    validate_positive_decimal,
    validate_strict_date,
    validate_utc_timestamp,
)
from market_data.cache import InMemoryMarketDataCache
from market_data.policies import (
    RetryPolicy,
    SlidingWindowRateLimiter,
    StalenessPolicy,
    TimeoutPolicy,
    _positive_decimal_to_finite_float,
    _read_finite_clock,
)
from market_data.protocols import MarketDataCache, MarketDataProvider

T = TypeVar("T")

_SHARED_CACHE_KEY_REGISTRY_LOCK = threading.Lock()
_SHARED_CACHE_KEY_REGISTRY: weakref.WeakKeyDictionary[
    object, tuple[threading.Lock, dict[str, set[str]]]
] = weakref.WeakKeyDictionary()
_MAX_CONDITION_WAIT_SECONDS = min(float(getattr(threading, "TIMEOUT_MAX", 3600.0)), 3600.0)
_MAX_UNOWNED_NON_WEAKREF_LOCKS = 256


class _DeadlineAwareRLock:
    """Reentrant mutex supporting deadline-bounded acquisition under injected clocks."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._owner: int | None = None
        self._count: int = 0

    def acquire_within_budget(self, remaining_budget_fn: Callable[[], float | None]) -> bool:
        """Acquire the lock within `remaining_budget_fn()`, returning False on budget expiry."""
        tid = threading.get_ident()
        wall_deadline: float | None = None
        with self._cond:
            if self._owner == tid:
                self._count += 1
                return True
            while self._owner is not None:
                remaining = remaining_budget_fn()
                if remaining is None:
                    self._cond.wait()
                    continue
                if remaining <= 0.0:
                    return False
                now_wall = time.monotonic()
                candidate_deadline = now_wall + remaining
                wall_deadline = (
                    candidate_deadline
                    if wall_deadline is None
                    else min(wall_deadline, candidate_deadline)
                )
                wall_remaining = wall_deadline - now_wall
                if wall_remaining <= 0.0:
                    return False
                self._cond.wait(timeout=min(wall_remaining, _MAX_CONDITION_WAIT_SECONDS))
                if self._owner is not None and (wall_deadline - time.monotonic()) <= 0.0:
                    return False
            self._owner = tid
            self._count = 1
            return True

    def release(self) -> None:
        """Release one reentrant hold and notify a waiting thread when unlocked."""
        with self._cond:
            if self._owner != threading.get_ident() or self._count <= 0:
                raise RuntimeError("Cannot release un-acquired _DeadlineAwareRLock.")
            self._count -= 1
            if self._count == 0:
                self._owner = None
                self._cond.notify(1)


class _NonWeakrefLockRecord:
    """Service-lifetime-bound provider lock entry for non-weak-referenceable providers."""

    __slots__ = ("lock", "owner_refs")

    def __init__(self, lock: _DeadlineAwareRLock) -> None:
        self.lock = lock
        self.owner_refs: set[weakref.ref[object]] = set()


_PROVIDER_TIMEOUT_LOCKS_GUARD = threading.RLock()
_PROVIDER_TIMEOUT_LOCKS: weakref.WeakKeyDictionary[object, _DeadlineAwareRLock] = (
    weakref.WeakKeyDictionary()
)
_WEAK_ID_PROVIDER_LOCKS: dict[int, tuple[weakref.ref[object], _DeadlineAwareRLock]] = {}
_NON_WEAKREF_PROVIDER_LOCKS: dict[int, _NonWeakrefLockRecord] = {}
_UNOWNED_NON_WEAKREF_LOCKS: OrderedDict[int, tuple[object, _DeadlineAwareRLock]] = OrderedDict()


@runtime_checkable
class TimeoutAwareMarketDataProvider(Protocol):
    """Optional cooperative timeout contract for synchronous market-data providers.

    Because `apply_timeout_policy` mutates provider-level timeout state before a synchronous
    call executes, `MarketDataService` serializes `apply_timeout_policy` + operation execution
    per `TimeoutAwareMarketDataProvider` instance using a deadline-bounded provider-scoped RLock.
    """

    def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
        """Apply connect/read/total timeout policy to subsequent provider operations."""
        ...


def _bind_non_weakref_owner(pid: int, record: _NonWeakrefLockRecord, owner: object) -> None:
    if any(ref() is owner for ref in record.owner_refs):
        return

    def _on_owner_dead(dead_ref: weakref.ref[object]) -> None:
        with _PROVIDER_TIMEOUT_LOCKS_GUARD:
            record.owner_refs.discard(dead_ref)
            if not record.owner_refs and _NON_WEAKREF_PROVIDER_LOCKS.get(pid) is record:
                del _NON_WEAKREF_PROVIDER_LOCKS[pid]

    record.owner_refs.add(weakref.ref(owner, _on_owner_dead))


def _record_matches_provider(record: _NonWeakrefLockRecord, provider: object) -> bool:
    for ref in record.owner_refs:
        live_owner = ref()
        if live_owner is not None and getattr(live_owner, "_provider", None) is provider:
            return True
    return False


def _get_provider_timeout_lock(
    provider: object, *, owner: object | None = None
) -> _DeadlineAwareRLock:
    """Return a provider-scoped deadline-aware RLock across all provider object shapes.

    Resolution tiers:
    1. Hashable, weak-referenceable providers -> `WeakKeyDictionary` (auto-reclaimed on GC).
    2. Unhashable, weak-referenceable providers -> weakref + identity check (`wref() is provider`),
       auto-reclaimed on GC via weakref callback without unsafe `id()` reuse.
    3. Non-weak-referenceable providers (e.g., `__slots__` without `__weakref__`):
       - When bound to one or more `MarketDataService` owners (`owner` supplied or live),
         reuses a lifetime-bound record verified via `owner._provider is provider` and
         reclaimed as soon as all owning services are GC'd.
       - Unowned limitation: direct lookups for non-weak-referenceable providers without any live
         `MarketDataService` owner use a bounded LRU (`_MAX_UNOWNED_NON_WEAKREF_LOCKS=256`) so
         neither unsafe `id()` reuse nor unbounded permanent lock retention occurs.
    """
    with _PROVIDER_TIMEOUT_LOCKS_GUARD:
        try:
            lock = _PROVIDER_TIMEOUT_LOCKS.get(provider)
            if lock is None:
                lock = _DeadlineAwareRLock()
                _PROVIDER_TIMEOUT_LOCKS[provider] = lock
            return lock
        except TypeError:
            pass

        pid = id(provider)

        weak_entry = _WEAK_ID_PROVIDER_LOCKS.get(pid)
        if weak_entry is not None and weak_entry[0]() is provider:
            return weak_entry[1]

        def _on_weak_provider_dead(dead_ref: weakref.ref[object]) -> None:
            with _PROVIDER_TIMEOUT_LOCKS_GUARD:
                current = _WEAK_ID_PROVIDER_LOCKS.get(pid)
                if current is not None and current[0] is dead_ref:
                    del _WEAK_ID_PROVIDER_LOCKS[pid]

        try:
            wref: weakref.ref[object] | None = weakref.ref(provider, _on_weak_provider_dead)
        except TypeError:
            wref = None

        if wref is not None:
            lock = _DeadlineAwareRLock()
            _WEAK_ID_PROVIDER_LOCKS[pid] = (wref, lock)
            return lock

        record = _NON_WEAKREF_PROVIDER_LOCKS.get(pid)
        if record is not None:
            if _record_matches_provider(record, provider):
                if owner is not None:
                    _bind_non_weakref_owner(pid, record, owner)
                return record.lock
            if not any(ref() is not None for ref in record.owner_refs):
                del _NON_WEAKREF_PROVIDER_LOCKS[pid]

        unowned_entry = _UNOWNED_NON_WEAKREF_LOCKS.get(pid)
        existing_unowned_lock = (
            unowned_entry[1] if unowned_entry is not None and unowned_entry[0] is provider else None
        )

        if owner is not None:
            if existing_unowned_lock is not None:
                _UNOWNED_NON_WEAKREF_LOCKS.pop(pid, None)
            lock = (
                existing_unowned_lock
                if existing_unowned_lock is not None
                else _DeadlineAwareRLock()
            )
            new_record = _NonWeakrefLockRecord(lock)
            _bind_non_weakref_owner(pid, new_record, owner)
            _NON_WEAKREF_PROVIDER_LOCKS[pid] = new_record
            return lock

        if existing_unowned_lock is not None:
            _UNOWNED_NON_WEAKREF_LOCKS.move_to_end(pid)
            return existing_unowned_lock

        lock = _DeadlineAwareRLock()
        if len(_UNOWNED_NON_WEAKREF_LOCKS) >= _MAX_UNOWNED_NON_WEAKREF_LOCKS:
            _UNOWNED_NON_WEAKREF_LOCKS.popitem(last=False)
        _UNOWNED_NON_WEAKREF_LOCKS[pid] = (provider, lock)
        return lock


def _get_cache_key_tracker(cache: object) -> tuple[threading.Lock, dict[str, set[str]]]:
    with _SHARED_CACHE_KEY_REGISTRY_LOCK:
        tracker = _SHARED_CACHE_KEY_REGISTRY.get(cache)
        if tracker is None:
            tracker = (threading.Lock(), {})
            _SHARED_CACHE_KEY_REGISTRY[cache] = tracker
        return tracker


class _TotalTimeoutBudgetExhaustedError(Exception):
    """Internal control-flow signal so exhausted total budget never triggers retries."""


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _validate_strict_bool_arg(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _validate_market_quote_for_analytics(
    quote: MarketQuote,
    *,
    role_label: str,
    valuation_timestamp: datetime,
    allow_stale_quotes: bool,
    max_quote_age_seconds: Decimal | int | str | None,
) -> None:
    """Validate quote quality and age against valuation_timestamp before analytics."""
    _validate_strict_bool_arg(allow_stale_quotes, "allow_stale_quotes")
    if quote.quality_status in (
        DataQualityStatus.INDICATIVE,
        DataQualityStatus.PARTIAL,
        DataQualityStatus.SUSPECT,
    ):
        raise QuoteConsistencyError(
            f"{role_label} quote quality_status '{quote.quality_status.value}' is disallowed "
            "for analytics."
        )
    if quote.quality_status == DataQualityStatus.STALE and not allow_stale_quotes:
        raise QuoteConsistencyError(
            f"STALE {role_label} quote is disallowed when allow_stale_quotes=False."
        )
    if quote.quote_timestamp > valuation_timestamp:
        raise QuoteConsistencyError(
            f"{role_label} quote timestamp ({quote.quote_timestamp.isoformat()}) cannot be after "
            f"valuation_timestamp ({valuation_timestamp.isoformat()})."
        )
    if max_quote_age_seconds is not None:
        policy = StalenessPolicy(
            max_quote_age_seconds=max_quote_age_seconds,  # type: ignore[arg-type]
            allow_stale_quotes=allow_stale_quotes,
            allow_indicative_quotes=False,
            reject_future_quotes=True,
        )
        policy.validate_quote(quote, reference_timestamp=valuation_timestamp)


def _validate_underlying_quote_for_analytics(
    quote: UnderlyingQuote,
    *,
    valuation_timestamp: datetime,
    allow_stale_quotes: bool,
    max_quote_age_seconds: Decimal | int | str | None,
) -> Decimal:
    """Validate underlying quote quality/staleness and extract observed positive spot price."""
    q = quote.quote
    _validate_market_quote_for_analytics(
        q,
        role_label="Underlying",
        valuation_timestamp=valuation_timestamp,
        allow_stale_quotes=allow_stale_quotes,
        max_quote_age_seconds=max_quote_age_seconds,
    )

    spot = q.mid_price if q.mid_price is not None else q.last_price
    if spot is None or spot <= Decimal("0"):
        raise QuoteConsistencyError(
            "Cannot determine positive observed spot price from UnderlyingQuote "
            "(both mid_price and positive last_price are unavailable)."
        )
    return spot


def _extract_quote_price_for_source(
    quote: MarketQuote,
    price_source: QuotePriceSource,
    *,
    leg_index: int,
) -> Decimal:
    """Resolve an explicit positive/non-negative option price from `MarketQuote` without IV."""
    if price_source == QuotePriceSource.MID:
        extracted = quote.mid_price
    elif price_source == QuotePriceSource.BID:
        extracted = quote.bid
    elif price_source == QuotePriceSource.ASK:
        extracted = quote.ask
    else:
        extracted = quote.last_price
    if extracted is None:
        raise QuoteConsistencyError(
            f"Leg {leg_index} MarketQuote is missing required price for "
            f"price_source='{price_source.value}'."
        )
    return extracted


@dataclass(frozen=True, slots=True)
class ChainScenarioAnalysisResult:
    """Immutable Phase 8 integration bundle linking an OptionChainSnapshot to Strategy risk."""

    underlying_symbol: str
    valuation_timestamp: datetime
    spot_price: Decimal
    price_source: QuotePriceSource
    matched_entries: tuple[OptionChainEntry, ...]
    implied_volatilities: tuple[ImpliedVolatilityResult, ...]
    leg_contexts: tuple[LegMarketContext, ...]
    strategy_greeks: StrategyGreeksSummary
    scenario_result: ScenarioEvaluationResult | None = None
    grid_result: ScenarioGridResult | None = None


class MarketDataService:
    """Orchestrates MarketDataProvider retrieval, policies, caching, and core analytics."""

    def __init__(
        self,
        provider: MarketDataProvider,
        *,
        cache: MarketDataCache[Any] | None = None,
        cache_ttl_seconds: Decimal | int = Decimal("60"),
        retry_policy: RetryPolicy | None = None,
        timeout_policy: TimeoutPolicy | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        staleness_policy: StalenessPolicy | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if not isinstance(provider, MarketDataProvider):
            raise DomainValidationError("provider must conform to MarketDataProvider protocol.")
        if cache is not None and not isinstance(cache, MarketDataCache):
            raise DomainValidationError("cache must conform to MarketDataCache protocol or None.")
        if retry_policy is not None and not isinstance(retry_policy, RetryPolicy):
            raise DomainValidationError("retry_policy must be a RetryPolicy instance or None.")
        if timeout_policy is not None and not isinstance(timeout_policy, TimeoutPolicy):
            raise DomainValidationError("timeout_policy must be a TimeoutPolicy instance or None.")
        if rate_limiter is not None and not isinstance(rate_limiter, SlidingWindowRateLimiter):
            raise DomainValidationError(
                "rate_limiter must be a SlidingWindowRateLimiter instance or None."
            )
        if staleness_policy is not None and not isinstance(staleness_policy, StalenessPolicy):
            raise DomainValidationError(
                "staleness_policy must be a StalenessPolicy instance or None."
            )
        if not callable(clock_fn):
            raise DomainValidationError("clock_fn must be callable.")
        if not callable(sleep_fn):
            raise DomainValidationError("sleep_fn must be callable.")
        if not callable(utc_now_fn):
            raise DomainValidationError("utc_now_fn must be callable.")

        self._provider = provider
        self._cache: MarketDataCache[Any] = (
            cache if cache is not None else InMemoryMarketDataCache[Any]()
        )
        self._cache_ttl_seconds = validate_positive_decimal(cache_ttl_seconds, "cache_ttl_seconds")
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._timeout_policy = timeout_policy if timeout_policy is not None else TimeoutPolicy()
        self._rate_limiter = rate_limiter
        self._staleness_policy = staleness_policy
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._utc_now_fn = utc_now_fn
        self._keys_lock, self._symbol_keys = _get_cache_key_tracker(self._cache)
        if isinstance(provider, TimeoutAwareMarketDataProvider):
            _get_provider_timeout_lock(provider, owner=self)

    @property
    def provider(self) -> MarketDataProvider:
        """Return the underlying MarketDataProvider."""
        return self._provider

    @property
    def timeout_policy(self) -> TimeoutPolicy:
        """Return the configured TimeoutPolicy."""
        return self._timeout_policy

    @property
    def retry_policy(self) -> RetryPolicy:
        """Return the configured RetryPolicy."""
        return self._retry_policy

    @property
    def staleness_policy(self) -> StalenessPolicy | None:
        """Return the configured StalenessPolicy, if any."""
        return self._staleness_policy

    def _execute_with_policies(self, operation: Callable[[], T]) -> T:
        """Execute `operation` under rate-limit, retry, and TimeoutPolicy budget controls.

        Note: Synchronous `MarketDataProvider` implementations cannot be forcibly preempted
        mid-call in Python without unsafe thread abandonment. When `provider` implements
        `TimeoutAwareMarketDataProvider`, `apply_timeout_policy` + `operation()` are
        serialized per provider instance via a provider-scoped `RLock` so concurrent
        requests (even across distinct `MarketDataService` instances) cannot overwrite each
        other's effective timeout mid-flight; `total_timeout_seconds` is enforced across
        rate-limit waits, lock waits, retry backoffs, attempt boundaries, and post-return
        deadline verification.
        """
        total_budget_sec = (
            _positive_decimal_to_finite_float(
                self._timeout_policy.total_timeout_seconds, "total_timeout_seconds"
            )
            if self._timeout_policy.total_timeout_seconds is not None
            else None
        )
        start_t = _read_finite_clock(self._clock_fn)

        def _remaining_budget(now: float) -> float | None:
            if total_budget_sec is None:
                return None
            return total_budget_sec - (now - start_t)

        def _budgeted_sleep(seconds: float) -> None:
            remaining = _remaining_budget(_read_finite_clock(self._clock_fn))
            if remaining is not None and (remaining <= 0.0 or seconds >= remaining):
                raise _TotalTimeoutBudgetExhaustedError(
                    "Retry backoff exceeds configured TimeoutPolicy.total_timeout_seconds."
                )
            self._sleep_fn(seconds)

        def _acquire_rate_limit_within_budget() -> None:
            if self._rate_limiter is None:
                return
            if total_budget_sec is None:
                self._rate_limiter.acquire()
                return
            limiter = self._rate_limiter
            while True:
                remaining = _remaining_budget(_read_finite_clock(self._clock_fn))
                if remaining is not None and remaining <= 0.0:
                    raise _TotalTimeoutBudgetExhaustedError(
                        "Operation exceeded configured TimeoutPolicy.total_timeout_seconds."
                    )
                with limiter._lock:
                    limiter_now = _read_finite_clock(limiter._clock_fn)
                    limiter._prune(limiter_now)
                    if len(limiter._timestamps) < limiter.policy.max_requests:
                        limiter._timestamps.append(limiter_now)
                        return
                    wait = (limiter._timestamps[0] + limiter._window) - limiter_now
                if wait <= 0.0:
                    continue
                if remaining is not None and wait >= remaining:
                    raise _TotalTimeoutBudgetExhaustedError(
                        "Rate-limit wait exceeds configured TimeoutPolicy.total_timeout_seconds."
                    )
                limiter._sleep_fn(wait)

        def _current_remaining() -> float | None:
            return _remaining_budget(_read_finite_clock(self._clock_fn))

        def _guarded_call() -> T:
            _acquire_rate_limit_within_budget()
            pre_remaining = _current_remaining()
            if pre_remaining is not None and pre_remaining <= 0.0:
                raise _TotalTimeoutBudgetExhaustedError(
                    "Operation exceeded configured TimeoutPolicy.total_timeout_seconds."
                )
            timeout_aware_provider = (
                self._provider
                if isinstance(self._provider, TimeoutAwareMarketDataProvider)
                else None
            )
            provider_lock: _DeadlineAwareRLock | None = None
            if timeout_aware_provider is not None:
                provider_lock = _get_provider_timeout_lock(timeout_aware_provider, owner=self)
                if not provider_lock.acquire_within_budget(_current_remaining):
                    raise _TotalTimeoutBudgetExhaustedError(
                        "Timed out waiting for shared provider lock within "
                        "TimeoutPolicy.total_timeout_seconds."
                    )
            try:
                remaining = _current_remaining()
                if remaining is not None and remaining <= 0.0:
                    raise _TotalTimeoutBudgetExhaustedError(
                        "Operation exceeded configured TimeoutPolicy.total_timeout_seconds."
                    )
                if timeout_aware_provider is not None:
                    effective_policy = self._timeout_policy
                    if remaining is not None:
                        rem_dec = Decimal(str(remaining))
                        effective_policy = TimeoutPolicy(
                            connect_timeout_seconds=min(
                                self._timeout_policy.connect_timeout_seconds, rem_dec
                            ),
                            read_timeout_seconds=min(
                                self._timeout_policy.read_timeout_seconds, rem_dec
                            ),
                            total_timeout_seconds=rem_dec,
                        )
                    timeout_aware_provider.apply_timeout_policy(effective_policy)
                result = operation()
                post_remaining = _current_remaining()
                if post_remaining is not None and post_remaining <= 0.0:
                    raise _TotalTimeoutBudgetExhaustedError(
                        "Operation exceeded configured TimeoutPolicy.total_timeout_seconds."
                    )
                return result
            finally:
                if provider_lock is not None:
                    provider_lock.release()

        try:
            return self._retry_policy.execute(_guarded_call, sleep_fn=_budgeted_sleep)
        except _TotalTimeoutBudgetExhaustedError as exc:
            raise ProviderTimeoutError(str(exc)) from None

    def _register_cache_key(self, norm_symbol: str, cache_key: str) -> None:
        with self._keys_lock:
            self._symbol_keys.setdefault(norm_symbol, set()).add(cache_key)

    def _resolve_reference_timestamp(self, reference_timestamp: datetime | None) -> datetime:
        if reference_timestamp is not None:
            return validate_utc_timestamp(reference_timestamp, "reference_timestamp")
        return validate_utc_timestamp(self._utc_now_fn(), "reference_timestamp")

    def health_check(self) -> ProviderHealthStatus:
        """Execute a policy-protected provider health check without caching."""
        status = self._execute_with_policies(self._provider.health_check)
        if not isinstance(status, ProviderHealthStatus):
            raise ProviderDataNormalizationError(
                "Provider health_check() returned non-ProviderHealthStatus object."
            )
        return status

    def get_underlying_asset(
        self,
        symbol: str,
        *,
        use_cache: bool = True,
    ) -> UnderlyingAsset:
        """Retrieve and cache normalized UnderlyingAsset metadata for `symbol`."""
        norm = normalize_trading_symbol(symbol, "symbol")
        cache_key = f"asset:{self._provider.provider_id}:{norm}"
        if use_cache:
            cached = self._cache.get(cache_key)
            if isinstance(cached, UnderlyingAsset):
                return cached

        asset = self._execute_with_policies(lambda: self._provider.get_underlying_asset(norm))
        if not isinstance(asset, UnderlyingAsset):
            raise ProviderDataNormalizationError(
                "Provider get_underlying_asset() returned non-UnderlyingAsset object."
            )
        if use_cache:
            self._cache.set(cache_key, asset, ttl_seconds=self._cache_ttl_seconds)
            self._register_cache_key(norm, cache_key)
        return asset

    def get_historical_ohlcv(
        self,
        symbol: str,
        *,
        interval: BarInterval,
        start: datetime,
        end: datetime,
        use_cache: bool = True,
    ) -> HistoricalOHLCVSeries:
        """Retrieve and cache normalized HistoricalOHLCVSeries for `[start, end]`."""
        norm = normalize_trading_symbol(symbol, "symbol")
        if not isinstance(interval, BarInterval):
            raise DomainValidationError("interval must be a BarInterval enum member.")
        start_utc = validate_strict_ts(start, "start")
        end_utc = validate_strict_ts(end, "end")
        if start_utc > end_utc:
            raise DomainValidationError("start timestamp cannot be after end timestamp.")

        cache_key = (
            f"ohlcv:{self._provider.provider_id}:{norm}:{interval.value}:"
            f"{start_utc.isoformat()}:{end_utc.isoformat()}"
        )
        if use_cache:
            cached = self._cache.get(cache_key)
            if isinstance(cached, HistoricalOHLCVSeries):
                return cached

        series = self._execute_with_policies(
            lambda: self._provider.get_historical_ohlcv(
                norm, interval=interval, start=start_utc, end=end_utc
            )
        )
        if not isinstance(series, HistoricalOHLCVSeries):
            raise ProviderDataNormalizationError(
                "Provider get_historical_ohlcv() returned non-HistoricalOHLCVSeries object."
            )
        if use_cache:
            self._cache.set(cache_key, series, ttl_seconds=self._cache_ttl_seconds)
            self._register_cache_key(norm, cache_key)
        return series

    def get_underlying_quote(
        self,
        symbol: str,
        *,
        use_cache: bool = True,
        reference_timestamp: datetime | None = None,
    ) -> UnderlyingQuote:
        """Retrieve, validate staleness/quality, and cache an `UnderlyingQuote`."""
        norm = normalize_trading_symbol(symbol, "symbol")
        cache_key = f"quote:{self._provider.provider_id}:{norm}"
        if use_cache:
            cached = self._cache.get(cache_key)
            if isinstance(cached, UnderlyingQuote):
                if self._staleness_policy is not None:
                    ref_ts = self._resolve_reference_timestamp(reference_timestamp)
                    self._staleness_policy.validate_quote(cached.quote, reference_timestamp=ref_ts)
                return cached

        quote = self._execute_with_policies(lambda: self._provider.get_underlying_quote(norm))
        if not isinstance(quote, UnderlyingQuote):
            raise ProviderDataNormalizationError(
                "Provider get_underlying_quote() returned non-UnderlyingQuote object."
            )
        if self._staleness_policy is not None:
            ref_ts = self._resolve_reference_timestamp(reference_timestamp)
            self._staleness_policy.validate_quote(quote.quote, reference_timestamp=ref_ts)
        if use_cache:
            self._cache.set(cache_key, quote, ttl_seconds=self._cache_ttl_seconds)
            self._register_cache_key(norm, cache_key)
        return quote

    def get_option_chain(
        self,
        symbol: str,
        *,
        expiration_date: date | None = None,
        use_cache: bool = True,
        reference_timestamp: datetime | None = None,
    ) -> OptionChainSnapshot:
        """Retrieve, validate staleness/quality, and cache an `OptionChainSnapshot`."""
        norm = normalize_trading_symbol(symbol, "symbol")
        exp = (
            validate_strict_date(expiration_date, "expiration_date")
            if expiration_date is not None
            else None
        )
        exp_key = exp.isoformat() if exp is not None else "ALL"
        cache_key = f"chain:{self._provider.provider_id}:{norm}:{exp_key}"

        if use_cache:
            cached = self._cache.get(cache_key)
            if isinstance(cached, OptionChainSnapshot):
                if self._staleness_policy is not None:
                    ref_ts = self._resolve_reference_timestamp(reference_timestamp)
                    self._validate_chain_staleness(cached, ref_ts)
                return cached

        chain = self._execute_with_policies(
            lambda: self._provider.get_option_chain(norm, expiration_date=exp)
        )
        if not isinstance(chain, OptionChainSnapshot):
            raise ProviderDataNormalizationError(
                "Provider get_option_chain() returned non-OptionChainSnapshot object."
            )
        if self._staleness_policy is not None:
            ref_ts = self._resolve_reference_timestamp(reference_timestamp)
            self._validate_chain_staleness(chain, ref_ts)
        if use_cache:
            self._cache.set(cache_key, chain, ttl_seconds=self._cache_ttl_seconds)
            self._register_cache_key(norm, cache_key)
        return chain

    def _validate_chain_staleness(self, chain: OptionChainSnapshot, ref_ts: datetime) -> None:
        assert self._staleness_policy is not None
        self._staleness_policy.validate_quote(
            chain.underlying_quote.quote, reference_timestamp=ref_ts
        )
        for entry in chain.entries:
            self._staleness_policy.validate_quote(entry.quote, reference_timestamp=ref_ts)

    def invalidate_symbol(self, symbol: str) -> int:
        """Invalidate all cached entries associated with `symbol`; returns invalidated count."""
        norm = normalize_trading_symbol(symbol, "symbol")
        with self._keys_lock:
            keys = self._symbol_keys.pop(norm, set())
        removed = 0
        for key in keys:
            if self._cache.invalidate(key):
                removed += 1
        return removed

    def clear_cache(self) -> None:
        """Clear all entries from the service cache."""
        with self._keys_lock:
            self._symbol_keys.clear()
        self._cache.clear()

    # ------------------------------------------------------------------
    # Analytics Integration Bridges (delegating purely to core/)
    # ------------------------------------------------------------------

    def calculate_historical_volatility(
        self,
        symbol: str,
        *,
        interval: BarInterval,
        start: datetime,
        end: datetime,
        annualization_factor: Decimal | int | str = Decimal("252"),
        use_adjusted_close: bool = False,
        use_cache: bool = True,
    ) -> HistoricalVolatilityResult:
        """Retrieve OHLCV series and compute pure-Decimal historical volatility via Phase 6."""
        series = self.get_historical_ohlcv(
            symbol, interval=interval, start=start, end=end, use_cache=use_cache
        )
        observations = series.to_price_observations(use_adjusted_close=use_adjusted_close)
        return calculate_historical_volatility_from_observations(
            observations,
            annualization_factor=annualization_factor,
        )

    def build_volatility_smile_from_chain(
        self,
        chain: OptionChainSnapshot,
        *,
        expiration_date: date,
        option_type: OptionType,
        time_to_expiration: Decimal | int | str,
        risk_free_rate: Decimal | int | str,
        price_source: QuotePriceSource | None = None,
        iv_config: ImpliedVolatilityConfig | None = None,
        allow_stale_quotes: bool = False,
        max_quote_age_seconds: Decimal | int | str | None = None,
    ) -> VolatilitySmile:
        """Build a pure-Decimal VolatilitySmile from a normalized OptionChainSnapshot slice."""
        if not isinstance(chain, OptionChainSnapshot):
            raise DomainValidationError("chain must be an OptionChainSnapshot instance.")
        spot = _validate_underlying_quote_for_analytics(
            chain.underlying_quote,
            valuation_timestamp=chain.valuation_timestamp,
            allow_stale_quotes=allow_stale_quotes,
            max_quote_age_seconds=max_quote_age_seconds,
        )
        quote_inputs = chain.to_quote_inputs(
            expiration_date, option_type, price_source=price_source
        )
        return build_volatility_smile(
            quote_inputs,
            spot_price=spot,
            valuation_timestamp=chain.valuation_timestamp,
            time_to_expiration=time_to_expiration,
            risk_free_rate=risk_free_rate,
            price_source=price_source,
            iv_config=iv_config,
            allow_stale_quotes=allow_stale_quotes,
            max_quote_age_seconds=max_quote_age_seconds,
        )

    def calculate_volatility_skew_from_smile(
        self,
        smile: VolatilitySmile,
        *,
        low_strike: Decimal | int | str | None = None,
        high_strike: Decimal | int | str | None = None,
        atm_strike: Decimal | int | str | None = None,
    ) -> VolatilitySkewResult:
        """Compute exact-strike skew, log-moneyness slope, and butterfly via Phase 6."""
        return calculate_volatility_skew(
            smile,
            low_strike=low_strike,
            high_strike=high_strike,
            atm_strike=atm_strike,
        )

    def build_volatility_surface_from_chain(
        self,
        chain: OptionChainSnapshot,
        *,
        option_type: OptionType,
        time_to_expirations: Mapping[date, Decimal | int | str],
        risk_free_rates: Mapping[date, Decimal | int | str],
        price_source: QuotePriceSource | None = None,
        iv_config: ImpliedVolatilityConfig | None = None,
        allow_stale_quotes: bool = False,
        max_quote_age_seconds: Decimal | int | str | None = None,
    ) -> VolatilitySurface:
        """Build a multi-expiry VolatilitySurface from explicit expiry (T, r) mappings."""
        if not isinstance(chain, OptionChainSnapshot):
            raise DomainValidationError("chain must be an OptionChainSnapshot instance.")
        if not isinstance(time_to_expirations, Mapping) or not time_to_expirations:
            raise DomainValidationError(
                "time_to_expirations must be a non-empty mapping of expiration_date to T."
            )
        if not isinstance(risk_free_rates, Mapping):
            raise DomainValidationError(
                "risk_free_rates must be a mapping of expiration_date to rate."
            )
        _validate_underlying_quote_for_analytics(
            chain.underlying_quote,
            valuation_timestamp=chain.valuation_timestamp,
            allow_stale_quotes=allow_stale_quotes,
            max_quote_age_seconds=max_quote_age_seconds,
        )

        smiles: list[VolatilitySmile] = []
        for exp_date, t_exp in sorted(time_to_expirations.items()):
            if exp_date not in risk_free_rates:
                raise DomainValidationError(
                    f"risk_free_rates is missing rate for expiration_date {exp_date.isoformat()}."
                )
            smiles.append(
                self.build_volatility_smile_from_chain(
                    chain,
                    expiration_date=exp_date,
                    option_type=option_type,
                    time_to_expiration=t_exp,
                    risk_free_rate=risk_free_rates[exp_date],
                    price_source=price_source,
                    iv_config=iv_config,
                    allow_stale_quotes=allow_stale_quotes,
                    max_quote_age_seconds=max_quote_age_seconds,
                )
            )
        return build_volatility_surface(smiles)

    def price_option_entry(
        self,
        entry: OptionChainEntry,
        *,
        spot_price: Decimal | int | str,
        time_to_expiration: Decimal | int | str,
        risk_free_rate: Decimal | int | str,
        volatility: Decimal | int | str,
    ) -> BsmPricingResult:
        """Compute theoretical BSM price for a European OptionChainEntry via Phase 4."""
        if not isinstance(entry, OptionChainEntry):
            raise DomainValidationError("entry must be an OptionChainEntry instance.")
        return calculate_bsm_contract_price(
            entry.contract,
            spot_price=spot_price,
            time_to_expiration=time_to_expiration,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
        )

    def calculate_option_entry_greeks(
        self,
        entry: OptionChainEntry,
        *,
        spot_price: Decimal | int | str,
        time_to_expiration: Decimal | int | str,
        risk_free_rate: Decimal | int | str,
        volatility: Decimal | int | str,
    ) -> BsmGreeksResult:
        """Compute analytical BSM Greeks for a European OptionChainEntry via Phase 5."""
        if not isinstance(entry, OptionChainEntry):
            raise DomainValidationError("entry must be an OptionChainEntry instance.")
        return calculate_bsm_contract_greeks(
            entry.contract,
            spot_price=spot_price,
            time_to_expiration=time_to_expiration,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
        )

    def evaluate_historical_var_from_ohlcv(
        self,
        target: OptionPosition | Strategy,
        *,
        spot_price: Decimal | int | str,
        leg_contexts: (
            LegMarketContext | Sequence[LegMarketContext] | Mapping[str, LegMarketContext]
        ),
        config: HistoricalVarConfig,
        series: HistoricalOHLCVSeries | None = None,
        symbol: str | None = None,
        interval: BarInterval | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        use_adjusted_close: bool = False,
        use_cache: bool = True,
        allow_stale_contexts: bool = False,
        allow_stale_bars: bool = False,
        max_series_age_seconds: Decimal | int | str | None = None,
        reference_timestamp: datetime | None = None,
        require_equal_bar_spacing: bool = True,
    ) -> VarEsResult:
        """Compute Historical Simulation VaR/ES from validated OHLCV series via Phase 8 core."""
        if isinstance(target, OptionPosition):
            target_asset_id = target.contract.underlying_asset_id
            target_currency = target.contract.currency
        elif isinstance(target, Strategy):
            target_asset_id = target.underlying_asset_id
            target_currency = target.currency
        else:
            raise DomainValidationError("target must be an OptionPosition or Strategy instance.")
        if not isinstance(config, HistoricalVarConfig):
            raise RiskValidationError("config must be a HistoricalVarConfig instance.")

        _validate_strict_bool_arg(use_adjusted_close, "use_adjusted_close")
        _validate_strict_bool_arg(use_cache, "use_cache")
        _validate_strict_bool_arg(allow_stale_contexts, "allow_stale_contexts")
        _validate_strict_bool_arg(allow_stale_bars, "allow_stale_bars")
        _validate_strict_bool_arg(require_equal_bar_spacing, "require_equal_bar_spacing")

        if series is not None:
            if not isinstance(series, HistoricalOHLCVSeries):
                raise DomainValidationError("series must be a HistoricalOHLCVSeries instance.")
            if start is not None or end is not None:
                raise DomainValidationError(
                    "Cannot specify start or end when a pre-resolved "
                    "HistoricalOHLCVSeries is given."
                )
            if symbol is not None:
                norm = normalize_trading_symbol(symbol, "symbol")
                if norm != series.asset.symbol:
                    raise DomainValidationError(
                        f"Supplied symbol '{norm}' does not match series.asset.symbol "
                        f"'{series.asset.symbol}'."
                    )
            if interval is not None:
                if not isinstance(interval, BarInterval):
                    raise DomainValidationError("interval must be a BarInterval enum member.")
                if interval != series.interval:
                    raise DomainValidationError(
                        f"Supplied interval '{interval.value}' does not match series.interval "
                        f"'{series.interval.value}'."
                    )
            resolved_series = series
        else:
            if symbol is None or interval is None or start is None or end is None:
                raise DomainValidationError(
                    "symbol, interval, start, and end are required when series is omitted."
                )
            resolved_series = self.get_historical_ohlcv(
                symbol,
                interval=interval,
                start=start,
                end=end,
                use_cache=use_cache,
            )

        if resolved_series.asset.asset_id != target_asset_id:
            raise DomainValidationError(
                f"OHLCV series asset_id '{resolved_series.asset.asset_id}' does not match "
                f"target underlying_asset_id '{target_asset_id}'."
            )
        if resolved_series.asset.currency != target_currency:
            raise CurrencyMismatchError(
                f"OHLCV series currency '{resolved_series.asset.currency}' does not match "
                f"target currency '{target_currency}'."
            )

        bars = resolved_series.bars
        expected_delta_us: int | None = None
        for idx, bar in enumerate(bars):
            if bar.quality_status in (
                DataQualityStatus.INDICATIVE,
                DataQualityStatus.PARTIAL,
                DataQualityStatus.SUSPECT,
            ):
                raise QuoteConsistencyError(
                    f"OHLCV bar[{idx}] quality_status '{bar.quality_status.value}' is disallowed "
                    "for historical VaR simulation."
                )
            if bar.quality_status == DataQualityStatus.STALE and not allow_stale_bars:
                raise QuoteConsistencyError(
                    f"STALE OHLCV bar[{idx}] is disallowed when allow_stale_bars=False."
                )
            if require_equal_bar_spacing and idx > 0:
                delta = bar.bar_timestamp - bars[idx - 1].bar_timestamp
                step_us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
                if expected_delta_us is None:
                    expected_delta_us = step_us
                elif step_us != expected_delta_us:
                    raise DomainValidationError(
                        f"Irregular OHLCV bar spacing at index {idx}: expected exact "
                        f"{expected_delta_us} microseconds, got {step_us} microseconds."
                    )

        if max_series_age_seconds is not None:
            age_policy = StalenessPolicy(
                max_quote_age_seconds=max_series_age_seconds,  # type: ignore[arg-type]
                allow_stale_quotes=allow_stale_bars,
                allow_indicative_quotes=False,
                reject_future_quotes=True,
            )
            ref_ts = self._resolve_reference_timestamp(reference_timestamp)
            age_policy.evaluate_age_seconds(resolved_series.retrieved_at, ref_ts)
            latest_age = age_policy.evaluate_age_seconds(bars[-1].bar_timestamp, ref_ts)
            if latest_age > age_policy.max_quote_age_seconds:
                raise QuoteConsistencyError(
                    f"Latest OHLCV bar age ({latest_age}s) exceeds max_series_age_seconds "
                    f"({age_policy.max_quote_age_seconds}s)."
                )

        observations = resolved_series.to_price_observations(use_adjusted_close=use_adjusted_close)
        price_series_input = HistoricalPriceSeriesInput(
            prices=tuple(obs.price for obs in observations),
            equally_spaced_confirmed=True,
        )
        return calculate_historical_var_es(
            target,
            spot_price=spot_price,
            leg_contexts=leg_contexts,
            historical_prices_or_returns=price_series_input,
            config=config,
            allow_stale_contexts=allow_stale_contexts,
        )

    def evaluate_strategy_scenarios_from_chain(
        self,
        strategy: Strategy,
        *,
        time_to_expirations: Mapping[date, Decimal | int | str],
        risk_free_rates: Mapping[date, Decimal | int | str] | Decimal | int | str,
        chain: OptionChainSnapshot | None = None,
        symbol: str | None = None,
        expiration_date: date | None = None,
        use_cache: bool = True,
        reference_timestamp: datetime | None = None,
        price_source: QuotePriceSource | None = None,
        iv_config: ImpliedVolatilityConfig | None = None,
        allow_stale_quotes: bool = False,
        max_quote_age_seconds: Decimal | int | str | None = None,
        shock: ScenarioShockSpec | None = None,
        grid_spec: ScenarioGridSpec | None = None,
        include_taylor_attribution: bool = True,
    ) -> ChainScenarioAnalysisResult:
        """Resolve exact Strategy legs from an OptionChainSnapshot and evaluate Phase 8 risk."""
        if not isinstance(strategy, Strategy):
            raise DomainValidationError("strategy must be a Strategy instance.")
        if not isinstance(time_to_expirations, Mapping) or not time_to_expirations:
            raise MissingRiskMarketDataError(
                "time_to_expirations must be a non-empty mapping of expiration_date to T."
            )
        if shock is None and grid_spec is None:
            raise DomainValidationError(
                "At least one of shock or grid_spec must be supplied for scenario evaluation."
            )
        if shock is not None and not isinstance(shock, ScenarioShockSpec):
            raise RiskValidationError("shock must be a ScenarioShockSpec instance or None.")
        if grid_spec is not None and not isinstance(grid_spec, ScenarioGridSpec):
            raise RiskValidationError("grid_spec must be a ScenarioGridSpec instance or None.")
        _validate_strict_bool_arg(use_cache, "use_cache")
        _validate_strict_bool_arg(allow_stale_quotes, "allow_stale_quotes")
        _validate_strict_bool_arg(include_taylor_attribution, "include_taylor_attribution")

        if price_source is not None and not isinstance(price_source, QuotePriceSource):
            raise DomainValidationError("price_source must be a QuotePriceSource enum or None.")
        if price_source == QuotePriceSource.EXPLICIT:
            raise QuoteConsistencyError(
                "price_source='EXPLICIT' cannot be used with MarketQuote-backed option chains."
            )
        if iv_config is not None and not isinstance(iv_config, ImpliedVolatilityConfig):
            raise DomainValidationError(
                "iv_config must be an ImpliedVolatilityConfig instance or None."
            )
        eff_source = price_source or QuotePriceSource.MID

        if chain is not None:
            if not isinstance(chain, OptionChainSnapshot):
                raise DomainValidationError("chain must be an OptionChainSnapshot instance.")
            if expiration_date is not None:
                raise DomainValidationError(
                    "Cannot specify expiration_date when a pre-resolved "
                    "OptionChainSnapshot is given."
                )
            if symbol is not None:
                norm = normalize_trading_symbol(symbol, "symbol")
                if norm != chain.underlying.symbol:
                    raise DomainValidationError(
                        f"Supplied symbol '{norm}' does not match chain.underlying.symbol "
                        f"'{chain.underlying.symbol}'."
                    )
            resolved_chain = chain
        else:
            if symbol is None:
                raise DomainValidationError("symbol is required when chain is omitted.")
            resolved_chain = self.get_option_chain(
                symbol,
                expiration_date=expiration_date,
                use_cache=use_cache,
                reference_timestamp=reference_timestamp,
            )

        if resolved_chain.underlying.asset_id != strategy.underlying_asset_id:
            raise RiskConsistencyError(
                f"OptionChainSnapshot underlying_asset_id '{resolved_chain.underlying.asset_id}' "
                f"does not match strategy underlying_asset_id '{strategy.underlying_asset_id}'."
            )
        if resolved_chain.underlying.currency != strategy.currency:
            raise CurrencyMismatchError(
                f"OptionChainSnapshot currency '{resolved_chain.underlying.currency}' does not "
                f"match strategy currency '{strategy.currency}'."
            )

        spot = _validate_underlying_quote_for_analytics(
            resolved_chain.underlying_quote,
            valuation_timestamp=resolved_chain.valuation_timestamp,
            allow_stale_quotes=allow_stale_quotes,
            max_quote_age_seconds=max_quote_age_seconds,
        )

        # Resolve per-expiry inputs without fabricating missing expirations or rates.
        uniform_rate: Decimal | None = None
        if not isinstance(risk_free_rates, Mapping):
            uniform_rate = coerce_strict_decimal(risk_free_rates, "risk_free_rates")

        matched_entries: list[OptionChainEntry] = []
        iv_results: list[ImpliedVolatilityResult] = []
        leg_contexts: list[LegMarketContext] = []

        for idx, leg in enumerate(strategy.legs):
            contract = leg.contract
            validate_european_contract(contract)

            coord = (contract.option_type, contract.expiration_date, contract.strike_price)
            matches = [
                entry
                for entry in resolved_chain.entries
                if (
                    entry.contract.option_type,
                    entry.contract.expiration_date,
                    entry.contract.strike_price,
                )
                == coord
            ]
            if not matches:
                raise MissingRiskMarketDataError(
                    f"No exact option chain entry found for leg {idx} coordinate "
                    f"({contract.option_type.value}, {contract.expiration_date.isoformat()}, "
                    f"strike={contract.strike_price})."
                )
            if len(matches) > 1:
                raise RiskConsistencyError(
                    f"Ambiguous option chain entries ({len(matches)}) for leg {idx} coordinate "
                    f"{coord}."
                )
            entry = matches[0]
            if entry.contract.underlying_asset_id != contract.underlying_asset_id:
                raise RiskConsistencyError(
                    f"Matched chain entry for leg {idx} has underlying_asset_id "
                    f"'{entry.contract.underlying_asset_id}' != '{contract.underlying_asset_id}'."
                )
            if entry.contract.currency != contract.currency:
                raise CurrencyMismatchError(
                    f"Matched chain entry for leg {idx} currency '{entry.contract.currency}' "
                    f"!= '{contract.currency}'."
                )
            if entry.contract.exercise_style != contract.exercise_style:
                raise UnsupportedContractError(
                    f"Matched chain entry for leg {idx} has exercise_style "
                    f"'{entry.contract.exercise_style.value}' != '{contract.exercise_style.value}'."
                )
            if entry.contract.settlement_type != contract.settlement_type:
                entry_st = (
                    entry.contract.settlement_type.value
                    if entry.contract.settlement_type is not None
                    else None
                )
                leg_st = (
                    contract.settlement_type.value if contract.settlement_type is not None else None
                )
                raise RiskConsistencyError(
                    f"Matched chain entry for leg {idx} has settlement_type "
                    f"{entry_st!r} != {leg_st!r}."
                )
            if entry.contract.multiplier != contract.multiplier:
                raise RiskConsistencyError(
                    f"Matched chain entry for leg {idx} has multiplier "
                    f"'{entry.contract.multiplier}' != '{contract.multiplier}'."
                )

            _validate_market_quote_for_analytics(
                entry.quote,
                role_label=f"Option leg {idx}",
                valuation_timestamp=resolved_chain.valuation_timestamp,
                allow_stale_quotes=allow_stale_quotes,
                max_quote_age_seconds=max_quote_age_seconds,
            )
            option_price = _extract_quote_price_for_source(entry.quote, eff_source, leg_index=idx)

            exp_date = contract.expiration_date
            if exp_date not in time_to_expirations:
                raise MissingRiskMarketDataError(
                    f"time_to_expirations is missing entry for leg {idx} expiration_date "
                    f"{exp_date.isoformat()}."
                )
            t_exp = time_to_expirations[exp_date]

            if isinstance(risk_free_rates, Mapping):
                if exp_date not in risk_free_rates:
                    raise MissingRiskMarketDataError(
                        f"risk_free_rates is missing entry for leg {idx} expiration_date "
                        f"{exp_date.isoformat()}."
                    )
                r_val: Decimal | int | str = risk_free_rates[exp_date]
            else:
                assert uniform_rate is not None
                r_val = uniform_rate

            # Always invert IV strictly via OptionsLab Phase 6 engine (never use provider_iv).
            iv_res = calculate_implied_volatility(
                option_type=contract.option_type,
                market_price=option_price,
                spot_price=spot,
                strike_price=contract.strike_price,
                time_to_expiration=t_exp,
                risk_free_rate=r_val,
                config=iv_config,
            )

            matched_entries.append(entry)
            iv_results.append(iv_res)
            leg_contexts.append(
                LegMarketContext(
                    contract_id=contract.contract_id,
                    time_to_expiration=iv_res.time_to_expiration,
                    risk_free_rate=iv_res.risk_free_rate,
                    volatility=iv_res.implied_volatility,
                    data_quality=entry.quote.quality_status,
                    source=f"{entry.quote.source}:{eff_source.value}",
                )
            )

        contexts_tuple = tuple(leg_contexts)
        strategy_greeks = calculate_strategy_greeks(
            strategy,
            spot_price=spot,
            leg_contexts=contexts_tuple,
            allow_stale_contexts=allow_stale_quotes,
        )

        scenario_res: ScenarioEvaluationResult | None = None
        if shock is not None:
            scenario_res = evaluate_strategy_scenario(
                strategy,
                spot_price=spot,
                leg_contexts=contexts_tuple,
                shock=shock,
                allow_stale_contexts=allow_stale_quotes,
                include_taylor_attribution=include_taylor_attribution,
            )

        grid_res: ScenarioGridResult | None = None
        if grid_spec is not None:
            grid_res = evaluate_strategy_scenario_grid(
                strategy,
                spot_price=spot,
                leg_contexts=contexts_tuple,
                grid_spec=grid_spec,
                allow_stale_contexts=allow_stale_quotes,
                include_taylor_attribution=include_taylor_attribution,
            )

        return ChainScenarioAnalysisResult(
            underlying_symbol=resolved_chain.underlying.symbol,
            valuation_timestamp=resolved_chain.valuation_timestamp,
            spot_price=spot,
            price_source=eff_source,
            matched_entries=tuple(matched_entries),
            implied_volatilities=tuple(iv_results),
            leg_contexts=contexts_tuple,
            strategy_greeks=strategy_greeks,
            scenario_result=scenario_res,
            grid_result=grid_res,
        )


def validate_strict_ts(value: datetime, field_name: str) -> datetime:
    """Validate and normalize a UTC timestamp for service queries."""
    return validate_utc_timestamp(value, field_name)
