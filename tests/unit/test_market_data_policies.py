"""Unit tests for Stage 7.2 market-data retry, timeout, rate-limit, and staleness policies."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from core.enums import DataQualityStatus
from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuoteConsistencyError,
    SymbolNotFoundError,
)
from core.models.market import MarketQuote
from market_data.policies import (
    RateLimitPolicy,
    RetryPolicy,
    SlidingWindowRateLimiter,
    StalenessPolicy,
    TimeoutPolicy,
)

_REF_TS = datetime(2026, 6, 18, 16, 0, tzinfo=UTC)
_TZ_PLUS5 = timezone(timedelta(hours=5))


class _FakeClock:
    """Deterministic thread-safe simulated monotonic clock and sleep driver."""

    def __init__(self, initial: float = 100.0) -> None:
        self._lock = threading.Lock()
        self.now = initial
        self.sleeps: list[float] = []

    def clock(self) -> float:
        with self._lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.now += seconds


class TestRetryPolicy:
    """Verify RetryPolicy validation, bounded delays, and failure classification."""

    def test_valid_retry_policy_and_bounded_exponential_backoff(self) -> None:
        policy = RetryPolicy(
            max_attempts=4,
            initial_backoff_seconds=Decimal("0.5"),
            max_backoff_seconds=Decimal("3"),
            backoff_multiplier=Decimal("2"),
        )
        assert policy.compute_delay_seconds(1) == Decimal("0.5")
        assert policy.compute_delay_seconds(2) == Decimal("1.0")
        assert policy.compute_delay_seconds(3) == Decimal("2.0")
        assert policy.compute_delay_seconds(4) == Decimal("3")  # capped at max_backoff_seconds

        # Retry-After respected but strictly bounded by max_backoff_seconds
        rl_small = ProviderRateLimitError("rl", retry_after_seconds=Decimal("1.5"))
        rl_huge = ProviderRateLimitError("rl", retry_after_seconds=Decimal("60"))
        assert policy.compute_delay_seconds(1, rl_small) == Decimal("1.5")
        assert policy.compute_delay_seconds(1, rl_huge) == Decimal("3")

        with pytest.raises(ValidationError):
            policy.max_attempts = 5  # type: ignore[misc]

    def test_retry_policy_rejects_invalid_configurations(self) -> None:
        for bad_kwargs in (
            {"max_attempts": 0},
            {"max_attempts": True},
            {"initial_backoff_seconds": Decimal("-0.1")},
            {"initial_backoff_seconds": 0.5},
            {"initial_backoff_seconds": Decimal("5"), "max_backoff_seconds": Decimal("2")},
            {"backoff_multiplier": Decimal("0.5")},
            {"respect_retry_after": 1},
            {"retryable_exceptions": (ProviderAuthenticationError,)},
            {"retryable_exceptions": (SymbolNotFoundError,)},
            {"retryable_exceptions": (ProviderDataNormalizationError,)},
            {"retryable_exceptions": (ValueError,)},
        ):
            with pytest.raises(ValidationError):
                RetryPolicy(**bad_kwargs)

    def test_execute_retries_transient_errors_and_never_retries_permanent_errors(self) -> None:
        fake = _FakeClock()
        policy = RetryPolicy(
            max_attempts=3,
            initial_backoff_seconds=Decimal("0.5"),
            max_backoff_seconds=Decimal("2"),
            backoff_multiplier=Decimal("2"),
        )

        attempts = 0

        def flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ProviderTimeoutError("timeout")
            if attempts == 2:
                raise ProviderRateLimitError("rl", retry_after_seconds=Decimal("1.25"))
            return "ok"

        assert policy.execute(flaky, sleep_fn=fake.sleep) == "ok"
        assert attempts == 3
        assert fake.sleeps == [0.5, 1.25]

        # Exhausting max_attempts re-raises the final transient error
        fail_count = 0

        def always_unavailable() -> str:
            nonlocal fail_count
            fail_count += 1
            raise ProviderUnavailableError("down")

        with pytest.raises(ProviderUnavailableError):
            policy.execute(always_unavailable, sleep_fn=fake.sleep)
        assert fail_count == 3

        # Non-retryable errors fail immediately on attempt 1
        for exc in (
            ProviderAuthenticationError("bad key"),
            SymbolNotFoundError("missing"),
            ProviderDataNormalizationError("bad json"),
            DomainValidationError("invalid"),
        ):
            calls = 0

            def fail_once(err: Exception = exc) -> str:
                nonlocal calls
                calls += 1
                raise err

            with pytest.raises(type(exc)):
                policy.execute(fail_once, sleep_fn=fake.sleep)
            assert calls == 1


class TestTimeoutAndRateLimitPolicies:
    """Verify TimeoutPolicy, RateLimitPolicy, and thread-safe SlidingWindowRateLimiter."""

    def test_timeout_policy_validation(self) -> None:
        tp = TimeoutPolicy(
            connect_timeout_seconds=Decimal("2"),
            read_timeout_seconds=Decimal("10"),
            total_timeout_seconds=Decimal("15"),
        )
        assert tp.total_timeout_seconds == Decimal("15")

        for bad in (
            {"connect_timeout_seconds": Decimal("0")},
            {"read_timeout_seconds": 5.0},
            {"total_timeout_seconds": Decimal("1")},  # < connect
            {
                "connect_timeout_seconds": Decimal("2"),
                "read_timeout_seconds": Decimal("10"),
                "total_timeout_seconds": Decimal("8"),
            },  # < read
        ):
            with pytest.raises(ValidationError):
                TimeoutPolicy(**bad)

    def test_rate_limiter_deterministic_timing_and_concurrency(self) -> None:
        fake = _FakeClock(initial=0.0)
        policy = RateLimitPolicy(max_requests=2, window_seconds=Decimal("10"))
        limiter = SlidingWindowRateLimiter(policy, clock_fn=fake.clock, sleep_fn=fake.sleep)

        assert limiter.policy == policy
        assert limiter.try_acquire() is True
        assert limiter.acquire() == 0.0
        assert limiter.try_acquire() is False

        # Third request at t=0 must wait 10.0s until oldest timestamp expires
        slept = limiter.acquire()
        assert slept == 10.0
        assert fake.clock() == 10.0
        assert fake.sleeps == [10.0]

        # Concurrent acquisition stress test across threads with simulated clock
        conc_clock = _FakeClock(initial=0.0)
        conc_limiter = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=3, window_seconds=Decimal("1")),
            clock_fn=conc_clock.clock,
            sleep_fn=conc_clock.sleep,
        )
        acquired_at: list[float] = []
        rec_lock = threading.Lock()

        def worker() -> None:
            conc_limiter.acquire()
            with rec_lock:
                acquired_at.append(conc_clock.clock())

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(worker) for _ in range(9)]
            for fut in futures:
                fut.result()

        assert len(acquired_at) == 9
        # In any half-open window [t, t + 1.0), at most 3 requests may be admitted
        acquired_at.sort()
        for idx, t in enumerate(acquired_at):
            in_window = [x for x in acquired_at[idx:] if x < t + 1.0]
            assert len(in_window) <= 3

        with pytest.raises(ValidationError):
            RateLimitPolicy(max_requests=0, window_seconds=Decimal("1"))
        with pytest.raises(ValidationError):
            RateLimitPolicy(max_requests=True, window_seconds=Decimal("1"))
        with pytest.raises(ValidationError):
            RateLimitPolicy(max_requests=1, window_seconds=Decimal("0"))

        # M-01: extreme Decimal window_seconds & non-finite/invalid clock readings rejected
        for extreme_window in (Decimal("1e-400"), Decimal("1e400")):
            with pytest.raises(DomainValidationError, match="finite positive float"):
                SlidingWindowRateLimiter(
                    RateLimitPolicy(max_requests=1, window_seconds=extreme_window)
                )
        for bad_clock in (float("nan"), float("inf"), float("-inf"), True, "bad"):
            bad_limiter = SlidingWindowRateLimiter(
                RateLimitPolicy(max_requests=1, window_seconds=Decimal("1")),
                clock_fn=lambda v=bad_clock: v,  # type: ignore[misc]
                sleep_fn=fake.sleep,
            )
            with pytest.raises(DomainValidationError, match="clock_fn"):
                bad_limiter.try_acquire()
            with pytest.raises(DomainValidationError, match="clock_fn"):
                bad_limiter.acquire()

        # M-03: oversized integer clock reading (10**10000) rejected without adding timestamps
        huge_int_limiter = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=1, window_seconds=Decimal("1")),
            clock_fn=lambda: 10**10000,
            sleep_fn=fake.sleep,
        )
        with pytest.raises(DomainValidationError, match="overflows finite float"):
            huge_int_limiter.try_acquire()
        with pytest.raises(DomainValidationError, match="overflows finite float"):
            huge_int_limiter.acquire()
        assert len(huge_int_limiter._timestamps) == 0


class TestStalenessPolicy:
    """Verify StalenessPolicy age boundaries, future rejection, and quality statuses."""

    def test_staleness_boundaries_and_quality_rules(self) -> None:
        policy = StalenessPolicy(max_quote_age_seconds=Decimal("30"))
        exact_boundary = MarketQuote(
            instrument_id="SPY",
            bid=Decimal("100"),
            ask=Decimal("101"),
            quote_timestamp=_REF_TS - timedelta(seconds=30),
            source="MOCK",
            currency="USD",
            quality_status=DataQualityStatus.VALID,
        )
        assert policy.evaluate_age_seconds(
            datetime(2026, 6, 18, 20, 59, 30, tzinfo=_TZ_PLUS5), _REF_TS
        ) == Decimal("30")
        assert policy.is_acceptable(exact_boundary, reference_timestamp=_REF_TS) is True

        too_old = exact_boundary.model_copy(
            update={"quote_timestamp": _REF_TS - timedelta(seconds=30, microseconds=1)}
        )
        assert policy.is_acceptable(too_old, reference_timestamp=_REF_TS) is False
        with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
            policy.validate_quote(too_old, reference_timestamp=_REF_TS)

        # Future quote rejected
        future_q = exact_boundary.model_copy(
            update={"quote_timestamp": _REF_TS + timedelta(microseconds=1)}
        )
        with pytest.raises(QuoteConsistencyError, match="future"):
            policy.validate_quote(future_q, reference_timestamp=_REF_TS)

        # Quality statuses: STALE / INDICATIVE gated; SUSPECT / PARTIAL always rejected
        stale_q = exact_boundary.model_copy(update={"quality_status": DataQualityStatus.STALE})
        ind_q = exact_boundary.model_copy(update={"quality_status": DataQualityStatus.INDICATIVE})
        sus_q = exact_boundary.model_copy(update={"quality_status": DataQualityStatus.SUSPECT})
        part_q = exact_boundary.model_copy(update={"quality_status": DataQualityStatus.PARTIAL})

        assert policy.is_acceptable(stale_q, reference_timestamp=_REF_TS) is False
        assert policy.is_acceptable(ind_q, reference_timestamp=_REF_TS) is False
        assert policy.is_acceptable(sus_q, reference_timestamp=_REF_TS) is False
        assert policy.is_acceptable(part_q, reference_timestamp=_REF_TS) is False

        permissive = StalenessPolicy(
            max_quote_age_seconds=Decimal("30"),
            allow_stale_quotes=True,
            allow_indicative_quotes=True,
        )
        assert permissive.is_acceptable(stale_q, reference_timestamp=_REF_TS) is True
        assert permissive.is_acceptable(ind_q, reference_timestamp=_REF_TS) is True
        assert permissive.is_acceptable(sus_q, reference_timestamp=_REF_TS) is False
        assert permissive.is_acceptable(part_q, reference_timestamp=_REF_TS) is False
