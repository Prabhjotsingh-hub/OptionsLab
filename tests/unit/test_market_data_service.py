"""Unit tests for Stage 7.3 MarketDataService, caching, policies, and secrets."""

from __future__ import annotations

import gc
import logging
import threading
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from config.logging_config import StructuredLogFormatter, redact_sensitive_text
from config.settings import AppSettings, load_settings
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import (
    ConfigurationError,
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuoteConsistencyError,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from market_data.cache import InMemoryMarketDataCache
from market_data.policies import (
    RateLimitPolicy,
    RetryPolicy,
    SlidingWindowRateLimiter,
    StalenessPolicy,
    TimeoutPolicy,
)
from market_data.protocols import MarketDataProvider
from market_data.providers.mock import MockMarketDataProvider
from market_data.service import (
    _MAX_UNOWNED_NON_WEAKREF_LOCKS,
    _NON_WEAKREF_PROVIDER_LOCKS,
    _UNOWNED_NON_WEAKREF_LOCKS,
    _WEAK_ID_PROVIDER_LOCKS,
    MarketDataService,
    TimeoutAwareMarketDataProvider,
    _get_provider_timeout_lock,
)

_T0 = datetime(2026, 6, 16, 20, 0, tzinfo=UTC)
_T1 = datetime(2026, 6, 17, 20, 0, tzinfo=UTC)
_RETRIEVED = datetime(2026, 6, 18, 16, 0, tzinfo=UTC)


def _build_service_fixtures() -> tuple[
    UnderlyingAsset,
    HistoricalOHLCVSeries,
    UnderlyingQuote,
    OptionChainSnapshot,
]:
    asset = UnderlyingAsset(
        asset_id="asset-spy-001",
        symbol="SPY",
        display_name="SPDR S&P 500 ETF Trust",
        category=AssetCategory.ETF,
        currency="USD",
        exchange="ARCX",
    )
    b1 = OHLCVBar(
        instrument_id=asset.asset_id,
        bar_timestamp=_T0,
        interval=BarInterval.ONE_DAY,
        open=Decimal("535"),
        high=Decimal("538"),
        low=Decimal("534"),
        close=Decimal("537"),
        volume=Decimal("1000"),
        currency="USD",
        source="MOCK",
    )
    b2 = OHLCVBar(
        instrument_id=asset.asset_id,
        bar_timestamp=_T1,
        interval=BarInterval.ONE_DAY,
        open=Decimal("537"),
        high=Decimal("542"),
        low=Decimal("536"),
        close=Decimal("541"),
        volume=Decimal("1200"),
        currency="USD",
        source="MOCK",
    )
    series = HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_DAY,
        bars=(b1, b2),
        source="MOCK",
        retrieved_at=_RETRIEVED,
    )
    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id=asset.asset_id,
            bid=Decimal("540.00"),
            ask=Decimal("540.20"),
            last_price=Decimal("540.10"),
            quote_timestamp=_RETRIEVED - timedelta(seconds=5),
            source="MOCK",
            currency="USD",
            quality_status=DataQualityStatus.VALID,
        ),
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.REAL_TIME,
        retrieved_at=_RETRIEVED,
    )
    c1 = OptionContract(
        contract_id="c-sep-540",
        underlying_asset_id=asset.asset_id,
        option_type=OptionType.CALL,
        strike_price=Decimal("540"),
        expiration_date=date(2026, 9, 18),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("100"),
        currency="USD",
    )
    e1 = OptionChainEntry(
        contract=c1,
        quote=MarketQuote(
            instrument_id=c1.contract_id,
            bid=Decimal("12.10"),
            ask=Decimal("12.30"),
            quote_timestamp=_RETRIEVED - timedelta(seconds=5),
            source="MOCK",
            currency="USD",
            quality_status=DataQualityStatus.VALID,
        ),
    )
    chain = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq,
        valuation_timestamp=_RETRIEVED - timedelta(seconds=5),
        retrieved_at=_RETRIEVED,
        entries=(e1,),
        source="MOCK",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    return asset, series, uq, chain


class TestMarketDataService:
    """Verify MarketDataService caching, staleness, retries, concurrency, and errors."""

    def test_caching_key_dimensions_and_invalidation(self) -> None:
        asset, series, uq, chain = _build_service_fixtures()
        provider = MockMarketDataProvider(
            assets={"SPY": asset},
            ohlcv_series={("SPY", BarInterval.ONE_DAY): series},
            underlying_quotes={"SPY": uq},
            option_chains={("SPY", None): chain},
        )
        svc = MarketDataService(
            provider,
            cache=InMemoryMarketDataCache(),
            utc_now_fn=lambda: _RETRIEVED,
        )

        # Repeated calls hit cache
        assert svc.get_underlying_asset("spy") == asset
        assert svc.get_underlying_asset("SPY") == asset
        assert provider.call_count("get_underlying_asset") == 1

        # Distinct OHLCV windows do not collide in cache
        s_full = svc.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T0, end=_T1)
        s_sub = svc.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T1, end=_T1)
        assert len(s_full.bars) == 2
        assert len(s_sub.bars) == 1
        assert provider.call_count("get_historical_ohlcv") == 2

        # Quote caching hit
        assert svc.get_underlying_quote("SPY") == uq
        assert svc.get_underlying_quote("SPY") == uq
        assert provider.call_count("get_underlying_quote") == 1

        # Distinct option chain expirations do not collide, and repeated calls hit cache
        _ = svc.get_option_chain("SPY")
        _ = svc.get_option_chain("SPY")
        _ = svc.get_option_chain("SPY", expiration_date=date(2026, 9, 18))
        assert provider.call_count("get_option_chain") == 2

        # Invalidate symbol clears all 6 cached entries for SPY (asset, 2 ohlcv, quote, 2 chains)
        removed = svc.invalidate_symbol("SPY")
        assert removed == 6
        _ = svc.get_underlying_asset("SPY")
        assert provider.call_count("get_underlying_asset") == 2

        svc.clear_cache()
        _ = svc.get_underlying_asset("SPY")
        assert provider.call_count("get_underlying_asset") == 3

    def test_staleness_policy_blocks_and_never_caches_stale_quotes(self) -> None:
        asset, _, uq, _ = _build_service_fixtures()
        stale_uq = uq.model_copy(
            update={
                "quote": uq.quote.model_copy(
                    update={"quote_timestamp": _RETRIEVED - timedelta(seconds=120)}
                )
            }
        )
        provider = MockMarketDataProvider(
            assets={"SPY": asset}, underlying_quotes={"SPY": stale_uq}
        )
        cache: InMemoryMarketDataCache[object] = InMemoryMarketDataCache()
        svc = MarketDataService(
            provider,
            cache=cache,
            staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("30")),
            utc_now_fn=lambda: _RETRIEVED,
        )

        with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
            svc.get_underlying_quote("SPY")
        assert len(cache) == 0

        # Stale entry inside OptionChainSnapshot is also rejected and never cached
        _, _, uq_fresh, chain_fresh = _build_service_fixtures()
        stale_entry = chain_fresh.entries[0].model_copy(
            update={
                "quote": chain_fresh.entries[0].quote.model_copy(
                    update={"quote_timestamp": _RETRIEVED - timedelta(seconds=120)}
                )
            }
        )
        stale_chain = chain_fresh.model_copy(update={"entries": (stale_entry,)})
        chain_provider = MockMarketDataProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq_fresh},
            option_chains={("SPY", None): stale_chain},
        )
        chain_cache: InMemoryMarketDataCache[object] = InMemoryMarketDataCache()
        chain_svc = MarketDataService(
            chain_provider,
            cache=chain_cache,
            staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("30")),
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(QuoteConsistencyError, match="exceeds max_quote_age_seconds"):
            chain_svc.get_option_chain("SPY")
        assert len(chain_cache) == 0

    def test_retry_rate_limit_and_faulty_provider_translation(self) -> None:
        asset, _, uq, _ = _build_service_fixtures()
        provider = MockMarketDataProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
            scripted_outcomes={
                "get_underlying_quote": [
                    ProviderRateLimitError("rl", retry_after_seconds=Decimal("0.5")),
                    None,
                ],
                "get_underlying_asset": [ProviderAuthenticationError("bad key")],
            },
        )
        sleeps: list[float] = []
        now = 0.0

        def fake_clock() -> float:
            return now

        def fake_sleep(sec: float) -> None:
            nonlocal now
            sleeps.append(sec)
            now += sec

        limiter = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=5, window_seconds=Decimal("1")),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
        )
        svc = MarketDataService(
            provider,
            retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=Decimal("0.1")),
            rate_limiter=limiter,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        assert svc.get_underlying_quote("SPY") == uq
        assert sleeps == [0.5]

        with pytest.raises(ProviderAuthenticationError):
            svc.get_underlying_asset("SPY")

        class _BrokenProvider(MockMarketDataProvider):
            def health_check(self) -> object:  # type: ignore[override]
                return {"not": "a-model"}

        broken_svc = MarketDataService(_BrokenProvider())  # type: ignore[arg-type]
        with pytest.raises(ProviderDataNormalizationError, match="ProviderHealthStatus"):
            broken_svc.health_check()

        # Constructor & query validation rejections
        with pytest.raises(DomainValidationError, match="MarketDataProvider"):
            MarketDataService("not-a-provider")  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="MarketDataCache"):
            MarketDataService(provider, cache={})  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="RetryPolicy"):
            MarketDataService(provider, retry_policy="bad")  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError, match="start"):
            svc.get_historical_ohlcv("SPY", interval=BarInterval.ONE_DAY, start=_T1, end=_T0)

    def test_concurrent_service_access_thread_safety(self) -> None:
        asset, series, uq, chain = _build_service_fixtures()
        provider = MockMarketDataProvider(
            assets={"SPY": asset},
            ohlcv_series={("SPY", BarInterval.ONE_DAY): series},
            underlying_quotes={"SPY": uq},
            option_chains={("SPY", None): chain},
        )
        svc = MarketDataService(provider, utc_now_fn=lambda: _RETRIEVED)

        def worker() -> UnderlyingQuote:
            _ = svc.get_underlying_asset("SPY")
            return svc.get_underlying_quote("SPY")

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = [fut.result() for fut in [pool.submit(worker) for _ in range(12)]]
        assert all(res == uq for res in results)
        assert provider.call_count("get_underlying_asset") == 1
        assert provider.call_count("get_underlying_quote") == 1


class TestMarketDataCredentialSecurity:
    """Verify market-data API keys use SecretStr and are redacted everywhere."""

    def test_market_data_secrets_excluded_and_redacted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        secret_key = "mk_live_super_secret_api_key_999"
        secret_val = "mk_secret_token_xyz_888"
        monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_PROVIDER", "upstox")
        monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_API_KEY", secret_key)
        monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_API_SECRET", secret_val)

        settings = load_settings()
        assert settings.market_data_provider == "upstox"
        assert settings.market_data_api_key is not None
        assert settings.market_data_api_key.get_secret_value() == secret_key
        assert secret_key not in repr(settings)
        assert secret_val not in str(settings)
        summary = settings.safe_display_summary()
        assert secret_key not in str(summary)
        assert secret_val not in str(summary)

        # Logging redactor strips API keys/secrets
        raw_log = f"provider failed with api_key={secret_key} and api_secret={secret_val}"
        redacted = redact_sensitive_text(raw_log)
        assert secret_key not in redacted
        assert secret_val not in redacted

        fmt = StructuredLogFormatter()
        rec = logging.LogRecord(
            name="optionslab.market_data",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg=raw_log,
            args=(),
            exc_info=None,
        )
        formatted = fmt.format(rec)
        assert secret_key not in formatted
        assert secret_val not in formatted

        # Invalid settings never leak secret in ConfigurationError traceback
        monkeypatch.setenv("OPTIONSLAB_MARKET_DATA_TIMEOUT_SECONDS", "0")
        with pytest.raises(ConfigurationError) as exc_info:
            load_settings()
        tb_str = "".join(traceback.format_exception(exc_info.value))
        assert secret_key not in tb_str
        assert secret_val not in tb_str

        with pytest.raises(ValidationError):
            AppSettings(_env_file=None, market_data_provider="   ")


class TestTimeoutAndSharedCacheRemediation:
    """Verify Stage 7.3 M-01 TimeoutPolicy enforcement and shared-cache invalidation."""

    def test_timeout_policy_enforcement_retries_rate_limit_and_cache_safety(self) -> None:
        asset, _, uq, _ = _build_service_fixtures()
        now = 0.0
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now

        def fake_sleep(sec: float) -> None:
            nonlocal now
            sleeps.append(sec)
            now += sec

        class _TimeoutAwareMockProvider(MockMarketDataProvider):
            def __init__(self, call_duration: float = 0.0, **kwargs: object) -> None:
                super().__init__(**kwargs)  # type: ignore[arg-type]
                self.applied_policies: list[TimeoutPolicy] = []
                self.call_duration = call_duration

            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                self.applied_policies.append(policy)

            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                nonlocal now
                active = self.applied_policies[-1]
                if self.call_duration > float(active.read_timeout_seconds):
                    now += float(active.read_timeout_seconds)
                    raise ProviderTimeoutError("simulated read timeout")
                now += self.call_duration
                return super().get_underlying_quote(symbol)

        # 1. Provider completes within timeout and populates cache
        p_ok = _TimeoutAwareMockProvider(
            call_duration=0.2,
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        assert isinstance(p_ok, TimeoutAwareMarketDataProvider)
        cache_ok: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_ok = MarketDataService(
            p_ok,
            cache=cache_ok,
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2"),
                total_timeout_seconds=Decimal("5"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        assert svc_ok.get_underlying_quote("SPY") == uq
        assert len(p_ok.applied_policies) == 1
        assert len(cache_ok) == 1

        # 2. Provider exceeds read_timeout_seconds -> retries until total_timeout_seconds exhausted,
        # never sleeps past total budget, and never populates cache
        now = 0.0
        sleeps.clear()
        p_slow = _TimeoutAwareMockProvider(
            call_duration=3.0,
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_fail: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_fail = MarketDataService(
            p_slow,
            cache=cache_fail,
            retry_policy=RetryPolicy(
                max_attempts=4,
                initial_backoff_seconds=Decimal("1"),
                max_backoff_seconds=Decimal("4"),
            ),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("1.5"),
                total_timeout_seconds=Decimal("2"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError):
            svc_fail.get_underlying_quote("SPY")
        assert len(cache_fail) == 0
        # 1st attempt took 1.5s; backoff=1.0s would exceed remaining 0.5s budget -> aborted
        assert sleeps == []

        # 3. Rate-limit wait exceeding total_timeout_seconds aborts before calling provider
        now = 0.0
        sleeps.clear()
        limiter = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=1, window_seconds=Decimal("5")),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
        )
        assert limiter.try_acquire() is True  # consume slot at t=0
        p_rl = _TimeoutAwareMockProvider(
            call_duration=0.1,
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_rl: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_rl = MarketDataService(
            p_rl,
            cache=cache_rl,
            rate_limiter=limiter,
            retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=Decimal("0")),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2"),
                total_timeout_seconds=Decimal("3"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            svc_rl.get_underlying_quote("SPY")
        assert sleeps == []
        assert now == 0.0
        assert len(p_rl.applied_policies) == 0
        assert len(cache_rl) == 0

    def test_end_to_end_timeout_budget_enforcement(self) -> None:
        asset, _, uq, _ = _build_service_fixtures()
        now = 0.0
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now

        def fake_sleep(sec: float) -> None:
            nonlocal now
            sleeps.append(sec)
            now += sec

        class _ConfigurableMockProvider(MockMarketDataProvider):
            def __init__(
                self,
                *,
                durations: list[float],
                failures_before_success: int = 0,
                **kwargs: object,
            ) -> None:
                super().__init__(**kwargs)  # type: ignore[arg-type]
                self.applied_policies: list[TimeoutPolicy] = []
                self.durations = list(durations)
                self.failures_before_success = failures_before_success
                self.calls = 0

            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                self.applied_policies.append(policy)

            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                nonlocal now
                idx = min(self.calls, len(self.durations) - 1)
                self.calls += 1
                now += self.durations[idx]
                if self.calls <= self.failures_before_success:
                    raise ProviderUnavailableError("transient failure")
                return super().get_underlying_quote(symbol)

        # B. Rate-limit wait within budget succeeds and forwards remaining budget
        now = 0.0
        sleeps.clear()
        limiter_ok = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=1, window_seconds=Decimal("1")),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
        )
        assert limiter_ok.try_acquire() is True
        p_ok = _ConfigurableMockProvider(
            durations=[0.2],
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_ok: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_ok = MarketDataService(
            p_ok,
            cache=cache_ok,
            rate_limiter=limiter_ok,
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2.5"),
                total_timeout_seconds=Decimal("3"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        assert svc_ok.get_underlying_quote("SPY") == uq
        assert sleeps == [1.0]
        assert now == pytest.approx(1.2)
        assert p_ok.applied_policies[-1].total_timeout_seconds == Decimal("2.0")
        assert p_ok.applied_policies[-1].read_timeout_seconds == Decimal("2.0")
        assert len(cache_ok) == 1

        # C. Provider returns valid result AFTER total deadline -> rejected & not cached
        now = 0.0
        sleeps.clear()
        p_late = _ConfigurableMockProvider(
            durations=[3.5],
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_late: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_late = MarketDataService(
            p_late,
            cache=cache_late,
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("3"),
                total_timeout_seconds=Decimal("3"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            svc_late.get_underlying_quote("SPY")
        assert p_late.calls == 1
        assert len(cache_late) == 0

        # D & E. Shared deadline across rate-limit wait + transient failure + retry backoff
        now = 0.0
        sleeps.clear()
        limiter_retry = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=1, window_seconds=Decimal("1")),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
        )
        assert limiter_retry.try_acquire() is True
        p_retry_ok = _ConfigurableMockProvider(
            durations=[0.5, 0.2],
            failures_before_success=1,
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_retry: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_retry_ok = MarketDataService(
            p_retry_ok,
            cache=cache_retry,
            rate_limiter=limiter_retry,
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_backoff_seconds=Decimal("1"),
                max_backoff_seconds=Decimal("2"),
            ),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2"),
                total_timeout_seconds=Decimal("3"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        assert svc_retry_ok.get_underlying_quote("SPY") == uq
        # 1.0s rate-limit wait + 0.5s 1st call + 1.0s backoff + 0.2s 2nd call = 2.7s < 3.0s
        assert sleeps == [1.0, 1.0]
        assert now == pytest.approx(2.7)
        assert len(cache_retry) == 1

        # E2. Remaining budget smaller than next retry backoff aborts without sleeping
        now = 0.0
        sleeps.clear()
        limiter_abort = SlidingWindowRateLimiter(
            RateLimitPolicy(max_requests=1, window_seconds=Decimal("1")),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
        )
        assert limiter_abort.try_acquire() is True
        p_retry_abort = _ConfigurableMockProvider(
            durations=[0.5, 0.2],
            failures_before_success=2,
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_abort: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_retry_abort = MarketDataService(
            p_retry_abort,
            cache=cache_abort,
            rate_limiter=limiter_abort,
            retry_policy=RetryPolicy(
                max_attempts=3,
                initial_backoff_seconds=Decimal("1.5"),
                max_backoff_seconds=Decimal("4"),
            ),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2"),
                total_timeout_seconds=Decimal("2.5"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            svc_retry_abort.get_underlying_quote("SPY")
        # 1.0s rate-limit wait + 0.5s call leaves 1.0s < 1.5s backoff -> aborted before retry sleep
        assert sleeps == [1.0]
        assert p_retry_abort.calls == 1
        assert len(cache_abort) == 0

        # F1. Boundary: provider completes exactly at deadline (remaining == 0.0) -> timed out
        now = 0.0
        sleeps.clear()
        p_exact = _ConfigurableMockProvider(
            durations=[1.0],
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_exact: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=fake_clock)
        svc_exact = MarketDataService(
            p_exact,
            cache=cache_exact,
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("1"),
                total_timeout_seconds=Decimal("1"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            svc_exact.get_underlying_quote("SPY")
        assert len(cache_exact) == 0

        # F1b. Boundary: remaining budget is zero at retry backoff (backoff == 0.0) -> timed out
        now = 0.0
        sleeps.clear()
        p_zero_rem = _ConfigurableMockProvider(
            durations=[1.0],
            failures_before_success=1,
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        svc_zero_rem = MarketDataService(
            p_zero_rem,
            cache=cache_exact,
            retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=Decimal("0")),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("1"),
                total_timeout_seconds=Decimal("1"),
            ),
            clock_fn=fake_clock,
            sleep_fn=fake_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            svc_zero_rem.get_underlying_quote("SPY")
        assert sleeps == []
        assert p_zero_rem.calls == 1
        assert len(cache_exact) == 0

        # F2. Boundary: invalid/non-finite clock reading raises DomainValidationError
        svc_bad_clock = MarketDataService(
            p_exact,
            clock_fn=lambda: float("nan"),
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(DomainValidationError, match="finite"):
            svc_bad_clock.get_underlying_quote("SPY")

    def test_concurrent_timeout_policy_isolation_and_recovery(self) -> None:
        asset, _, uq, _ = _build_service_fixtures()
        telemetry_lock = threading.Lock()
        thread_clocks: dict[int, float] = {}
        post_start_offsets: dict[int, float] = {}
        events: list[tuple[str, Decimal | None]] = []
        observations: list[tuple[TimeoutPolicy | None, TimeoutPolicy | None]] = []

        def thread_clock() -> float:
            tid = threading.get_ident()
            with telemetry_lock:
                val = thread_clocks.get(tid, 0.0)
                offset = post_start_offsets.pop(tid, 0.0)
                if offset:
                    thread_clocks[tid] = val + offset
                return val

        def thread_sleep(sec: float) -> None:
            tid = threading.get_ident()
            with telemetry_lock:
                thread_clocks[tid] = thread_clocks.get(tid, 0.0) + sec

        req1_entered = threading.Event()
        req1_release = threading.Event()

        class _SharedTimeoutAwareProvider(MockMarketDataProvider):
            def __init__(self, **kwargs: object) -> None:
                super().__init__(**kwargs)  # type: ignore[arg-type]
                self.active_policy: TimeoutPolicy | None = None
                self.durations_by_tid: dict[int, float] = {}
                self.block_first_tid: int | None = None

            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                with telemetry_lock:
                    self.active_policy = policy
                    events.append(("apply", policy.total_timeout_seconds))

            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                tid = threading.get_ident()
                with telemetry_lock:
                    policy_at_entry = self.active_policy
                    events.append(
                        (
                            "enter",
                            policy_at_entry.total_timeout_seconds if policy_at_entry else None,
                        )
                    )
                    should_block = self.block_first_tid == tid
                if should_block:
                    req1_entered.set()
                    assert req1_release.wait(timeout=5.0)
                with telemetry_lock:
                    duration = self.durations_by_tid.get(tid, 0.1)
                    thread_clocks[tid] = thread_clocks.get(tid, 0.0) + duration
                    policy_at_exit = self.active_policy
                    observations.append((policy_at_entry, policy_at_exit))
                    events.append(
                        ("exit", policy_at_exit.total_timeout_seconds if policy_at_exit else None)
                    )
                return super().get_underlying_quote(symbol)

        # A. Concurrent requests on ONE MarketDataService with different remaining budgets
        provider_a = _SharedTimeoutAwareProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        svc_single = MarketDataService(
            provider_a,
            cache=InMemoryMarketDataCache(clock_fn=thread_clock),
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("5"),
                total_timeout_seconds=Decimal("5"),
            ),
            clock_fn=thread_clock,
            sleep_fn=thread_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )

        def _run_single_req(pre_elapsed: float, *, block: bool) -> UnderlyingQuote:
            tid = threading.get_ident()
            with telemetry_lock:
                thread_clocks[tid] = 0.0
                if pre_elapsed > 0.0:
                    post_start_offsets[tid] = pre_elapsed
                provider_a.durations_by_tid[tid] = 0.2
                if block:
                    provider_a.block_first_tid = tid
            return svc_single.get_underlying_quote("SPY", use_cache=False)

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut1 = pool.submit(_run_single_req, 0.0, block=True)
            assert req1_entered.wait(timeout=5.0)
            # Simulate second request with only 3.0s remaining budget (pre_elapsed=2.0s)
            fut2 = pool.submit(_run_single_req, 2.0, block=False)
            req1_release.set()
            assert fut1.result(timeout=5.0) == uq
            assert fut2.result(timeout=5.0) == uq

        assert len(observations) == 2
        assert all(entry == exit_ for entry, exit_ in observations)
        assert observations[0][0] is not None
        assert observations[0][0].total_timeout_seconds == Decimal("5.0")
        assert observations[1][0] is not None
        assert observations[1][0].total_timeout_seconds == Decimal("3.0")
        assert events == [
            ("apply", Decimal("5.0")),
            ("enter", Decimal("5.0")),
            ("exit", Decimal("5.0")),
            ("apply", Decimal("3.0")),
            ("enter", Decimal("3.0")),
            ("exit", Decimal("3.0")),
        ]

        # B & C. Concurrent requests across TWO MarketDataService instances sharing ONE provider
        events.clear()
        observations.clear()
        req1_entered.clear()
        req1_release.clear()

        provider_b = _SharedTimeoutAwareProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
        )
        cache_a: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=thread_clock)
        cache_b: InMemoryMarketDataCache[object] = InMemoryMarketDataCache(clock_fn=thread_clock)
        svc_a = MarketDataService(
            provider_b,
            cache=cache_a,
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("4"),
                total_timeout_seconds=Decimal("5"),
            ),
            clock_fn=thread_clock,
            sleep_fn=thread_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )
        svc_b = MarketDataService(
            provider_b,
            cache=cache_b,
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2"),
                total_timeout_seconds=Decimal("2"),
            ),
            clock_fn=thread_clock,
            sleep_fn=thread_sleep,
            utc_now_fn=lambda: _RETRIEVED,
        )

        def _run_service_req(
            svc: MarketDataService, *, block: bool, duration: float
        ) -> UnderlyingQuote:
            tid = threading.get_ident()
            with telemetry_lock:
                thread_clocks[tid] = 0.0
                provider_b.durations_by_tid[tid] = duration
                if block:
                    provider_b.block_first_tid = tid
            return svc.get_underlying_quote("SPY")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(_run_service_req, svc_a, block=True, duration=0.3)
            assert req1_entered.wait(timeout=5.0)
            fut_b = pool.submit(_run_service_req, svc_b, block=False, duration=0.4)
            req1_release.set()
            assert fut_a.result(timeout=5.0) == uq
            assert fut_b.result(timeout=5.0) == uq

        assert len(cache_a) == 1
        assert len(cache_b) == 1
        assert observations[0][0] is not None and observations[0][0] == observations[0][1]
        assert observations[1][0] is not None and observations[1][0] == observations[1][1]
        assert observations[0][0].total_timeout_seconds == Decimal("5.0")
        assert observations[1][0].total_timeout_seconds == Decimal("2.0")
        assert events == [
            ("apply", Decimal("5.0")),
            ("enter", Decimal("5.0")),
            ("exit", Decimal("5.0")),
            ("apply", Decimal("2.0")),
            ("enter", Decimal("2.0")),
            ("exit", Decimal("2.0")),
        ]

        # D & E. Late result on one service raises ProviderTimeoutError, does not cache,
        # releases provider lock cleanly, and does not corrupt subsequent requests.
        events.clear()
        observations.clear()
        provider_b.block_first_tid = None
        svc_a.clear_cache()
        svc_b.clear_cache()

        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            _run_service_req(svc_b, block=False, duration=2.5)
        assert len(cache_b) == 0

        # Subsequent request on svc_a succeeds with its own 5.0s policy
        assert _run_service_req(svc_a, block=False, duration=0.2) == uq
        assert len(cache_a) == 1
        assert observations[-1][0] is not None
        assert observations[-1][0].total_timeout_seconds == Decimal("5.0")

    def test_provider_lock_acquisition_respects_remaining_timeout_budget(self) -> None:
        asset, _, uq, _ = _build_service_fixtures()
        req_a_entered = threading.Event()
        req_a_release = threading.Event()
        telemetry_lock = threading.Lock()
        applied_tags: list[Decimal | None] = []
        quote_calls = 0

        class _SlowLockedProvider(MockMarketDataProvider):
            def __init__(self, **kwargs: object) -> None:
                super().__init__(**kwargs)  # type: ignore[arg-type]
                self.block_tid: int | None = None

            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                with telemetry_lock:
                    applied_tags.append(policy.total_timeout_seconds)

            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                nonlocal quote_calls
                with telemetry_lock:
                    quote_calls += 1
                    should_block = self.block_tid == threading.get_ident()
                if should_block:
                    req_a_entered.set()
                    assert req_a_release.wait(timeout=5.0)
                return super().get_underlying_quote(symbol)

        provider = _SlowLockedProvider(assets={"SPY": asset}, underlying_quotes={"SPY": uq})
        cache_a: InMemoryMarketDataCache[object] = InMemoryMarketDataCache()
        cache_b: InMemoryMarketDataCache[object] = InMemoryMarketDataCache()
        svc_a = MarketDataService(
            provider,
            cache=cache_a,
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("5"),
                total_timeout_seconds=Decimal("5"),
            ),
            utc_now_fn=lambda: _RETRIEVED,
        )
        svc_b = MarketDataService(
            provider,
            cache=cache_b,
            retry_policy=RetryPolicy(max_attempts=2, initial_backoff_seconds=Decimal("0")),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("0.05"),
                read_timeout_seconds=Decimal("0.05"),
                total_timeout_seconds=Decimal("0.05"),
            ),
            utc_now_fn=lambda: _RETRIEVED,
        )

        def _call_a() -> UnderlyingQuote:
            provider.block_tid = threading.get_ident()
            return svc_a.get_underlying_quote("SPY")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(_call_a)
            assert req_a_entered.wait(timeout=5.0)

            # Request B must time out waiting for the provider lock without waiting for A
            fut_b = pool.submit(svc_b.get_underlying_quote, "SPY")
            with pytest.raises(ProviderTimeoutError, match="shared provider lock"):
                fut_b.result(timeout=2.0)

            assert len(cache_b) == 0
            assert quote_calls == 1
            assert applied_tags == [Decimal("5")]

            # Releasing Request A completes A and leaves subsequent requests healthy
            req_a_release.set()
            assert fut_a.result(timeout=5.0) == uq

        assert len(cache_a) == 1
        provider.block_tid = None
        assert svc_b.get_underlying_quote("SPY") == uq
        assert len(cache_b) == 1

        # Post-acquisition deadline check: injected clock advancing past deadline raises before call
        calls_before = quote_calls
        clock_ticks = iter([0.0, 0.0, 1.5])  # start_t=0.0, pre_lock=0.0, post_lock=1.5 > 1.0
        svc_clock_jump = MarketDataService(
            provider,
            cache=InMemoryMarketDataCache(),
            retry_policy=RetryPolicy(max_attempts=1),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("0.5"),
                read_timeout_seconds=Decimal("1"),
                total_timeout_seconds=Decimal("1"),
            ),
            clock_fn=lambda: next(clock_ticks),
            utc_now_fn=lambda: _RETRIEVED,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            svc_clock_jump.get_underlying_quote("SPY")
        assert quote_calls == calls_before
        # Lock must have been released on the post-acquisition timeout exception
        assert svc_b.get_underlying_quote("SPY", use_cache=False) == uq

    def test_provider_lock_registry_unhashable_non_weakref_concurrency_and_gc(self) -> None:
        asset, _, uq, chain = _build_service_fixtures()
        telemetry_lock = threading.Lock()

        class _UnhashableProvider(MockMarketDataProvider):
            __hash__ = None  # type: ignore[assignment]

            def __init__(self, **kwargs: object) -> None:
                super().__init__(**kwargs)  # type: ignore[arg-type]
                self.entered = threading.Event()
                self.release = threading.Event()
                self.block_tid: int | None = None
                self.active_policy: TimeoutPolicy | None = None
                self.pairs: list[tuple[TimeoutPolicy | None, TimeoutPolicy | None]] = []

            def __eq__(self, other: object) -> bool:
                return self is other

            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                self.active_policy = policy

            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                entry = self.active_policy
                if self.block_tid == threading.get_ident():
                    self.entered.set()
                    assert self.release.wait(timeout=5.0)
                exit_ = self.active_policy
                with telemetry_lock:
                    self.pairs.append((entry, exit_))
                return super().get_underlying_quote(symbol)

        class _SlotsTimeoutProvider:
            __slots__ = (
                "_inner",
                "active_policy",
                "block_tid",
                "entered",
                "pairs",
                "release",
            )

            def __init__(self, inner: MockMarketDataProvider) -> None:
                self._inner = inner
                self.entered = threading.Event()
                self.release = threading.Event()
                self.block_tid: int | None = None
                self.active_policy: TimeoutPolicy | None = None
                self.pairs: list[tuple[TimeoutPolicy | None, TimeoutPolicy | None]] = []

            @property
            def provider_id(self) -> str:
                return self._inner.provider_id

            @property
            def capabilities(self) -> ProviderCapabilities:
                return self._inner.capabilities

            def health_check(self) -> ProviderHealthStatus:
                return self._inner.health_check()

            def get_underlying_asset(self, symbol: str) -> UnderlyingAsset:
                return self._inner.get_underlying_asset(symbol)

            def get_historical_ohlcv(
                self,
                symbol: str,
                *,
                interval: BarInterval,
                start: datetime,
                end: datetime,
            ) -> HistoricalOHLCVSeries:
                return self._inner.get_historical_ohlcv(
                    symbol, interval=interval, start=start, end=end
                )

            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                entry = self.active_policy
                if self.block_tid == threading.get_ident():
                    self.entered.set()
                    assert self.release.wait(timeout=5.0)
                exit_ = self.active_policy
                with telemetry_lock:
                    self.pairs.append((entry, exit_))
                return self._inner.get_underlying_quote(symbol)

            def get_option_chain(
                self,
                symbol: str,
                *,
                expiration_date: date | None = None,
            ) -> OptionChainSnapshot:
                return self._inner.get_option_chain(symbol, expiration_date=expiration_date)

            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                self.active_policy = policy

        # 1. Unhashable weak-referenceable provider: concurrent services + GC cleanup
        p_unhash = _UnhashableProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
            option_chains={("SPY", None): chain},
        )
        assert isinstance(p_unhash, MarketDataProvider)
        assert isinstance(p_unhash, TimeoutAwareMarketDataProvider)
        with pytest.raises(TypeError, match="unhashable"):
            hash(p_unhash)
        pid_unhash = id(p_unhash)

        svc_u1 = MarketDataService(
            p_unhash,
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("4"),
                total_timeout_seconds=Decimal("4"),
            ),
            utc_now_fn=lambda: _RETRIEVED,
        )
        svc_u2 = MarketDataService(
            p_unhash,
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("2"),
                total_timeout_seconds=Decimal("2"),
            ),
            utc_now_fn=lambda: _RETRIEVED,
        )
        assert pid_unhash in _WEAK_ID_PROVIDER_LOCKS

        def _run_u1(prov: _UnhashableProvider, svc: MarketDataService) -> UnderlyingQuote:
            prov.block_tid = threading.get_ident()
            return svc.get_underlying_quote("SPY")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_u1 = pool.submit(_run_u1, p_unhash, svc_u1)
            assert p_unhash.entered.wait(timeout=5.0)
            fut_u2 = pool.submit(svc_u2.get_underlying_quote, "SPY")
            p_unhash.release.set()
            assert fut_u1.result(timeout=5.0) == uq
            assert fut_u2.result(timeout=5.0) == uq

        assert len(p_unhash.pairs) == 2
        assert all(e == x for e, x in p_unhash.pairs)
        assert {e.total_timeout_seconds for e, _ in p_unhash.pairs if e is not None} == {
            Decimal("4"),
            Decimal("2"),
        }

        del fut_u1, fut_u2, svc_u1, svc_u2, p_unhash
        gc.collect()
        assert pid_unhash not in _WEAK_ID_PROVIDER_LOCKS

        # 2. Non-weak-referenceable provider: shared services, bounded lock wait, GC & bounded LRU
        base_mock = MockMarketDataProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
            option_chains={("SPY", None): chain},
        )
        p_slots = _SlotsTimeoutProvider(base_mock)
        assert isinstance(p_slots, MarketDataProvider)
        assert isinstance(p_slots, TimeoutAwareMarketDataProvider)
        with pytest.raises(TypeError, match="weak reference"):
            weakref.ref(p_slots)
        pid_slots = id(p_slots)

        svc_s1 = MarketDataService(
            p_slots,
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("4"),
                total_timeout_seconds=Decimal("4"),
            ),
            utc_now_fn=lambda: _RETRIEVED,
        )
        svc_s2 = MarketDataService(
            p_slots,
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("0.05"),
                read_timeout_seconds=Decimal("0.05"),
                total_timeout_seconds=Decimal("0.05"),
            ),
            utc_now_fn=lambda: _RETRIEVED,
        )
        assert pid_slots in _NON_WEAKREF_PROVIDER_LOCKS
        assert _get_provider_timeout_lock(p_slots) is _NON_WEAKREF_PROVIDER_LOCKS[pid_slots].lock

        def _run_s1(prov: _SlotsTimeoutProvider, svc: MarketDataService) -> UnderlyingQuote:
            prov.block_tid = threading.get_ident()
            return svc.get_underlying_quote("SPY")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_s1 = pool.submit(_run_s1, p_slots, svc_s1)
            assert p_slots.entered.wait(timeout=5.0)
            fut_s2 = pool.submit(svc_s2.get_underlying_quote, "SPY")
            with pytest.raises(ProviderTimeoutError, match="shared provider lock"):
                fut_s2.result(timeout=2.0)
            p_slots.release.set()
            assert fut_s1.result(timeout=5.0) == uq

        del fut_s1, fut_s2, svc_s1, svc_s2
        gc.collect()
        assert pid_slots not in _NON_WEAKREF_PROVIDER_LOCKS

        # 3. Concurrent registry access across all provider object shapes + bounded unowned LRU
        hashable_p = MockMarketDataProvider(assets={"SPY": asset})
        unhash_p = _UnhashableProvider(assets={"SPY": asset})
        slots_p = _SlotsTimeoutProvider(base_mock)
        targets: list[object] = [hashable_p, unhash_p, slots_p]
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(
                    lambda idx: _get_provider_timeout_lock(targets[idx % len(targets)]),
                    range(64),
                )
            )
        assert len({id(results[i]) for i in range(0, 64, 3)}) == 1
        assert len({id(results[i]) for i in range(1, 64, 3)}) == 1
        assert len({id(results[i]) for i in range(2, 64, 3)}) == 1

        unowned_objs = [_SlotsTimeoutProvider(base_mock) for _ in range(300)]
        for obj in unowned_objs:
            _get_provider_timeout_lock(obj)
        assert len(_UNOWNED_NON_WEAKREF_LOCKS) <= _MAX_UNOWNED_NON_WEAKREF_LOCKS

        del unhash_p
        gc.collect()

    def test_shared_cache_symbol_invalidation_across_service_instances(self) -> None:
        asset, _, uq, chain = _build_service_fixtures()
        provider = MockMarketDataProvider(
            assets={"SPY": asset},
            underlying_quotes={"SPY": uq},
            option_chains={("SPY", None): chain},
        )
        shared_cache: InMemoryMarketDataCache[object] = InMemoryMarketDataCache()
        svc_a = MarketDataService(provider, cache=shared_cache, utc_now_fn=lambda: _RETRIEVED)
        svc_b = MarketDataService(provider, cache=shared_cache, utc_now_fn=lambda: _RETRIEVED)

        assert svc_a.get_underlying_asset("SPY") == asset
        assert svc_b.get_underlying_quote("SPY") == uq
        assert svc_b.get_option_chain("SPY") == chain
        assert len(shared_cache) == 3

        # Invalidating via svc_a removes entries written by svc_b to the shared cache
        assert svc_a.invalidate_symbol("SPY") == 3
        assert len(shared_cache) == 0
