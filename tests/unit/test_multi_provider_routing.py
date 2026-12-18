"""Offline tests for Stage 7.4.5 multi-provider routing, failover, provenance, and cache."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    TradingSessionStatus,
)
from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    ProviderCapabilities,
    UnderlyingQuote,
)
from market_data.cache import InMemoryMarketDataCache
from market_data.instruments import InstrumentRegistry, UnsupportedInstrumentError
from market_data.policies import RetryPolicy, StalenessPolicy, TimeoutPolicy
from market_data.protocols import ClosableMarketDataProvider, MarketDataProvider
from market_data.providers import (
    AngelOneMarketDataProvider,
    AngelOneSessionProvider,
    MockMarketDataProvider,
    UpstoxMarketDataProvider,
    normalize_angelone_instruments,
    normalize_upstox_instruments,
)
from market_data.routing import FailoverEvent, FailoverMarketDataProvider, FailoverPolicy
from market_data.service import MarketDataService, TimeoutAwareMarketDataProvider

_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)


def _sbin_asset() -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NSE_EQ|INE062A01020",
        symbol="SBIN",
        display_name="STATE BANK OF INDIA",
        category=AssetCategory.EQUITY,
        currency="INR",
        exchange="NSE",
    )


def _mock_quote(source: str, price: str) -> UnderlyingQuote:
    asset = _sbin_asset()
    return UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id=asset.asset_id,
            last_price=Decimal(price),
            quote_timestamp=_NOW,
            source=source,
            currency="INR",
            quality_status=DataQualityStatus.VALID,
        ),
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.REAL_TIME,
        retrieved_at=_NOW,
    )


def _mock_series(source: str) -> HistoricalOHLCVSeries:
    asset = _sbin_asset()
    return HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_DAY,
        bars=(
            OHLCVBar(
                instrument_id=asset.asset_id,
                bar_timestamp=_NOW,
                interval=BarInterval.ONE_DAY,
                open=Decimal("780"),
                high=Decimal("790"),
                low=Decimal("778"),
                close=Decimal("786"),
                volume=Decimal("1000"),
                currency="INR",
                source=source,
            ),
        ),
        source=source,
        retrieved_at=_NOW,
    )


class TestFailoverRouterCoreAndValidation:
    """Verify construction, capability routing, failover rules, and provenance."""

    def test_validation_guards_prevent_loops_and_duplicates(self) -> None:
        m1 = MockMarketDataProvider(provider_id="mock-a")
        m2 = MockMarketDataProvider(provider_id="mock-a")
        with pytest.raises(DomainValidationError, match="at least one"):
            FailoverMarketDataProvider([])
        with pytest.raises(DomainValidationError, match="Duplicate provider_id"):
            FailoverMarketDataProvider([m1, m2])

        router_inner = FailoverMarketDataProvider([m1])
        with pytest.raises(DomainValidationError, match="Nested"):
            FailoverMarketDataProvider([router_inner])
        with pytest.raises(ValidationError, match="must not be included"):
            FailoverPolicy(failover_exceptions=(ProviderDataNormalizationError,))

    def test_primary_success_transient_failover_provenance_and_both_failing(self) -> None:
        primary = MockMarketDataProvider(
            provider_id="upstox",
            assets={"SBIN": _sbin_asset()},
            underlying_quotes={"SBIN": _mock_quote("upstox", "785.00")},
            ohlcv_series={("SBIN", BarInterval.ONE_DAY): _mock_series("upstox")},
        )
        secondary = MockMarketDataProvider(
            provider_id="angelone",
            assets={"SBIN": _sbin_asset()},
            underlying_quotes={"SBIN": _mock_quote("angelone", "786.25")},
            ohlcv_series={("SBIN", BarInterval.ONE_DAY): _mock_series("angelone")},
        )
        events: list[FailoverEvent] = []
        router = FailoverMarketDataProvider(
            [primary, secondary],
            on_failover=events.append,
            utc_now_fn=lambda: _NOW,
        )
        assert isinstance(router, MarketDataProvider)
        assert isinstance(router, ClosableMarketDataProvider)
        assert isinstance(router, TimeoutAwareMarketDataProvider)

        # Primary succeeds cleanly without touching secondary
        q1 = router.get_underlying_quote("SBIN")
        assert q1.quote.source == "upstox"
        assert q1.quote.last_price == Decimal("785.00")
        assert router.last_failover_event is not None
        assert router.last_failover_event.did_failover is False
        assert events == []
        assert secondary.call_count("get_underlying_quote") == 0

        # Eligible transient failures trigger read-only failover to secondary & preserve provenance
        for transient_exc in (
            ProviderUnavailableError("503 down"),
            ProviderTimeoutError("read timeout"),
            ProviderRateLimitError("429 throttle"),
        ):
            primary.set_outcomes("get_underlying_quote", [transient_exc])
            q_fb = router.get_underlying_quote("SBIN")
            assert q_fb.quote.source == "angelone"
            assert q_fb.quote.last_price == Decimal("786.25")
            last_ev = router.last_failover_event
            assert last_ev is not None
            assert last_ev.did_failover is True
            assert last_ev.selected_provider_id == "angelone"
            assert last_ev.attempted_providers == ("upstox", "angelone")
            assert last_ev.failed_attempts == (("upstox", type(transient_exc).__name__),)

        assert len(events) == 3

        # Non-retryable errors MUST NOT trigger failover
        prev_sec_calls = secondary.call_count("get_underlying_quote")
        for non_retry_exc in (
            ProviderAuthenticationError("bad token"),
            SymbolNotFoundError("not listed"),
            ProviderDataNormalizationError("corrupt payload"),
            UnsupportedInstrumentError("bad instrument"),
            DomainValidationError("bad input"),
        ):
            primary.set_outcomes("get_underlying_quote", [non_retry_exc])
            with pytest.raises(type(non_retry_exc)):
                router.get_underlying_quote("SBIN")
        assert secondary.call_count("get_underlying_quote") == prev_sec_calls

        # Both failing preserves original primary exception context (__cause__ links secondary)
        primary.set_outcomes("get_underlying_quote", [ProviderTimeoutError("primary timed out")])
        secondary.set_outcomes("get_underlying_quote", [ProviderUnavailableError("secondary 503")])
        with pytest.raises(ProviderTimeoutError, match="primary timed out") as exc_info:
            router.get_underlying_quote("SBIN")
        assert isinstance(exc_info.value.__cause__, ProviderUnavailableError)
        # Retry loop prevention: each provider invoked once per routed call
        assert secondary.call_count("get_underlying_quote") == prev_sec_calls + 1

        # Explicit policy opt-in allows auth/not-found failover and strict capability non-skip
        opt_in_router = FailoverMarketDataProvider(
            [primary, secondary],
            policy=FailoverPolicy(
                failover_on_auth_error=True,
                failover_on_symbol_not_found=True,
                skip_unsupported_capability=False,
            ),
            utc_now_fn=lambda: _NOW,
        )
        primary.set_outcomes("get_underlying_quote", [ProviderAuthenticationError("expired")])
        q_auth_fb = opt_in_router.get_underlying_quote("SBIN")
        assert q_auth_fb.quote.source == "angelone"

        # Health check failover works identically
        primary.set_outcomes("health_check", [ProviderUnavailableError("503")])
        h = router.health_check()
        assert h.provider_id == "angelone"

    def test_capability_routing_deadline_exhaustion_and_live_http_providers(self) -> None:
        # Realistic offline integration of AngelOne (primary) + Upstox (secondary) via MockTransport
        angel_rows = [
            {
                "token": "99926000",
                "symbol": "Nifty 50",
                "name": "NIFTY",
                "expiry": "",
                "strike": "0.000000",
                "lotsize": "1",
                "instrumenttype": "AMXIDX",
                "exch_seg": "NSE",
                "tick_size": "0.000000",
            }
        ]
        angel_reg = InstrumentRegistry()
        angel_reg.replace_all(
            normalize_angelone_instruments(angel_rows, default_currency="INR").records
        )

        upstox_rows = [
            {
                "segment": "NSE_INDEX",
                "exchange": "NSE",
                "instrument_type": "INDEX",
                "instrument_key": "NSE_INDEX|Nifty 50",
                "trading_symbol": "Nifty 50",
                "short_name": "NIFTY",
                "exchange_token": "26000",
            }
        ]
        upstox_reg = InstrumentRegistry()
        upstox_reg.replace_all(
            normalize_upstox_instruments(upstox_rows, default_currency="INR").records
        )

        angel = AngelOneMarketDataProvider(
            registry=angel_reg,
            session_provider=AngelOneSessionProvider(api_key="k1", jwt_token="j1"),
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(503, json={"status": False, "errorcode": "AB1004"})
            ),
            utc_now_fn=lambda: _NOW,
        )

        def _upstox_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v2/option/chain":
                return httpx.Response(200, json={"status": "success", "data": []})
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "NSE_INDEX|Nifty 50": {
                            "instrument_token": "NSE_INDEX|Nifty 50",
                            "timestamp": "1774000800000",
                            "last_price": 24150.25,
                        }
                    },
                },
            )

        upstox = UpstoxMarketDataProvider(
            registry=upstox_reg,
            access_token="u1",
            http_backend=httpx.MockTransport(_upstox_handler),
            option_exercise_style=ExerciseStyle.EUROPEAN,
            utc_now_fn=lambda: _NOW,
        )

        router = FailoverMarketDataProvider([angel, upstox], utc_now_fn=lambda: _NOW)
        quote = router.get_underlying_quote("NIFTY")
        assert quote.quote.source == "upstox"
        assert quote.quote.last_price == Decimal("24150.25")

        # Option-chain skips AngelOne (supports_option_chains=False) and calls Upstox,
        # which raises SymbolNotFoundError when registry lacks NIFTY options for that expiry
        with pytest.raises(SymbolNotFoundError):
            router.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26))
        # Ensure AngelOne did not crash or block option chain routing with ProviderUnavailableError

        # Deadline exhaustion prevents calling secondary after clock exceeds total budget
        clock_val = 0.0

        def _advancing_clock() -> float:
            return clock_val

        p_fast_b = MockMarketDataProvider(
            provider_id="fast-b",
            underlying_quotes={"SBIN": _mock_quote("fast-b", "790")},
        )

        class _SlowFailingMock(MockMarketDataProvider):
            def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
                nonlocal clock_val
                clock_val = 2.0
                raise ProviderUnavailableError(f"slow 503 for {symbol}")

        p_timed = _SlowFailingMock(provider_id="timed-primary")

        deadline_router = FailoverMarketDataProvider(
            [p_timed, p_fast_b],
            default_timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("1"),
                total_timeout_seconds=Decimal("1.5"),
            ),
            clock_fn=_advancing_clock,
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            deadline_router.get_underlying_quote("SBIN")
        assert p_fast_b.call_count("get_underlying_quote") == 0

        # Post-return deadline overrun on primary MUST raise ProviderTimeoutError (no fallback)
        clock_val = 0.0

        class _SlowReturningMock(MockMarketDataProvider):
            def get_underlying_quote(self, _symbol: str) -> UnderlyingQuote:
                nonlocal clock_val
                clock_val = 2.0
                return _mock_quote(self.provider_id, "777")

        p_slow_ok = _SlowReturningMock(provider_id="slow-return")
        post_router = FailoverMarketDataProvider(
            [p_slow_ok, p_fast_b],
            default_timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("1"),
                read_timeout_seconds=Decimal("1"),
                total_timeout_seconds=Decimal("1.5"),
            ),
            clock_fn=_advancing_clock,
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(ProviderTimeoutError, match="total_timeout_seconds"):
            post_router.get_underlying_quote("SBIN")
        assert p_fast_b.call_count("get_underlying_quote") == 0

        # Router close() closes all child transports cleanly
        with router:
            assert not angel.is_closed
        assert angel.is_closed and upstox.is_closed and router.is_closed

    def test_cache_isolation_staleness_and_concurrency_with_service(self) -> None:
        p1 = MockMarketDataProvider(
            provider_id="upstox",
            assets={"SBIN": _sbin_asset()},
            underlying_quotes={"SBIN": _mock_quote("upstox", "780")},
        )
        p2 = MockMarketDataProvider(
            provider_id="angelone",
            assets={"SBIN": _sbin_asset()},
            underlying_quotes={"SBIN": _mock_quote("angelone", "785")},
        )
        router = FailoverMarketDataProvider([p1, p2], utc_now_fn=lambda: _NOW)
        shared_cache = InMemoryMarketDataCache[object]()

        svc_upstox = MarketDataService(p1, cache=shared_cache, utc_now_fn=lambda: _NOW)
        svc_angel = MarketDataService(p2, cache=shared_cache, utc_now_fn=lambda: _NOW)
        svc_router = MarketDataService(
            router,
            cache=shared_cache,
            retry_policy=RetryPolicy(max_attempts=1),
            staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("60")),
            utc_now_fn=lambda: _NOW,
        )

        # Distinct provider cache namespaces prevent cache collisions across providers
        assert svc_upstox.get_underlying_quote("SBIN").quote.source == "upstox"
        assert svc_angel.get_underlying_quote("SBIN").quote.source == "angelone"

        # Failover response retains true originating provenance ('angelone') in router cache
        p1.set_outcomes("get_underlying_quote", [ProviderUnavailableError("503")])
        routed_quote = svc_router.get_underlying_quote("SBIN")
        assert routed_quote.quote.source == "angelone"
        assert routed_quote.quote.last_price == Decimal("785")
        assert svc_upstox.get_underlying_quote("SBIN").quote.last_price == Decimal("780")

        # Stale cached fallback is rejected by StalenessPolicy cleanly
        with pytest.raises(Exception, match="age"):
            svc_router.get_underlying_quote(
                "SBIN",
                reference_timestamp=datetime(2026, 3, 20, 10, 5, 0, tzinfo=UTC),
            )

        # Concurrency across multiple threads
        with ThreadPoolExecutor(max_workers=4) as pool:
            vals = list(
                pool.map(
                    lambda _: svc_router.get_underlying_quote("SBIN", use_cache=False).quote.source,
                    range(8),
                )
            )
        assert all(src == "upstox" for src in vals)

    def test_historical_ohlcv_asset_failover_strict_skip_and_timeout_forwarding(self) -> None:
        # Provider 1 supports 1d only (no chains); Provider 2 supports default capabilities
        p1 = MockMarketDataProvider(
            provider_id="angelone",
            assets={"SBIN": _sbin_asset()},
            ohlcv_series={("SBIN", BarInterval.ONE_DAY): _mock_series("angelone")},
            capabilities=ProviderCapabilities(
                provider_id="angelone",
                display_name="Angel Mock",
                supported_asset_categories=(AssetCategory.EQUITY,),
                supports_historical_ohlcv=True,
                supports_underlying_quotes=True,
                supports_option_chains=False,
                supports_real_time=True,
                provides_delayed_quotes=False,
                supported_intervals=(BarInterval.ONE_DAY,),
                requires_api_key=True,
            ),
        )
        p2 = MockMarketDataProvider(
            provider_id="upstox",
            assets={"SBIN": _sbin_asset()},
            ohlcv_series={("SBIN", BarInterval.ONE_DAY): _mock_series("upstox")},
        )
        router = FailoverMarketDataProvider([p1, p2], utc_now_fn=lambda: _NOW)

        # Failover on get_underlying_asset preserves response cleanly
        p1.set_outcomes("get_underlying_asset", [ProviderUnavailableError("503")])
        assert router.get_underlying_asset("SBIN").symbol == "SBIN"
        assert router.last_failover_event is not None
        assert router.last_failover_event.selected_provider_id == "upstox"

        # Failover on get_historical_ohlcv preserves fallback series source
        p1.set_outcomes("get_historical_ohlcv", [ProviderTimeoutError("timeout")])
        bars = router.get_historical_ohlcv(
            "SBIN",
            interval=BarInterval.ONE_DAY,
            start=datetime(2026, 3, 18, 0, 0, tzinfo=UTC),
            end=_NOW,
        )
        assert bars.source == "upstox"
        assert bars.bars[0].close == Decimal("786")

        # skip_unsupported_capability=False sends option-chain request to primary first
        strict_router = FailoverMarketDataProvider(
            [p1, p2],
            policy=FailoverPolicy(skip_unsupported_capability=False),
            default_timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("2"),
                read_timeout_seconds=Decimal("4"),
                total_timeout_seconds=None,
            ),
            utc_now_fn=lambda: _NOW,
        )
        p1.set_outcomes(
            "get_option_chain",
            [ProviderUnavailableError("no chain on p1")],
        )
        with pytest.raises(SymbolNotFoundError):
            strict_router.get_option_chain("SBIN")
        assert p1.call_count("get_option_chain") == 1

    def test_deadline_bounded_child_lock_prevents_unbounded_wait(self) -> None:
        entered = threading.Event()
        release_t1 = threading.Event()

        class _SlowTimeoutAwareMock(MockMarketDataProvider):
            def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
                _ = policy

            def get_underlying_quote(self, _symbol: str) -> UnderlyingQuote:
                entered.set()
                release_t1.wait(timeout=3.0)
                return _mock_quote(self.provider_id, "781")

        primary_slow = _SlowTimeoutAwareMock(provider_id="slow-ta")
        backup = MockMarketDataProvider(
            provider_id="backup-ta",
            underlying_quotes={"SBIN": _mock_quote("backup-ta", "782")},
        )
        router = FailoverMarketDataProvider(
            [primary_slow, backup],
            default_timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("0.04"),
                read_timeout_seconds=Decimal("0.04"),
                total_timeout_seconds=Decimal("0.04"),
            ),
            utc_now_fn=lambda: _NOW,
        )

        def _run_slow_t1() -> UnderlyingQuote:
            router.apply_timeout_policy(
                TimeoutPolicy(
                    connect_timeout_seconds=Decimal("5"),
                    read_timeout_seconds=Decimal("5"),
                    total_timeout_seconds=Decimal("5"),
                )
            )
            return router.get_underlying_quote("SBIN")

        with ThreadPoolExecutor(max_workers=2) as pool:
            t1 = pool.submit(_run_slow_t1)
            assert entered.wait(timeout=2.0)
            with pytest.raises(ProviderTimeoutError, match="timed out waiting for provider lock"):
                router.get_underlying_quote("SBIN")
            assert backup.call_count("get_underlying_quote") == 0
            release_t1.set()
            res1 = t1.result(timeout=3.0)
        assert res1.quote.source == "slow-ta"
