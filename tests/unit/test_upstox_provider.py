"""Comprehensive offline unit and adversarial tests for UpstoxMarketDataProvider (Stage 7.4.4)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from config.settings import AppSettings
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    ExerciseStyle,
    TradingSessionStatus,
)
from core.exceptions import (
    ConfigurationError,
    CurrencyMismatchError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from market_data.cache import InMemoryMarketDataCache
from market_data.instruments import (
    AmbiguousInstrumentError,
    InstrumentRegistry,
    UnsupportedInstrumentError,
)
from market_data.policies import RetryPolicy, StalenessPolicy, TimeoutPolicy
from market_data.protocols import ClosableMarketDataProvider, MarketDataProvider
from market_data.providers import (
    UPSTOX_API_BASE_URL,
    BearerAccessTokenProvider,
    HttpMarketDataTransport,
    UpstoxMarketDataProvider,
    load_upstox_instruments_json,
    normalize_upstox_instruments,
)
from market_data.service import MarketDataService, TimeoutAwareMarketDataProvider

_FIXTURE_PATH = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "market_data"
    / "upstox_nse_bod_sample.json"
)
_EVAL_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)  # 15:30 IST
_TEST_SECRET = "upstox_live_stage744_secret_token_987654321"


def _build_fixture_registry(
    *,
    reference_date: date | None = date(2026, 3, 20),
    default_currency: str | None = "INR",
) -> InstrumentRegistry:
    batch = load_upstox_instruments_json(
        _FIXTURE_PATH.read_bytes(),
        default_currency=default_currency,
        reference_date=reference_date,
    )
    reg = InstrumentRegistry()
    reg.replace_all(batch.records)
    return reg


def _sample_quote_payload(
    *,
    instrument_key: str = "NSE_INDEX|Nifty 50",
    response_key: str | None = None,
    last_price: float = 24150.25,
    timestamp: object = "1774000800000",  # 2026-03-20T10:00:00Z
    include_depth: bool = True,
) -> dict[str, object]:
    item: dict[str, object] = {
        "instrument_token": instrument_key,
        "timestamp": timestamp,
        "last_price": last_price,
        "volume": 0 if "INDEX" in instrument_key else 1250000,
        "prev_close_price": 24010.5,
        "ohlc": {
            "open": 24050.0,
            "high": 24200.0,
            "low": 24025.0,
            "close": 24150.25,
            "volume": 0,
            "ts": 1773978300000,
        },
    }
    if include_depth:
        item["depth"] = {
            "buy": [{"quantity": 150, "price": last_price - 0.25, "orders": 4}],
            "sell": [{"quantity": 225, "price": last_price + 0.25, "orders": 6}],
        }
    key = response_key or instrument_key
    return {"status": "success", "data": {key: item}}


def _sample_option_chain_payload(
    *,
    expiry: str = "2026-03-26",
    underlying_key: str = "NSE_INDEX|Nifty 50",
    spot: float = 24150.25,
) -> dict[str, object]:
    return {
        "status": "success",
        "data": [
            {
                "expiry": expiry,
                "pcr": 1.08,
                "strike_price": 24000,
                "underlying_key": underlying_key,
                "underlying_spot_price": spot,
                "call_options": {
                    "instrument_key": "NSE_FO|48101",
                    "market_data": {
                        "ltp": 245.5,
                        "volume": 180000,
                        "oi": 2500000,
                        "bid_price": 245.0,
                        "bid_qty": 150,
                        "ask_price": 246.0,
                        "ask_qty": 225,
                    },
                    "option_greeks": {
                        "vega": 12.5,
                        "theta": -18.25,
                        "gamma": 0.0008,
                        "delta": 0.62,
                        "iv": 13.8,
                        "pop": 58.0,
                    },
                },
                "put_options": {
                    "instrument_key": "NSE_FO|48102",
                    "market_data": {
                        "ltp": 88.25,
                        "volume": 140000,
                        "oi": 2100000,
                        "bid_price": 88.0,
                        "bid_qty": 300,
                        "ask_price": 88.5,
                        "ask_qty": 150,
                    },
                    "option_greeks": {
                        "vega": 12.1,
                        "theta": -16.75,
                        "gamma": 0.0007,
                        "delta": -0.38,
                        "iv": 14.4,
                    },
                },
            }
        ],
    }


class TestUpstoxProviderCoreOperations:
    """Verify protocol compliance, quote/OHLCV/option-chain retrieval, and settings factory."""

    def test_protocols_capabilities_and_from_settings(self) -> None:
        reg = _build_fixture_registry()
        observed_urls: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            observed_urls.append(str(request.url))
            assert request.headers["Authorization"] == f"Bearer {_TEST_SECRET}"
            assert request.headers["Accept"] == "application/json"
            if request.url.path == "/v2/market/status/NSE":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {"exchange": "NSE", "status": "NORMAL_OPEN"},
                    },
                )
            if request.url.path == "/v2/user/profile":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {"email": "secret@example.com", "is_active": True},
                    },
                )
            return httpx.Response(404, json={"status": "error"})

        settings = AppSettings(
            _env_file=None,
            market_data_provider="upstox",
            market_data_access_token=SecretStr(_TEST_SECRET),
            market_data_connect_timeout_seconds=3,
            market_data_timeout_seconds=12,
        )
        provider = UpstoxMarketDataProvider.from_settings(
            settings,
            registry=reg,
            http_backend=httpx.MockTransport(_handler),
            option_exercise_style=ExerciseStyle.EUROPEAN,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        assert isinstance(provider, MarketDataProvider)
        assert isinstance(provider, ClosableMarketDataProvider)
        assert isinstance(provider, TimeoutAwareMarketDataProvider)
        assert provider.capabilities.requires_api_key is True
        assert provider.capabilities.max_requests_per_minute == 500
        assert AssetCategory.INDEX in provider.capabilities.supported_asset_categories
        assert _TEST_SECRET not in repr(provider)
        assert _TEST_SECRET not in str(provider)

        with provider:
            health = provider.health_check()
            assert health.is_healthy is True
            assert health.checked_at == _EVAL_NOW
            assert "NORMAL_OPEN" in (health.message or "")
        assert provider.is_closed is True

        # User profile health mode does not leak user PII and checks is_active
        profile_provider = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_handler),
            health_check_mode="user_profile",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with profile_provider:
            prof_health = profile_provider.health_check()
            assert prof_health.is_healthy is True
            assert "secret@example.com" not in (prof_health.message or "")

        # Cannot build Upstox provider from mock settings
        mock_settings = AppSettings(_env_file=None, market_data_provider="mock")
        with pytest.raises(ConfigurationError, match="mock"):
            UpstoxMarketDataProvider.from_settings(mock_settings, registry=reg)

    def test_underlying_asset_and_quote_normalization(self) -> None:
        reg = _build_fixture_registry()

        def _handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/v3/market-quote/quotes"
            key = request.url.params["instrument_key"]
            if key == "NSE_EQ|INE002A01018":
                # Simulate Upstox segment:symbol response key with empty depth and ohlc.ts fallback
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "NSE_EQ:RELIANCE": {
                                "instrument_token": "NSE_EQ|INE002A01018",
                                "last_price": 2950.75,
                                "volume": 450000,
                                "prev_close_price": 2935.0,
                                "ohlc": {
                                    "open": 2940.0,
                                    "high": 2960.0,
                                    "low": 2938.0,
                                    "close": 2950.75,
                                    "ts": "2026-03-20T15:29:00+05:30",
                                },
                                "depth": {
                                    "buy": [{"quantity": 0, "price": 0, "orders": 0}],
                                    "sell": [{"quantity": 0, "price": 0, "orders": 0}],
                                },
                            }
                        },
                    },
                )
            return httpx.Response(200, json=_sample_quote_payload(instrument_key=key))

        # Default_exchange=None flags cross-exchange RELIANCE ambiguity
        unscoped = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_handler),
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(AmbiguousInstrumentError):
            unscoped.get_underlying_asset("RELIANCE")

        # Direct qualified key resolves unambiguously
        nse_rel = unscoped.get_underlying_quote("NSE_EQ|INE002A01018")
        assert nse_rel.asset.symbol == "RELIANCE"
        assert nse_rel.quote.last_price == Decimal("2950.75")
        assert nse_rel.quote.bid is None  # empty zero book not fabricated as bid=0
        assert nse_rel.quote.ask is None
        assert nse_rel.quote.quote_timestamp == datetime(2026, 3, 20, 9, 59, 0, tzinfo=UTC)
        assert nse_rel.session_status == TradingSessionStatus.UNKNOWN
        assert nse_rel.latency_class == DataLatencyClass.REAL_TIME

        # Exchange-scoped NIFTY resolution via alias -> NSE_INDEX|Nifty 50
        nse_only = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_handler),
            default_exchange="NSE",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        nifty_quote = nse_only.get_underlying_quote("NIFTY")
        assert nifty_quote.asset.asset_id == "NSE_INDEX|Nifty 50"
        assert nifty_quote.quote.bid == Decimal("24150.0")
        assert nifty_quote.quote.ask == Decimal("24150.5")
        assert isinstance(nifty_quote.quote.last_price, Decimal)

    def test_historical_ohlcv_v3_ist_boundaries_and_sorting(self) -> None:
        reg = _build_fixture_registry()
        seen_paths: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.raw_path.decode("ascii"))
            # Upstox returns newest-first candles in IST (+05:30), with optional out-of-window bar
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "candles": [
                            [
                                "2026-03-20T15:15:00+05:30",
                                24120.0,
                                24160.0,
                                24110.0,
                                24150.25,
                                1000,
                                0,
                            ],
                            [
                                "2026-03-19T15:15:00+05:30",
                                24000.0,
                                24130.0,
                                23990.0,
                                24120.0,
                                2000,
                                0,
                            ],
                            [
                                "2026-03-18T15:15:00+05:30",
                                23950.0,
                                24010.0,
                                23940.0,
                                24000.0,
                                1500,
                                0,
                            ],
                        ]
                    },
                },
            )

        provider = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_handler),
            default_exchange="NSE",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        # 2026-03-18T18:30:00Z == 2026-03-19T00:00:00+05:30 IST boundary
        start_utc = datetime(2026, 3, 18, 18, 30, 0, tzinfo=UTC)
        end_utc = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)
        series = provider.get_historical_ohlcv(
            "NIFTY",
            interval=BarInterval.ONE_DAY,
            start=start_utc,
            end=end_utc,
        )
        assert seen_paths == [
            "/v3/historical-candle/NSE_INDEX%7CNifty%2050/days/1/2026-03-20/2026-03-19"
        ]
        assert len(series.bars) == 2
        assert series.bars[0].bar_timestamp == datetime(2026, 3, 19, 9, 45, 0, tzinfo=UTC)
        assert series.bars[1].bar_timestamp == datetime(2026, 3, 20, 9, 45, 0, tzinfo=UTC)
        assert series.bars[0].adjusted_close is None

    def test_option_chain_explicit_and_multi_expiry_preserves_multiplier_and_greeks(self) -> None:
        reg = _build_fixture_registry()
        seen_params: list[tuple[str, str]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            exp = request.url.params["expiry_date"]
            seen_params.append((request.url.params["instrument_key"], exp))
            if exp == "2026-03-26":
                return httpx.Response(200, json=_sample_option_chain_payload(expiry=exp))
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "expiry": "2026-04-02",
                            "strike_price": 24500.5,
                            "underlying_key": "NSE_INDEX|Nifty 50",
                            "underlying_spot_price": 24150.25,
                            "call_options": {
                                "instrument_key": "NSE_FO|48201",
                                "market_data": {"ltp": 120.5, "volume": 50000, "oi": 900000},
                                "option_greeks": {"iv": 15.0, "delta": 0.35},
                            },
                            "put_options": None,
                        }
                    ],
                },
            )

        provider = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_handler),
            option_exercise_style=ExerciseStyle.EUROPEAN,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        # Explicit single expiry
        chain_mar = provider.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26))
        assert len(chain_mar.entries) == 2
        assert all(entry.contract.multiplier == Decimal("75") for entry in chain_mar.entries)
        assert chain_mar.entries[0].provider_implied_volatility == Decimal("13.8")
        assert chain_mar.entries[0].provider_rho is None

        # Omitted expiration_date resolves all active future expiries from InstrumentRegistry
        seen_params.clear()
        chain_all = provider.get_option_chain("NIFTY")
        assert seen_params == [
            ("NSE_INDEX|Nifty 50", "2026-03-26"),
            ("NSE_INDEX|Nifty 50", "2026-04-02"),
        ]
        assert chain_all.expirations() == (date(2026, 3, 26), date(2026, 4, 2))
        assert len(chain_all.entries) == 3


class TestUpstoxErrorHandlingSecurityAndAdversarialCases:
    """Verify HTTP error mapping, retries, token invalidation, non-fabrication, and redaction."""

    def test_missing_credentials_and_401_403_token_invalidation(self) -> None:
        reg = _build_fixture_registry()
        calls = 0

        def _should_not_send(_req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={})

        no_token_provider = UpstoxMarketDataProvider(
            registry=reg,
            access_token=None,
            http_backend=httpx.MockTransport(_should_not_send),
        )
        with pytest.raises(ProviderAuthenticationError, match="re-authentication"):
            no_token_provider.get_underlying_quote("NSE_EQ|INE002A01018")
        assert calls == 0

        # Expired / rejected token (HTTP 401 then UDAPI100050 on HTTP 400) invalidates held token
        for status_code, body in [
            (401, {"status": "error", "errors": [{"error_code": "UDAPI100050"}]}),
            (400, {"status": "error", "errors": [{"error_code": "UDAPI100050"}]}),
            (200, {"status": "error", "errors": [{"error_code": "UDAPI100050"}]}),
        ]:
            net_hits = 0

            def _auth_fail(
                _req: httpx.Request, code: int = status_code, b: object = body
            ) -> httpx.Response:
                nonlocal net_hits
                net_hits += 1
                return httpx.Response(code, json=b)

            auth = BearerAccessTokenProvider(_TEST_SECRET)
            p = UpstoxMarketDataProvider(
                registry=reg,
                token_provider=auth,
                http_backend=httpx.MockTransport(_auth_fail),
            )
            with pytest.raises(ProviderAuthenticationError):
                p.health_check()
            assert auth.has_token is False
            # Second call does not touch network until explicit token replacement
            with pytest.raises(ProviderAuthenticationError):
                p.health_check()
            assert net_hits == 1

        # HTTP 403 without token-invalid code raises ProviderAuthenticationError but preserves token
        auth_403 = BearerAccessTokenProvider(_TEST_SECRET)
        p403 = UpstoxMarketDataProvider(
            registry=reg,
            token_provider=auth_403,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(403, json={"status": "error"})
            ),
        )
        with pytest.raises(ProviderAuthenticationError, match="403"):
            p403.health_check()
        assert auth_403.has_token is True

    def test_http_404_429_5xx_retries_and_timeouts(self) -> None:
        reg = _build_fixture_registry()

        # 404 -> SymbolNotFoundError
        p404 = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(404, json={"status": "error"})
            ),
        )
        with pytest.raises(SymbolNotFoundError):
            p404.get_underlying_quote("NSE_INDEX|Nifty 50")

        # 429 with Retry-After followed by 503 followed by 200 recovered via MarketDataService
        attempts = 0
        sleeps: list[float] = []

        def _flaky(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "1.5"},
                    json={"status": "error", "errors": [{"error_code": "UDAPI10005"}]},
                )
            if attempts == 2:
                return httpx.Response(503, json={"status": "error"})
            return httpx.Response(200, json=_sample_quote_payload())

        p_flaky = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_flaky),
            default_exchange="NSE",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        svc = MarketDataService(
            p_flaky,
            retry_policy=RetryPolicy(
                max_attempts=3,
                initial_backoff_seconds=Decimal("0.25"),
                backoff_multiplier=Decimal("1"),
                respect_retry_after=True,
            ),
            sleep_fn=sleeps.append,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        quote = svc.get_underlying_quote("NIFTY")
        assert quote.quote.last_price == Decimal("24150.25")
        assert attempts == 3
        assert sleeps == [1.5, 0.25]

        # Connection errors & timeouts map to typed exceptions
        p_timeout = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("read timed out", request=r))
            ),
        )
        with pytest.raises(ProviderTimeoutError):
            p_timeout.health_check()

        p_conn = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda r: (_ for _ in ()).throw(httpx.ConnectError("dns failed", request=r))
            ),
        )
        with pytest.raises(ProviderUnavailableError):
            p_conn.health_check()

    @pytest.mark.parametrize(
        "bad_body",
        [
            b"{not-valid-json",
            b"[]",
            b'{"status": "unexpected", "data": {}}',
            b'{"status": "success"}',
            b'{"status": "error"}',
        ],
    )
    def test_malformed_envelopes_rejected_strictly(self, bad_body: bytes) -> None:
        reg = _build_fixture_registry()
        p = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(lambda _r: httpx.Response(200, content=bad_body)),
        )
        with pytest.raises(ProviderDataNormalizationError):
            p.health_check()

    @pytest.mark.parametrize(
        "bad_quote_payload",
        [
            {"status": "success", "data": {}},
            {"status": "success", "data": {"OTHER_KEY": {"last_price": 100}}},
        ],
    )
    def test_empty_or_missing_quote_symbol_raises_not_found(
        self, bad_quote_payload: dict[str, object]
    ) -> None:
        reg = _build_fixture_registry()
        p = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=bad_quote_payload)
            ),
        )
        with pytest.raises(SymbolNotFoundError):
            p.get_underlying_quote("NSE_INDEX|Nifty 50")

    @pytest.mark.parametrize(
        "bad_entry",
        [
            {"instrument_token": "NSE_INDEX|Nifty 50", "last_price": 24000},  # missing timestamp
            {"timestamp": 1774000800000},  # missing all prices
            {"timestamp": False, "last_price": 24000, "ohlc": {"ts": 1774000800000}},
            {"timestamp": 0, "last_price": 24000, "ohlc": {"ts": 1774000800000}},
            {"timestamp": "2026-03-20", "last_price": 24000},  # date-only timestamp
            {"timestamp": 1774000800000.0, "last_price": 24000},  # float timestamp
            {"timestamp": True, "last_price": 24000},  # bool timestamp
            {"timestamp": 1000, "last_price": 24000},  # out-of-range epoch (1970)
            {"timestamp": "1774000800000", "last_price": "NaN"},  # non-finite price
            {"timestamp": "1774000800000", "last_price": True},  # bool price
            {"instrument_token": "WRONG|KEY", "timestamp": "1774000800000", "last_price": 24000},
        ],
    )
    def test_invalid_quote_fields_and_timestamps_rejected(
        self, bad_entry: dict[str, object]
    ) -> None:
        reg = _build_fixture_registry()
        p = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200, json={"status": "success", "data": {"NSE_INDEX|Nifty 50": bad_entry}}
                )
            ),
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(ProviderDataNormalizationError):
            p.get_underlying_quote("NSE_INDEX|Nifty 50")

    def test_unknown_expired_suspended_and_non_fabricated_metadata_handling(self) -> None:
        # Registry ingested WITHOUT reference_date marks expiry-bearing derivatives as UNKNOWN
        unknown_reg = _build_fixture_registry(reference_date=None)
        p_unknown = UpstoxMarketDataProvider(
            registry=unknown_reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=_sample_option_chain_payload())
            ),
            option_exercise_style=ExerciseStyle.EUROPEAN,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(SymbolNotFoundError):
            p_unknown.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26))

        # Expired option (RELIANCE 1300 CE 2026-02-26) rejected when evaluated on 2026-03-20
        reg = _build_fixture_registry(reference_date=date(2026, 3, 20))
        p_exp = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json=_sample_option_chain_payload(
                        expiry="2026-02-26",
                        underlying_key="NSE_EQ|INE002A01018",
                        spot=2950.0,
                    ),
                )
            ),
            option_exercise_style=ExerciseStyle.EUROPEAN,
            default_exchange="NSE",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(SymbolNotFoundError):
            p_exp.get_option_chain("NSE_EQ|INE002A01018", expiration_date=date(2026, 2, 26))

        # Non-spot derivative key passed to get_underlying_asset rejected
        with pytest.raises(UnsupportedInstrumentError):
            p_exp.get_underlying_asset("NSE_FO|48101")

        # Non-fabrication: missing currency or exercise_style fails loudly
        no_currency_reg = _build_fixture_registry(default_currency=None)
        p_no_ccy = UpstoxMarketDataProvider(
            registry=no_currency_reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        )
        with pytest.raises(ProviderDataNormalizationError, match="Currency"):
            p_no_ccy.get_underlying_asset("NSE_INDEX|Nifty 50")

        p_ccy_conflict = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
            default_currency="USD",
        )
        with pytest.raises(CurrencyMismatchError):
            p_ccy_conflict.get_underlying_asset("NSE_INDEX|Nifty 50")

        p_no_style = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=_sample_option_chain_payload())
            ),
            option_exercise_style=None,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(ProviderDataNormalizationError, match="exercise_style"):
            p_no_style.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26))

        # Option missing multiplier in manual row never defaults to 100
        bad_opt_row = {
            "segment": "NSE_FO",
            "exchange": "NSE",
            "expiry": "2026-03-26",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|49999",
            "trading_symbol": "NIFTY 24000 CE 26 MAR 26",
            "underlying_key": "NSE_INDEX|Nifty 50",
            "underlying_symbol": "NIFTY",
            "strike_price": 24000,
        }
        with pytest.raises(ProviderDataNormalizationError):
            normalize_upstox_instruments([bad_opt_row])

    def test_concurrency_caching_staleness_closure_and_secret_redaction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        reg = _build_fixture_registry()

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v3/market-quote/quotes":
                return httpx.Response(200, json=_sample_quote_payload())
            if request.url.path == "/v2/option/chain":
                return httpx.Response(200, json=_sample_option_chain_payload())
            return httpx.Response(404, json={"status": "error"})

        provider = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(_handler),
            default_exchange="NSE",
            option_exercise_style=ExerciseStyle.EUROPEAN,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        svc = MarketDataService(
            provider,
            cache=InMemoryMarketDataCache(),
            staleness_policy=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            timeout_policy=TimeoutPolicy(
                connect_timeout_seconds=Decimal("2"),
                read_timeout_seconds=Decimal("5"),
                total_timeout_seconds=Decimal("10"),
            ),
            utc_now_fn=lambda: _EVAL_NOW,
        )

        # Concurrent quote & option-chain execution succeeds cleanly with cache bypassed
        def _worker(idx: int) -> Decimal:
            if idx % 2 == 0:
                q = svc.get_underlying_quote("NIFTY", use_cache=False)
                return q.quote.last_price or Decimal("0")
            c = svc.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26), use_cache=False)
            return c.entries[0].contract.multiplier

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(12)))
        assert results[:2] in (
            [Decimal("24150.25"), Decimal("75")],
            [Decimal("75"), Decimal("24150.25")],
        )

        # Cache hit & invalidation behavior
        cached_quote = svc.get_underlying_quote("NIFTY", use_cache=True)
        assert cached_quote.quote.last_price == Decimal("24150.25")
        assert svc.invalidate_symbol("NIFTY") >= 1

        # Empty candle series & duplicate candle timestamps rejected
        empty_ohlcv = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"status": "success", "data": {"candles": []}})
            ),
            default_exchange="NSE",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(SymbolNotFoundError):
            empty_ohlcv.get_historical_ohlcv(
                "NIFTY",
                interval=BarInterval.ONE_DAY,
                start=datetime(2026, 3, 18, 0, 0, tzinfo=UTC),
                end=_EVAL_NOW,
            )

        dup_candles = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "candles": [
                                ["2026-03-20T15:15:00+05:30", 24100, 24200, 24050, 24150, 100, 0],
                                ["2026-03-20T15:15:00+05:30", 24100, 24200, 24050, 24150, 100, 0],
                            ]
                        },
                    },
                )
            ),
            default_exchange="NSE",
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(ProviderDataNormalizationError, match="duplicate"):
            dup_candles.get_historical_ohlcv(
                "NIFTY",
                interval=BarInterval.ONE_DAY,
                start=datetime(2026, 3, 18, 0, 0, tzinfo=UTC),
                end=_EVAL_NOW,
            )

        # Incomplete/empty option chain & invalid depth level rejected
        bad_depth_p = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {
                            "NSE_INDEX|Nifty 50": {
                                "instrument_token": "NSE_INDEX|Nifty 50",
                                "timestamp": "1774000800000",
                                "last_price": 24150.25,
                                "depth": {"buy": [{"quantity": 100, "price": 0}]},
                            }
                        },
                    },
                )
            ),
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(ProviderDataNormalizationError, match="zero price"):
            bad_depth_p.get_underlying_quote("NSE_INDEX|Nifty 50")

        empty_chain_p = UpstoxMarketDataProvider(
            registry=reg,
            access_token=_TEST_SECRET,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"status": "success", "data": []})
            ),
            option_exercise_style=ExerciseStyle.EUROPEAN,
            utc_now_fn=lambda: _EVAL_NOW,
        )
        with pytest.raises(SymbolNotFoundError):
            empty_chain_p.get_option_chain("NIFTY", expiration_date=date(2026, 3, 26))

        # Stale check rejects old cached/live quote relative to later reference_timestamp
        with pytest.raises(Exception, match="age"):
            svc.get_underlying_quote(
                "NIFTY",
                reference_timestamp=datetime(2026, 3, 20, 10, 10, 0, tzinfo=UTC),
            )

        # Closure rejects subsequent HTTP requests and logs/exceptions never leak secrets
        provider.close()
        provider.close()  # idempotent
        assert provider.is_closed is True
        with pytest.raises(ProviderUnavailableError, match="closed"):
            provider.get_underlying_quote("NIFTY")

        assert _TEST_SECRET not in caplog.text

        # Direct token redaction in auth error paths
        fail_tx = HttpMarketDataTransport(
            provider_id="upstox",
            base_url=UPSTOX_API_BASE_URL,
            token_provider=BearerAccessTokenProvider(_TEST_SECRET),
            transport=httpx.MockTransport(lambda _r: httpx.Response(401, json={"status": "error"})),
        )
        fail_p = UpstoxMarketDataProvider(registry=reg, transport=fail_tx)
        with pytest.raises(ProviderAuthenticationError) as exc_info:
            fail_p.health_check()
        assert _TEST_SECRET not in str(exc_info.value)
