"""Offline unit and adversarial tests for AngelOneMarketDataProvider (Stage 7.4.5)."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
from pydantic import SecretStr

from config.logging_config import redact_sensitive_text
from config.settings import AppSettings
from core.enums import BarInterval, DataLatencyClass, TradingSessionStatus
from core.exceptions import (
    ConfigurationError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from market_data.instruments import AmbiguousInstrumentError, InstrumentRegistry
from market_data.policies import RetryPolicy, TimeoutPolicy
from market_data.protocols import ClosableMarketDataProvider, MarketDataProvider
from market_data.providers import (
    AngelOneMarketDataProvider,
    AngelOneSessionProvider,
    normalize_angelone_instruments,
)
from market_data.service import MarketDataService, TimeoutAwareMarketDataProvider

_NOW = datetime(2026, 3, 20, 10, 0, 0, tzinfo=UTC)
_API_KEY = "angelone_test_api_key_secret_001"
_JWT_1 = "jwt_initial_session_token_abc123"
_JWT_2 = "jwt_refreshed_session_token_xyz789"
_REFRESH_1 = "refresh_token_secret_456"
_REFRESH_2 = "refresh_token_rotated_999"
_FEED_1 = "feed_token_secret_007"
_PASSWORD_PIN = "mpin_super_secret_4321"
_TOTP_VAL = "654321"


def _build_registry() -> InstrumentRegistry:
    rows = [
        {
            "token": "3045",
            "symbol": "SBIN-EQ",
            "name": "SBIN",
            "expiry": "",
            "strike": "-1.000000",
            "lotsize": "1",
            "instrumenttype": "",
            "exch_seg": "NSE",
            "tick_size": "5.000000",
        },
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
        },
        # Duplicate trading name SBIN on BSE to verify cross-exchange ambiguity when unscoped
        {
            "token": "500112",
            "symbol": "SBIN",
            "name": "SBIN",
            "expiry": "",
            "strike": "-1.000000",
            "lotsize": "1",
            "instrumenttype": "",
            "exch_seg": "BSE",
            "tick_size": "5.000000",
        },
    ]
    batch = normalize_angelone_instruments(rows, default_currency="INR")
    reg = InstrumentRegistry()
    reg.replace_all(batch.records)
    return reg


def _sample_quote_response(
    *,
    token: str = "3045",
    exchange: str = "NSE",
    ltp: float = 785.5,
    feed_time: object = "20-Mar-2026 15:29:30",
) -> dict[str, object]:
    return {
        "status": True,
        "message": "SUCCESS",
        "errorcode": "",
        "data": {
            "fetched": [
                {
                    "exchange": exchange,
                    "tradingSymbol": "SBIN-EQ",
                    "symbolToken": token,
                    "ltp": ltp,
                    "open": 780.0,
                    "high": 790.0,
                    "low": 779.0,
                    "close": 782.0,
                    "exchFeedTime": feed_time,
                    "exchTradeTime": "20-Mar-2026 15:29:25",
                    "tradeVolume": 1245900,
                    "depth": {
                        "buy": [{"price": ltp - 0.05, "quantity": 500, "orders": 2}],
                        "sell": [{"price": ltp + 0.05, "quantity": 400, "orders": 3}],
                    },
                }
            ],
            "unfetched": [],
        },
    }


class TestAngelOneSessionAndProviderCore:
    """Verify Angel One authentication, header safety, quote, and OHLCV retrieval."""

    def test_session_auth_lifecycle_login_refresh_logout_and_redaction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        reg = _build_registry()
        calls: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            assert request.headers["X-PrivateKey"] == _API_KEY
            assert request.headers["X-UserType"] == "USER"
            if request.url.path == "/rest/auth/angelbroking/user/v1/loginByPassword":
                assert "Authorization" not in request.headers
                return httpx.Response(
                    200,
                    json={
                        "status": True,
                        "message": "SUCCESS",
                        "errorcode": "",
                        "data": {
                            "jwtToken": _JWT_1,
                            "refreshToken": _REFRESH_1,
                            "feedToken": _FEED_1,
                        },
                    },
                )
            if request.url.path == "/rest/secure/angelbroking/user/v1/getProfile":
                if request.headers.get("Authorization") == f"Bearer {_JWT_1}":
                    return httpx.Response(
                        200,
                        json={"status": False, "message": "Invalid Token", "errorcode": "AG8001"},
                    )
                assert request.headers.get("Authorization") == f"Bearer {_JWT_2}"
                return httpx.Response(
                    200,
                    json={
                        "status": True,
                        "message": "SUCCESS",
                        "data": {"clientcode": "SECRET_CLIENT_ID", "email": "user@example.com"},
                    },
                )
            if request.url.path == "/rest/auth/angelbroking/jwt/v1/generateTokens":
                return httpx.Response(
                    200,
                    json={
                        "status": True,
                        "message": "SUCCESS",
                        "data": {
                            "jwtToken": _JWT_2,
                            "refreshToken": _REFRESH_2,
                            "feedToken": _FEED_1,
                        },
                    },
                )
            if request.url.path == "/rest/secure/angelbroking/user/v1/logout":
                return httpx.Response(200, json={"status": True, "message": "SUCCESS", "data": {}})
            return httpx.Response(404, json={"status": False})

        session = AngelOneSessionProvider(api_key=_API_KEY)
        assert session.has_token is False
        assert _API_KEY not in repr(session)

        provider = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(_handler),
            utc_now_fn=lambda: _NOW,
        )
        assert isinstance(provider, MarketDataProvider)
        assert isinstance(provider, ClosableMarketDataProvider)
        assert isinstance(provider, TimeoutAwareMarketDataProvider)

        # Protected call without session fails loudly before sending HTTP request
        with pytest.raises(ProviderAuthenticationError):
            provider.health_check()
        assert calls == []

        # Ephemeral login populates tokens safely without leaking secrets
        provider.login_with_credentials(
            client_code="CLIENT01",
            password_or_mpin=_PASSWORD_PIN,
            totp=_TOTP_VAL,
        )
        assert session.has_token is True
        assert session.has_refresh_token is True
        assert session.has_feed_token is True
        for secret_val in (_API_KEY, _JWT_1, _REFRESH_1, _FEED_1, _PASSWORD_PIN, _TOTP_VAL):
            assert secret_val not in repr(session)
            assert secret_val not in repr(provider)

        # Expired JWT (AG8001) triggers one bounded refreshTokens rotation and succeeds cleanly
        health = provider.health_check()
        assert health.is_healthy is True
        assert "SECRET_CLIENT_ID" not in (health.message or "")
        assert "user@example.com" not in (health.message or "")
        assert calls == [
            "/rest/auth/angelbroking/user/v1/loginByPassword",
            "/rest/secure/angelbroking/user/v1/getProfile",
            "/rest/auth/angelbroking/jwt/v1/generateTokens",
            "/rest/secure/angelbroking/user/v1/getProfile",
        ]

        # Logout clears all held tokens cleanly
        provider.logout(client_code="CLIENT01")
        assert session.has_token is False
        assert session.has_refresh_token is False
        assert session.has_feed_token is False
        provider.close()
        assert provider.is_closed is True
        for secret_val in (
            _API_KEY,
            _JWT_1,
            _JWT_2,
            _REFRESH_1,
            _REFRESH_2,
            _FEED_1,
            _PASSWORD_PIN,
        ):
            assert secret_val not in caplog.text

        # Logging redaction covers SmartAPI X-PrivateKey, totp, mpin
        sample = (
            f'X-PrivateKey: "{_API_KEY}" mpin={_PASSWORD_PIN} totp={_TOTP_VAL} jwtToken="{_JWT_2}"'
        )
        redacted = redact_sensitive_text(sample)
        assert _API_KEY not in redacted
        assert _PASSWORD_PIN not in redacted
        assert _TOTP_VAL not in redacted
        assert _JWT_2 not in redacted

    def test_failed_refresh_clears_session_and_from_settings_validation(self) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(
            api_key=_API_KEY,
            jwt_token=_JWT_1,
            refresh_token=_REFRESH_1,
        )

        def _reject_all(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"status": False, "message": "Invalid Token", "errorcode": "AG8001"},
            )

        p = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(_reject_all),
        )
        with pytest.raises(ProviderAuthenticationError):
            p.health_check()
        assert session.has_token is False
        assert session.has_refresh_token is False

        # from_settings builds cleanly for angelone with API key + JWT and rejects missing API key
        settings_ok = AppSettings(
            _env_file=None,
            market_data_provider="angelone",
            market_data_api_key=SecretStr(_API_KEY),
            market_data_access_token=SecretStr(_JWT_1),
        )
        from_cfg = AngelOneMarketDataProvider.from_settings(
            settings_ok,
            registry=reg,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"status": True, "data": {}})
            ),
        )
        assert from_cfg.session_provider.has_token is True

        settings_no_key = AppSettings(_env_file=None, market_data_provider="angelone")
        with pytest.raises(ConfigurationError, match="OPTIONSLAB_MARKET_DATA_API_KEY"):
            AngelOneMarketDataProvider.from_settings(settings_no_key, registry=reg)

    def test_quote_historical_ohlcv_and_option_chain_limitation(self) -> None:
        reg = _build_registry()

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/rest/secure/angelbroking/market/v1/quote/":
                return httpx.Response(200, json=_sample_quote_response())
            if request.url.path == "/rest/secure/angelbroking/historical/v1/getCandleData":
                return httpx.Response(
                    200,
                    json={
                        "status": True,
                        "message": "SUCCESS",
                        "data": [
                            ["2026-03-20T15:15:00+05:30", 782.0, 790.0, 780.0, 785.5, 500000],
                            ["2026-03-19T15:15:00+05:30", 775.0, 784.0, 772.0, 782.0, 450000],
                        ],
                    },
                )
            return httpx.Response(404, json={"status": False})

        session = AngelOneSessionProvider(api_key=_API_KEY, jwt_token=_JWT_1)
        unscoped = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(_handler),
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(AmbiguousInstrumentError):
            unscoped.get_underlying_asset("SBIN")

        nse_provider = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(_handler),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        quote = nse_provider.get_underlying_quote("SBIN")
        assert quote.asset.asset_id == "NSE|3045"
        assert quote.quote.source == "angelone"
        assert quote.quote.last_price == Decimal("785.5")
        assert quote.quote.bid == Decimal("785.45")
        assert quote.quote.ask == Decimal("785.55")
        assert quote.quote.quote_timestamp == datetime(2026, 3, 20, 9, 59, 30, tzinfo=UTC)
        assert quote.session_status == TradingSessionStatus.UNKNOWN
        assert quote.latency_class == DataLatencyClass.REAL_TIME

        # Historical OHLCV sorts ascending & rejects unsupported 1wk/1mo intervals
        series = nse_provider.get_historical_ohlcv(
            "SBIN",
            interval=BarInterval.ONE_DAY,
            start=datetime(2026, 3, 19, 0, 0, tzinfo=UTC),
            end=_NOW,
        )
        assert len(series.bars) == 2
        assert series.bars[0].bar_timestamp < series.bars[1].bar_timestamp
        assert series.bars[0].adjusted_close is None
        assert series.source == "angelone"

        with pytest.raises(ProviderUnavailableError, match="does not support historical"):
            nse_provider.get_historical_ohlcv(
                "SBIN",
                interval=BarInterval.ONE_WEEK,
                start=datetime(2026, 3, 1, 0, 0, tzinfo=UTC),
                end=_NOW,
            )

        # SmartAPI has no unified REST option-chain endpoint -> explicit ProviderUnavailableError
        assert nse_provider.capabilities.supports_option_chains is False
        with pytest.raises(ProviderUnavailableError, match="native REST option-chain"):
            nse_provider.get_option_chain("NIFTY")


class TestAngelOneErrorsAndAdversarialCases:
    """Verify error translation, retries, rate limits, malformed payloads, and concurrency."""

    def test_error_mapping_retries_unfetched_and_concurrency(self) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(api_key=_API_KEY, jwt_token=_JWT_1)

        # HTTP 403 'exceeding access rate' triggers ProviderRateLimitError -> recovered via retry
        attempts = 0

        def _rate_then_ok(_req: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    403,
                    headers={"Retry-After": "1"},
                    json={
                        "status": False,
                        "message": "Access denied because of exceeding access rate",
                    },
                )
            if attempts == 2:
                return httpx.Response(
                    200,
                    json={
                        "status": False,
                        "message": "Something went wrong",
                        "errorcode": "AB1004",
                    },
                )
            return httpx.Response(200, json=_sample_quote_response())

        sleeps: list[float] = []
        p = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(_rate_then_ok),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        svc = MarketDataService(
            p,
            retry_policy=RetryPolicy(max_attempts=3, initial_backoff_seconds=Decimal("0.1")),
            sleep_fn=sleeps.append,
            utc_now_fn=lambda: _NOW,
        )
        got = svc.get_underlying_quote("SBIN")
        assert got.quote.last_price == Decimal("785.5")
        assert attempts == 3
        assert sleeps == [1.0, 0.2]

        # Direct ProviderRateLimitError on HTTP 429 & ProviderTimeoutError on ReadTimeout
        p_429 = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(429, headers={"Retry-After": "2"}, json={})
            ),
        )
        with pytest.raises(ProviderRateLimitError) as rl_exc:
            p_429.health_check()
        assert rl_exc.value.retry_after_seconds == Decimal("2")

        p_to = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("timeout", request=r))
            ),
        )
        with pytest.raises(ProviderTimeoutError):
            p_to.health_check()

        # Unfetched token in response -> SymbolNotFoundError
        p_unfetched = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "status": True,
                        "data": {"fetched": [], "unfetched": [{"symbolToken": "3045"}]},
                    },
                )
            ),
            default_exchange="NSE",
        )
        with pytest.raises(SymbolNotFoundError, match="unfetched"):
            p_unfetched.get_underlying_quote("SBIN")

        # Falsy exchFeedTime=False rejected strictly without falling back to exchTradeTime
        p_bad_ts = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=_sample_quote_response(feed_time=False))
            ),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(ProviderDataNormalizationError):
            p_bad_ts.get_underlying_quote("SBIN")

        # Concurrent execution + clean closure
        p_conc = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json=_sample_quote_response())
            ),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        p_conc.apply_timeout_policy(
            TimeoutPolicy(connect_timeout_seconds=Decimal("2"), read_timeout_seconds=Decimal("4"))
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            prices = list(
                pool.map(lambda _: p_conc.get_underlying_quote("SBIN").quote.last_price, range(8))
            )
        assert all(val == Decimal("785.5") for val in prices)
        p_conc.close()
        with pytest.raises(ProviderUnavailableError, match="closed"):
            p_conc.health_check()

    def test_http_403_404_500_malformed_candles_and_index_quote(self) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(api_key=_API_KEY, jwt_token=_JWT_1)

        # HTTP 403 without rate-limit phrase translates to ProviderAuthenticationError
        p_403 = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    403,
                    json={"status": False, "message": "Forbidden access for user"},
                )
            ),
        )
        with pytest.raises(ProviderAuthenticationError):
            p_403.health_check()

        # HTTP 404 translates to SymbolNotFoundError
        p_404 = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(404, json={"status": False, "message": "Not found"})
            ),
            default_exchange="NSE",
        )
        with pytest.raises(SymbolNotFoundError):
            p_404.get_underlying_quote("SBIN")

        # HTTP 500 translates to ProviderUnavailableError
        p_500 = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(500, json={"status": False, "message": "Server error"})
            ),
        )
        with pytest.raises(ProviderUnavailableError):
            p_500.health_check()

        # Empty candle dataset raises SymbolNotFoundError
        p_empty_bars = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(200, json={"status": True, "data": []})
            ),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(SymbolNotFoundError):
            p_empty_bars.get_historical_ohlcv(
                "SBIN",
                interval=BarInterval.ONE_DAY,
                start=datetime(2026, 3, 19, 0, 0, tzinfo=UTC),
                end=_NOW,
            )

        # Malformed candle row raises ProviderDataNormalizationError
        p_bad_bar = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={"status": True, "data": [["2026-03-19T15:15:00+05:30", 775.0]]},
                )
            ),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        with pytest.raises(ProviderDataNormalizationError):
            p_bad_bar.get_historical_ohlcv(
                "SBIN",
                interval=BarInterval.ONE_DAY,
                start=datetime(2026, 3, 19, 0, 0, tzinfo=UTC),
                end=_NOW,
            )

        # Index symbol resolves and normalizes FULL quote cleanly (including empty depth)
        idx_quote: dict[str, object] = {
            "status": True,
            "message": "SUCCESS",
            "data": {
                "fetched": [
                    {
                        "exchange": "NSE",
                        "tradingSymbol": "Nifty 50",
                        "symbolToken": "99926000",
                        "ltp": 22500.5,
                        "open": 22400.0,
                        "high": 22550.0,
                        "low": 22380.0,
                        "close": 22410.0,
                        "exchFeedTime": "20-Mar-2026 15:29:30",
                        "tradeVolume": 0,
                        "depth": {"buy": [], "sell": []},
                    }
                ],
                "unfetched": [],
            },
        }
        p_idx = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=httpx.MockTransport(lambda _r: httpx.Response(200, json=idx_quote)),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        q_idx = p_idx.get_underlying_quote("NIFTY")
        assert q_idx.asset.asset_id == "NSE|99926000"
        assert q_idx.quote.last_price == Decimal("22500.5")
        assert q_idx.quote.bid is None and q_idx.quote.ask is None

    def test_concurrent_single_flight_refresh_delayed_401_and_preauth_header_hygiene(self) -> None:
        reg = _build_registry()
        session = AngelOneSessionProvider(
            api_key=_API_KEY,
            jwt_token=_JWT_1,
            refresh_token=_REFRESH_1,
            feed_token=_FEED_1,
        )
        # Re-calling login_with_credentials without refreshToken clears stale refresh/feed tokens
        relogin_resp_without_refresh = httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"status": True, "data": {"jwtToken": _JWT_1}},
            )
        )
        p_relogin = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=session,
            http_backend=relogin_resp_without_refresh,
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        p_relogin.login_with_credentials(
            client_code="C1",
            password_or_mpin=_PASSWORD_PIN,
            totp=_TOTP_VAL,
        )
        assert session.has_token is True
        assert session.has_refresh_token is False
        assert session.has_feed_token is False

        # Concurrent 401 AG8001 burst triggers generateTokens strictly ONCE without clobbering JWT_2
        concurrent_session = AngelOneSessionProvider(
            api_key=_API_KEY,
            jwt_token=_JWT_1,
            refresh_token=_REFRESH_1,
            feed_token=_FEED_1,
        )
        stale_barrier = threading.Barrier(2)
        refresh_count_lock = threading.Lock()
        refresh_calls = 0

        def _concurrent_handler(request: httpx.Request) -> httpx.Response:
            nonlocal refresh_calls
            if request.url.path == "/rest/secure/angelbroking/user/v1/getProfile":
                if request.headers.get("Authorization") == f"Bearer {_JWT_1}":
                    stale_barrier.wait(timeout=2.0)
                    return httpx.Response(
                        401,
                        json={"status": False, "message": "Invalid Token", "errorcode": "AG8001"},
                    )
                assert request.headers.get("Authorization") == f"Bearer {_JWT_2}"
                return httpx.Response(200, json={"status": True, "data": {"clientcode": "OK"}})
            if request.url.path == "/rest/auth/angelbroking/jwt/v1/generateTokens":
                assert "Authorization" not in request.headers
                with refresh_count_lock:
                    refresh_calls += 1
                return httpx.Response(
                    200,
                    json={
                        "status": True,
                        "data": {
                            "jwtToken": _JWT_2,
                            "refreshToken": _REFRESH_2,
                            "feedToken": _FEED_1,
                        },
                    },
                )
            return httpx.Response(404, json={"status": False})

        p_conc = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=concurrent_session,
            http_backend=httpx.MockTransport(_concurrent_handler),
            default_exchange="NSE",
            utc_now_fn=lambda: _NOW,
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(p_conc.health_check)
            f2 = pool.submit(p_conc.health_check)
            assert f1.result(timeout=5.0).is_healthy is True
            assert f2.result(timeout=5.0).is_healthy is True
        assert refresh_calls == 1
        assert concurrent_session.has_token is True

        # Delayed invalidation matching old JWT_1 must NOT wipe active JWT_2
        concurrent_session.invalidate_token(expected_authorization_header=f"Bearer {_JWT_1}")
        assert concurrent_session.has_token is True

        # Manual refresh_session while JWT_2 is present omits stale Authorization header
        p_conc.refresh_session()
        assert refresh_calls == 2

        # Whitespace / int symbolToken in data.unfetched is detected strictly
        p_unfetched_int = AngelOneMarketDataProvider(
            registry=reg,
            session_provider=concurrent_session,
            http_backend=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "status": True,
                        "data": {"fetched": [], "unfetched": [{"symbolToken": 3045}]},
                    },
                )
            ),
            default_exchange="NSE",
        )
        with pytest.raises(SymbolNotFoundError, match="unfetched"):
            p_unfetched_int.get_underlying_quote("SBIN")
