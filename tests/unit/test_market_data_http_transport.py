"""Unit tests for Stage 7.4.2 HTTP transport, lifecycle protocols, and auth abstractions."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
from pydantic import SecretStr

from core.exceptions import (
    DomainValidationError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from market_data.policies import RetryPolicy, TimeoutPolicy
from market_data.protocols import ClosableMarketDataProvider, MarketDataProvider
from market_data.providers import (
    AccessTokenProvider,
    BearerAccessTokenProvider,
    HttpMarketDataTransport,
    MockMarketDataProvider,
    parse_retry_after_seconds,
    validate_https_base_url,
)

_NOW = datetime(2026, 6, 18, 16, 0, 0, tzinfo=UTC)


class TestClosableProtocolAndAuthProvider:
    """Verify ClosableMarketDataProvider compatibility and BearerAccessTokenProvider safety."""

    def test_protocol_compatibility_with_mock_and_transport(self) -> None:
        mock_provider = MockMarketDataProvider()
        assert isinstance(mock_provider, MarketDataProvider)

        transport = HttpMarketDataTransport(
            provider_id="test-http",
            base_url="https://api.example.test",
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"ok": True})),
        )
        assert isinstance(transport, ClosableMarketDataProvider)
        with transport as managed:
            assert managed is transport
            assert not transport.is_closed
        assert transport.is_closed

    def test_bearer_token_lifecycle_redaction_and_concurrency(self) -> None:
        secret = "daily_access_token_secret_12345"
        auth = BearerAccessTokenProvider(SecretStr(secret))
        assert isinstance(auth, AccessTokenProvider)
        assert auth.has_token is True

        headers = auth.get_authorization_headers()
        assert headers["Authorization"] == f"Bearer {secret}"
        with pytest.raises(TypeError):
            headers["Authorization"] = "mutated"  # type: ignore[index]

        # Secret never exposed in repr/str
        assert secret not in repr(auth)
        assert secret not in str(auth)

        # Invalidate removes token; subsequent access fails loudly
        auth.invalidate_token()
        assert auth.has_token is False
        with pytest.raises(ProviderAuthenticationError, match="re-authentication"):
            auth.get_authorization_headers()

        # Replace validates strictly and restores header generation
        new_secret = "rotated_daily_token_67890"
        auth.replace_token(new_secret)
        assert auth.has_token is True
        assert auth.get_authorization_headers()["Authorization"] == f"Bearer {new_secret}"

        with pytest.raises(DomainValidationError):
            auth.replace_token("   ")
        with pytest.raises(DomainValidationError):
            auth.replace_token("bad\r\ntoken")
        with pytest.raises(DomainValidationError):
            BearerAccessTokenProvider("tok", header_name="Bad Header")

        # Concurrent reads/replacements never corrupt headers or expose partial values
        def _worker(idx: int) -> str:
            if idx % 2 == 0:
                auth.replace_token(f"tok_{idx % 4}")
            try:
                return auth.get_authorization_headers()["Authorization"]
            except ProviderAuthenticationError:
                return "missing"

        with ThreadPoolExecutor(max_workers=6) as pool:
            vals = list(pool.map(_worker, range(30)))
        assert all(v.startswith("Bearer tok_") for v in vals)


class TestRetryAfterAndUrlSecurity:
    """Verify Retry-After header parsing, fixed HTTPS URL validation, and path safety."""

    def test_parse_retry_after_seconds(self) -> None:
        assert parse_retry_after_seconds(None) is None
        assert parse_retry_after_seconds("   ") is None
        assert parse_retry_after_seconds("15") == Decimal("15")
        assert parse_retry_after_seconds("2.5") == Decimal("2.5")
        assert parse_retry_after_seconds("-3") == Decimal("0")
        assert parse_retry_after_seconds("NaN") is None
        assert parse_retry_after_seconds("Infinity") is None
        assert parse_retry_after_seconds("garbage-date") is None

        parsed_date = parse_retry_after_seconds(
            "Thu, 18 Jun 2026 16:00:30 GMT",
            utc_now_fn=lambda: _NOW,
        )
        assert parsed_date == Decimal("30")

        past_date = parse_retry_after_seconds(
            "Thu, 18 Jun 2026 15:59:00 GMT",
            utc_now_fn=lambda: _NOW,
        )
        assert past_date == Decimal("0")

    def test_base_url_and_endpoint_validation(self) -> None:
        assert validate_https_base_url("https://api.example.test/") == "https://api.example.test"
        assert (
            validate_https_base_url("https://api.example.test:443/")
            == "https://api.example.test:443"
        )
        assert (
            validate_https_base_url("https://api.example.test:8443")
            == "https://api.example.test:8443"
        )
        assert validate_https_base_url("https://[::1]:8443") == "https://[::1]:8443"

        for bad_url in [
            "http://api.example.test",
            "https://user:pass@api.example.test",
            "https://api.example.test?a=1",
            "https://api.example.test#frag",
            "https://",
            "https://api.example.test:",
            "https://api.example.test:abc",
            "https://api.example.test:0",
            "https://api.example.test:65536",
            "https://api.example.test:99999",
            "https://api.example.test:-1",
            "https://[::1",
            "   ",
        ]:
            with pytest.raises(DomainValidationError):
                validate_https_base_url(bad_url)

        recorded_paths: list[str] = []

        def _capture_handler(request: httpx.Request) -> httpx.Response:
            recorded_paths.append(str(request.url.raw_path.decode("ascii")))
            return httpx.Response(200, json={})

        tx = HttpMarketDataTransport(
            provider_id="url-check",
            base_url="https://api.example.test",
            transport=httpx.MockTransport(_capture_handler),
        )
        with tx:
            for bad_path in [
                "https://evil.example.test/steal",
                "//evil.example.test/steal",
                "/%2f/evil.example.test/steal",
                "/v2/../secret",
                "/v2/%2e%2e/secret",
                "/v2/%2E%2E/secret",
                "/v2/%2e./secret",
                "/v2/.%2E/secret",
                "/v2/%2f..%2fsecret",
                "/v2/..%5csecret",
                "/v2/%5c..%5csecret",
                "/v2/%2e%2e%5csecret",
                "/v2/%252e%252e/secret",
                "/v2/%252f..%252fsecret",
                "/v2/bad\npath",
                "/v2/bad path",
                "/v2/bad%09path",
                "/v2/bad%C2%A0path",
                "/v2/path#frag",
                "/v2/path%23frag",
                "/v2/path%2523frag",
                "/v2/path%25%32%33frag",
                "   ",
            ]:
                with pytest.raises(DomainValidationError):
                    tx.request("GET", bad_path)

            # Zero HTTP requests were sent for any rejected traversal/URL bypass attempt
            assert recorded_paths == []

            # Legitimate paths and encoded query/segment values succeed
            for safe_path in [
                "/v2/option/chain?instrument_key=NSE_INDEX%7CNifty%2050&expiry_date=2026-06-25",
                "/v3/historical-candle/NSE_INDEX%7CNifty%2050/days/1/2026-06-18/2026-06-01",
                "/v2/quotes/foo..bar",
                "/v2/search?note=a%2e%2eb",
            ]:
                assert tx.request("GET", safe_path).status_code == 200
            assert len(recorded_paths) == 4

            # RFC 9110 header-name token validation (positive and negative)
            assert (
                tx.request(
                    "GET",
                    "/v2/ok",
                    headers={"X-Api-Version": "2.0", "If-None-Match": "etag-1"},
                ).status_code
                == 200
            )
            for bad_header_name in [
                "Bad Header",
                "Bad@Header",
                "Bad(Header)",
                "Bad,Header",
                "Bad;Header",
                'Bad"Header',
                "Bad[Header]",
                "Bad\\Header",
                "Bad:Header",
            ]:
                with pytest.raises(DomainValidationError):
                    tx.request("GET", "/v2/ok", headers={bad_header_name: "val"})
                with pytest.raises(DomainValidationError):
                    BearerAccessTokenProvider("tok", header_name=bad_header_name)

            # Custom valid RFC 9110 header name in BearerAccessTokenProvider works
            custom_auth = BearerAccessTokenProvider(
                "tok", header_name="X-Custom-Token", scheme=None
            )
            assert custom_auth.get_authorization_headers()["X-Custom-Token"] == "tok"

            # Case-insensitive sensitive credential header blocking preserved
            for forbidden_hdr in ("Authorization", "authorization", "X-Api-Key", "x-api-key"):
                with pytest.raises(DomainValidationError):
                    tx.request("GET", "/v2/ok", headers={forbidden_hdr: "direct"})


class TestHttpMarketDataTransport:
    """Verify MockTransport HTTP error mapping, timeouts, retries, and concurrent close."""

    def test_status_mappings_malformed_json_and_retry_safety(self) -> None:
        secret = "live_bearer_secret_token_abc"
        auth = BearerAccessTokenProvider(secret)
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            assert request.headers.get("Authorization") == f"Bearer {secret}"
            path = request.url.path
            if path == "/ok":
                return httpx.Response(200, json={"price": "22500.50"})
            if path == "/401":
                return httpx.Response(401, json={"error": "invalid token"})
            if path == "/403":
                return httpx.Response(403, json={"error": "forbidden"})
            if path == "/404":
                return httpx.Response(404, json={"error": "missing"})
            if path == "/429-num":
                return httpx.Response(429, headers={"Retry-After": "7.5"})
            if path == "/429-date":
                return httpx.Response(429, headers={"Retry-After": "Thu, 18 Jun 2026 16:00:45 GMT"})
            if path == "/503":
                return httpx.Response(503, text="service unavailable")
            if path == "/302":
                return httpx.Response(302, headers={"Location": "https://other.example.test"})
            if path == "/400":
                return httpx.Response(400, json={"error": "bad param"})
            if path == "/bad-json":
                return httpx.Response(200, content=b"{not-valid-json")
            raise AssertionError(f"Unexpected path {path}")

        tx = HttpMarketDataTransport(
            provider_id="mock-http",
            base_url="https://api.example.test",
            token_provider=auth,
            transport=httpx.MockTransport(handler),
            utc_now_fn=lambda: _NOW,
        )
        assert tx._client._trust_env is False

        with tx:
            assert tx.request_json("GET", "/ok") == {"price": "22500.50"}

            with pytest.raises(ProviderAuthenticationError):
                tx.request_json("GET", "/403")
            with pytest.raises(SymbolNotFoundError):
                tx.request_json("GET", "/404")

            with pytest.raises(ProviderRateLimitError) as rl_num:
                tx.request_json("GET", "/429-num")
            assert rl_num.value.retry_after_seconds == Decimal("7.5")

            with pytest.raises(ProviderRateLimitError) as rl_date:
                tx.request_json("GET", "/429-date")
            assert rl_date.value.retry_after_seconds == Decimal("45")

            with pytest.raises(ProviderUnavailableError):
                tx.request_json("GET", "/503")
            with pytest.raises(ProviderUnavailableError, match="redirect"):
                tx.request_json("GET", "/302")
            with pytest.raises(ProviderDataNormalizationError):
                tx.request_json("GET", "/400")
            with pytest.raises(ProviderDataNormalizationError, match="malformed JSON"):
                tx.request_json("GET", "/bad-json")

            # RetryPolicy must NEVER retry authentication, missing symbol, or normalization failures
            retry_policy = RetryPolicy(max_attempts=3, initial_backoff_seconds=Decimal("0"))
            calls.clear()
            with pytest.raises(ProviderAuthenticationError):
                retry_policy.execute(lambda: tx.request_json("GET", "/403"))
            assert calls == ["/403"]

            calls.clear()
            with pytest.raises(SymbolNotFoundError):
                retry_policy.execute(lambda: tx.request_json("GET", "/404"))
            assert calls == ["/404"]

            calls.clear()
            with pytest.raises(ProviderDataNormalizationError):
                retry_policy.execute(lambda: tx.request_json("GET", "/bad-json"))
            assert calls == ["/bad-json"]

            # 401 invalidates token and does not retry
            calls.clear()
            with pytest.raises(ProviderAuthenticationError):
                retry_policy.execute(lambda: tx.request_json("GET", "/401"))
            assert calls == ["/401"]
            assert auth.has_token is False

    def test_timeout_forwarding_and_transport_exceptions_redact_secrets(self) -> None:
        secret = "top_secret_bearer_token_do_not_leak"
        auth = BearerAccessTokenProvider(secret)
        recorded_timeouts: list[object] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded_timeouts.append(request.extensions.get("timeout"))
            if request.url.path == "/timeout":
                raise httpx.ReadTimeout(
                    "timed out reading https://api.example.test", request=request
                )
            if request.url.path == "/network":
                raise httpx.ConnectError(f"failed with token={secret}", request=request)
            return httpx.Response(200, json={"ok": True})

        default_policy = TimeoutPolicy(
            connect_timeout_seconds=Decimal("2"),
            read_timeout_seconds=Decimal("4"),
            total_timeout_seconds=Decimal("6"),
        )
        override_policy = TimeoutPolicy(
            connect_timeout_seconds=Decimal("1.5"),
            read_timeout_seconds=Decimal("3.25"),
            total_timeout_seconds=Decimal("5"),
        )

        with HttpMarketDataTransport(
            provider_id="timeout-test",
            base_url="https://api.example.test",
            token_provider=auth,
            default_timeout_policy=default_policy,
            transport=httpx.MockTransport(handler),
        ) as tx:
            assert tx.request_json("GET", "/ok") == {"ok": True}
            assert recorded_timeouts[-1] == {
                "connect": 2.0,
                "read": 4.0,
                "write": 2.0,
                "pool": 2.0,
            }

            tx.apply_timeout_policy(override_policy)
            assert tx.request_json("GET", "/ok") == {"ok": True}
            assert recorded_timeouts[-1] == {
                "connect": 1.5,
                "read": 3.25,
                "write": 1.5,
                "pool": 1.5,
            }

            with pytest.raises(ProviderTimeoutError) as timeout_exc:
                tx.request_json("GET", "/timeout")
            assert secret not in str(timeout_exc.value)

            with pytest.raises(ProviderUnavailableError) as net_exc:
                tx.request_json("GET", "/network")
            assert secret not in str(net_exc.value)

    def test_concurrent_close_waits_cleanly_for_in_flight_request(self) -> None:
        in_flight_entered = threading.Event()
        release_in_flight = threading.Event()
        transport_calls = 0
        lock = threading.Lock()

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal transport_calls
            with lock:
                transport_calls += 1
            in_flight_entered.set()
            assert release_in_flight.wait(timeout=5.0)
            return httpx.Response(200, json={"status": "completed"})

        tx = HttpMarketDataTransport(
            provider_id="close-race",
            base_url="https://api.example.test",
            transport=httpx.MockTransport(handler),
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(tx.request_json, "GET", "/slow")
            assert in_flight_entered.wait(timeout=5.0)

            # Initiate concurrent close while request is active; idempotent second close succeeds
            tx.close()
            tx.close()
            assert tx.is_closed is True

            # Subsequent requests fail immediately without hitting transport
            with pytest.raises(ProviderUnavailableError, match="closed"):
                tx.request_json("GET", "/after-close")

            release_in_flight.set()
            assert fut.result(timeout=5.0) == {"status": "completed"}

        assert transport_calls == 1
        assert tx._client.is_closed is True

    def test_injected_client_validation_and_non_ownership(self) -> None:
        mock_transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"ok": True}))
        with pytest.raises(DomainValidationError, match="follow_redirects=False"):
            HttpMarketDataTransport(
                provider_id="bad-redirect-client",
                base_url="https://api.example.test",
                client=httpx.Client(transport=mock_transport, follow_redirects=True),
            )

        with pytest.raises(DomainValidationError, match="base_url"):
            HttpMarketDataTransport(
                provider_id="bad-base-client",
                base_url="https://api.example.test",
                client=httpx.Client(
                    base_url="https://other.example.test",
                    transport=mock_transport,
                ),
            )

        shared_client = httpx.Client(
            base_url="https://api.example.test",
            transport=mock_transport,
            trust_env=False,
        )
        try:
            with HttpMarketDataTransport(
                provider_id="shared-client",
                base_url="https://api.example.test",
                client=shared_client,
            ) as tx:
                assert tx.request_json("GET", "/ok") == {"ok": True}
            # Caller-owned client stays open when transport closes
            assert not shared_client.is_closed
        finally:
            shared_client.close()
