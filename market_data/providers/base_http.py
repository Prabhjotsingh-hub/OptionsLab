"""Reusable synchronous HTTPS transport foundation for external market-data providers."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Self
from urllib.parse import unquote, urlsplit

import httpx

from config.logging_config import redact_sensitive_text
from core.exceptions import (
    DomainValidationError,
    MarketDataError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.policies import TimeoutPolicy, _positive_decimal_to_finite_float
from market_data.providers.auth import AccessTokenProvider, validate_http_header_name

_ALLOWED_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"})
_SENSITIVE_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "apikey",
        "x-privatekey",
        "x-private-key",
        "x-auth-token",
        "access_token",
        "request_token",
        "feed_token",
    }
)


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


_MAX_PATH_DECODE_PASSES = 5


def validate_https_base_url(base_url: object) -> str:
    """Validate and normalize a fixed HTTPS provider base URL without embedded credentials."""
    cleaned = validate_non_blank_text(base_url, "base_url")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise DomainValidationError("base_url must not contain whitespace or control characters.")
    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        raise DomainValidationError("base_url is malformed or specifies an invalid port.") from None
    if parsed.scheme.lower() != "https":
        raise DomainValidationError(f"base_url must use the 'https' scheme, got {parsed.scheme!r}.")
    if not parsed.hostname:
        raise DomainValidationError("base_url must include a valid HTTPS hostname.")
    if parsed.netloc.endswith(":"):
        raise DomainValidationError("base_url must not end with an empty port separator.")
    if port is not None and not (1 <= port <= 65535):
        raise DomainValidationError(f"base_url port must be in 1..65535, got {port}.")
    if parsed.username is not None or parsed.password is not None:
        raise DomainValidationError("base_url must not embed credentials in userinfo.")
    if parsed.query or parsed.fragment:
        raise DomainValidationError("base_url must not include query parameters or fragments.")
    return cleaned.rstrip("/")


def _validate_relative_endpoint_path(endpoint_path: object) -> str:
    cleaned = validate_non_blank_text(endpoint_path, "endpoint_path")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise DomainValidationError(
            "endpoint_path must not contain whitespace or control characters."
        )
    if cleaned.startswith("//") or "://" in cleaned:
        raise DomainValidationError("endpoint_path must be a relative path, not a URL or host.")
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        raise DomainValidationError("endpoint_path is not a valid relative URL path.") from None
    if parsed.scheme or parsed.netloc:
        raise DomainValidationError("endpoint_path must not specify a scheme or network host.")
    if parsed.fragment:
        raise DomainValidationError("endpoint_path must not include URL fragments.")

    normalized = cleaned if cleaned.startswith("/") else f"/{cleaned}"
    raw_path = parsed.path if parsed.path.startswith("/") else f"/{parsed.path}"
    decoded = raw_path
    for _ in range(_MAX_PATH_DECODE_PASSES):
        if (
            "#" in decoded
            or "\\" in decoded
            or any((ch.isspace() and ch != " ") or ord(ch) < 32 or ord(ch) == 127 for ch in decoded)
        ):
            raise DomainValidationError(
                "endpoint_path must not contain fragments, backslashes, whitespace, "
                "or control characters."
            )
        if decoded.startswith("//"):
            raise DomainValidationError(
                "endpoint_path must not resolve to a protocol-relative host."
            )
        if ".." in decoded.split("/"):
            raise DomainValidationError("endpoint_path must not contain '..' traversal segments.")
        next_decoded = unquote(decoded)
        if next_decoded == decoded:
            break
        decoded = next_decoded
    else:
        raise DomainValidationError("endpoint_path exceeds maximum allowed percent-encoding depth.")
    return normalized


def _validate_http_method(method: object) -> str:
    cleaned = validate_non_blank_text(method, "method").upper()
    if cleaned not in _ALLOWED_HTTP_METHODS:
        raise DomainValidationError(f"Unsupported HTTP method {cleaned!r}.")
    return cleaned


def _validate_headers(headers: Mapping[str, str] | None, field_name: str) -> dict[str, str]:
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        raise DomainValidationError(f"{field_name} must be a mapping of string header pairs.")
    validated: dict[str, str] = {}
    for raw_key, raw_val in headers.items():
        key = validate_http_header_name(raw_key, f"{field_name} key")
        val = validate_non_blank_text(raw_val, f"{field_name}[{key}]")
        if any(ch in val for ch in ("\r", "\n", "\x00")):
            raise DomainValidationError(f"Illegal control characters in header value for {key!r}.")
        validated[key] = val
    return validated


def parse_retry_after_seconds(
    raw_value: object,
    *,
    utc_now_fn: Callable[[], datetime] = _default_utc_now,
) -> Decimal | None:
    """Parse an HTTP Retry-After header (seconds or IMF-fixdate) into non-negative Decimal."""
    if raw_value is None or not isinstance(raw_value, str):
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None

    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        dec = None
    if dec is not None:
        if not dec.is_finite():
            return None
        return Decimal("0") if dec < Decimal("0") else dec

    try:
        parsed_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=UTC)
    else:
        parsed_dt = parsed_dt.astimezone(UTC)

    now_utc = validate_utc_timestamp(utc_now_fn(), "utc_now_fn()")
    delta = parsed_dt - now_utc
    micros = (delta.days * 86_400_000_000) + (delta.seconds * 1_000_000) + delta.microseconds
    if micros <= 0:
        return Decimal("0")
    return Decimal(micros) / Decimal("1000000")


def _build_httpx_timeout(policy: TimeoutPolicy) -> httpx.Timeout:
    connect_sec = _positive_decimal_to_finite_float(
        policy.connect_timeout_seconds, "connect_timeout_seconds"
    )
    read_sec = _positive_decimal_to_finite_float(
        policy.read_timeout_seconds, "read_timeout_seconds"
    )
    return httpx.Timeout(
        connect=connect_sec,
        read=read_sec,
        write=connect_sec,
        pool=connect_sec,
    )


class HttpMarketDataTransport:
    """Thread-safe synchronous HTTPS transport wrapper with policy and error translation."""

    def __init__(
        self,
        *,
        provider_id: str,
        base_url: str,
        token_provider: AccessTokenProvider | None = None,
        default_timeout_policy: TimeoutPolicy | None = None,
        default_headers: Mapping[str, str] | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        max_connections: int = 20,
        max_keepalive_connections: int = 10,
        trust_env: bool = False,
        invalidate_token_on_401: bool = True,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
        error_classifier: Callable[[httpx.Response], MarketDataError | None] | None = None,
    ) -> None:
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        self._base_url = validate_https_base_url(base_url)
        self._base_netloc = urlsplit(self._base_url).netloc

        if token_provider is not None and not isinstance(token_provider, AccessTokenProvider):
            raise DomainValidationError(
                "token_provider must conform to AccessTokenProvider protocol or None."
            )
        if default_timeout_policy is not None and not isinstance(
            default_timeout_policy, TimeoutPolicy
        ):
            raise DomainValidationError(
                "default_timeout_policy must be a TimeoutPolicy instance or None."
            )
        if client is not None and transport is not None:
            raise DomainValidationError(
                "Cannot specify both 'client' and 'transport'; provide at most one."
            )
        if client is not None and not isinstance(client, httpx.Client):
            raise DomainValidationError("client must be an httpx.Client instance or None.")
        if transport is not None and not isinstance(transport, httpx.BaseTransport):
            raise DomainValidationError(
                "transport must be an httpx.BaseTransport instance or None."
            )
        if isinstance(max_connections, bool) or not isinstance(max_connections, int):
            raise DomainValidationError("max_connections must be an integer.")
        if max_connections < 1:
            raise DomainValidationError("max_connections must be >= 1.")
        if isinstance(max_keepalive_connections, bool) or not isinstance(
            max_keepalive_connections, int
        ):
            raise DomainValidationError("max_keepalive_connections must be an integer.")
        if max_keepalive_connections < 0:
            raise DomainValidationError("max_keepalive_connections must be >= 0.")
        if not isinstance(trust_env, bool):
            raise DomainValidationError("trust_env must be a boolean.")
        if not isinstance(invalidate_token_on_401, bool):
            raise DomainValidationError("invalidate_token_on_401 must be a boolean.")
        if not callable(utc_now_fn):
            raise DomainValidationError("utc_now_fn must be callable.")
        if error_classifier is not None and not callable(error_classifier):
            raise DomainValidationError("error_classifier must be callable or None.")

        self._token_provider = token_provider
        self._default_timeout_policy = (
            default_timeout_policy if default_timeout_policy is not None else TimeoutPolicy()
        )
        self._default_headers = _validate_headers(default_headers, "default_headers")
        for key in self._default_headers:
            if key.lower() in _SENSITIVE_HEADER_NAMES:
                raise DomainValidationError(
                    f"Sensitive credential header '{key}' must be supplied via token_provider."
                )

        self._owns_client = client is None
        if client is not None:
            if client.follow_redirects:
                raise DomainValidationError(
                    "Injected httpx.Client must have follow_redirects=False."
                )
            client_base = str(client.base_url).rstrip("/")
            if client_base and client_base != self._base_url:
                raise DomainValidationError(
                    f"Injected httpx.Client base_url ({client_base!r}) does not match "
                    f"configured base_url ({self._base_url!r})."
                )
            self._client = client
        else:
            self._client = httpx.Client(
                base_url=self._base_url,
                transport=transport,
                limits=httpx.Limits(
                    max_connections=max_connections,
                    max_keepalive_connections=max_keepalive_connections,
                ),
                trust_env=trust_env,
                follow_redirects=False,
            )

        self._invalidate_token_on_401 = invalidate_token_on_401
        self._utc_now_fn = utc_now_fn
        self._error_classifier = error_classifier
        self._thread_local = threading.local()
        self._lifecycle_lock = threading.Lock()
        self._closed = False
        self._client_closed = False
        self._in_flight = 0

    @property
    def provider_id(self) -> str:
        """Return configured provider identifier."""
        return self._provider_id

    @property
    def base_url(self) -> str:
        """Return validated fixed HTTPS base URL."""
        return self._base_url

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been initiated."""
        with self._lifecycle_lock:
            return self._closed

    @property
    def effective_timeout_policy(self) -> TimeoutPolicy:
        """Return current thread's active TimeoutPolicy or instance default."""
        thread_policy: TimeoutPolicy | None = getattr(self._thread_local, "timeout_policy", None)
        return thread_policy if thread_policy is not None else self._default_timeout_policy

    def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
        """Apply connect/read/total timeout policy to subsequent calls on this thread."""
        if not isinstance(policy, TimeoutPolicy):
            raise DomainValidationError("policy must be a TimeoutPolicy instance.")
        self._thread_local.timeout_policy = policy

    def _enter_request(self) -> httpx.Client:
        with self._lifecycle_lock:
            if self._closed:
                raise ProviderUnavailableError(
                    f"HTTP transport for '{self._provider_id}' is closed."
                )
            self._in_flight += 1
            return self._client

    def _exit_request(self) -> None:
        client_to_close: httpx.Client | None = None
        with self._lifecycle_lock:
            self._in_flight -= 1
            if (
                self._closed
                and self._in_flight == 0
                and self._owns_client
                and not self._client_closed
            ):
                self._client_closed = True
                client_to_close = self._client
        if client_to_close is not None:
            client_to_close.close()

    def _invalidate_auth_token_safely(self) -> None:
        if self._invalidate_token_on_401 and self._token_provider is not None:
            self._token_provider.invalidate_token()

    def _translate_http_error(self, response: httpx.Response) -> MarketDataError:
        if self._error_classifier is not None:
            classified = self._error_classifier(response)
            if classified is not None:
                if (
                    isinstance(classified, ProviderAuthenticationError)
                    and response.status_code == 401
                ):
                    self._invalidate_auth_token_safely()
                return classified

        status = response.status_code
        if status == 401:
            self._invalidate_auth_token_safely()
            return ProviderAuthenticationError(
                f"Provider '{self._provider_id}' authentication failed (HTTP 401)."
            )
        if status == 403:
            return ProviderAuthenticationError(
                f"Provider '{self._provider_id}' authorization denied (HTTP 403)."
            )
        if status == 404:
            return SymbolNotFoundError(
                f"Requested resource or symbol was not found on '{self._provider_id}' (HTTP 404)."
            )
        if status == 429:
            retry_after = parse_retry_after_seconds(
                response.headers.get("Retry-After"),
                utc_now_fn=self._utc_now_fn,
            )
            return ProviderRateLimitError(
                f"Provider '{self._provider_id}' rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
            )
        if 300 <= status < 400:
            return ProviderUnavailableError(
                f"Provider '{self._provider_id}' returned unexpected HTTP redirect ({status})."
            )
        if 500 <= status < 600:
            return ProviderUnavailableError(
                f"Provider '{self._provider_id}' temporarily unavailable (HTTP {status})."
            )
        return ProviderDataNormalizationError(
            f"Provider '{self._provider_id}' rejected request with HTTP {status}."
        )

    def request(
        self,
        method: str,
        endpoint_path: str,
        *,
        params: Mapping[str, str | int | float | bool] | None = None,
        json_body: object | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_policy: TimeoutPolicy | None = None,
    ) -> httpx.Response:
        """Execute a synchronous HTTPS request with timeout, header, and error translation."""
        clean_method = _validate_http_method(method)
        clean_path = _validate_relative_endpoint_path(endpoint_path)
        if timeout_policy is not None and not isinstance(timeout_policy, TimeoutPolicy):
            raise DomainValidationError("timeout_policy must be a TimeoutPolicy instance or None.")
        extra_headers = _validate_headers(headers, "headers")
        for key in extra_headers:
            if key.lower() in _SENSITIVE_HEADER_NAMES:
                raise DomainValidationError(
                    f"Sensitive credential header '{key}' must be supplied via token_provider."
                )

        target_url = f"{self._base_url}{clean_path}"
        if urlsplit(target_url).netloc != self._base_netloc:
            raise DomainValidationError("Resolved target URL host mismatched fixed base_url.")

        active_policy = (
            timeout_policy if timeout_policy is not None else self.effective_timeout_policy
        )
        httpx_timeout = _build_httpx_timeout(active_policy)

        client = self._enter_request()
        try:
            merged_headers = dict(self._default_headers)
            merged_headers.update(extra_headers)
            if self._token_provider is not None:
                auth_headers = _validate_headers(
                    self._token_provider.get_authorization_headers(), "authorization_headers"
                )
                merged_headers.update(auth_headers)

            try:
                response = client.request(
                    method=clean_method,
                    url=target_url,
                    params=params,
                    json=json_body,
                    headers=merged_headers,
                    timeout=httpx_timeout,
                )
            except httpx.TimeoutException:
                raise ProviderTimeoutError(
                    f"HTTP {clean_method} {clean_path} to '{self._provider_id}' timed out."
                ) from None
            except httpx.HTTPError as exc:
                safe_type = redact_sensitive_text(type(exc).__name__)
                raise ProviderUnavailableError(
                    f"HTTP transport error ({safe_type}) communicating with '{self._provider_id}'."
                ) from None

            if not response.is_success:
                raise self._translate_http_error(response)
            return response
        finally:
            self._exit_request()

    def request_json(
        self,
        method: str,
        endpoint_path: str,
        *,
        params: Mapping[str, str | int | float | bool] | None = None,
        json_body: object | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_policy: TimeoutPolicy | None = None,
    ) -> Any:
        """Execute an HTTPS request and decode JSON strictly into Python primitives."""
        response = self.request(
            method,
            endpoint_path,
            params=params,
            json_body=json_body,
            headers=headers,
            timeout_policy=timeout_policy,
        )
        try:
            return response.json()
        except (ValueError, UnicodeDecodeError):
            raise ProviderDataNormalizationError(
                f"Provider '{self._provider_id}' returned a malformed JSON payload."
            ) from None

    def close(self) -> None:
        """Idempotently close the transport, deferring physical close until in-flight calls end."""
        client_to_close: httpx.Client | None = None
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            if self._in_flight == 0 and self._owns_client and not self._client_closed:
                self._client_closed = True
                client_to_close = self._client
        if client_to_close is not None:
            client_to_close.close()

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
        return (
            f"HttpMarketDataTransport(provider_id={self._provider_id!r}, "
            f"base_url={self._base_url!r}, closed={self.is_closed})"
        )

    def __str__(self) -> str:
        return self.__repr__()
