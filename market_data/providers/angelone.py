"""Angel One SmartAPI REST adapter conforming to OptionsLab MarketDataProvider contracts.

Verified official Angel One SmartAPI endpoints (2026-12-18):
- Authentication / Login: `POST /rest/auth/angelbroking/user/v1/loginByPassword`
- Token Refresh: `POST /rest/auth/angelbroking/jwt/v1/generateTokens`
- User Profile (Health Check): `GET /rest/secure/angelbroking/user/v1/getProfile`
- Logout: `POST /rest/secure/angelbroking/user/v1/logout`
- Market Quote (FULL): `POST /rest/secure/angelbroking/market/v1/quote/`
- Historical Candle Data: `POST /rest/secure/angelbroking/historical/v1/getCandleData`
- Option Greeks (documented limitation):
  `POST /rest/secure/angelbroking/marketData/v1/optionGreek`

Explicit Limitations:
- SmartAPI does NOT expose a unified native REST option-chain endpoint combining option
  prices (bid/ask/LTP), open interest, and underlying spot price across strikes. Calling
  `get_option_chain()` raises `ProviderUnavailableError` rather than fabricating incomplete
  quotes.
- SmartAPI `getCandleData` does not support weekly (`1wk`) or monthly (`1mo`) bars; only
  `1m`, `5m`, `15m`, `1h`, and `1d` are declared in `capabilities.supported_intervals`.
- Interactive password/MPIN/TOTP login parameters are never stored in plain config or
  instance attributes; credentials are accepted only ephemerally as `SecretStr`.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType, TracebackType
from typing import Any, Self
from zoneinfo import ZoneInfo

from pydantic import SecretStr, ValidationError

from config.logging_config import redact_sensitive_text
from config.settings import AppSettings
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    TradingSessionStatus,
)
from core.exceptions import (
    ConfigurationError,
    CurrencyMismatchError,
    DomainValidationError,
    MarketDataError,
    ProviderAuthenticationError,
    ProviderDataNormalizationError,
    ProviderRateLimitError,
    ProviderUnavailableError,
    SymbolNotFoundError,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.validators import (
    validate_currency_code,
    validate_non_blank_text,
    validate_strict_date,
    validate_utc_timestamp,
)
from market_data.instruments import (
    AmbiguousInstrumentError,
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentRegistry,
    InstrumentStatus,
    UnsupportedInstrumentError,
    _validate_clean_identifier,
)
from market_data.normalization import (
    _build_domain_model,
    normalize_decimal,
    normalize_optional_decimal,
    normalize_timestamp,
)
from market_data.policies import TimeoutPolicy
from market_data.providers.auth import _coerce_secret_token, _validate_header_token_component
from market_data.providers.base_http import (
    HttpMarketDataTransport,
    parse_retry_after_seconds,
)

ANGELONE_API_BASE_URL = "https://apiconnect.angelone.in"
ANGELONE_LOGIN_ENDPOINT = "/rest/auth/angelbroking/user/v1/loginByPassword"
ANGELONE_TOKEN_REFRESH_ENDPOINT = "/rest/auth/angelbroking/jwt/v1/generateTokens"
ANGELONE_USER_PROFILE_ENDPOINT = "/rest/secure/angelbroking/user/v1/getProfile"
ANGELONE_LOGOUT_ENDPOINT = "/rest/secure/angelbroking/user/v1/logout"
ANGELONE_MARKET_QUOTE_ENDPOINT = "/rest/secure/angelbroking/market/v1/quote/"
ANGELONE_HISTORICAL_CANDLE_ENDPOINT = "/rest/secure/angelbroking/historical/v1/getCandleData"
ANGELONE_OPTION_GREEKS_ENDPOINT = "/rest/secure/angelbroking/marketData/v1/optionGreek"

ANGELONE_AUTH_DOCS_URL = "https://smartapi.angelbroking.com/docs/User"
ANGELONE_MARKET_QUOTE_DOCS_URL = "https://smartapi.angelbroking.com/docs/MarketData"
ANGELONE_HISTORICAL_DOCS_URL = "https://smartapi.angelbroking.com/docs/Historical"
ANGELONE_RATE_LIMITS_DOCS_URL = "https://smartapi.angelbroking.com/docs/RateLimit"
ANGELONE_EXCEPTIONS_DOCS_URL = "https://smartapi.angelbroking.com/docs/Exceptions"
ANGELONE_WEBSOCKET_DOCS_URL = "https://smartapi.angelbroking.com/docs/WebSocket2"

_IST = ZoneInfo("Asia/Kolkata")
_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MIN_VALID_EPOCH_MS = 315_532_800_000
_MAX_VALID_EPOCH_MS = 4_102_444_800_000
_MAX_ANGELONE_QUOTE_RPM = 500  # Quote & market API ceiling: 500/min

_SPOT_ASSET_KINDS = frozenset(
    {
        InstrumentKind.EQUITY,
        InstrumentKind.INDEX,
        InstrumentKind.ETF,
    }
)

_ANGELONE_INTERVAL_MAP: Mapping[BarInterval, str] = {
    BarInterval.ONE_MINUTE: "ONE_MINUTE",
    BarInterval.FIVE_MINUTES: "FIVE_MINUTE",
    BarInterval.FIFTEEN_MINUTES: "FIFTEEN_MINUTE",
    BarInterval.ONE_HOUR: "ONE_HOUR",
    BarInterval.ONE_DAY: "ONE_DAY",
}

_SAFE_ERROR_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,32}\Z")
_SMARTAPI_AUTH_ERROR_CODES = frozenset({"AG8001", "AG8002", "AG8003", "AB1010", "AB1050", "AB1007"})
_SMARTAPI_TRANSIENT_ERROR_CODES = frozenset({"AB1004", "AB2001", "AB1000"})
_SMARTAPI_NOT_FOUND_ERROR_CODES = frozenset({"AB1009", "AB1019"})
_FEED_TIME_PATTERN = re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4} \d{2}:\d{2}:\d{2}\Z")


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _strip_optional_bearer(secret: SecretStr | None) -> SecretStr | None:
    if secret is None:
        return None
    raw = secret.get_secret_value()
    if raw.lower().startswith("bearer "):
        stripped = _validate_header_token_component(raw[7:], "jwt_token")
        return SecretStr(stripped)
    return secret


class AngelOneSessionProvider:
    """Thread-safe SmartAPI `AccessTokenProvider` managing SecretStr session tokens."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        jwt_token: SecretStr | str | None = None,
        refresh_token: SecretStr | str | None = None,
        feed_token: SecretStr | str | None = None,
        client_local_ip: str = "127.0.0.1",
        client_public_ip: str = "127.0.0.1",
        mac_address: str = "00:00:00:00:00:00",
        user_type: str = "USER",
        source_id: str = "WEB",
    ) -> None:
        coerced_key = _coerce_secret_token(api_key, "api_key")
        if coerced_key is None:
            raise DomainValidationError("api_key must not be None.")
        self._api_key: SecretStr = coerced_key
        self._jwt_token: SecretStr | None = _strip_optional_bearer(
            _coerce_secret_token(jwt_token, "jwt_token")
        )
        self._refresh_token: SecretStr | None = _coerce_secret_token(refresh_token, "refresh_token")
        self._feed_token: SecretStr | None = _coerce_secret_token(feed_token, "feed_token")

        self._client_local_ip = _validate_header_token_component(client_local_ip, "client_local_ip")
        self._client_public_ip = _validate_header_token_component(
            client_public_ip, "client_public_ip"
        )
        self._mac_address = _validate_header_token_component(mac_address, "mac_address")
        self._user_type = _validate_header_token_component(user_type, "user_type")
        self._source_id = _validate_header_token_component(source_id, "source_id")

        self._lock = threading.Lock()
        self._thread_local = threading.local()
        self._token_generation: int = 0

    @property
    def token_generation(self) -> int:
        """Return monotonically increasing token state generation counter."""
        with self._lock:
            return self._token_generation

    @property
    def has_token(self) -> bool:
        """Return True when an active JWT access token is held."""
        with self._lock:
            return self._jwt_token is not None

    @property
    def has_refresh_token(self) -> bool:
        """Return True when a refresh token is held for session renewal."""
        with self._lock:
            return self._refresh_token is not None

    @property
    def has_feed_token(self) -> bool:
        """Return True when a WebSocket feed token is held."""
        with self._lock:
            return self._feed_token is not None

    @contextmanager
    def _preauth_headers_context(self) -> Any:
        prev = getattr(self._thread_local, "allow_preauth", False)
        self._thread_local.allow_preauth = True
        try:
            yield
        finally:
            self._thread_local.allow_preauth = prev

    def get_authorization_headers(self) -> MappingProxyType[str, str]:
        """Return immutable SmartAPI request headers without leaking secrets."""
        allow_preauth = bool(getattr(self._thread_local, "allow_preauth", False))
        with self._lock:
            jwt = self._jwt_token
            api_key = self._api_key.get_secret_value()
        headers: dict[str, str] = {
            "X-PrivateKey": api_key,
            "X-UserType": self._user_type,
            "X-SourceID": self._source_id,
            "X-ClientLocalIP": self._client_local_ip,
            "X-ClientPublicIP": self._client_public_ip,
            "X-MACAddress": self._mac_address,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if allow_preauth:
            return MappingProxyType(headers)
        if jwt is None:
            raise ProviderAuthenticationError(
                "Angel One JWT session token is missing or expired; login or refresh is required."
            )
        headers["Authorization"] = f"Bearer {jwt.get_secret_value()}"
        return MappingProxyType(headers)

    def get_websocket_auth_headers(
        self,
        *,
        client_code: SecretStr | str,
        include_bearer_prefix: bool = True,
    ) -> MappingProxyType[str, str]:
        """Return immutable SmartAPI WebSocket v2 handshake headers without storing client_code."""
        coerced_client = _coerce_secret_token(client_code, "client_code")
        if coerced_client is None:
            raise DomainValidationError("client_code must not be None.")
        with self._lock:
            jwt = self._jwt_token
            feed = self._feed_token
            api_key = self._api_key.get_secret_value()
        if jwt is None:
            raise ProviderAuthenticationError(
                "Angel One JWT session token is missing or expired; login or refresh is required."
            )
        if feed is None:
            raise ProviderAuthenticationError(
                "Angel One feedToken is missing; SmartAPI WebSocket v2 streaming requires login."
            )
        raw_jwt = jwt.get_secret_value()
        auth_val = f"Bearer {raw_jwt}" if include_bearer_prefix else raw_jwt
        return MappingProxyType(
            {
                "Authorization": auth_val,
                "x-api-key": api_key,
                "x-client-code": coerced_client.get_secret_value(),
                "x-feed-token": feed.get_secret_value(),
            }
        )

    def get_refresh_token_secret(self) -> SecretStr:
        """Return current refresh token wrapped in SecretStr, or raise if unavailable."""
        with self._lock:
            if self._refresh_token is None:
                raise ProviderAuthenticationError(
                    "Angel One refresh token is unavailable; explicit login is required."
                )
            return self._refresh_token

    def replace_tokens(
        self,
        *,
        jwt_token: SecretStr | str,
        refresh_token: SecretStr | str | None = None,
        feed_token: SecretStr | str | None = None,
        reset_missing: bool = False,
    ) -> None:
        """Validate and atomically update held session tokens."""
        coerced_jwt = _strip_optional_bearer(_coerce_secret_token(jwt_token, "jwt_token"))
        if coerced_jwt is None:
            raise DomainValidationError("jwt_token must not be None.")
        coerced_refresh = _coerce_secret_token(refresh_token, "refresh_token")
        coerced_feed = _coerce_secret_token(feed_token, "feed_token")
        with self._lock:
            self._jwt_token = coerced_jwt
            if reset_missing or coerced_refresh is not None:
                self._refresh_token = coerced_refresh
            if reset_missing or coerced_feed is not None:
                self._feed_token = coerced_feed
            self._token_generation += 1

    def invalidate_token(
        self,
        *,
        expected_authorization_header: str | None = None,
        expected_generation: int | None = None,
    ) -> None:
        """Clear held JWT only if still matching the invalidated token/generation."""
        with self._lock:
            if expected_generation is not None and self._token_generation != expected_generation:
                return
            if expected_authorization_header is not None:
                if self._jwt_token is None:
                    return
                if f"Bearer {self._jwt_token.get_secret_value()}" != expected_authorization_header:
                    return
            if self._jwt_token is not None:
                self._jwt_token = None
                self._token_generation += 1

    def clear_session_tokens_if_refresh_matches(self, expected_refresh: SecretStr) -> None:
        """Clear session tokens only if refresh token has not been rotated concurrently."""
        target_val = expected_refresh.get_secret_value()
        with self._lock:
            if (
                self._refresh_token is not None
                and self._refresh_token.get_secret_value() == target_val
            ):
                self._jwt_token = None
                self._refresh_token = None
                self._feed_token = None
                self._token_generation += 1

    def clear_all_session_tokens(self) -> None:
        """Clear JWT, refresh, and feed tokens completely (preserving API key only)."""
        with self._lock:
            self._jwt_token = None
            self._refresh_token = None
            self._feed_token = None
            self._token_generation += 1

    def __repr__(self) -> str:
        return (
            f"AngelOneSessionProvider(user_type={self._user_type!r}, "
            f"source_id={self._source_id!r}, has_token={self.has_token}, "
            f"has_refresh_token={self.has_refresh_token})"
        )

    def __str__(self) -> str:
        return self.__repr__()


def _classify_smartapi_error(
    *,
    provider_id: str,
    status_code: int | None,
    payload: object,
    retry_after_header: object = None,
    utc_now_fn: Callable[[], datetime] = _default_utc_now,
) -> tuple[MarketDataError, bool] | None:
    """Classify SmartAPI JSON envelope (`status: false`, `errorcode`) and HTTP status.

    Returns `(exception, should_invalidate_jwt)` or `None`.
    """
    error_code = ""
    raw_msg = ""
    if isinstance(payload, Mapping):
        raw_code = payload.get("errorcode") or payload.get("errorCode")
        if isinstance(raw_code, str) and _SAFE_ERROR_CODE_PATTERN.fullmatch(raw_code.strip()):
            error_code = raw_code.strip().upper()
        msg_obj = payload.get("message")
        if isinstance(msg_obj, str):
            raw_msg = redact_sensitive_text(msg_obj.strip())

    code_tag = f" [{error_code}]" if error_code else ""
    lower_msg = raw_msg.lower()

    if error_code in _SMARTAPI_AUTH_ERROR_CODES:
        return (
            ProviderAuthenticationError(
                redact_sensitive_text(
                    f"Provider '{provider_id}' rejected SmartAPI session token{code_tag}."
                )
            ),
            True,
        )
    if "exceeding access rate" in lower_msg or "access rate" in lower_msg or status_code == 429:
        retry_after = parse_retry_after_seconds(retry_after_header, utc_now_fn=utc_now_fn)
        return (
            ProviderRateLimitError(
                redact_sensitive_text(f"Provider '{provider_id}' rate limit exceeded{code_tag}."),
                retry_after_seconds=retry_after,
            ),
            False,
        )
    if error_code in _SMARTAPI_TRANSIENT_ERROR_CODES:
        return (
            ProviderUnavailableError(
                redact_sensitive_text(
                    f"Provider '{provider_id}' experienced transient SmartAPI failure{code_tag}."
                )
            ),
            False,
        )
    if error_code in _SMARTAPI_NOT_FOUND_ERROR_CODES:
        return (
            SymbolNotFoundError(
                redact_sensitive_text(
                    f"Requested instrument was not found on '{provider_id}'{code_tag}."
                )
            ),
            False,
        )

    if status_code is None:
        return None
    if status_code == 401:
        return (
            ProviderAuthenticationError(
                redact_sensitive_text(
                    f"Provider '{provider_id}' authentication failed (HTTP 401){code_tag}."
                )
            ),
            True,
        )
    if status_code == 403:
        return (
            ProviderAuthenticationError(
                redact_sensitive_text(
                    f"Provider '{provider_id}' authorization denied (HTTP 403){code_tag}."
                )
            ),
            False,
        )
    if status_code == 404:
        return (
            SymbolNotFoundError(
                redact_sensitive_text(
                    f"Requested SmartAPI resource was not found on '{provider_id}' (HTTP 404)"
                    f"{code_tag}."
                )
            ),
            False,
        )
    if 500 <= status_code < 600:
        return (
            ProviderUnavailableError(
                redact_sensitive_text(
                    f"Provider '{provider_id}' temporarily unavailable (HTTP {status_code})"
                    f"{code_tag}."
                )
            ),
            False,
        )
    if 400 <= status_code < 500:
        return (
            ProviderDataNormalizationError(
                redact_sensitive_text(
                    f"Provider '{provider_id}' rejected SmartAPI request (HTTP {status_code})"
                    f"{code_tag}."
                )
            ),
            False,
        )
    return None


def _build_angelone_http_error_classifier(
    provider_id: str,
    utc_now_fn: Callable[[], datetime],
    on_invalidate_token: Callable[[str | None], None] | None = None,
) -> Callable[[Any], MarketDataError | None]:
    def _classifier(response: Any) -> MarketDataError | None:
        try:
            payload: object = response.json()
        except (ValueError, UnicodeDecodeError):
            payload = None
        classified = _classify_smartapi_error(
            provider_id=provider_id,
            status_code=getattr(response, "status_code", None),
            payload=payload,
            retry_after_header=response.headers.get("Retry-After"),
            utc_now_fn=utc_now_fn,
        )
        if classified is None:
            return None
        err, should_invalidate = classified
        if should_invalidate and on_invalidate_token is not None:
            req = getattr(response, "request", None)
            req_headers = getattr(req, "headers", None)
            raw_auth = req_headers.get("Authorization") if req_headers is not None else None
            auth_hdr = raw_auth if isinstance(raw_auth, str) else None
            on_invalidate_token(auth_hdr)
        return err

    return _classifier


def _normalize_angelone_timestamp(raw_value: object, field_name: str) -> datetime:
    """Normalize SmartAPI timestamps (`13-Mar-2024 11:07:56`, ISO-8601, epoch ms) into UTC."""
    if isinstance(raw_value, bool):
        raise ProviderDataNormalizationError(f"{field_name} cannot be a boolean.")
    if isinstance(raw_value, float):
        raise ProviderDataNormalizationError(
            f"{field_name} cannot be a float; expected timestamp string or epoch ms."
        )
    if isinstance(raw_value, int):
        if raw_value < _MIN_VALID_EPOCH_MS or raw_value > _MAX_VALID_EPOCH_MS:
            raise ProviderDataNormalizationError(
                f"{field_name} epoch milliseconds out of supported range: {raw_value}."
            )
        sec, rem_ms = divmod(raw_value, 1000)
        return _UNIX_EPOCH_UTC + timedelta(seconds=sec, milliseconds=rem_ms)
    if isinstance(raw_value, str):
        cleaned = validate_non_blank_text(raw_value, field_name)
        if _FEED_TIME_PATTERN.fullmatch(cleaned):
            try:
                dt_ist = datetime.strptime(f"{cleaned} +0530", "%d-%b-%Y %H:%M:%S %z")
            except ValueError as exc:
                raise ProviderDataNormalizationError(
                    f"{field_name} '{cleaned}' is not a valid SmartAPI feed timestamp: {exc}"
                ) from None
            return dt_ist.astimezone(UTC)
        if cleaned.isdigit():
            return _normalize_angelone_timestamp(int(cleaned), field_name)
        return normalize_timestamp(cleaned, field_name, default_tz=_IST)
    if isinstance(raw_value, datetime):
        return normalize_timestamp(raw_value, field_name, default_tz=_IST)
    raise ProviderDataNormalizationError(
        f"{field_name} has unsupported timestamp type {type(raw_value).__name__}."
    )


def _extract_smartapi_depth_side(
    levels: object,
    side_name: str,
) -> tuple[Decimal | None, Decimal | None]:
    if levels is None:
        return None, None
    if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
        raise ProviderDataNormalizationError(
            f"Angel One depth.{side_name} must be a sequence of book levels."
        )
    if not levels:
        return None, None
    top = levels[0]
    if not isinstance(top, Mapping):
        raise ProviderDataNormalizationError(f"Angel One depth.{side_name}[0] must be a mapping.")
    price = normalize_optional_decimal(top.get("price"), f"depth.{side_name}[0].price")
    qty = normalize_optional_decimal(top.get("quantity"), f"depth.{side_name}[0].quantity")
    if price is None or price == Decimal("0"):
        if price == Decimal("0") and qty is not None and qty > Decimal("0"):
            raise ProviderDataNormalizationError(
                f"Angel One depth.{side_name}[0] has zero price with positive quantity ({qty})."
            )
        return None, None
    return price, qty


class AngelOneMarketDataProvider:
    """Live Angel One SmartAPI REST adapter conforming to `MarketDataProvider` contracts."""

    def __init__(
        self,
        *,
        registry: InstrumentRegistry,
        session_provider: AngelOneSessionProvider,
        provider_id: str = "angelone",
        transport: HttpMarketDataTransport | None = None,
        http_backend: Any | None = None,
        base_url: str = ANGELONE_API_BASE_URL,
        default_timeout_policy: TimeoutPolicy | None = None,
        default_currency: str | None = None,
        default_exchange: str | None = None,
        auto_refresh_on_auth_error: bool = True,
        logout_on_close: bool = False,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if not isinstance(registry, InstrumentRegistry):
            raise DomainValidationError("registry must be an InstrumentRegistry instance.")
        if not isinstance(session_provider, AngelOneSessionProvider):
            raise DomainValidationError(
                "session_provider must be an AngelOneSessionProvider instance."
            )
        if not isinstance(auto_refresh_on_auth_error, bool):
            raise DomainValidationError("auto_refresh_on_auth_error must be a boolean.")
        if not isinstance(logout_on_close, bool):
            raise DomainValidationError("logout_on_close must be a boolean.")
        if not callable(utc_now_fn):
            raise DomainValidationError("utc_now_fn must be callable.")

        self._registry = registry
        self._session_provider = session_provider
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        self._default_currency = (
            validate_currency_code(default_currency, "default_currency")
            if default_currency is not None
            else None
        )
        self._default_exchange = (
            _validate_clean_identifier(default_exchange, "default_exchange", uppercase=True)
            if default_exchange is not None
            else None
        )
        self._auto_refresh = auto_refresh_on_auth_error
        self._logout_on_close = logout_on_close
        self._utc_now_fn = utc_now_fn
        self._refresh_lock = threading.Lock()

        if transport is not None:
            if not isinstance(transport, HttpMarketDataTransport):
                raise DomainValidationError(
                    "transport must be an HttpMarketDataTransport instance or None."
                )
            if (
                http_backend is not None
                or base_url != ANGELONE_API_BASE_URL
                or default_timeout_policy is not None
            ):
                raise DomainValidationError(
                    "Provide either 'transport' or direct HTTP configuration, not both."
                )
            if transport.provider_id != self._provider_id:
                raise DomainValidationError(
                    f"transport.provider_id '{transport.provider_id}' does not match "
                    f"provider_id '{self._provider_id}'."
                )
            self._transport = transport
        else:
            self._transport = HttpMarketDataTransport(
                provider_id=self._provider_id,
                base_url=base_url,
                token_provider=session_provider,
                default_timeout_policy=default_timeout_policy,
                transport=http_backend,
                invalidate_token_on_401=False,
                utc_now_fn=utc_now_fn,
                error_classifier=_build_angelone_http_error_classifier(
                    self._provider_id,
                    utc_now_fn,
                    on_invalidate_token=lambda auth_hdr: session_provider.invalidate_token(
                        expected_authorization_header=auth_hdr
                    ),
                ),
            )

        self._capabilities = ProviderCapabilities(
            provider_id=self._provider_id,
            display_name="Angel One SmartAPI Provider",
            supported_asset_categories=(
                AssetCategory.EQUITY,
                AssetCategory.ETF,
                AssetCategory.INDEX,
            ),
            supports_historical_ohlcv=True,
            supports_underlying_quotes=True,
            supports_option_chains=False,
            supports_real_time=True,
            provides_delayed_quotes=False,
            typical_delay_seconds=None,
            supported_intervals=tuple(_ANGELONE_INTERVAL_MAP.keys()),
            requires_api_key=True,
            max_requests_per_minute=_MAX_ANGELONE_QUOTE_RPM,
        )

    @classmethod
    def from_settings(
        cls,
        settings: AppSettings,
        *,
        registry: InstrumentRegistry,
        session_provider: AngelOneSessionProvider | None = None,
        provider_id: str = "angelone",
        transport: HttpMarketDataTransport | None = None,
        http_backend: Any | None = None,
        base_url: str = ANGELONE_API_BASE_URL,
        default_currency: str | None = None,
        default_exchange: str | None = None,
        auto_refresh_on_auth_error: bool = True,
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> AngelOneMarketDataProvider:
        """Build `AngelOneMarketDataProvider` from `AppSettings` without plaintext PIN/TOTP."""
        if not isinstance(settings, AppSettings):
            raise DomainValidationError("settings must be an AppSettings instance.")
        if settings.market_data_provider != "angelone":
            raise ConfigurationError(
                f"Cannot construct AngelOneMarketDataProvider when "
                f"market_data_provider={settings.market_data_provider!r}."
            )
        resolved_session = session_provider
        if resolved_session is None:
            if settings.market_data_api_key is None:
                raise ConfigurationError(
                    "Angel One provider requires OPTIONSLAB_MARKET_DATA_API_KEY or "
                    "an explicit AngelOneSessionProvider."
                )
            resolved_session = AngelOneSessionProvider(
                api_key=settings.market_data_api_key,
                jwt_token=settings.market_data_access_token,
            )

        if transport is not None:
            if http_backend is not None:
                raise DomainValidationError(
                    "Specify either 'transport' or 'http_backend', not both."
                )
            return cls(
                registry=registry,
                session_provider=resolved_session,
                provider_id=provider_id,
                transport=transport,
                default_currency=default_currency,
                default_exchange=default_exchange,
                auto_refresh_on_auth_error=auto_refresh_on_auth_error,
                utc_now_fn=utc_now_fn,
            )

        total_sec = Decimal(settings.market_data_timeout_seconds)
        connect_sec = (
            Decimal(settings.market_data_connect_timeout_seconds)
            if settings.market_data_connect_timeout_seconds is not None
            else min(Decimal("5"), total_sec)
        )
        timeout_policy = TimeoutPolicy(
            connect_timeout_seconds=connect_sec,
            read_timeout_seconds=total_sec,
            total_timeout_seconds=total_sec,
        )
        return cls(
            registry=registry,
            session_provider=resolved_session,
            provider_id=provider_id,
            http_backend=http_backend,
            base_url=base_url,
            default_timeout_policy=timeout_policy,
            default_currency=default_currency,
            default_exchange=default_exchange,
            auto_refresh_on_auth_error=auto_refresh_on_auth_error,
            utc_now_fn=utc_now_fn,
        )

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this market-data provider."""
        return self._provider_id

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return immutable SmartAPI capability declaration."""
        return self._capabilities

    @property
    def session_provider(self) -> AngelOneSessionProvider:
        """Return associated SmartAPI session provider."""
        return self._session_provider

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been initiated."""
        return self._transport.is_closed

    def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
        """Apply connect/read/total timeout policy to subsequent calls on this thread."""
        self._transport.apply_timeout_policy(policy)

    def _unwrap_smartapi_response(
        self,
        payload: object,
        endpoint_desc: str,
        *,
        expected_generation: int | None = None,
    ) -> Any:
        if not isinstance(payload, Mapping):
            raise ProviderDataNormalizationError(
                f"Angel One {endpoint_desc} response must be a JSON object mapping."
            )
        status_flag = payload.get("status")
        if not isinstance(status_flag, bool):
            raise ProviderDataNormalizationError(
                f"Angel One {endpoint_desc} response must include boolean 'status'."
            )
        if not status_flag:
            classified = _classify_smartapi_error(
                provider_id=self._provider_id,
                status_code=None,
                payload=payload,
                utc_now_fn=self._utc_now_fn,
            )
            if classified is not None:
                err, should_invalidate = classified
                if should_invalidate:
                    self._session_provider.invalidate_token(expected_generation=expected_generation)
                raise err
            raise ProviderDataNormalizationError(
                f"Angel One {endpoint_desc} returned status=false without recognized details."
            )
        if "data" not in payload or payload["data"] is None:
            raise ProviderDataNormalizationError(
                f"Angel One {endpoint_desc} response is missing required 'data' payload."
            )
        return payload["data"]

    def _extract_token_bundle(
        self, data: object, operation: str
    ) -> tuple[str, str | None, str | None]:
        if not isinstance(data, Mapping):
            raise ProviderDataNormalizationError(f"Angel One {operation} 'data' must be a mapping.")
        raw_jwt = data.get("jwtToken")
        if not isinstance(raw_jwt, str) or not raw_jwt.strip():
            raise ProviderDataNormalizationError(
                f"Angel One {operation} response missing valid 'jwtToken'."
            )
        raw_refresh = data.get("refreshToken")
        raw_feed = data.get("feedToken")
        refresh_str = raw_refresh if isinstance(raw_refresh, str) and raw_refresh.strip() else None
        feed_str = raw_feed if isinstance(raw_feed, str) and raw_feed.strip() else None
        return raw_jwt, refresh_str, feed_str

    def login_with_credentials(
        self,
        *,
        client_code: SecretStr | str,
        password_or_mpin: SecretStr | str,
        totp: SecretStr | str,
    ) -> None:
        """Authenticate ephemerally against `loginByPassword` and store SecretStr tokens."""
        c_code = _coerce_secret_token(client_code, "client_code")
        c_pwd = _coerce_secret_token(password_or_mpin, "password_or_mpin")
        c_totp = _coerce_secret_token(totp, "totp")
        if c_code is None or c_pwd is None or c_totp is None:
            raise DomainValidationError("client_code, password_or_mpin, and totp are required.")

        body = {
            "clientcode": c_code.get_secret_value(),
            "password": c_pwd.get_secret_value(),
            "totp": c_totp.get_secret_value(),
        }
        with self._refresh_lock:
            with self._session_provider._preauth_headers_context():
                payload = self._transport.request_json(
                    "POST", ANGELONE_LOGIN_ENDPOINT, json_body=body
                )
            data = self._unwrap_smartapi_response(payload, "loginByPassword")
            jwt, refresh, feed = self._extract_token_bundle(data, "loginByPassword")
            self._session_provider.replace_tokens(
                jwt_token=jwt,
                refresh_token=refresh,
                feed_token=feed,
                reset_missing=True,
            )

    def refresh_session(self, *, expected_generation: int | None = None) -> None:
        """Renew JWT access token once using stored `refreshToken` via `generateTokens`."""
        with self._refresh_lock:
            if (
                expected_generation is not None
                and self._session_provider.has_token
                and self._session_provider.token_generation != expected_generation
            ):
                return
            refresh_secret = self._session_provider.get_refresh_token_secret()
            with self._session_provider._preauth_headers_context():
                try:
                    payload = self._transport.request_json(
                        "POST",
                        ANGELONE_TOKEN_REFRESH_ENDPOINT,
                        json_body={"refreshToken": refresh_secret.get_secret_value()},
                    )
                    data = self._unwrap_smartapi_response(payload, "generateTokens")
                    jwt, new_refresh, feed = self._extract_token_bundle(data, "generateTokens")
                except ProviderAuthenticationError:
                    self._session_provider.clear_session_tokens_if_refresh_matches(refresh_secret)
                    raise
                except MarketDataError:
                    raise
            self._session_provider.replace_tokens(
                jwt_token=jwt, refresh_token=new_refresh, feed_token=feed
            )

    def logout(self, *, client_code: SecretStr | str | None = None) -> None:
        """Terminate remote session (when JWT present) and clear all held session tokens."""
        body: dict[str, str] | None = None
        if client_code is not None:
            c_code = _coerce_secret_token(client_code, "client_code")
            if c_code is not None:
                body = {"clientcode": c_code.get_secret_value()}
        with self._refresh_lock:
            try:
                if self._session_provider.has_token and not self._transport.is_closed:
                    payload = self._transport.request_json(
                        "POST",
                        ANGELONE_LOGOUT_ENDPOINT,
                        json_body=body,
                    )
                    self._unwrap_smartapi_response(payload, "logout")
            finally:
                self._session_provider.clear_all_session_tokens()

    def _request_smartapi_json(
        self,
        method: str,
        endpoint_path: str,
        *,
        endpoint_desc: str,
        json_body: object | None = None,
    ) -> Any:
        gen_before = self._session_provider.token_generation
        try:
            payload = self._transport.request_json(method, endpoint_path, json_body=json_body)
            return self._unwrap_smartapi_response(
                payload, endpoint_desc, expected_generation=gen_before
            )
        except ProviderAuthenticationError:
            if not self._auto_refresh:
                raise
            already_refreshed = (
                self._session_provider.has_token
                and self._session_provider.token_generation != gen_before
            )
            if not already_refreshed:
                if not self._session_provider.has_refresh_token:
                    raise
                self.refresh_session(expected_generation=gen_before)
            gen_retry = self._session_provider.token_generation
            payload = self._transport.request_json(method, endpoint_path, json_body=json_body)
            return self._unwrap_smartapi_response(
                payload, endpoint_desc, expected_generation=gen_retry
            )

    def _validate_active_spot_record(
        self,
        rec: CanonicalInstrumentRecord,
        query_desc: str,
    ) -> CanonicalInstrumentRecord:
        if rec.status != InstrumentStatus.ACTIVE:
            raise SymbolNotFoundError(
                f"Instrument '{query_desc}' is not ACTIVE in registry (status={rec.status.value})."
            )
        if rec.instrument_kind not in _SPOT_ASSET_KINDS:
            raise UnsupportedInstrumentError(
                f"Instrument '{rec.instrument_key}' has unsupported underlying kind "
                f"'{rec.instrument_kind.value}'."
            )
        if rec.exchange_token is None:
            raise ProviderDataNormalizationError(
                f"Angel One instrument '{rec.instrument_key}' lacks required 'exchange_token'."
            )
        return rec

    def _resolve_currency_for_record(self, rec: CanonicalInstrumentRecord) -> str:
        if rec.currency is not None:
            if self._default_currency is not None and rec.currency != self._default_currency:
                raise CurrencyMismatchError(
                    f"Instrument '{rec.instrument_key}' currency '{rec.currency}' conflicts "
                    f"with configured default_currency '{self._default_currency}'."
                )
            return rec.currency
        if self._default_currency is not None:
            return self._default_currency
        raise ProviderDataNormalizationError(
            f"Currency is unavailable on instrument '{rec.instrument_key}' and no "
            "default_currency was supplied."
        )

    def _build_underlying_asset(self, rec: CanonicalInstrumentRecord) -> UnderlyingAsset:
        currency = self._resolve_currency_for_record(rec)
        try:
            return rec.to_underlying_asset(currency=currency)
        except (ValidationError, DomainValidationError, MarketDataError) as exc:
            raise ProviderDataNormalizationError(
                f"Failed to normalize UnderlyingAsset: {exc}"
            ) from exc

    def _resolve_underlying_record(self, symbol: str) -> CanonicalInstrumentRecord:
        cleaned = validate_non_blank_text(symbol, "symbol")
        if "|" in cleaned:
            rec = self._registry.get_by_instrument_key(cleaned, exchange=self._default_exchange)
            return self._validate_active_spot_record(rec, cleaned)

        upper_clean = cleaned.upper()
        # Evaluate all matching spot identifiers simultaneously so '-EQ' vs bare symbols on BSE/NSE
        # surface AmbiguousInstrumentError rather than silently preferring one exchange.
        spot_candidates = [
            cand
            for kind in _SPOT_ASSET_KINDS
            for cand in self._registry.find_instruments(
                exchange=self._default_exchange,
                instrument_kind=kind,
                include_inactive=True,
            )
            if (
                cand.trading_symbol.upper() == upper_clean
                or cand.trading_symbol.upper() == f"{upper_clean}-EQ"
                or cand.metadata.get("short_name", "").upper() == upper_clean
                or cand.exchange_token == cleaned
            )
        ]
        if len(spot_candidates) > 1:
            keys = ", ".join(c.instrument_key for c in spot_candidates[:5])
            raise AmbiguousInstrumentError(
                f"Ambiguous symbol '{cleaned}': matched multiple Angel One spots ({keys})."
            )
        if len(spot_candidates) == 1:
            return self._validate_active_spot_record(spot_candidates[0], cleaned)

        # Fallback: verify if derivative exists without matching spot to raise kind error
        try:
            rec = self._registry.get_by_trading_symbol(cleaned, exchange=self._default_exchange)
            return self._validate_active_spot_record(rec, cleaned)
        except SymbolNotFoundError:
            pass

        raise SymbolNotFoundError(
            f"Underlying symbol '{cleaned}' was not found in InstrumentRegistry."
        )

    def health_check(self) -> ProviderHealthStatus:
        """Verify SmartAPI session availability via `GET .../getProfile` without exposing PII."""
        t0 = time.monotonic()
        data = self._request_smartapi_json(
            "GET", ANGELONE_USER_PROFILE_ENDPOINT, endpoint_desc="getProfile"
        )
        if not isinstance(data, Mapping):
            raise ProviderDataNormalizationError(
                "Angel One getProfile 'data' payload must be a mapping."
            )
        elapsed_ms_raw = max(0.0, (time.monotonic() - t0) * 1000.0)
        latency_ms = (
            Decimal(str(round(elapsed_ms_raw, 3))) if math.isfinite(elapsed_ms_raw) else None
        )
        checked_at = validate_utc_timestamp(self._utc_now_fn(), "checked_at")
        return ProviderHealthStatus(
            provider_id=self._provider_id,
            is_healthy=True,
            checked_at=checked_at,
            latency_ms=latency_ms,
            message="Angel One SmartAPI session verified",
        )

    def get_underlying_asset(self, symbol: str) -> UnderlyingAsset:
        """Resolve `symbol` via `InstrumentRegistry` into an immutable `UnderlyingAsset`."""
        rec = self._resolve_underlying_record(symbol)
        return self._build_underlying_asset(rec)

    def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
        """Fetch latest quote via SmartAPI `POST .../market/v1/quote/` (FULL mode)."""
        rec = self._resolve_underlying_record(symbol)
        asset = self._build_underlying_asset(rec)
        assert rec.exchange_token is not None

        data = self._request_smartapi_json(
            "POST",
            ANGELONE_MARKET_QUOTE_ENDPOINT,
            endpoint_desc="market quote",
            json_body={
                "mode": "FULL",
                "exchangeTokens": {rec.segment: [rec.exchange_token]},
            },
        )
        retrieved_at = validate_utc_timestamp(self._utc_now_fn(), "retrieved_at")
        if not isinstance(data, Mapping):
            raise ProviderDataNormalizationError(
                "Angel One market quote 'data' payload must be a mapping."
            )

        unfetched = data.get("unfetched")
        if unfetched is not None:
            if isinstance(unfetched, (str, bytes)) or not isinstance(unfetched, Sequence):
                raise ProviderDataNormalizationError(
                    "Angel One market quote 'data.unfetched' must be a sequence when present."
                )
            for fail_item in unfetched:
                if not isinstance(fail_item, Mapping):
                    continue
                raw_fail_tok = fail_item.get("symbolToken")
                if raw_fail_tok is None:
                    raw_fail_tok = fail_item.get("token")
                if raw_fail_tok is None or str(raw_fail_tok).strip() != rec.exchange_token:
                    continue
                raw_fail_exch = fail_item.get("exchange")
                if raw_fail_exch is None or str(raw_fail_exch).strip().upper() in (
                    rec.segment,
                    rec.exchange,
                ):
                    raise SymbolNotFoundError(
                        f"Angel One returned '{rec.instrument_key}' in unfetched quote list."
                    )

        fetched = data.get("fetched")
        if (
            fetched is None
            or isinstance(fetched, (str, bytes))
            or not isinstance(fetched, Sequence)
        ):
            raise ProviderDataNormalizationError(
                "Angel One market quote 'data.fetched' must be a sequence."
            )
        if not fetched:
            raise SymbolNotFoundError(
                f"Angel One returned no fetched quote entries for '{rec.instrument_key}'."
            )

        matched = [
            item
            for item in fetched
            if isinstance(item, Mapping)
            and str(item.get("symbolToken", "")).strip() == rec.exchange_token
            and str(item.get("exchange", rec.segment)).strip().upper()
            in (rec.segment, rec.exchange)
        ]
        if len(matched) > 1:
            raise AmbiguousInstrumentError(
                f"Multiple Angel One quote entries matched '{rec.instrument_key}'."
            )
        if not matched:
            raise SymbolNotFoundError(
                f"Angel One quote response did not match token '{rec.exchange_token}'."
            )
        raw_quote = matched[0]

        raw_ts: object | None = None
        if "exchFeedTime" in raw_quote and raw_quote["exchFeedTime"] is not None:
            raw_ts = raw_quote["exchFeedTime"]
        elif "exchTradeTime" in raw_quote and raw_quote["exchTradeTime"] is not None:
            raw_ts = raw_quote["exchTradeTime"]
        if raw_ts is None:
            raise ProviderDataNormalizationError(
                f"Angel One quote for '{rec.instrument_key}' is missing exchFeedTime/exchTradeTime."
            )
        quote_ts = _normalize_angelone_timestamp(raw_ts, "exchFeedTime")

        last_price = normalize_optional_decimal(raw_quote.get("ltp"), "ltp")
        depth = raw_quote.get("depth")
        if depth is not None and not isinstance(depth, Mapping):
            raise ProviderDataNormalizationError("Angel One quote 'depth' field must be a mapping.")
        if isinstance(depth, Mapping):
            bid, bid_size = _extract_smartapi_depth_side(depth.get("buy"), "buy")
            ask, ask_size = _extract_smartapi_depth_side(depth.get("sell"), "sell")
        else:
            bid = bid_size = ask = ask_size = None

        if bid is None and ask is None and last_price is None:
            raise ProviderDataNormalizationError(
                f"Angel One quote for '{rec.instrument_key}' lacks valid ltp, bid, and ask."
            )

        previous_close = normalize_optional_decimal(
            raw_quote.get("close"), "close", allow_zero=False
        )
        volume = normalize_optional_decimal(raw_quote.get("tradeVolume"), "tradeVolume")

        market_quote = _build_domain_model(
            MarketQuote,
            instrument_id=asset.asset_id,
            bid=bid,
            ask=ask,
            last_price=last_price,
            bid_size=bid_size,
            ask_size=ask_size,
            quote_timestamp=quote_ts,
            source=self._provider_id,
            currency=asset.currency,
            quality_status=DataQualityStatus.VALID,
        )
        return _build_domain_model(
            UnderlyingQuote,
            asset=asset,
            quote=market_quote,
            session_status=TradingSessionStatus.UNKNOWN,
            latency_class=DataLatencyClass.REAL_TIME,
            delay_seconds=None,
            previous_close=previous_close,
            volume=volume,
            retrieved_at=retrieved_at,
        )

    def get_historical_ohlcv(
        self,
        symbol: str,
        *,
        interval: BarInterval,
        start: datetime,
        end: datetime,
    ) -> HistoricalOHLCVSeries:
        """Fetch historical OHLCV bars from SmartAPI `POST .../historical/v1/getCandleData`."""
        if not isinstance(interval, BarInterval):
            raise DomainValidationError("interval must be a BarInterval enum member.")
        smartapi_interval = _ANGELONE_INTERVAL_MAP.get(interval)
        if smartapi_interval is None:
            raise ProviderUnavailableError(
                f"Angel One SmartAPI does not support historical bar interval '{interval.value}'."
            )
        start_utc = validate_utc_timestamp(start, "start")
        end_utc = validate_utc_timestamp(end, "end")
        if start_utc > end_utc:
            raise DomainValidationError("start timestamp cannot be after end timestamp.")

        rec = self._resolve_underlying_record(symbol)
        asset = self._build_underlying_asset(rec)
        assert rec.exchange_token is not None

        from_ist = start_utc.astimezone(_IST).strftime("%Y-%m-%d %H:%M")
        to_ist = end_utc.astimezone(_IST).strftime("%Y-%m-%d %H:%M")

        data = self._request_smartapi_json(
            "POST",
            ANGELONE_HISTORICAL_CANDLE_ENDPOINT,
            endpoint_desc="getCandleData",
            json_body={
                "exchange": rec.segment,
                "symboltoken": rec.exchange_token,
                "interval": smartapi_interval,
                "fromdate": from_ist,
                "todate": to_ist,
            },
        )
        retrieved_at = validate_utc_timestamp(self._utc_now_fn(), "retrieved_at")

        if isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
            raise ProviderDataNormalizationError(
                "Angel One getCandleData 'data' payload must be a sequence of OHLCV rows."
            )

        bars_in_window: list[OHLCVBar] = []
        seen_timestamps: set[datetime] = set()
        for idx, row in enumerate(data):
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) < 6:
                raise ProviderDataNormalizationError(
                    f"Angel One candle row[{idx}] must be a sequence with >= 6 elements."
                )
            bar_ts = _normalize_angelone_timestamp(row[0], f"data[{idx}][0]")
            bar = _build_domain_model(
                OHLCVBar,
                instrument_id=asset.asset_id,
                bar_timestamp=bar_ts,
                interval=interval,
                open=normalize_decimal(row[1], f"data[{idx}].open", allow_zero=False),
                high=normalize_decimal(row[2], f"data[{idx}].high", allow_zero=False),
                low=normalize_decimal(row[3], f"data[{idx}].low", allow_zero=False),
                close=normalize_decimal(row[4], f"data[{idx}].close", allow_zero=False),
                adjusted_close=None,
                volume=normalize_decimal(row[5], f"data[{idx}].volume"),
                currency=asset.currency,
                source=self._provider_id,
                quality_status=DataQualityStatus.VALID,
            )
            if bar_ts in seen_timestamps:
                raise ProviderDataNormalizationError(
                    f"Angel One historical candle response contains duplicate timestamp "
                    f"{bar_ts.isoformat()}."
                )
            seen_timestamps.add(bar_ts)
            if start_utc <= bar_ts <= end_utc:
                bars_in_window.append(bar)

        if not bars_in_window:
            raise SymbolNotFoundError(
                f"No OHLCV bars returned by Angel One for '{rec.instrument_key}' in window."
            )
        bars_in_window.sort(key=lambda b: b.bar_timestamp)
        return _build_domain_model(
            HistoricalOHLCVSeries,
            asset=asset,
            interval=interval,
            bars=tuple(bars_in_window),
            source=self._provider_id,
            latency_class=DataLatencyClass.HISTORICAL,
            retrieved_at=retrieved_at,
        )

    def get_option_chain(
        self,
        symbol: str,
        *,
        expiration_date: date | None = None,
    ) -> OptionChainSnapshot:
        """Raise ProviderUnavailableError: SmartAPI has no native REST option-chain endpoint."""
        validate_non_blank_text(symbol, "symbol")
        if expiration_date is not None:
            validate_strict_date(expiration_date, "expiration_date")
        raise ProviderUnavailableError(
            "Angel One SmartAPI does not provide a native REST option-chain endpoint with option "
            "quotes, open interest, and spot price; optionGreek excludes contract prices."
        )

    def close(self) -> None:
        """Close transport resources idempotently (and optionally trigger remote logout)."""
        if self._logout_on_close:
            with suppress(MarketDataError):
                self.logout()
        self._transport.close()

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
            f"AngelOneMarketDataProvider(provider_id={self._provider_id!r}, "
            f"base_url={self._transport.base_url!r}, closed={self.is_closed})"
        )

    def __str__(self) -> str:
        return self.__repr__()
