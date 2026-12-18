"""Live Upstox REST API v2/v3 market-data provider adapter.

Implements the provider-independent `MarketDataProvider`, `ClosableMarketDataProvider`,
and `TimeoutAwareMarketDataProvider` protocols on top of OptionsLab's synchronous
`HttpMarketDataTransport`, `AccessTokenProvider`, and `InstrumentRegistry`.

Verified official Upstox API endpoints (2026-12-18):
- Market Quote Full Quotes V3: `GET /v3/market-quote/quotes`
- Historical Candle Data V3:
  `GET /v3/historical-candle/{instrument_key}/{unit}/{interval}/{to_date}/{from_date}`
- Put/Call Option Chain V2: `GET /v2/option/chain`
- Option Contracts V2: `GET /v2/option/contract`
- Market Status V2: `GET /v2/market/status/{exchange}`
- User Profile V2: `GET /v2/user/profile`

Does NOT fabricate missing `exercise_style`, `multiplier`, `currency`, `trading_session`,
or quote values, and never logs credentials, access tokens, or authorization headers.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import TracebackType
from typing import Any, Literal, Self
from urllib.parse import quote
from zoneinfo import ZoneInfo

from pydantic import SecretStr, ValidationError

from config.logging_config import redact_sensitive_text
from config.settings import AppSettings
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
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
    OptionChainEntry,
    OptionChainSnapshot,
    ProviderCapabilities,
    ProviderHealthStatus,
    UnderlyingQuote,
)
from core.models.option import OptionContract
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
from market_data.providers.auth import AccessTokenProvider, BearerAccessTokenProvider
from market_data.providers.base_http import (
    HttpMarketDataTransport,
    parse_retry_after_seconds,
)

UPSTOX_API_BASE_URL = "https://api.upstox.com"
UPSTOX_USER_PROFILE_ENDPOINT = "/v2/user/profile"
UPSTOX_MARKET_STATUS_ENDPOINT_PREFIX = "/v2/market/status"
UPSTOX_MARKET_QUOTE_ENDPOINT = "/v3/market-quote/quotes"
UPSTOX_HISTORICAL_CANDLE_ENDPOINT_PREFIX = "/v3/historical-candle"
UPSTOX_OPTION_CHAIN_ENDPOINT = "/v2/option/chain"
UPSTOX_OPTION_CONTRACT_ENDPOINT = "/v2/option/contract"

UPSTOX_AUTH_DOCS_URL = "https://upstox.com/developer/api-documentation/authentication/"
UPSTOX_USER_PROFILE_DOCS_URL = "https://upstox.com/developer/api-documentation/get-profile/"
UPSTOX_MARKET_STATUS_DOCS_URL = "https://upstox.com/developer/api-documentation/get-market-status/"
UPSTOX_FULL_MARKET_QUOTE_DOCS_URL = (
    "https://upstox.com/developer/api-documentation/get-full-market-quote/"
)
UPSTOX_HISTORICAL_CANDLE_V3_DOCS_URL = (
    "https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/"
)
UPSTOX_OPTION_CHAIN_DOCS_URL = (
    "https://upstox.com/developer/api-documentation/get-put-call-option-chain/"
)
UPSTOX_OPTION_CONTRACTS_DOCS_URL = (
    "https://upstox.com/developer/api-documentation/get-option-contracts/"
)
UPSTOX_RATE_LIMITS_DOCS_URL = "https://upstox.com/developer/api-documentation/rate-limiting/"

_IST = ZoneInfo("Asia/Kolkata")
_UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MIN_VALID_EPOCH_MS = 315_532_800_000  # 1980-01-01T00:00:00Z in ms
_MAX_VALID_EPOCH_MS = 4_102_444_800_000  # 2100-01-01T00:00:00Z in ms
_MAX_UPSTOX_RATE_RPM = 500  # Documented: 50/s, 500/min, 2000/30min

_SPOT_ASSET_KINDS = frozenset(
    {
        InstrumentKind.EQUITY,
        InstrumentKind.INDEX,
        InstrumentKind.ETF,
    }
)

_UPSTOX_V3_INTERVAL_MAP: Mapping[BarInterval, tuple[str, str]] = {
    BarInterval.ONE_MINUTE: ("minutes", "1"),
    BarInterval.FIVE_MINUTES: ("minutes", "5"),
    BarInterval.FIFTEEN_MINUTES: ("minutes", "15"),
    BarInterval.ONE_HOUR: ("hours", "1"),
    BarInterval.ONE_DAY: ("days", "1"),
    BarInterval.ONE_WEEK: ("weeks", "1"),
    BarInterval.ONE_MONTH: ("months", "1"),
}

_SAFE_ERROR_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,32}\Z")
_UPSTOX_AUTH_ERROR_CODES = frozenset(
    {
        "UDAPI100050",
        "UDAPI100057",
        "UDAPI100058",
        "UDAPI100059",
        "UDAPI100060",
        "UDAPI100061",
    }
)
_UPSTOX_RATE_LIMIT_ERROR_CODES = frozenset({"UDAPI10005"})
_UPSTOX_NOT_FOUND_ERROR_CODES = frozenset({"UDAPI100011"})


def _default_utc_now() -> datetime:
    return datetime.now(UTC)


def _extract_safe_upstox_error_codes(payload: object) -> tuple[str, ...]:
    if not isinstance(payload, Mapping):
        return ()
    errors = payload.get("errors")
    if isinstance(errors, (str, bytes)) or not isinstance(errors, Sequence):
        return ()
    codes: list[str] = []
    for item in errors:
        if isinstance(item, Mapping):
            raw_code = item.get("error_code")
            if isinstance(raw_code, str):
                cleaned = raw_code.strip()
                if _SAFE_ERROR_CODE_PATTERN.fullmatch(cleaned):
                    codes.append(cleaned)
    return tuple(codes)


def _classify_upstox_error_payload(
    *,
    provider_id: str,
    status_code: int | None,
    payload: object,
    retry_after_header: object = None,
    utc_now_fn: Callable[[], datetime] = _default_utc_now,
) -> tuple[MarketDataError, bool] | None:
    """Map Upstox JSON error envelope / HTTP status to sanitized `MarketDataError`.

    Returns `(exception, should_invalidate_token)` or `None` for generic transport fallback.
    Never embeds raw headers, credentials, or unredacted response payloads.
    """
    codes = _extract_safe_upstox_error_codes(payload)
    code_suffix = f" [{', '.join(codes)}]" if codes else ""

    for code in codes:
        if code in _UPSTOX_AUTH_ERROR_CODES:
            msg = redact_sensitive_text(
                f"Provider '{provider_id}' rejected authentication token{code_suffix}."
            )
            return ProviderAuthenticationError(msg), True
        if code in _UPSTOX_RATE_LIMIT_ERROR_CODES:
            retry_after = parse_retry_after_seconds(retry_after_header, utc_now_fn=utc_now_fn)
            msg = redact_sensitive_text(
                f"Provider '{provider_id}' rate limit exceeded{code_suffix}."
            )
            return ProviderRateLimitError(msg, retry_after_seconds=retry_after), False
        if code in _UPSTOX_NOT_FOUND_ERROR_CODES:
            msg = redact_sensitive_text(
                f"Requested Upstox instrument or endpoint was not found{code_suffix}."
            )
            return SymbolNotFoundError(msg), False

    if status_code is None:
        return None
    if status_code == 401:
        msg = redact_sensitive_text(
            f"Provider '{provider_id}' authentication failed (HTTP 401){code_suffix}."
        )
        return ProviderAuthenticationError(msg), True
    if status_code == 403:
        msg = redact_sensitive_text(
            f"Provider '{provider_id}' authorization denied (HTTP 403){code_suffix}."
        )
        return ProviderAuthenticationError(msg), False
    if status_code == 404:
        msg = redact_sensitive_text(
            f"Requested resource was not found on '{provider_id}' (HTTP 404){code_suffix}."
        )
        return SymbolNotFoundError(msg), False
    if status_code == 429:
        retry_after = parse_retry_after_seconds(retry_after_header, utc_now_fn=utc_now_fn)
        msg = redact_sensitive_text(
            f"Provider '{provider_id}' rate limit exceeded (HTTP 429){code_suffix}."
        )
        return ProviderRateLimitError(msg, retry_after_seconds=retry_after), False
    if 500 <= status_code < 600:
        msg = redact_sensitive_text(
            f"Provider '{provider_id}' temporarily unavailable (HTTP {status_code}){code_suffix}."
        )
        return ProviderUnavailableError(msg), False
    if 400 <= status_code < 500:
        msg = redact_sensitive_text(
            f"Provider '{provider_id}' rejected request with HTTP {status_code}{code_suffix}."
        )
        return ProviderDataNormalizationError(msg), False
    return None


def _build_upstox_http_error_classifier(
    provider_id: str,
    utc_now_fn: Callable[[], datetime],
    on_invalidate_token: Callable[[], None] | None = None,
) -> Callable[[Any], MarketDataError | None]:
    def _classifier(response: Any) -> MarketDataError | None:
        try:
            payload: object = response.json()
        except (ValueError, UnicodeDecodeError):
            payload = None
        classified = _classify_upstox_error_payload(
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
            on_invalidate_token()
        return err

    return _classifier


def _normalize_upstox_timestamp(raw_value: object, field_name: str) -> datetime:
    """Parse Upstox epoch-ms (int or digit str) or ISO-8601 timestamp into UTC."""
    if isinstance(raw_value, bool):
        raise ProviderDataNormalizationError(f"{field_name} cannot be a boolean.")
    if isinstance(raw_value, float):
        raise ProviderDataNormalizationError(
            f"{field_name} cannot be a float; expected epoch ms or ISO-8601 timestamp."
        )
    if isinstance(raw_value, int):
        return _epoch_ms_to_utc(raw_value, field_name)
    if isinstance(raw_value, str):
        cleaned = validate_non_blank_text(raw_value, field_name)
        if cleaned.isdigit():
            try:
                epoch_ms = int(cleaned)
            except ValueError:
                raise ProviderDataNormalizationError(
                    f"{field_name} integer timestamp is invalid."
                ) from None
            return _epoch_ms_to_utc(epoch_ms, field_name)
        return normalize_timestamp(cleaned, field_name, default_tz=_IST)
    if isinstance(raw_value, datetime):
        return normalize_timestamp(raw_value, field_name, default_tz=_IST)
    raise ProviderDataNormalizationError(
        f"{field_name} has unsupported timestamp type {type(raw_value).__name__}."
    )


def _epoch_ms_to_utc(epoch_ms: int, field_name: str) -> datetime:
    if epoch_ms < _MIN_VALID_EPOCH_MS or epoch_ms > _MAX_VALID_EPOCH_MS:
        raise ProviderDataNormalizationError(
            f"{field_name} epoch milliseconds out of supported range (1980-2100): {epoch_ms}."
        )
    sec, rem_ms = divmod(epoch_ms, 1000)
    return _UNIX_EPOCH_UTC + timedelta(seconds=sec, milliseconds=rem_ms)


def _extract_top_book_side(
    levels: object,
    side_name: str,
) -> tuple[Decimal | None, Decimal | None]:
    """Extract level-0 `(price, quantity)` from Upstox depth list without fabricating 0."""
    if levels is None:
        return None, None
    if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
        raise ProviderDataNormalizationError(
            f"Upstox depth.{side_name} must be a list of order book levels."
        )
    if not levels:
        return None, None
    top = levels[0]
    if not isinstance(top, Mapping):
        raise ProviderDataNormalizationError(f"Upstox depth.{side_name}[0] must be a mapping.")
    raw_price = top.get("price")
    raw_qty = top.get("quantity")
    price = normalize_optional_decimal(raw_price, f"depth.{side_name}[0].price")
    qty = normalize_optional_decimal(raw_qty, f"depth.{side_name}[0].quantity")
    if price is None or price == Decimal("0"):
        if qty is not None and qty > Decimal("0") and price == Decimal("0"):
            raise ProviderDataNormalizationError(
                f"Upstox depth.{side_name}[0] has zero price with positive quantity ({qty})."
            )
        return None, None
    return price, qty


def _extract_option_side_quotes(
    market_data: object,
    prefix: str,
) -> tuple[
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
    Decimal | None,
]:
    if not isinstance(market_data, Mapping):
        raise ProviderDataNormalizationError(f"Upstox {prefix}.market_data must be a mapping.")
    ltp = normalize_optional_decimal(market_data.get("ltp"), f"{prefix}.market_data.ltp")
    bid_p = normalize_optional_decimal(
        market_data.get("bid_price"), f"{prefix}.market_data.bid_price"
    )
    bid_q = normalize_optional_decimal(market_data.get("bid_qty"), f"{prefix}.market_data.bid_qty")
    ask_p = normalize_optional_decimal(
        market_data.get("ask_price"), f"{prefix}.market_data.ask_price"
    )
    ask_q = normalize_optional_decimal(market_data.get("ask_qty"), f"{prefix}.market_data.ask_qty")

    if bid_p is None or bid_p == Decimal("0"):
        if bid_p == Decimal("0") and bid_q is not None and bid_q > Decimal("0"):
            raise ProviderDataNormalizationError(
                f"Upstox {prefix}.market_data has zero bid_price with positive bid_qty."
            )
        bid_p = None
        bid_q = None
    if ask_p is None or ask_p == Decimal("0"):
        if ask_p == Decimal("0") and ask_q is not None and ask_q > Decimal("0"):
            raise ProviderDataNormalizationError(
                f"Upstox {prefix}.market_data has zero ask_price with positive ask_qty."
            )
        ask_p = None
        ask_q = None

    if bid_p is None and ask_p is None and ltp is None:
        raise ProviderDataNormalizationError(
            f"Upstox {prefix}.market_data lacks all observable prices (ltp, bid_price, ask_price)."
        )

    volume = normalize_optional_decimal(market_data.get("volume"), f"{prefix}.market_data.volume")
    oi = normalize_optional_decimal(market_data.get("oi"), f"{prefix}.market_data.oi")
    return bid_p, bid_q, ask_p, ask_q, ltp, volume, oi


class UpstoxMarketDataProvider:
    """Live Upstox REST API provider conforming to `MarketDataProvider` & lifecycle protocols."""

    def __init__(
        self,
        *,
        registry: InstrumentRegistry,
        provider_id: str = "upstox",
        transport: HttpMarketDataTransport | None = None,
        http_backend: Any | None = None,
        token_provider: AccessTokenProvider | None = None,
        access_token: SecretStr | str | None = None,
        base_url: str = UPSTOX_API_BASE_URL,
        default_timeout_policy: TimeoutPolicy | None = None,
        default_currency: str | None = None,
        option_exercise_style: ExerciseStyle | None = None,
        default_exchange: str | None = None,
        health_check_mode: Literal["market_status", "user_profile"] = "market_status",
        health_check_exchange: str = "NSE",
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> None:
        if not isinstance(registry, InstrumentRegistry):
            raise DomainValidationError("registry must be an InstrumentRegistry instance.")
        self._registry = registry
        self._provider_id = validate_non_blank_text(provider_id, "provider_id")
        if not callable(utc_now_fn):
            raise DomainValidationError("utc_now_fn must be callable.")
        self._utc_now_fn = utc_now_fn

        self._default_currency = (
            validate_currency_code(default_currency, "default_currency")
            if default_currency is not None
            else None
        )
        if option_exercise_style is not None and not isinstance(
            option_exercise_style, ExerciseStyle
        ):
            raise DomainValidationError(
                "option_exercise_style must be an ExerciseStyle enum or None."
            )
        self._option_exercise_style = option_exercise_style
        self._default_exchange = (
            _validate_clean_identifier(default_exchange, "default_exchange", uppercase=True)
            if default_exchange is not None
            else None
        )

        if health_check_mode not in ("market_status", "user_profile"):
            raise DomainValidationError(
                "health_check_mode must be 'market_status' or 'user_profile'."
            )
        self._health_check_mode = health_check_mode
        self._health_check_exchange = _validate_clean_identifier(
            health_check_exchange, "health_check_exchange", uppercase=True
        )

        if transport is not None:
            if not isinstance(transport, HttpMarketDataTransport):
                raise DomainValidationError(
                    "transport must be an HttpMarketDataTransport instance or None."
                )
            if (
                http_backend is not None
                or token_provider is not None
                or access_token is not None
                or base_url != UPSTOX_API_BASE_URL
                or default_timeout_policy is not None
            ):
                raise DomainValidationError(
                    "Provide either 'transport' or direct HTTP/token configuration, not both."
                )
            if transport.provider_id != self._provider_id:
                raise DomainValidationError(
                    f"transport.provider_id '{transport.provider_id}' does not match "
                    f"provider_id '{self._provider_id}'."
                )
            self._transport = transport
            self._token_provider = transport._token_provider
        else:
            if token_provider is not None and access_token is not None:
                raise DomainValidationError(
                    "Specify either 'token_provider' or 'access_token', not both."
                )
            resolved_token_provider: AccessTokenProvider = (
                token_provider
                if token_provider is not None
                else BearerAccessTokenProvider(access_token)
            )
            self._token_provider = resolved_token_provider
            self._transport = HttpMarketDataTransport(
                provider_id=self._provider_id,
                base_url=base_url,
                token_provider=resolved_token_provider,
                default_timeout_policy=default_timeout_policy,
                default_headers={"Accept": "application/json"},
                transport=http_backend,
                utc_now_fn=utc_now_fn,
                error_classifier=_build_upstox_http_error_classifier(
                    self._provider_id,
                    utc_now_fn,
                    on_invalidate_token=self._invalidate_token_safely,
                ),
            )

        self._capabilities = ProviderCapabilities(
            provider_id=self._provider_id,
            display_name="Upstox Market Data Provider",
            supported_asset_categories=(
                AssetCategory.EQUITY,
                AssetCategory.ETF,
                AssetCategory.INDEX,
            ),
            supports_historical_ohlcv=True,
            supports_underlying_quotes=True,
            supports_option_chains=True,
            supports_real_time=True,
            provides_delayed_quotes=False,
            typical_delay_seconds=None,
            supported_intervals=(
                BarInterval.ONE_MINUTE,
                BarInterval.FIVE_MINUTES,
                BarInterval.FIFTEEN_MINUTES,
                BarInterval.ONE_HOUR,
                BarInterval.ONE_DAY,
                BarInterval.ONE_WEEK,
                BarInterval.ONE_MONTH,
            ),
            requires_api_key=True,
            max_requests_per_minute=_MAX_UPSTOX_RATE_RPM,
        )

    @classmethod
    def from_settings(
        cls,
        settings: AppSettings,
        *,
        registry: InstrumentRegistry,
        provider_id: str = "upstox",
        transport: HttpMarketDataTransport | None = None,
        http_backend: Any | None = None,
        base_url: str = UPSTOX_API_BASE_URL,
        default_currency: str | None = None,
        option_exercise_style: ExerciseStyle | None = None,
        default_exchange: str | None = None,
        health_check_mode: Literal["market_status", "user_profile"] = "market_status",
        health_check_exchange: str = "NSE",
        utc_now_fn: Callable[[], datetime] = _default_utc_now,
    ) -> UpstoxMarketDataProvider:
        """Instantiate `UpstoxMarketDataProvider` from validated `AppSettings`."""
        if not isinstance(settings, AppSettings):
            raise DomainValidationError("settings must be an AppSettings instance.")
        if settings.market_data_provider != "upstox":
            raise ConfigurationError(
                f"Cannot construct UpstoxMarketDataProvider when "
                f"market_data_provider={settings.market_data_provider!r}."
            )
        if transport is not None:
            if http_backend is not None:
                raise DomainValidationError(
                    "Specify either 'transport' or 'http_backend', not both."
                )
            return cls(
                registry=registry,
                provider_id=provider_id,
                transport=transport,
                default_currency=default_currency,
                option_exercise_style=option_exercise_style,
                default_exchange=default_exchange,
                health_check_mode=health_check_mode,
                health_check_exchange=health_check_exchange,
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
            provider_id=provider_id,
            http_backend=http_backend,
            access_token=settings.market_data_access_token,
            base_url=base_url,
            default_timeout_policy=timeout_policy,
            default_currency=default_currency,
            option_exercise_style=option_exercise_style,
            default_exchange=default_exchange,
            health_check_mode=health_check_mode,
            health_check_exchange=health_check_exchange,
            utc_now_fn=utc_now_fn,
        )

    @property
    def provider_id(self) -> str:
        """Return unique identifier for this market-data provider."""
        return self._provider_id

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return immutable Upstox capability declaration."""
        return self._capabilities

    @property
    def is_closed(self) -> bool:
        """Return True once close() has been initiated on the underlying transport."""
        return self._transport.is_closed

    @property
    def token_provider(self) -> AccessTokenProvider | None:
        """Return the configured token provider, if any."""
        return self._token_provider

    def apply_timeout_policy(self, policy: TimeoutPolicy) -> None:
        """Apply connect/read/total timeout policy to subsequent calls on this thread."""
        self._transport.apply_timeout_policy(policy)

    def _invalidate_token_safely(self) -> None:
        if self._token_provider is not None:
            self._token_provider.invalidate_token()

    def _unwrap_upstox_response(self, payload: object, endpoint_desc: str) -> Any:
        if not isinstance(payload, Mapping):
            raise ProviderDataNormalizationError(
                f"Upstox {endpoint_desc} response must be a JSON object mapping."
            )
        raw_status = payload.get("status")
        if raw_status == "error":
            classified = _classify_upstox_error_payload(
                provider_id=self._provider_id,
                status_code=None,
                payload=payload,
                utc_now_fn=self._utc_now_fn,
            )
            if classified is not None:
                err, should_invalidate = classified
                if should_invalidate:
                    self._invalidate_token_safely()
                raise err
            raise ProviderDataNormalizationError(
                f"Upstox {endpoint_desc} returned an error status without recognized details."
            )
        if raw_status != "success":
            raise ProviderDataNormalizationError(
                f"Upstox {endpoint_desc} returned unexpected status {raw_status!r}."
            )
        if "data" not in payload or payload["data"] is None:
            raise ProviderDataNormalizationError(
                f"Upstox {endpoint_desc} response is missing required 'data' field."
            )
        return payload["data"]

    def _request_upstox_json(
        self,
        endpoint_path: str,
        *,
        endpoint_desc: str,
        params: Mapping[str, str | int | float | bool] | None = None,
    ) -> Any:
        payload = self._transport.request_json("GET", endpoint_path, params=params)
        return self._unwrap_upstox_response(payload, endpoint_desc)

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

    def _build_option_contract(
        self,
        opt_rec: CanonicalInstrumentRecord,
        underlying_asset: UnderlyingAsset,
    ) -> OptionContract:
        currency = self._resolve_currency_for_record(opt_rec)
        style = (
            opt_rec.exercise_style
            if opt_rec.exercise_style is not None
            else self._option_exercise_style
        )
        if style is None:
            raise ProviderDataNormalizationError(
                f"Option '{opt_rec.instrument_key}' lacks exercise_style and no "
                "explicit option_exercise_style was configured."
            )
        try:
            contract = opt_rec.to_option_contract(
                currency=currency,
                exercise_style=style,
            )
        except (ValidationError, DomainValidationError, MarketDataError) as exc:
            raise ProviderDataNormalizationError(
                f"Failed to normalize OptionContract: {exc}"
            ) from exc
        if contract.underlying_asset_id != underlying_asset.asset_id:
            raise ProviderDataNormalizationError(
                f"Option contract '{opt_rec.instrument_key}' underlying "
                f"'{contract.underlying_asset_id}' does not match '{underlying_asset.asset_id}'."
            )
        return contract

    def _resolve_underlying_record(self, symbol: str) -> CanonicalInstrumentRecord:
        cleaned = validate_non_blank_text(symbol, "symbol")
        if "|" in cleaned:
            rec = self._registry.get_by_instrument_key(cleaned, exchange=self._default_exchange)
            return self._validate_active_spot_record(rec, cleaned)

        try:
            rec = self._registry.get_by_trading_symbol(cleaned, exchange=self._default_exchange)
            return self._validate_active_spot_record(rec, cleaned)
        except SymbolNotFoundError:
            pass

        # Resolve underlying alias mapped across option/future records (e.g., NIFTY -> Nifty 50)
        alias_matches = self._registry.find_instruments(
            underlying=cleaned,
            exchange=self._default_exchange,
            include_inactive=True,
        )
        unique_keys: list[str] = []
        for candidate in alias_matches:
            if candidate.underlying_key is not None and candidate.underlying_key not in unique_keys:
                unique_keys.append(candidate.underlying_key)
        if len(unique_keys) > 1:
            joined = ", ".join(unique_keys[:5])
            raise AmbiguousInstrumentError(
                f"Ambiguous underlying alias '{cleaned}': matched multiple keys ({joined})."
            )
        if len(unique_keys) == 1:
            rec = self._registry.get_by_instrument_key(
                unique_keys[0], exchange=self._default_exchange
            )
            return self._validate_active_spot_record(rec, cleaned)

        # Fallback: exact match on spot short_name or exchange_token via active snapshot query
        upper_clean = cleaned.upper()
        spot_candidates = [
            cand
            for kind in _SPOT_ASSET_KINDS
            for cand in self._registry.find_instruments(
                exchange=self._default_exchange,
                instrument_kind=kind,
                include_inactive=True,
            )
            if (cand.metadata.get("short_name", "").upper() == upper_clean)
            or (cand.exchange_token == cleaned)
        ]
        if len(spot_candidates) > 1:
            keys = ", ".join(c.instrument_key for c in spot_candidates[:5])
            raise AmbiguousInstrumentError(
                f"Ambiguous symbol '{cleaned}': matched multiple spot instruments ({keys})."
            )
        if len(spot_candidates) == 1:
            return self._validate_active_spot_record(spot_candidates[0], cleaned)

        raise SymbolNotFoundError(
            f"Underlying symbol '{cleaned}' was not found in InstrumentRegistry."
        )

    def health_check(self) -> ProviderHealthStatus:
        """Check live Upstox endpoint availability and return a normalized health snapshot."""
        t0 = time.monotonic()
        if self._health_check_mode == "market_status":
            endpoint = f"{UPSTOX_MARKET_STATUS_ENDPOINT_PREFIX}/{self._health_check_exchange}"
            data = self._request_upstox_json(endpoint, endpoint_desc="market status")
            if not isinstance(data, Mapping):
                raise ProviderDataNormalizationError(
                    "Upstox market status 'data' payload must be a mapping."
                )
            raw_state = validate_non_blank_text(data.get("status"), "market_status.status")
            is_healthy = True
            message = f"Upstox market status ({self._health_check_exchange}): {raw_state}"
        else:
            data = self._request_upstox_json(
                UPSTOX_USER_PROFILE_ENDPOINT, endpoint_desc="user profile"
            )
            if not isinstance(data, Mapping):
                raise ProviderDataNormalizationError(
                    "Upstox user profile 'data' payload must be a mapping."
                )
            is_active = data.get("is_active")
            if is_active is not None and not isinstance(is_active, bool):
                raise ProviderDataNormalizationError(
                    "Upstox user profile 'is_active' must be a boolean or None."
                )
            is_healthy = is_active is not False
            message = (
                "Upstox user profile verified" if is_healthy else "Upstox user profile inactive"
            )

        elapsed_ms_raw = max(0.0, (time.monotonic() - t0) * 1000.0)
        latency_ms = (
            Decimal(str(round(elapsed_ms_raw, 3))) if math.isfinite(elapsed_ms_raw) else None
        )
        checked_at = validate_utc_timestamp(self._utc_now_fn(), "checked_at")
        return ProviderHealthStatus(
            provider_id=self._provider_id,
            is_healthy=is_healthy,
            checked_at=checked_at,
            latency_ms=latency_ms,
            message=message,
        )

    def get_underlying_asset(self, symbol: str) -> UnderlyingAsset:
        """Resolve `symbol` via `InstrumentRegistry` into an immutable `UnderlyingAsset`."""
        rec = self._resolve_underlying_record(symbol)
        return self._build_underlying_asset(rec)

    def get_underlying_quote(self, symbol: str) -> UnderlyingQuote:
        """Fetch latest quote for `symbol` from `GET /v3/market-quote/quotes`."""
        rec = self._resolve_underlying_record(symbol)
        asset = self._build_underlying_asset(rec)
        data = self._request_upstox_json(
            UPSTOX_MARKET_QUOTE_ENDPOINT,
            endpoint_desc="market quote",
            params={"instrument_key": rec.instrument_key},
        )
        retrieved_at = validate_utc_timestamp(self._utc_now_fn(), "retrieved_at")
        if not isinstance(data, Mapping) or not data:
            raise SymbolNotFoundError(
                f"Upstox returned no market-quote entry for '{rec.instrument_key}'."
            )

        raw_quote = data.get(rec.instrument_key)
        if raw_quote is None:
            matched_entries = [
                item
                for item in data.values()
                if isinstance(item, Mapping) and item.get("instrument_token") == rec.instrument_key
            ]
            if len(matched_entries) > 1:
                raise AmbiguousInstrumentError(
                    f"Multiple quote entries matched '{rec.instrument_key}' in Upstox response."
                )
            if len(matched_entries) == 1:
                raw_quote = matched_entries[0]

        if not isinstance(raw_quote, Mapping):
            raise SymbolNotFoundError(
                f"Upstox market-quote response did not contain '{rec.instrument_key}'."
            )

        token_field = raw_quote.get("instrument_token")
        if token_field is not None and token_field != rec.instrument_key:
            raise ProviderDataNormalizationError(
                f"Upstox quote instrument_token '{token_field}' does not match "
                f"'{rec.instrument_key}'."
            )

        ohlc = raw_quote.get("ohlc")
        if ohlc is not None and not isinstance(ohlc, Mapping):
            raise ProviderDataNormalizationError("Upstox quote 'ohlc' field must be a mapping.")

        raw_ts: object | None = None
        if "timestamp" in raw_quote and raw_quote["timestamp"] is not None:
            raw_ts = raw_quote["timestamp"]
        elif "last_trade_time" in raw_quote and raw_quote["last_trade_time"] is not None:
            raw_ts = raw_quote["last_trade_time"]
        elif isinstance(ohlc, Mapping) and "ts" in ohlc and ohlc["ts"] is not None:
            raw_ts = ohlc["ts"]
        if raw_ts is None:
            raise ProviderDataNormalizationError(
                f"Upstox market quote for '{rec.instrument_key}' is missing quote timestamp."
            )
        quote_ts = _normalize_upstox_timestamp(raw_ts, "timestamp")

        last_price = normalize_optional_decimal(
            raw_quote.get("last_price"),
            "last_price",
        )
        depth = raw_quote.get("depth")
        if depth is not None and not isinstance(depth, Mapping):
            raise ProviderDataNormalizationError("Upstox quote 'depth' field must be a mapping.")
        if isinstance(depth, Mapping):
            bid, bid_size = _extract_top_book_side(depth.get("buy"), "buy")
            ask, ask_size = _extract_top_book_side(depth.get("sell"), "sell")
        else:
            bid = bid_size = ask = ask_size = None

        if bid is None and ask is None and last_price is None:
            raise ProviderDataNormalizationError(
                f"Upstox market quote for '{rec.instrument_key}' has no valid bid, ask, "
                "or last_price."
            )

        previous_close = normalize_optional_decimal(
            raw_quote.get("prev_close_price")
            if raw_quote.get("prev_close_price") is not None
            else (ohlc.get("close") if isinstance(ohlc, Mapping) else None),
            "previous_close",
            allow_zero=False,
        )
        volume = normalize_optional_decimal(
            raw_quote.get("volume")
            if raw_quote.get("volume") is not None
            else (ohlc.get("volume") if isinstance(ohlc, Mapping) else None),
            "volume",
        )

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
        """Fetch historical OHLCV bars from Upstox V3 `GET /v3/historical-candle/...`."""
        if not isinstance(interval, BarInterval):
            raise DomainValidationError("interval must be a BarInterval enum member.")
        start_utc = validate_utc_timestamp(start, "start")
        end_utc = validate_utc_timestamp(end, "end")
        if start_utc > end_utc:
            raise DomainValidationError("start timestamp cannot be after end timestamp.")

        rec = self._resolve_underlying_record(symbol)
        asset = self._build_underlying_asset(rec)

        unit, unit_interval = _UPSTOX_V3_INTERVAL_MAP[interval]
        from_date = start_utc.astimezone(_IST).date()
        to_date = end_utc.astimezone(_IST).date()
        encoded_key = quote(rec.instrument_key, safe="")
        endpoint = (
            f"{UPSTOX_HISTORICAL_CANDLE_ENDPOINT_PREFIX}/"
            f"{encoded_key}/{unit}/{unit_interval}/{to_date.isoformat()}/{from_date.isoformat()}"
        )
        data = self._request_upstox_json(endpoint, endpoint_desc="historical candle v3")
        retrieved_at = validate_utc_timestamp(self._utc_now_fn(), "retrieved_at")

        if not isinstance(data, Mapping):
            raise ProviderDataNormalizationError(
                "Upstox historical candle 'data' payload must be a mapping."
            )
        candles = data.get("candles")
        if (
            candles is None
            or isinstance(candles, (str, bytes))
            or not isinstance(candles, Sequence)
        ):
            raise ProviderDataNormalizationError(
                "Upstox historical candle 'data.candles' must be a sequence."
            )

        bars_in_window: list[OHLCVBar] = []
        seen_timestamps: set[datetime] = set()
        for idx, row in enumerate(candles):
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) < 6:
                raise ProviderDataNormalizationError(
                    f"Upstox candle row[{idx}] must be an OHLCV sequence with >= 6 fields."
                )
            bar_ts = _normalize_upstox_timestamp(row[0], f"candles[{idx}][0]")
            bar = _build_domain_model(
                OHLCVBar,
                instrument_id=asset.asset_id,
                bar_timestamp=bar_ts,
                interval=interval,
                open=normalize_decimal(row[1], f"candles[{idx}].open", allow_zero=False),
                high=normalize_decimal(row[2], f"candles[{idx}].high", allow_zero=False),
                low=normalize_decimal(row[3], f"candles[{idx}].low", allow_zero=False),
                close=normalize_decimal(row[4], f"candles[{idx}].close", allow_zero=False),
                adjusted_close=None,
                volume=normalize_decimal(row[5], f"candles[{idx}].volume"),
                currency=asset.currency,
                source=self._provider_id,
                quality_status=DataQualityStatus.VALID,
            )
            if bar_ts in seen_timestamps:
                raise ProviderDataNormalizationError(
                    "Upstox historical candle response contains duplicate timestamp "
                    f"{bar_ts.isoformat()}."
                )
            seen_timestamps.add(bar_ts)
            if start_utc <= bar_ts <= end_utc:
                bars_in_window.append(bar)

        if not bars_in_window:
            raise SymbolNotFoundError(
                f"No OHLCV bars returned by Upstox for '{rec.instrument_key}' in requested window."
            )
        bars_in_window.sort(key=lambda item: item.bar_timestamp)
        return _build_domain_model(
            HistoricalOHLCVSeries,
            asset=asset,
            interval=interval,
            bars=tuple(bars_in_window),
            source=self._provider_id,
            latency_class=DataLatencyClass.HISTORICAL,
            retrieved_at=retrieved_at,
        )

    def _resolve_chain_expirations(
        self,
        underlying_record: CanonicalInstrumentRecord,
        expiration_date: date | None,
        eval_date_ist: date,
    ) -> tuple[date, ...]:
        if expiration_date is not None:
            return (validate_strict_date(expiration_date, "expiration_date"),)
        active_options = self._registry.find_instruments(
            underlying=underlying_record.instrument_key,
            instrument_kind=InstrumentKind.OPTION,
            exchange=self._default_exchange,
            include_inactive=False,
        )
        expiries = sorted(
            {
                rec.expiration_date
                for rec in active_options
                if rec.expiration_date is not None and rec.expiration_date >= eval_date_ist
            }
        )
        if not expiries:
            raise SymbolNotFoundError(
                "No active option expirations found in registry for "
                f"'{underlying_record.instrument_key}'."
            )
        return tuple(expiries)

    def _normalize_option_side_entry(
        self,
        side_payload: object,
        *,
        side_name: str,
        option_type: OptionType,
        underlying_record: CanonicalInstrumentRecord,
        underlying_asset: UnderlyingAsset,
        row_expiry: date,
        row_strike: Decimal,
        eval_date_ist: date,
        default_quote_ts: datetime,
    ) -> OptionChainEntry:
        if not isinstance(side_payload, Mapping):
            raise ProviderDataNormalizationError(
                f"Upstox option chain {side_name} must be a mapping."
            )
        raw_opt_key = validate_non_blank_text(
            side_payload.get("instrument_key"), f"{side_name}.instrument_key"
        )
        opt_rec = self._registry.resolve_option_contract(
            underlying=underlying_record.instrument_key,
            expiration_date=row_expiry,
            strike_price=row_strike,
            option_type=option_type,
            exchange=self._default_exchange,
            include_inactive=False,
            reference_date=eval_date_ist,
        )
        if opt_rec.instrument_key != raw_opt_key:
            raise ProviderDataNormalizationError(
                f"Upstox option chain instrument_key '{raw_opt_key}' conflicts with "
                f"registry record '{opt_rec.instrument_key}'."
            )
        contract = self._build_option_contract(opt_rec, underlying_asset)

        bid, bid_qty, ask, ask_qty, ltp, volume, oi = _extract_option_side_quotes(
            side_payload.get("market_data"), side_name
        )

        raw_side_ts: object | None = None
        if "timestamp" in side_payload and side_payload["timestamp"] is not None:
            raw_side_ts = side_payload["timestamp"]
        elif "last_trade_time" in side_payload and side_payload["last_trade_time"] is not None:
            raw_side_ts = side_payload["last_trade_time"]
        quote_ts = (
            _normalize_upstox_timestamp(raw_side_ts, f"{side_name}.timestamp")
            if raw_side_ts is not None
            else default_quote_ts
        )

        quote_model = _build_domain_model(
            MarketQuote,
            instrument_id=contract.contract_id,
            bid=bid,
            ask=ask,
            last_price=ltp,
            bid_size=bid_qty,
            ask_size=ask_qty,
            quote_timestamp=quote_ts,
            source=self._provider_id,
            currency=contract.currency,
            quality_status=DataQualityStatus.VALID,
        )

        greeks_raw = side_payload.get("option_greeks")
        if greeks_raw is not None and not isinstance(greeks_raw, Mapping):
            raise ProviderDataNormalizationError(
                f"Upstox option chain {side_name}.option_greeks must be a mapping."
            )
        greeks_map: Mapping[str, Any] = greeks_raw if isinstance(greeks_raw, Mapping) else {}

        return _build_domain_model(
            OptionChainEntry,
            contract=contract,
            quote=quote_model,
            volume=volume,
            open_interest=oi,
            provider_implied_volatility=normalize_optional_decimal(
                greeks_map.get("iv"), f"{side_name}.option_greeks.iv"
            ),
            provider_delta=normalize_optional_decimal(
                greeks_map.get("delta"), f"{side_name}.option_greeks.delta", allow_negative=True
            ),
            provider_gamma=normalize_optional_decimal(
                greeks_map.get("gamma"), f"{side_name}.option_greeks.gamma"
            ),
            provider_theta=normalize_optional_decimal(
                greeks_map.get("theta"), f"{side_name}.option_greeks.theta", allow_negative=True
            ),
            provider_vega=normalize_optional_decimal(
                greeks_map.get("vega"), f"{side_name}.option_greeks.vega"
            ),
            provider_rho=None,
        )

    def get_option_chain(
        self,
        symbol: str,
        *,
        expiration_date: date | None = None,
    ) -> OptionChainSnapshot:
        """Fetch and normalize option chain from `GET /v2/option/chain`."""
        underlying_record = self._resolve_underlying_record(symbol)
        asset = self._build_underlying_asset(underlying_record)
        eval_now = validate_utc_timestamp(self._utc_now_fn(), "utc_now_fn()")
        eval_date_ist = eval_now.astimezone(_IST).date()
        expiries = self._resolve_chain_expirations(
            underlying_record, expiration_date, eval_date_ist
        )

        raw_buckets_by_expiry: list[tuple[date, Sequence[Any]]] = []
        for exp in expiries:
            data = self._request_upstox_json(
                UPSTOX_OPTION_CHAIN_ENDPOINT,
                endpoint_desc="option chain",
                params={
                    "instrument_key": underlying_record.instrument_key,
                    "expiry_date": exp.isoformat(),
                },
            )
            if isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
                raise ProviderDataNormalizationError(
                    "Upstox option chain 'data' payload must be a list of strike buckets."
                )
            if not data:
                raise SymbolNotFoundError(
                    f"Upstox returned empty option chain for '{underlying_record.instrument_key}' "
                    f"on {exp.isoformat()}."
                )
            raw_buckets_by_expiry.append((exp, data))

        retrieved_at = validate_utc_timestamp(self._utc_now_fn(), "retrieved_at")
        spot_price: Decimal | None = None
        entries: list[OptionChainEntry] = []

        for expected_exp, buckets in raw_buckets_by_expiry:
            for idx, bucket in enumerate(buckets):
                if not isinstance(bucket, Mapping):
                    raise ProviderDataNormalizationError(
                        f"Upstox option chain bucket[{idx}] must be a mapping."
                    )
                bucket_underlying = bucket.get("underlying_key")
                if (
                    bucket_underlying is not None
                    and bucket_underlying != underlying_record.instrument_key
                ):
                    raise ProviderDataNormalizationError(
                        f"Upstox option chain bucket[{idx}] underlying_key '{bucket_underlying}' "
                        f"does not match '{underlying_record.instrument_key}'."
                    )
                raw_bucket_exp = bucket.get("expiry")
                if raw_bucket_exp is None:
                    raise ProviderDataNormalizationError(
                        f"Upstox option chain bucket[{idx}] is missing required 'expiry'."
                    )
                try:
                    row_exp = validate_strict_date(raw_bucket_exp, f"bucket[{idx}].expiry")
                except DomainValidationError as exc:
                    raise ProviderDataNormalizationError(str(exc)) from exc
                if row_exp != expected_exp:
                    raise ProviderDataNormalizationError(
                        f"Upstox option chain bucket[{idx}] expiry {row_exp.isoformat()} "
                        f"does not match requested {expected_exp.isoformat()}."
                    )
                row_strike = normalize_decimal(
                    bucket.get("strike_price"),
                    f"bucket[{idx}].strike_price",
                    allow_zero=False,
                )

                raw_spot = bucket.get("underlying_spot_price")
                if raw_spot is not None:
                    bucket_spot = normalize_decimal(
                        raw_spot, f"bucket[{idx}].underlying_spot_price", allow_zero=False
                    )
                    if spot_price is None:
                        spot_price = bucket_spot

                call_raw = bucket.get("call_options")
                put_raw = bucket.get("put_options")
                if call_raw is None and put_raw is None:
                    raise ProviderDataNormalizationError(
                        f"Upstox option chain bucket[{idx}] lacks both call_options "
                        "and put_options."
                    )
                if call_raw is not None:
                    entries.append(
                        self._normalize_option_side_entry(
                            call_raw,
                            side_name=f"bucket[{idx}].call_options",
                            option_type=OptionType.CALL,
                            underlying_record=underlying_record,
                            underlying_asset=asset,
                            row_expiry=row_exp,
                            row_strike=row_strike,
                            eval_date_ist=eval_date_ist,
                            default_quote_ts=retrieved_at,
                        )
                    )
                if put_raw is not None:
                    entries.append(
                        self._normalize_option_side_entry(
                            put_raw,
                            side_name=f"bucket[{idx}].put_options",
                            option_type=OptionType.PUT,
                            underlying_record=underlying_record,
                            underlying_asset=asset,
                            row_expiry=row_exp,
                            row_strike=row_strike,
                            eval_date_ist=eval_date_ist,
                            default_quote_ts=retrieved_at,
                        )
                    )

        if spot_price is None:
            raise ProviderDataNormalizationError(
                "Upstox option chain payload is missing 'underlying_spot_price'."
            )

        underlying_quote_model = _build_domain_model(
            MarketQuote,
            instrument_id=asset.asset_id,
            last_price=spot_price,
            quote_timestamp=retrieved_at,
            source=self._provider_id,
            currency=asset.currency,
            quality_status=DataQualityStatus.VALID,
        )
        underlying_quote = _build_domain_model(
            UnderlyingQuote,
            asset=asset,
            quote=underlying_quote_model,
            session_status=TradingSessionStatus.UNKNOWN,
            latency_class=DataLatencyClass.REAL_TIME,
            delay_seconds=None,
            retrieved_at=retrieved_at,
        )
        return _build_domain_model(
            OptionChainSnapshot,
            underlying=asset,
            underlying_quote=underlying_quote,
            valuation_timestamp=retrieved_at,
            retrieved_at=retrieved_at,
            entries=tuple(entries),
            source=self._provider_id,
            latency_class=DataLatencyClass.REAL_TIME,
            session_status=TradingSessionStatus.UNKNOWN,
        )

    def close(self) -> None:
        """Idempotently close the underlying HTTP transport."""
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
            f"UpstoxMarketDataProvider(provider_id={self._provider_id!r}, "
            f"base_url={self._transport.base_url!r}, closed={self.is_closed})"
        )

    def __str__(self) -> str:
        return self.__repr__()
