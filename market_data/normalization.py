"""Strict provider-to-domain normalization for external market-data payloads.

Converts raw external payloads at the infrastructure boundary into immutable
Stage 7.1 `core.models.market_data` objects without binary-float contamination
in core calculations, silent contract relabeling, or fabricated missing values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, tzinfo
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import ValidationError

from core.enums import BarInterval, DataLatencyClass, DataQualityStatus, TradingSessionStatus
from core.exceptions import DomainValidationError, MarketDataError, ProviderDataNormalizationError
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from core.validators import validate_strict_date, validate_utc_timestamp


def normalize_decimal(
    raw_value: object,
    field_name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = False,
) -> Decimal:
    """Convert an external raw numeric value to a finite Decimal at the adapter boundary.

    Accepts `Decimal`, `int`, numeric `str`, or finite `float` (converted via `Decimal(str(...))`
    strictly at this adapter boundary). Rejects `bool`, `NaN`, `Infinity`, and blank strings.
    """
    if isinstance(raw_value, bool):
        raise ProviderDataNormalizationError(
            f"{field_name} cannot be normalized from bool ({raw_value!r})."
        )
    if isinstance(raw_value, float):
        if not math.isfinite(raw_value):
            raise ProviderDataNormalizationError(
                f"{field_name} received non-finite float ({raw_value!r})."
            )
        dec = Decimal(str(raw_value))
    elif isinstance(raw_value, Decimal):
        dec = raw_value
    elif isinstance(raw_value, int):
        dec = Decimal(raw_value)
    elif isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned:
            raise ProviderDataNormalizationError(f"{field_name} cannot be a blank numeric string.")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ProviderDataNormalizationError(
                f"{field_name} '{raw_value}' is not a valid decimal number."
            ) from exc
    else:
        raise ProviderDataNormalizationError(
            f"{field_name} has unsupported numeric type {type(raw_value).__name__}."
        )

    if not dec.is_finite():
        raise ProviderDataNormalizationError(
            f"{field_name} must be finite (NaN/Infinity disallowed)."
        )
    if dec == Decimal("0") and dec.is_signed():
        dec = dec.copy_abs()
    if not allow_negative and dec < Decimal("0"):
        raise ProviderDataNormalizationError(f"{field_name} cannot be negative ({dec}).")
    if not allow_zero and dec == Decimal("0"):
        raise ProviderDataNormalizationError(f"{field_name} must be strictly positive (> 0).")
    return dec


def normalize_optional_decimal(
    raw_value: object,
    field_name: str,
    *,
    allow_zero: bool = True,
    allow_negative: bool = False,
) -> Decimal | None:
    """Normalize an optional external numeric value, preserving `None` explicitly."""
    if raw_value is None:
        return None
    return normalize_decimal(
        raw_value,
        field_name,
        allow_zero=allow_zero,
        allow_negative=allow_negative,
    )


def normalize_timestamp(
    raw_value: object,
    field_name: str,
    *,
    default_tz: tzinfo | None = None,
) -> datetime:
    """Normalize an external timestamp to timezone-aware UTC `datetime`.

    If `raw_value` is a naive `datetime` or timezone-less ISO-8601 timestamp string and
    `default_tz` is explicitly supplied, attaches `default_tz` and converts to UTC.
    Naive timestamps without an explicit `default_tz` are rejected.
    """
    if isinstance(raw_value, date) and not isinstance(raw_value, datetime):
        raise ProviderDataNormalizationError(
            f"{field_name} must include a time component, not a date-only value."
        )
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned:
            raise ProviderDataNormalizationError(f"{field_name} cannot be blank.")
        try:
            parsed = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise ProviderDataNormalizationError(
                f"{field_name} '{raw_value}' is not a valid ISO-8601 timestamp."
            ) from exc
        if len(cleaned) == 10:
            raise ProviderDataNormalizationError(
                f"{field_name} '{raw_value}' is date-only; expected full timestamp."
            )
        dt = parsed
    elif isinstance(raw_value, datetime):
        dt = raw_value
    else:
        raise ProviderDataNormalizationError(
            f"{field_name} must be a datetime or ISO-8601 string, not {type(raw_value).__name__}."
        )

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        if default_tz is None:
            raise ProviderDataNormalizationError(
                f"{field_name} is timezone-naive and no default_tz was provided."
            )
        dt = dt.replace(tzinfo=default_tz)
    try:
        return validate_utc_timestamp(dt, field_name)
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from exc


def _require_mapping(payload: object, name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ProviderDataNormalizationError(f"{name} payload must be a mapping.")
    return payload


def _require_field(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ProviderDataNormalizationError(f"{context} is missing required field '{key}'.")
    return mapping[key]


def _normalize_date_field(raw_value: object, field_name: str) -> date:
    try:
        return validate_strict_date(raw_value, field_name)
    except DomainValidationError as exc:
        raise ProviderDataNormalizationError(str(exc)) from exc


def _build_domain_model[T](factory: type[T], **kwargs: Any) -> T:
    try:
        return factory(**kwargs)
    except (ValidationError, DomainValidationError, MarketDataError) as exc:
        raise ProviderDataNormalizationError(
            f"Failed to normalize {factory.__name__}: {exc}"
        ) from exc


def normalize_underlying_asset(
    payload: Mapping[str, Any],
    *,
    default_currency: str | None = None,
) -> UnderlyingAsset:
    """Normalize a raw provider asset dictionary into an immutable `UnderlyingAsset`."""
    data = _require_mapping(payload, "UnderlyingAsset")
    currency = data.get("currency") if data.get("currency") is not None else default_currency
    if currency is None:
        raise ProviderDataNormalizationError(
            "UnderlyingAsset payload is missing required field 'currency'."
        )
    return _build_domain_model(
        UnderlyingAsset,
        asset_id=_require_field(data, "asset_id", "UnderlyingAsset"),
        symbol=_require_field(data, "symbol", "UnderlyingAsset"),
        display_name=_require_field(data, "display_name", "UnderlyingAsset"),
        category=_require_field(data, "category", "UnderlyingAsset"),
        currency=currency,
        exchange=data.get("exchange"),
    )


def normalize_market_quote(
    payload: Mapping[str, Any],
    *,
    default_tz: tzinfo | None = None,
) -> MarketQuote:
    """Normalize a raw provider quote dictionary into an immutable `MarketQuote`."""
    data = _require_mapping(payload, "MarketQuote")
    ts = normalize_timestamp(
        _require_field(data, "quote_timestamp", "MarketQuote"),
        "quote_timestamp",
        default_tz=default_tz,
    )
    quality = data.get("quality_status", DataQualityStatus.VALID)
    return _build_domain_model(
        MarketQuote,
        instrument_id=_require_field(data, "instrument_id", "MarketQuote"),
        bid=normalize_optional_decimal(data.get("bid"), "bid"),
        ask=normalize_optional_decimal(data.get("ask"), "ask"),
        last_price=normalize_optional_decimal(data.get("last_price"), "last_price"),
        bid_size=normalize_optional_decimal(data.get("bid_size"), "bid_size"),
        ask_size=normalize_optional_decimal(data.get("ask_size"), "ask_size"),
        quote_timestamp=ts,
        source=_require_field(data, "source", "MarketQuote"),
        currency=_require_field(data, "currency", "MarketQuote"),
        quality_status=quality,
    )


def normalize_ohlcv_bar(
    payload: Mapping[str, Any],
    *,
    default_tz: tzinfo | None = None,
) -> OHLCVBar:
    """Normalize a raw provider bar dictionary into an immutable `OHLCVBar`."""
    data = _require_mapping(payload, "OHLCVBar")
    ts = normalize_timestamp(
        _require_field(data, "bar_timestamp", "OHLCVBar"),
        "bar_timestamp",
        default_tz=default_tz,
    )
    return _build_domain_model(
        OHLCVBar,
        instrument_id=_require_field(data, "instrument_id", "OHLCVBar"),
        bar_timestamp=ts,
        interval=_require_field(data, "interval", "OHLCVBar"),
        open=normalize_decimal(_require_field(data, "open", "OHLCVBar"), "open", allow_zero=False),
        high=normalize_decimal(_require_field(data, "high", "OHLCVBar"), "high", allow_zero=False),
        low=normalize_decimal(_require_field(data, "low", "OHLCVBar"), "low", allow_zero=False),
        close=normalize_decimal(
            _require_field(data, "close", "OHLCVBar"), "close", allow_zero=False
        ),
        adjusted_close=normalize_optional_decimal(
            data.get("adjusted_close"), "adjusted_close", allow_zero=False
        ),
        volume=normalize_decimal(_require_field(data, "volume", "OHLCVBar"), "volume"),
        currency=_require_field(data, "currency", "OHLCVBar"),
        source=_require_field(data, "source", "OHLCVBar"),
        quality_status=data.get("quality_status", DataQualityStatus.VALID),
    )


def normalize_historical_ohlcv_series(
    payload: Mapping[str, Any],
    *,
    default_tz: tzinfo | None = None,
) -> HistoricalOHLCVSeries:
    """Normalize a raw provider OHLCV series payload into a `HistoricalOHLCVSeries`."""
    data = _require_mapping(payload, "HistoricalOHLCVSeries")
    asset_raw = _require_field(data, "asset", "HistoricalOHLCVSeries")
    asset = (
        asset_raw
        if isinstance(asset_raw, UnderlyingAsset)
        else normalize_underlying_asset(asset_raw)
    )
    raw_bars = _require_field(data, "bars", "HistoricalOHLCVSeries")
    if isinstance(raw_bars, (str, bytes)) or not isinstance(raw_bars, Sequence):
        raise ProviderDataNormalizationError("HistoricalOHLCVSeries 'bars' must be a sequence.")
    bars = tuple(
        bar if isinstance(bar, OHLCVBar) else normalize_ohlcv_bar(bar, default_tz=default_tz)
        for bar in raw_bars
    )
    retrieved_at = normalize_timestamp(
        _require_field(data, "retrieved_at", "HistoricalOHLCVSeries"),
        "retrieved_at",
        default_tz=default_tz,
    )
    interval_raw = _require_field(data, "interval", "HistoricalOHLCVSeries")
    interval = interval_raw if isinstance(interval_raw, BarInterval) else str(interval_raw)
    latency_raw = data.get("latency_class", DataLatencyClass.HISTORICAL)
    return _build_domain_model(
        HistoricalOHLCVSeries,
        asset=asset,
        interval=interval,
        bars=bars,
        source=_require_field(data, "source", "HistoricalOHLCVSeries"),
        latency_class=latency_raw,
        retrieved_at=retrieved_at,
    )


def normalize_underlying_quote(
    payload: Mapping[str, Any],
    *,
    default_tz: tzinfo | None = None,
) -> UnderlyingQuote:
    """Normalize a raw provider underlying-quote payload into an `UnderlyingQuote`.

    Requires explicit `session_status` and `latency_class`; never infers `REAL_TIME`
    merely because `delay_seconds` is omitted.
    """
    data = _require_mapping(payload, "UnderlyingQuote")
    asset_raw = _require_field(data, "asset", "UnderlyingQuote")
    asset = (
        asset_raw
        if isinstance(asset_raw, UnderlyingAsset)
        else normalize_underlying_asset(asset_raw)
    )
    quote_raw = _require_field(data, "quote", "UnderlyingQuote")
    quote = (
        quote_raw
        if isinstance(quote_raw, MarketQuote)
        else normalize_market_quote(quote_raw, default_tz=default_tz)
    )
    retrieved_at = normalize_timestamp(
        _require_field(data, "retrieved_at", "UnderlyingQuote"),
        "retrieved_at",
        default_tz=default_tz,
    )
    session_raw = _require_field(data, "session_status", "UnderlyingQuote")
    latency_raw = _require_field(data, "latency_class", "UnderlyingQuote")
    session = session_raw if isinstance(session_raw, TradingSessionStatus) else str(session_raw)
    latency = latency_raw if isinstance(latency_raw, DataLatencyClass) else str(latency_raw)
    return _build_domain_model(
        UnderlyingQuote,
        asset=asset,
        quote=quote,
        session_status=session,
        latency_class=latency,
        delay_seconds=data.get("delay_seconds"),
        previous_close=normalize_optional_decimal(
            data.get("previous_close"), "previous_close", allow_zero=False
        ),
        volume=normalize_optional_decimal(data.get("volume"), "volume"),
        retrieved_at=retrieved_at,
    )


def normalize_option_contract(payload: Mapping[str, Any]) -> OptionContract:
    """Normalize a raw provider option-contract dictionary into an `OptionContract`.

    Requires explicit `exercise_style` and `multiplier`; never silently defaults
    `multiplier` to 100 or relabels `AMERICAN` contracts as `EUROPEAN`.
    """
    data = _require_mapping(payload, "OptionContract")
    return _build_domain_model(
        OptionContract,
        contract_id=_require_field(data, "contract_id", "OptionContract"),
        underlying_asset_id=_require_field(data, "underlying_asset_id", "OptionContract"),
        option_type=_require_field(data, "option_type", "OptionContract"),
        strike_price=normalize_decimal(
            _require_field(data, "strike_price", "OptionContract"),
            "strike_price",
            allow_zero=False,
        ),
        expiration_date=_normalize_date_field(
            _require_field(data, "expiration_date", "OptionContract"),
            "expiration_date",
        ),
        exercise_style=_require_field(data, "exercise_style", "OptionContract"),
        multiplier=normalize_decimal(
            _require_field(data, "multiplier", "OptionContract"),
            "multiplier",
            allow_zero=False,
        ),
        currency=_require_field(data, "currency", "OptionContract"),
        settlement_type=data.get("settlement_type"),
        metadata=data.get("metadata"),
    )


def normalize_option_chain_entry(
    payload: Mapping[str, Any],
    *,
    default_tz: tzinfo | None = None,
) -> OptionChainEntry:
    """Normalize a raw provider chain-entry payload into an `OptionChainEntry`."""
    data = _require_mapping(payload, "OptionChainEntry")
    contract_raw = _require_field(data, "contract", "OptionChainEntry")
    contract = (
        contract_raw
        if isinstance(contract_raw, OptionContract)
        else normalize_option_contract(contract_raw)
    )
    quote_raw = _require_field(data, "quote", "OptionChainEntry")
    quote = (
        quote_raw
        if isinstance(quote_raw, MarketQuote)
        else normalize_market_quote(quote_raw, default_tz=default_tz)
    )
    return _build_domain_model(
        OptionChainEntry,
        contract=contract,
        quote=quote,
        volume=normalize_optional_decimal(data.get("volume"), "volume"),
        open_interest=normalize_optional_decimal(data.get("open_interest"), "open_interest"),
        provider_implied_volatility=normalize_optional_decimal(
            data.get("provider_implied_volatility"), "provider_implied_volatility"
        ),
        provider_delta=normalize_optional_decimal(
            data.get("provider_delta"), "provider_delta", allow_negative=True
        ),
        provider_gamma=normalize_optional_decimal(data.get("provider_gamma"), "provider_gamma"),
        provider_theta=normalize_optional_decimal(
            data.get("provider_theta"), "provider_theta", allow_negative=True
        ),
        provider_vega=normalize_optional_decimal(data.get("provider_vega"), "provider_vega"),
        provider_rho=normalize_optional_decimal(
            data.get("provider_rho"), "provider_rho", allow_negative=True
        ),
    )


def normalize_option_chain_snapshot(
    payload: Mapping[str, Any],
    *,
    default_tz: tzinfo | None = None,
) -> OptionChainSnapshot:
    """Normalize a raw provider option-chain payload into an `OptionChainSnapshot`."""
    data = _require_mapping(payload, "OptionChainSnapshot")
    underlying_raw = _require_field(data, "underlying", "OptionChainSnapshot")
    underlying = (
        underlying_raw
        if isinstance(underlying_raw, UnderlyingAsset)
        else normalize_underlying_asset(underlying_raw)
    )
    uq_raw = _require_field(data, "underlying_quote", "OptionChainSnapshot")
    uq = (
        uq_raw
        if isinstance(uq_raw, UnderlyingQuote)
        else normalize_underlying_quote(uq_raw, default_tz=default_tz)
    )
    raw_entries = _require_field(data, "entries", "OptionChainSnapshot")
    if isinstance(raw_entries, (str, bytes)) or not isinstance(raw_entries, Sequence):
        raise ProviderDataNormalizationError("OptionChainSnapshot 'entries' must be a sequence.")
    entries = tuple(
        entry
        if isinstance(entry, OptionChainEntry)
        else normalize_option_chain_entry(entry, default_tz=default_tz)
        for entry in raw_entries
    )
    val_ts = normalize_timestamp(
        _require_field(data, "valuation_timestamp", "OptionChainSnapshot"),
        "valuation_timestamp",
        default_tz=default_tz,
    )
    retrieved_at = normalize_timestamp(
        _require_field(data, "retrieved_at", "OptionChainSnapshot"),
        "retrieved_at",
        default_tz=default_tz,
    )
    return _build_domain_model(
        OptionChainSnapshot,
        underlying=underlying,
        underlying_quote=uq,
        valuation_timestamp=val_ts,
        retrieved_at=retrieved_at,
        entries=entries,
        source=_require_field(data, "source", "OptionChainSnapshot"),
        latency_class=_require_field(data, "latency_class", "OptionChainSnapshot"),
        session_status=_require_field(data, "session_status", "OptionChainSnapshot"),
    )


# Explicit reference so UTC import is retained for callers/tests inspecting UTC normalization
_UTC_ZONE = UTC
