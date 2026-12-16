"""Immutable market-data domain models for Phase 7."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    OptionType,
    QuotePriceSource,
    TradingSessionStatus,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    QuoteConsistencyError,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.option import OptionContract
from core.models.volatility import OptionQuoteInput, PriceObservation
from core.validators import (
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
    validate_positive_decimal,
    validate_strict_date,
    validate_utc_timestamp,
)


def _validate_strict_bool(value: object, field_name: str) -> bool:
    """Validate a strict boolean field without int-to-bool coercion."""
    if not isinstance(value, bool):
        raise DomainValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _validate_optional_strict_int(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
) -> int | None:
    """Validate an optional integer field while rejecting booleans and non-integers."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise DomainValidationError(
            f"{field_name} must be an integer or None, not {type(value).__name__}."
        )
    if value < minimum:
        raise DomainValidationError(f"{field_name} must be >= {minimum}; received {value}.")
    return value


def _validate_sequence(value: object, field_name: str) -> tuple[object, ...]:
    """Validate that an input is a sequence (excluding str/bytes) and return an immutable tuple."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise DomainValidationError(f"{field_name} must be a sequence.")
    return tuple(value)


def _validate_asset_category(value: object) -> AssetCategory:
    """Validate an AssetCategory enum value."""
    if isinstance(value, AssetCategory):
        return value
    if isinstance(value, str):
        try:
            return AssetCategory(value.strip().upper())
        except ValueError as exc:
            raise DomainValidationError(
                f"supported_asset_categories item {value!r} is not a valid AssetCategory."
            ) from exc
    raise DomainValidationError("AssetCategory item must be an AssetCategory enum or string.")


def _validate_bar_interval(value: object, field_name: str = "interval") -> BarInterval:
    """Validate a BarInterval enum value."""
    if isinstance(value, BarInterval):
        return value
    if isinstance(value, str):
        try:
            return BarInterval(value.strip().lower())
        except ValueError as exc:
            raise DomainValidationError(
                f"{field_name} {value!r} is not a valid BarInterval."
            ) from exc
    raise DomainValidationError(f"{field_name} must be a BarInterval enum or string.")


def _validate_session_status(value: object) -> TradingSessionStatus:
    """Validate a TradingSessionStatus enum value."""
    if isinstance(value, TradingSessionStatus):
        return value
    if isinstance(value, str):
        try:
            return TradingSessionStatus(value.strip().upper())
        except ValueError as exc:
            raise DomainValidationError(
                f"session_status {value!r} is not a valid TradingSessionStatus."
            ) from exc
    raise DomainValidationError("session_status must be a TradingSessionStatus enum or string.")


def _validate_latency_class(value: object) -> DataLatencyClass:
    """Validate a DataLatencyClass enum value."""
    if isinstance(value, DataLatencyClass):
        return value
    if isinstance(value, str):
        try:
            return DataLatencyClass(value.strip().upper())
        except ValueError as exc:
            raise DomainValidationError(
                f"latency_class {value!r} is not a valid DataLatencyClass."
            ) from exc
    raise DomainValidationError("latency_class must be a DataLatencyClass enum or string.")


def _validate_quality_status(value: object) -> DataQualityStatus:
    """Validate a DataQualityStatus enum value."""
    if isinstance(value, DataQualityStatus):
        return value
    if isinstance(value, str):
        try:
            return DataQualityStatus(value.strip().upper())
        except ValueError as exc:
            raise DomainValidationError(
                f"quality_status {value!r} is not a valid DataQualityStatus."
            ) from exc
    raise DomainValidationError("quality_status must be a DataQualityStatus enum or string.")


class ProviderCapabilities(BaseModel):
    """Immutable declaration of a market-data provider's supported features and limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str
    display_name: str
    supported_asset_categories: tuple[AssetCategory, ...]
    supports_historical_ohlcv: bool
    supports_underlying_quotes: bool
    supports_option_chains: bool
    supports_real_time: bool
    provides_delayed_quotes: bool
    typical_delay_seconds: int | None = None
    supported_intervals: tuple[BarInterval, ...] = ()
    requires_api_key: bool
    max_requests_per_minute: int | None = None

    @field_validator("provider_id", "display_name", mode="before")
    @classmethod
    def _validate_text(cls, value: object, info: Any) -> str:
        return validate_non_blank_text(value, str(info.field_name))

    @field_validator("supported_asset_categories", mode="before")
    @classmethod
    def _validate_categories(cls, value: object) -> tuple[AssetCategory, ...]:
        items = _validate_sequence(value, "supported_asset_categories")
        if not items:
            raise DomainValidationError("supported_asset_categories must not be empty.")
        parsed = tuple(_validate_asset_category(item) for item in items)
        if len(set(parsed)) != len(parsed):
            raise DomainValidationError(
                "supported_asset_categories must not contain duplicate AssetCategory values."
            )
        return parsed

    @field_validator("supported_intervals", mode="before")
    @classmethod
    def _validate_intervals(cls, value: object) -> tuple[BarInterval, ...]:
        items = _validate_sequence(value, "supported_intervals")
        parsed = tuple(_validate_bar_interval(item, "supported_intervals item") for item in items)
        if len(set(parsed)) != len(parsed):
            raise DomainValidationError(
                "supported_intervals must not contain duplicate BarInterval values."
            )
        return parsed

    @field_validator(
        "supports_historical_ohlcv",
        "supports_underlying_quotes",
        "supports_option_chains",
        "supports_real_time",
        "provides_delayed_quotes",
        "requires_api_key",
        mode="before",
    )
    @classmethod
    def _validate_bools(cls, value: object, info: Any) -> bool:
        return _validate_strict_bool(value, str(info.field_name))

    @field_validator("typical_delay_seconds", mode="before")
    @classmethod
    def _validate_delay(cls, value: object) -> int | None:
        return _validate_optional_strict_int(value, "typical_delay_seconds", minimum=0)

    @field_validator("max_requests_per_minute", mode="before")
    @classmethod
    def _validate_rpm(cls, value: object) -> int | None:
        return _validate_optional_strict_int(value, "max_requests_per_minute", minimum=1)

    @model_validator(mode="after")
    def _validate_capability_invariants(self) -> ProviderCapabilities:
        if not (
            self.supports_historical_ohlcv
            or self.supports_underlying_quotes
            or self.supports_option_chains
        ):
            raise DomainValidationError(
                "ProviderCapabilities must support at least one of historical OHLCV, "
                "underlying quotes, or option chains."
            )
        if self.supports_historical_ohlcv and not self.supported_intervals:
            raise DomainValidationError(
                "supported_intervals must be non-empty when supports_historical_ohlcv=True."
            )
        if (
            self.provides_delayed_quotes
            and self.typical_delay_seconds is not None
            and self.typical_delay_seconds <= 0
        ):
            raise DomainValidationError(
                "typical_delay_seconds must be > 0 when provides_delayed_quotes=True."
            )
        if (
            not self.provides_delayed_quotes
            and self.typical_delay_seconds is not None
            and self.typical_delay_seconds > 0
        ):
            raise DomainValidationError(
                "typical_delay_seconds > 0 requires provides_delayed_quotes=True."
            )
        return self


class ProviderHealthStatus(BaseModel):
    """Immutable health-check snapshot for a market-data provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider_id: str
    is_healthy: bool
    checked_at: datetime
    latency_ms: Decimal | None = None
    message: str | None = None

    @field_validator("provider_id", mode="before")
    @classmethod
    def _validate_provider_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "provider_id")

    @field_validator("is_healthy", mode="before")
    @classmethod
    def _validate_healthy(cls, value: object) -> bool:
        return _validate_strict_bool(value, "is_healthy")

    @field_validator("checked_at", mode="before")
    @classmethod
    def _validate_checked_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "checked_at")

    @field_validator("latency_ms", mode="before")
    @classmethod
    def _validate_latency_ms(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "latency_ms")

    @field_validator("message", mode="before")
    @classmethod
    def _validate_message(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "message")


class OHLCVBar(BaseModel):
    """Immutable single historical OHLCV bar with strict price and timestamp invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_id: str
    bar_timestamp: datetime
    interval: BarInterval
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    adjusted_close: Decimal | None = None
    volume: Decimal
    currency: str
    source: str
    quality_status: DataQualityStatus = DataQualityStatus.VALID

    @field_validator("instrument_id", "source", mode="before")
    @classmethod
    def _validate_text(cls, value: object, info: Any) -> str:
        return validate_non_blank_text(value, str(info.field_name))

    @field_validator("bar_timestamp", mode="before")
    @classmethod
    def _validate_ts(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "bar_timestamp")

    @field_validator("interval", mode="before")
    @classmethod
    def _validate_interval(cls, value: object) -> BarInterval:
        return _validate_bar_interval(value)

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def _validate_ohlc(cls, value: object, info: Any) -> Decimal:
        return validate_positive_decimal(value, str(info.field_name))

    @field_validator("adjusted_close", mode="before")
    @classmethod
    def _validate_adj_close(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_positive_decimal(value, "adjusted_close")

    @field_validator("volume", mode="before")
    @classmethod
    def _validate_volume(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "volume")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("quality_status", mode="before")
    @classmethod
    def _validate_quality(cls, value: object) -> DataQualityStatus:
        return _validate_quality_status(value)

    @model_validator(mode="after")
    def _validate_ohlc_envelope(self) -> OHLCVBar:
        if self.low > self.high:
            raise QuoteConsistencyError(
                f"OHLCVBar low ({self.low}) cannot exceed high ({self.high})."
            )
        if self.low > min(self.open, self.close):
            raise QuoteConsistencyError(
                f"OHLCVBar low ({self.low}) cannot exceed min(open, close) "
                f"({min(self.open, self.close)})."
            )
        if self.high < max(self.open, self.close):
            raise QuoteConsistencyError(
                f"OHLCVBar high ({self.high}) cannot be less than max(open, close) "
                f"({max(self.open, self.close)})."
            )
        return self


class HistoricalOHLCVSeries(BaseModel):
    """Immutable time-ordered historical OHLCV series for a single underlying asset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset: UnderlyingAsset
    interval: BarInterval
    bars: tuple[OHLCVBar, ...]
    source: str
    latency_class: DataLatencyClass = DataLatencyClass.HISTORICAL
    retrieved_at: datetime

    @field_validator("interval", mode="before")
    @classmethod
    def _validate_interval(cls, value: object) -> BarInterval:
        return _validate_bar_interval(value)

    @field_validator("bars", mode="before")
    @classmethod
    def _validate_bars_seq(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence(value, "bars")
        if not items:
            raise DomainValidationError("HistoricalOHLCVSeries must contain at least one bar.")
        return items

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> str:
        return validate_non_blank_text(value, "source")

    @field_validator("latency_class", mode="before")
    @classmethod
    def _validate_latency(cls, value: object) -> DataLatencyClass:
        return _validate_latency_class(value)

    @field_validator("retrieved_at", mode="before")
    @classmethod
    def _validate_retrieved_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "retrieved_at")

    @model_validator(mode="after")
    def _validate_series_invariants(self) -> HistoricalOHLCVSeries:
        prev_ts: datetime | None = None
        for idx, bar in enumerate(self.bars):
            if bar.instrument_id != self.asset.asset_id:
                raise DomainValidationError(
                    f"bars[{idx}].instrument_id '{bar.instrument_id}' does not match "
                    f"asset.asset_id '{self.asset.asset_id}'."
                )
            if bar.currency != self.asset.currency:
                raise CurrencyMismatchError(
                    f"bars[{idx}].currency '{bar.currency}' does not match "
                    f"asset.currency '{self.asset.currency}'."
                )
            if bar.interval != self.interval:
                raise DomainValidationError(
                    f"bars[{idx}].interval '{bar.interval.value}' does not match "
                    f"series interval '{self.interval.value}'."
                )
            if prev_ts is not None and bar.bar_timestamp <= prev_ts:
                raise DomainValidationError(
                    "HistoricalOHLCVSeries bars must have strictly increasing unique timestamps."
                )
            if bar.bar_timestamp > self.retrieved_at:
                raise QuoteConsistencyError(
                    f"bars[{idx}].bar_timestamp ({bar.bar_timestamp.isoformat()}) cannot be after "
                    f"retrieved_at ({self.retrieved_at.isoformat()})."
                )
            prev_ts = bar.bar_timestamp
        return self

    def to_price_observations(
        self,
        *,
        use_adjusted_close: bool = False,
    ) -> tuple[PriceObservation, ...]:
        """Convert series bars to immutable PriceObservation tuples for historical volatility.

        Uses `adjusted_close` only when `use_adjusted_close=True`; raises
        `DomainValidationError` if any bar lacks `adjusted_close` rather than
        silently falling back to unadjusted `close`.
        """
        use_adj = _validate_strict_bool(use_adjusted_close, "use_adjusted_close")
        observations: list[PriceObservation] = []
        for idx, bar in enumerate(self.bars):
            if use_adj:
                if bar.adjusted_close is None:
                    raise DomainValidationError(
                        f"bars[{idx}] has adjusted_close=None; cannot construct adjusted "
                        "PriceObservation without silent fallback."
                    )
                price = bar.adjusted_close
            else:
                price = bar.close
            observations.append(PriceObservation(observed_at=bar.bar_timestamp, price=price))
        return tuple(observations)


class UnderlyingQuote(BaseModel):
    """Immutable observed underlying quote enriched with session and latency metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset: UnderlyingAsset
    quote: MarketQuote
    session_status: TradingSessionStatus
    latency_class: DataLatencyClass
    delay_seconds: int | None = None
    previous_close: Decimal | None = None
    volume: Decimal | None = None
    retrieved_at: datetime

    @field_validator("session_status", mode="before")
    @classmethod
    def _validate_session(cls, value: object) -> TradingSessionStatus:
        return _validate_session_status(value)

    @field_validator("latency_class", mode="before")
    @classmethod
    def _validate_latency(cls, value: object) -> DataLatencyClass:
        return _validate_latency_class(value)

    @field_validator("delay_seconds", mode="before")
    @classmethod
    def _validate_delay_seconds(cls, value: object) -> int | None:
        return _validate_optional_strict_int(value, "delay_seconds", minimum=0)

    @field_validator("previous_close", mode="before")
    @classmethod
    def _validate_prev_close(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return validate_positive_decimal(value, "previous_close")

    @field_validator("volume", mode="before")
    @classmethod
    def _validate_volume(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "volume")

    @field_validator("retrieved_at", mode="before")
    @classmethod
    def _validate_retrieved_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "retrieved_at")

    @model_validator(mode="after")
    def _validate_underlying_quote_invariants(self) -> UnderlyingQuote:
        if self.quote.instrument_id != self.asset.asset_id:
            raise DomainValidationError(
                f"quote.instrument_id '{self.quote.instrument_id}' does not match "
                f"asset.asset_id '{self.asset.asset_id}'."
            )
        if self.quote.currency != self.asset.currency:
            raise CurrencyMismatchError(
                f"quote.currency '{self.quote.currency}' does not match "
                f"asset.currency '{self.asset.currency}'."
            )
        if self.quote.quote_timestamp > self.retrieved_at:
            raise QuoteConsistencyError(
                f"quote.quote_timestamp ({self.quote.quote_timestamp.isoformat()}) cannot be after "
                f"retrieved_at ({self.retrieved_at.isoformat()})."
            )
        if self.latency_class == DataLatencyClass.DELAYED and (
            self.delay_seconds is None or self.delay_seconds <= 0
        ):
            raise QuoteConsistencyError("DELAYED UnderlyingQuote must specify delay_seconds > 0.")
        if (
            self.latency_class == DataLatencyClass.REAL_TIME
            and self.delay_seconds is not None
            and self.delay_seconds > 0
        ):
            raise QuoteConsistencyError("REAL_TIME UnderlyingQuote cannot have delay_seconds > 0.")
        return self


class OptionChainEntry(BaseModel):
    """Immutable single option contract quote entry within an OptionChainSnapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: OptionContract
    quote: MarketQuote
    volume: Decimal | None = None
    open_interest: Decimal | None = None
    provider_implied_volatility: Decimal | None = None
    provider_delta: Decimal | None = None
    provider_gamma: Decimal | None = None
    provider_theta: Decimal | None = None
    provider_vega: Decimal | None = None
    provider_rho: Decimal | None = None

    @field_validator(
        "volume",
        "open_interest",
        "provider_implied_volatility",
        "provider_gamma",
        "provider_vega",
        mode="before",
    )
    @classmethod
    def _validate_opt_non_negative(cls, value: object, info: Any) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, str(info.field_name))

    @field_validator("provider_delta", "provider_theta", "provider_rho", mode="before")
    @classmethod
    def _validate_opt_signed(cls, value: object, info: Any) -> Decimal | None:
        if value is None:
            return None
        return coerce_strict_decimal(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_entry_invariants(self) -> OptionChainEntry:
        if self.quote.instrument_id != self.contract.contract_id:
            raise DomainValidationError(
                f"quote.instrument_id '{self.quote.instrument_id}' does not match "
                f"contract.contract_id '{self.contract.contract_id}'."
            )
        if self.quote.currency != self.contract.currency:
            raise CurrencyMismatchError(
                f"quote.currency '{self.quote.currency}' does not match "
                f"contract.currency '{self.contract.currency}'."
            )
        return self


class OptionChainSnapshot(BaseModel):
    """Immutable option-chain snapshot normalized and sorted across expirations and strikes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying: UnderlyingAsset
    underlying_quote: UnderlyingQuote
    valuation_timestamp: datetime
    retrieved_at: datetime
    entries: tuple[OptionChainEntry, ...]
    source: str
    latency_class: DataLatencyClass
    session_status: TradingSessionStatus

    @field_validator("valuation_timestamp", "retrieved_at", mode="before")
    @classmethod
    def _validate_timestamps(cls, value: object, info: Any) -> datetime:
        return validate_utc_timestamp(value, str(info.field_name))

    @field_validator("entries", mode="before")
    @classmethod
    def _validate_entries_seq(cls, value: object) -> tuple[object, ...]:
        items = _validate_sequence(value, "entries")
        if not items:
            raise DomainValidationError("OptionChainSnapshot must contain at least one entry.")
        return items

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> str:
        return validate_non_blank_text(value, "source")

    @field_validator("latency_class", mode="before")
    @classmethod
    def _validate_latency(cls, value: object) -> DataLatencyClass:
        return _validate_latency_class(value)

    @field_validator("session_status", mode="before")
    @classmethod
    def _validate_session(cls, value: object) -> TradingSessionStatus:
        return _validate_session_status(value)

    @model_validator(mode="after")
    def _validate_snapshot_invariants(self) -> OptionChainSnapshot:
        if self.underlying_quote.asset != self.underlying:
            raise DomainValidationError(
                "underlying_quote.asset does not match snapshot underlying."
            )
        if self.valuation_timestamp > self.retrieved_at:
            raise QuoteConsistencyError(
                f"valuation_timestamp ({self.valuation_timestamp.isoformat()}) cannot be after "
                f"retrieved_at ({self.retrieved_at.isoformat()})."
            )
        if self.underlying_quote.quote.quote_timestamp > self.retrieved_at:
            raise QuoteConsistencyError(
                "underlying_quote.quote.quote_timestamp "
                f"({self.underlying_quote.quote.quote_timestamp.isoformat()}) cannot be after "
                f"snapshot retrieved_at ({self.retrieved_at.isoformat()})."
            )
        if self.underlying_quote.retrieved_at > self.retrieved_at:
            raise QuoteConsistencyError(
                f"underlying_quote.retrieved_at ({self.underlying_quote.retrieved_at.isoformat()}) "
                f"cannot be after snapshot retrieved_at ({self.retrieved_at.isoformat()})."
            )

        seen_coords: set[tuple[OptionType, date, Decimal]] = set()
        for idx, entry in enumerate(self.entries):
            if entry.contract.underlying_asset_id != self.underlying.asset_id:
                raise DomainValidationError(
                    f"entries[{idx}].contract.underlying_asset_id "
                    f"'{entry.contract.underlying_asset_id}' does not match "
                    f"underlying.asset_id '{self.underlying.asset_id}'."
                )
            if entry.contract.currency != self.underlying.currency:
                raise CurrencyMismatchError(
                    f"entries[{idx}].contract.currency '{entry.contract.currency}' does not match "
                    f"underlying.currency '{self.underlying.currency}'."
                )
            if entry.quote.quote_timestamp > self.retrieved_at:
                raise QuoteConsistencyError(
                    f"entries[{idx}].quote.quote_timestamp "
                    f"({entry.quote.quote_timestamp.isoformat()}) cannot be after snapshot "
                    f"retrieved_at ({self.retrieved_at.isoformat()})."
                )
            coord = (
                entry.contract.option_type,
                entry.contract.expiration_date,
                entry.contract.strike_price,
            )
            if coord in seen_coords:
                raise DomainValidationError(
                    f"Duplicate option chain coordinate {coord} in OptionChainSnapshot."
                )
            seen_coords.add(coord)

        sorted_entries = tuple(
            sorted(
                self.entries,
                key=lambda item: (
                    item.contract.expiration_date,
                    item.contract.option_type.value,
                    item.contract.strike_price,
                ),
            )
        )
        object.__setattr__(self, "entries", sorted_entries)
        return self

    def expirations(self) -> tuple[date, ...]:
        """Return unique expiration dates in ascending chronological order."""
        seen: set[date] = set()
        ordered: list[date] = []
        for entry in self.entries:
            exp = entry.contract.expiration_date
            if exp not in seen:
                seen.add(exp)
                ordered.append(exp)
        return tuple(ordered)

    def to_quote_inputs(
        self,
        expiration_date: date,
        option_type: OptionType,
        price_source: QuotePriceSource | None = None,
    ) -> tuple[OptionQuoteInput, ...]:
        """Convert a single-expiry, single-option-type slice into OptionQuoteInput tuples.

        Preserves actual contract exercise style (e.g., AMERICAN contracts are rejected by
        OptionQuoteInput rather than silently relabeled as EUROPEAN).
        """
        exp = validate_strict_date(expiration_date, "expiration_date")
        if not isinstance(option_type, OptionType):
            raise DomainValidationError("option_type must be an OptionType enum member.")
        if price_source is not None and not isinstance(price_source, QuotePriceSource):
            raise DomainValidationError("price_source must be a QuotePriceSource enum or None.")
        if price_source == QuotePriceSource.EXPLICIT:
            raise QuoteConsistencyError(
                "price_source='EXPLICIT' cannot be used with MarketQuote-backed chain entries."
            )

        slice_entries = [
            entry
            for entry in self.entries
            if entry.contract.expiration_date == exp and entry.contract.option_type == option_type
        ]
        if not slice_entries:
            raise DomainValidationError(
                f"No option chain entries found for expiration_date={exp.isoformat()} and "
                f"option_type={option_type.value}."
            )
        return tuple(
            OptionQuoteInput(
                contract=entry.contract,
                market_quote=entry.quote,
                price_source=price_source,
            )
            for entry in slice_entries
        )
