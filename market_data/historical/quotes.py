"""Immutable historical quotes, OHLCV bars, option-chain snapshots, and provenance models."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import BarInterval, DataQualityStatus, TradingSessionStatus
from core.models.market import MarketQuote
from core.models.market_data import (
    OHLCVBar,
    _validate_bar_interval,
    _validate_quality_status,
    _validate_session_status,
)
from core.validators import validate_currency_code
from market_data.historical._common import (
    MAX_CHAIN_QUOTES_PER_SNAPSHOT,
    MAX_IDENTIFIER_LENGTH,
    isolated_historical_decimal_context,
    validate_bounded_positive_decimal,
    validate_bounded_text,
    validate_bounded_utc_timestamp,
    validate_optional_bounded_non_negative_decimal,
    validate_optional_bounded_positive_decimal,
    validate_optional_bounded_text,
    validate_sequence_input,
    validate_sha256_hex,
    validate_strict_bool,
)
from market_data.historical.enums import DataOrigin
from market_data.historical.exceptions import (
    HistoricalCausalityError,
    HistoricalValidationError,
)

__all__ = [
    "HistoricalDataProvenance",
    "HistoricalOptionChainSnapshot",
    "HistoricalOptionQuote",
    "HistoricalPriceBar",
    "HistoricalUnderlyingObservation",
]


def _validate_data_origin(value: object) -> DataOrigin:
    if isinstance(value, DataOrigin):
        return value
    if isinstance(value, str):
        cleaned = validate_bounded_text(value, "data_origin", uppercase=True)
        try:
            return DataOrigin(cleaned)
        except ValueError as exc:
            raise HistoricalValidationError(f"Unsupported DataOrigin: '{value}'.") from exc
    raise HistoricalValidationError("data_origin must be a DataOrigin enum or string.")


class HistoricalDataProvenance(BaseModel):
    """Cryptographic and origin provenance distinguishing actual vs synthetic data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    data_origin: DataOrigin
    dataset_id: str | None = None
    ingestion_batch_id: str | None = None
    raw_checksum_sha256: str | None = None
    ingested_at_utc: datetime | None = None
    is_adjusted: bool = False

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> str:
        return validate_bounded_text(value, "source", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("data_origin", mode="before")
    @classmethod
    def _validate_origin(cls, value: object) -> DataOrigin:
        return _validate_data_origin(value)

    @field_validator("dataset_id", "ingestion_batch_id", mode="before")
    @classmethod
    def _validate_opt_ids(cls, value: object, info: Any) -> str | None:
        return validate_optional_bounded_text(
            value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("raw_checksum_sha256", mode="before")
    @classmethod
    def _validate_hash(cls, value: object) -> str | None:
        return validate_sha256_hex(value, "raw_checksum_sha256")

    @field_validator("ingested_at_utc", mode="before")
    @classmethod
    def _validate_ingested(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, "ingested_at_utc")

    @field_validator("is_adjusted", mode="before")
    @classmethod
    def _validate_adj(cls, value: object) -> bool:
        return validate_strict_bool(value, "is_adjusted")


class HistoricalPriceBar(BaseModel):
    """Immutable historical OHLCV bar with strict envelope and availability causality."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    interval: BarInterval
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    adjusted_close: Decimal | None = None
    volume: Decimal
    open_interest: Decimal | None = None
    currency: str
    provenance: HistoricalDataProvenance
    quality_status: DataQualityStatus = DataQualityStatus.VALID

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _validate_id(cls, value: object) -> str:
        return validate_bounded_text(
            value, "canonical_instrument_id", max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("interval", mode="before")
    @classmethod
    def _validate_interval(cls, value: object) -> BarInterval:
        try:
            return _validate_bar_interval(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _validate_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def _validate_pos_ohlc(cls, value: object, info: Any) -> Decimal:
        return validate_bounded_positive_decimal(value, str(info.field_name))

    @field_validator("adjusted_close", mode="before")
    @classmethod
    def _validate_adj_close(cls, value: object) -> Decimal | None:
        return validate_optional_bounded_positive_decimal(value, "adjusted_close")

    @field_validator("volume", mode="before")
    @classmethod
    def _validate_vol(cls, value: object) -> Decimal:
        vol = validate_optional_bounded_non_negative_decimal(value, "volume")
        assert vol is not None
        return vol

    @field_validator("open_interest", mode="before")
    @classmethod
    def _validate_oi(cls, value: object) -> Decimal | None:
        return validate_optional_bounded_non_negative_decimal(value, "open_interest")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        try:
            return validate_currency_code(value, "currency")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("quality_status", mode="before")
    @classmethod
    def _validate_qual(cls, value: object) -> DataQualityStatus:
        try:
            return _validate_quality_status(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @model_validator(mode="after")
    def _validate_bar_invariants(self) -> HistoricalPriceBar:
        if self.available_at_utc < self.observation_timestamp_utc:
            raise HistoricalCausalityError(
                f"available_at_utc ({self.available_at_utc.isoformat()}) cannot precede "
                f"observation_timestamp_utc ({self.observation_timestamp_utc.isoformat()})."
            )
        if self.low > self.high:
            raise HistoricalValidationError(
                f"HistoricalPriceBar low ({self.low}) exceeds high ({self.high})."
            )
        if self.low > min(self.open, self.close):
            raise HistoricalValidationError(
                f"HistoricalPriceBar low ({self.low}) exceeds min(open, close)."
            )
        if self.high < max(self.open, self.close):
            raise HistoricalValidationError(
                f"HistoricalPriceBar high ({self.high}) is less than max(open, close)."
            )
        return self

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Enforce `available_at_utc <= clock_utc` causal visibility."""
        clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        return self.available_at_utc <= clock

    def to_ohlcv_bar(self, *, instrument_id: str | None = None) -> OHLCVBar:
        """Convert into Stage 7.1 immutable OHLCVBar without mutating original."""
        return OHLCVBar(
            instrument_id=instrument_id or self.canonical_instrument_id,
            bar_timestamp=self.observation_timestamp_utc,
            interval=self.interval,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            adjusted_close=self.adjusted_close,
            volume=self.volume,
            currency=self.currency,
            source=self.provenance.source,
            quality_status=self.quality_status,
        )


class HistoricalUnderlyingObservation(BaseModel):
    """Point-in-time historical underlying price observation with causal availability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    underlying_id: str
    price: Decimal
    bid: Decimal | None = None
    ask: Decimal | None = None
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None
    volume: Decimal | None = None
    currency: str
    quote_timestamp_utc: datetime
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    session_status: TradingSessionStatus = TradingSessionStatus.REGULAR
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    provenance: HistoricalDataProvenance

    @field_validator("underlying_id", mode="before")
    @classmethod
    def _validate_uid(cls, value: object) -> str:
        return validate_bounded_text(value, "underlying_id", max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("price", mode="before")
    @classmethod
    def _validate_price(cls, value: object) -> Decimal:
        return validate_bounded_positive_decimal(value, "price")

    @field_validator("bid", "ask", "bid_size", "ask_size", "volume", mode="before")
    @classmethod
    def _validate_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return validate_optional_bounded_non_negative_decimal(value, str(info.field_name))

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        try:
            return validate_currency_code(value, "currency")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator(
        "quote_timestamp_utc", "observation_timestamp_utc", "available_at_utc", mode="before"
    )
    @classmethod
    def _validate_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("session_status", mode="before")
    @classmethod
    def _validate_session(cls, value: object) -> TradingSessionStatus:
        try:
            return _validate_session_status(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("quality_status", mode="before")
    @classmethod
    def _validate_quality(cls, value: object) -> DataQualityStatus:
        try:
            return _validate_quality_status(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @model_validator(mode="after")
    def _validate_underlying_obs_invariants(self) -> HistoricalUnderlyingObservation:
        if self.quote_timestamp_utc > self.observation_timestamp_utc:
            raise HistoricalCausalityError(
                "quote_timestamp_utc cannot follow observation_timestamp_utc."
            )
        if self.observation_timestamp_utc > self.available_at_utc:
            raise HistoricalCausalityError(
                "observation_timestamp_utc cannot follow available_at_utc."
            )
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise HistoricalValidationError(
                f"HistoricalUnderlyingObservation bid ({self.bid}) exceeds ask ({self.ask})."
            )
        if self.bid is None and self.bid_size is not None:
            raise HistoricalValidationError("bid_size requires non-None bid price.")
        if self.ask is None and self.ask_size is not None:
            raise HistoricalValidationError("ask_size requires non-None ask price.")
        return self

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Enforce `available_at_utc <= clock_utc` causal visibility."""
        clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        return self.available_at_utc <= clock


class HistoricalOptionQuote(BaseModel):
    """Immutable historical option quote preserving strict missing-field & causal separation.

    Never fabricates missing `bid`/`ask` from `last_price`, mid, or theoretical BSM values,
    and explicitly separates `quote_timestamp_utc`, `observation_timestamp_utc`, and
    `available_at_utc`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    currency: str
    bid: Decimal | None = None
    ask: Decimal | None = None
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None
    last_price: Decimal | None = None
    closing_settlement_price: Decimal | None = None
    volume: Decimal | None = None
    open_interest: Decimal | None = None
    observed_implied_volatility: Decimal | None = None
    underlying_spot_price: Decimal | None = None
    underlying_timestamp_utc: datetime | None = None
    quote_timestamp_utc: datetime
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    session_status: TradingSessionStatus = TradingSessionStatus.REGULAR
    quality_status: DataQualityStatus = DataQualityStatus.VALID
    provenance: HistoricalDataProvenance

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _validate_id(cls, value: object) -> str:
        return validate_bounded_text(
            value, "canonical_instrument_id", max_length=MAX_IDENTIFIER_LENGTH
        )

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_ccy(cls, value: object) -> str:
        try:
            return validate_currency_code(value, "currency")
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator(
        "bid",
        "ask",
        "bid_size",
        "ask_size",
        "last_price",
        "closing_settlement_price",
        "volume",
        "open_interest",
        "observed_implied_volatility",
        mode="before",
    )
    @classmethod
    def _validate_opt_nonneg(cls, value: object, info: Any) -> Decimal | None:
        return validate_optional_bounded_non_negative_decimal(value, str(info.field_name))

    @field_validator("underlying_spot_price", mode="before")
    @classmethod
    def _validate_spot(cls, value: object) -> Decimal | None:
        return validate_optional_bounded_positive_decimal(value, "underlying_spot_price")

    @field_validator(
        "underlying_timestamp_utc",
        "quote_timestamp_utc",
        "observation_timestamp_utc",
        "available_at_utc",
        mode="before",
    )
    @classmethod
    def _validate_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @field_validator("session_status", mode="before")
    @classmethod
    def _validate_session(cls, value: object) -> TradingSessionStatus:
        try:
            return _validate_session_status(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @field_validator("quality_status", mode="before")
    @classmethod
    def _validate_quality(cls, value: object) -> DataQualityStatus:
        try:
            return _validate_quality_status(value)
        except Exception as exc:
            raise HistoricalValidationError(str(exc)) from exc

    @model_validator(mode="after")
    def _validate_quote_invariants(self) -> HistoricalOptionQuote:
        if self.quote_timestamp_utc > self.observation_timestamp_utc:
            raise HistoricalCausalityError(
                f"quote_timestamp_utc ({self.quote_timestamp_utc.isoformat()}) cannot follow "
                f"observation_timestamp_utc ({self.observation_timestamp_utc.isoformat()})."
            )
        if self.observation_timestamp_utc > self.available_at_utc:
            raise HistoricalCausalityError(
                f"observation_timestamp_utc ({self.observation_timestamp_utc.isoformat()}) cannot "
                f"follow available_at_utc ({self.available_at_utc.isoformat()})."
            )
        if (
            self.underlying_timestamp_utc is not None
            and self.underlying_timestamp_utc > self.available_at_utc
        ):
            raise HistoricalCausalityError(
                "underlying_timestamp_utc cannot follow available_at_utc."
            )
        if self.underlying_timestamp_utc is not None and self.underlying_spot_price is None:
            raise HistoricalValidationError(
                "underlying_timestamp_utc requires underlying_spot_price."
            )
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise HistoricalValidationError(
                f"HistoricalOptionQuote bid ({self.bid}) cannot exceed ask ({self.ask})."
            )
        if self.bid is None and self.bid_size is not None:
            raise HistoricalValidationError(
                "HistoricalOptionQuote cannot specify bid_size when bid is None."
            )
        if self.ask is None and self.ask_size is not None:
            raise HistoricalValidationError(
                "HistoricalOptionQuote cannot specify ask_size when ask is None."
            )
        has_any_price = (
            self.bid is not None
            or self.ask is not None
            or self.last_price is not None
            or self.closing_settlement_price is not None
        )
        if self.quality_status == DataQualityStatus.VALID and not has_any_price:
            raise HistoricalValidationError(
                "VALID HistoricalOptionQuote must provide at least one price field."
            )
        return self

    @property
    def mid_price(self) -> Decimal | None:
        """Compute exact two-sided midpoint iff BOTH bid and ask exist; else None."""
        if self.bid is None or self.ask is None:
            return None
        with isolated_historical_decimal_context():
            return (self.bid + self.ask) / Decimal("2")

    @property
    def spread(self) -> Decimal | None:
        """Compute exact bid-ask spread iff BOTH bid and ask exist; else None."""
        if self.bid is None or self.ask is None:
            return None
        with isolated_historical_decimal_context():
            return self.ask - self.bid

    @property
    def is_two_sided(self) -> bool:
        """Return True iff both bid and ask quotes are present."""
        return self.bid is not None and self.ask is not None

    @property
    def has_executable_sizes(self) -> bool:
        """Return True iff two-sided quotes and non-zero depth quantities are both present."""
        return (
            self.bid is not None
            and self.ask is not None
            and self.bid_size is not None
            and self.ask_size is not None
            and self.bid_size > Decimal("0")
            and self.ask_size > Decimal("0")
        )

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Enforce `available_at_utc <= clock_utc` causal visibility."""
        clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        return self.available_at_utc <= clock

    def to_market_quote(self) -> MarketQuote:
        """Convert clean two-sided or LTP historical quote into core `MarketQuote`."""
        return MarketQuote(
            instrument_id=self.canonical_instrument_id,
            bid=self.bid,
            ask=self.ask,
            last_price=self.last_price,
            bid_size=self.bid_size,
            ask_size=self.ask_size,
            quote_timestamp=self.quote_timestamp_utc,
            source=self.provenance.source,
            currency=self.currency,
            quality_status=self.quality_status,
        )


class HistoricalOptionChainSnapshot(BaseModel):
    """Immutable point-in-time collection of historical option quotes for one underlying."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str
    underlying: HistoricalUnderlyingObservation
    quotes: tuple[HistoricalOptionQuote, ...]
    observation_timestamp_utc: datetime
    available_at_utc: datetime
    source: str

    @field_validator("snapshot_id", "source", mode="before")
    @classmethod
    def _validate_ids(cls, value: object, info: Any) -> str:
        return validate_bounded_text(value, str(info.field_name), max_length=MAX_IDENTIFIER_LENGTH)

    @field_validator("quotes", mode="before")
    @classmethod
    def _validate_quotes_seq(cls, value: object) -> tuple[object, ...]:
        return validate_sequence_input(
            value, "quotes", max_items=MAX_CHAIN_QUOTES_PER_SNAPSHOT, min_items=1
        )

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _validate_ts(cls, value: object, info: Any) -> datetime:
        return validate_bounded_utc_timestamp(value, str(info.field_name))

    @model_validator(mode="after")
    def _validate_snapshot_invariants(self) -> HistoricalOptionChainSnapshot:
        if self.available_at_utc < self.observation_timestamp_utc:
            raise HistoricalCausalityError(
                "Snapshot available_at_utc cannot precede observation_timestamp_utc."
            )
        if self.underlying.available_at_utc > self.available_at_utc:
            raise HistoricalCausalityError(
                "underlying.available_at_utc cannot follow snapshot available_at_utc."
            )

        seen_keys: set[tuple[str, datetime]] = set()
        for idx, quote in enumerate(self.quotes):
            if quote.available_at_utc > self.available_at_utc:
                raise HistoricalCausalityError(
                    f"quotes[{idx}].available_at_utc exceeds snapshot available_at_utc."
                )
            if quote.currency != self.underlying.currency:
                raise HistoricalValidationError(
                    f"quotes[{idx}].currency '{quote.currency}' mismatches underlying currency "
                    f"'{self.underlying.currency}'."
                )
            dup_key = (quote.canonical_instrument_id, quote.quote_timestamp_utc)
            if dup_key in seen_keys:
                raise HistoricalValidationError(
                    f"Duplicate option quote for ({dup_key[0]}, {dup_key[1].isoformat()})."
                )
            seen_keys.add(dup_key)

        sorted_quotes = tuple(
            sorted(
                self.quotes,
                key=lambda q: (q.canonical_instrument_id, q.quote_timestamp_utc),
            )
        )
        object.__setattr__(self, "quotes", sorted_quotes)
        return self

    def is_visible_at(self, clock_utc: datetime) -> bool:
        """Return True iff the snapshot is causally visible at `clock_utc`."""
        clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        return self.available_at_utc <= clock

    def visible_quotes_at(self, clock_utc: datetime) -> tuple[HistoricalOptionQuote, ...]:
        """Return causally visible quotes at `clock_utc` (empty tuple if snapshot is future)."""
        clock = validate_bounded_utc_timestamp(clock_utc, "clock_utc")
        if self.available_at_utc > clock:
            return ()
        return tuple(q for q in self.quotes if q.is_visible_at(clock))
