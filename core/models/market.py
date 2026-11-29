"""Market quote domain model."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import DataQualityStatus
from core.exceptions import QuoteConsistencyError
from core.validators import (
    calculation_decimal_context,
    validate_currency_code,
    validate_non_blank_text,
    validate_optional_non_negative_decimal,
    validate_utc_timestamp,
)


class MarketQuote(BaseModel):
    """Represents an observed market quote for an underlying asset or option contract.

    Invariants:
    - A market quote is distinct from a theoretical model valuation.
    - Missing prices (`bid`, `ask`, `last_price`) and sizes (`bid_size`, `ask_size`)
      are represented explicitly as `None` and are never fabricated as zero.
    - Present prices and sizes must be finite and non-negative (`>= 0`).
    - When both `bid` and `ask` are present, `bid` cannot exceed `ask` (`bid <= ask`).
    - `bid_size` cannot be present when `bid` is `None`, and `ask_size` cannot be
      present when `ask` is `None`.
    - When `quality_status` is `DataQualityStatus.VALID`, at least one price (`bid`,
      `ask`, or `last_price`) must be present.
    - `quote_timestamp` must be timezone-aware and is normalized to UTC.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_id: str
    bid: Decimal | None = None
    ask: Decimal | None = None
    last_price: Decimal | None = None
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None
    quote_timestamp: datetime
    source: str
    currency: str
    quality_status: DataQualityStatus = DataQualityStatus.VALID

    @field_validator("instrument_id", mode="before")
    @classmethod
    def _validate_instrument_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "instrument_id")

    @field_validator("bid", mode="before")
    @classmethod
    def _validate_bid(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "bid")

    @field_validator("ask", mode="before")
    @classmethod
    def _validate_ask(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "ask")

    @field_validator("last_price", mode="before")
    @classmethod
    def _validate_last_price(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "last_price")

    @field_validator("bid_size", mode="before")
    @classmethod
    def _validate_bid_size(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "bid_size")

    @field_validator("ask_size", mode="before")
    @classmethod
    def _validate_ask_size(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "ask_size")

    @field_validator("quote_timestamp", mode="before")
    @classmethod
    def _validate_quote_timestamp(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "quote_timestamp")

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: object) -> str:
        return validate_non_blank_text(value, "source")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @model_validator(mode="after")
    def _validate_quote_consistency(self) -> MarketQuote:
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise QuoteConsistencyError(
                f"MarketQuote bid ({self.bid}) cannot exceed ask ({self.ask})."
            )
        if self.bid is None and self.bid_size is not None:
            raise QuoteConsistencyError(
                "MarketQuote cannot specify bid_size when bid price is None."
            )
        if self.ask is None and self.ask_size is not None:
            raise QuoteConsistencyError(
                "MarketQuote cannot specify ask_size when ask price is None."
            )
        if (
            self.quality_status == DataQualityStatus.VALID
            and self.bid is None
            and self.ask is None
            and self.last_price is None
        ):
            raise QuoteConsistencyError(
                "MarketQuote with quality_status 'VALID' must include at least one price "
                "(bid, ask, or last_price)."
            )
        return self

    @property
    def mid_price(self) -> Decimal | None:
        """Compute exact arithmetic mid-price when both `bid` and `ask` are present."""
        if self.bid is None or self.ask is None:
            return None
        with calculation_decimal_context():
            return (self.bid + self.ask) / Decimal("2")

    @property
    def spread(self) -> Decimal | None:
        """Compute bid-ask spread (`ask - bid`) when both `bid` and `ask` are present."""
        if self.bid is None or self.ask is None:
            return None
        with calculation_decimal_context():
            return self.ask - self.bid
