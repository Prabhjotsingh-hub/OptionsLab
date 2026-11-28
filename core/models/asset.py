"""Underlying asset domain model."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

from core.enums import AssetCategory
from core.validators import (
    normalize_trading_symbol,
    validate_currency_code,
    validate_non_blank_text,
)


class UnderlyingAsset(BaseModel):
    """Represents a financial underlying asset on which option contracts are written.

    Separates internal unique identifier (`asset_id`), normalized trading ticker (`symbol`),
    and human-readable presentation name (`display_name`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    asset_id: str
    symbol: str
    display_name: str
    category: AssetCategory
    currency: str
    exchange: str | None = None

    @field_validator("asset_id", mode="before")
    @classmethod
    def _validate_asset_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "asset_id")

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: object) -> str:
        return normalize_trading_symbol(value, "symbol")

    @field_validator("display_name", mode="before")
    @classmethod
    def _validate_display_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "display_name")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("exchange", mode="before")
    @classmethod
    def _validate_exchange(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "exchange").upper()
