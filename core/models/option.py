"""Option contract domain model."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from core.enums import ExerciseStyle, OptionType, SettlementType
from core.validators import (
    validate_currency_code,
    validate_non_blank_text,
    validate_positive_decimal,
    validate_strict_date,
    validate_string_metadata,
)


def _empty_immutable_metadata() -> Mapping[str, str]:
    """Return an empty immutable metadata mapping."""
    return MappingProxyType({})


class OptionContract(BaseModel):
    """Represents a standardized or OTC option contract specification.

    Notes on conventions:
    - `strike_price` is quoted in `currency` per single unit of the underlying asset.
    - `multiplier` defines the number of underlying units Deliverable/Notional per 1 contract.
      No universal default (such as 100) is silently assumed because index, FX, commodity,
      and international equity options vary by exchange specification.
    - `exercise_style` is required explicitly so contracts are never silently classified
      as European.
    - `expiration_date` is strictly a calendar `date` (never an arbitrary timestamp).
    - `metadata` is stored as a deeply immutable `MappingProxyType` view.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_id: str
    underlying_asset_id: str
    option_type: OptionType
    strike_price: Decimal
    expiration_date: date
    exercise_style: ExerciseStyle
    multiplier: Decimal
    currency: str
    settlement_type: SettlementType | None = None
    metadata: Mapping[str, str] = Field(default_factory=_empty_immutable_metadata)

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("underlying_asset_id", mode="before")
    @classmethod
    def _validate_underlying_asset_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "underlying_asset_id")

    @field_validator("strike_price", mode="before")
    @classmethod
    def _validate_strike_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "strike_price")

    @field_validator("expiration_date", mode="before")
    @classmethod
    def _validate_expiration_date(cls, value: object) -> date:
        return validate_strict_date(value, "expiration_date")

    @field_validator("multiplier", mode="before")
    @classmethod
    def _validate_multiplier(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "multiplier")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata_before(cls, value: object) -> Mapping[str, str]:
        return validate_string_metadata(value, "metadata")

    @field_validator("metadata", mode="after")
    @classmethod
    def _freeze_metadata_after(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(value))

    @field_serializer("metadata")
    def _serialize_metadata(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)
