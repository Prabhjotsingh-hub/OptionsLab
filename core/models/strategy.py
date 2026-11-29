"""Multi-leg option strategy and strategy leg domain models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.enums import PositionDirection
from core.exceptions import CurrencyMismatchError, DomainValidationError, StrategyConsistencyError
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.validators import (
    calculation_decimal_context,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_string_metadata,
    validate_utc_timestamp,
)


def _empty_immutable_metadata() -> Mapping[str, str]:
    """Return an empty immutable metadata mapping."""
    return MappingProxyType({})


class StrategyLeg(BaseModel):
    """Represents a single component leg within an options strategy.

    Unit and cash-flow conventions:
    - `quantity` is the strictly positive number of contracts for this leg (`> 0`).
    - `entry_premium` is the unsigned option price per single underlying unit.
    - `premium_per_contract` is the unsigned gross premium for 1 contract (`>= 0`).
    - `total_entry_premium` is the unsigned gross premium for this leg (`>= 0`).
    - `signed_premium_cash_flow` is `-total_entry_premium` for `LONG` (debit outflow)
      and `+total_entry_premium` for `SHORT` (credit inflow).
    - `transaction_cost` is the total execution cost for this leg in `contract.currency` (`>= 0`),
      always treated as a cash outflow.
    - `net_initial_cash_flow` is `signed_premium_cash_flow - transaction_cost`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: OptionContract
    direction: PositionDirection
    quantity: Decimal
    entry_premium: Decimal
    transaction_cost: Decimal = Field(default=Decimal("0.00"))

    @field_validator("quantity", mode="before")
    @classmethod
    def _validate_quantity(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "quantity")

    @field_validator("entry_premium", mode="before")
    @classmethod
    def _validate_entry_premium(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "entry_premium")

    @field_validator("transaction_cost", mode="before")
    @classmethod
    def _validate_transaction_cost(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "transaction_cost")

    @property
    def direction_sign(self) -> int:
        """Return `+1` for LONG leg exposure and `-1` for SHORT leg exposure."""
        return 1 if self.direction == PositionDirection.LONG else -1

    @property
    def premium_per_contract(self) -> Decimal:
        """Return unsigned gross entry premium for 1 contract (`entry_premium * multiplier`)."""
        with calculation_decimal_context():
            return self.entry_premium * self.contract.multiplier

    @property
    def total_entry_premium(self) -> Decimal:
        """Return unsigned total gross premium (`entry_premium * multiplier * quantity`)."""
        with calculation_decimal_context():
            return self.entry_premium * self.contract.multiplier * self.quantity

    @property
    def signed_premium_cash_flow(self) -> Decimal:
        """Return signed initial premium cash flow (negative for LONG, positive for SHORT)."""
        gross = self.total_entry_premium
        if gross == Decimal("0"):
            return gross
        return gross.copy_negate() if self.direction == PositionDirection.LONG else gross

    @property
    def net_initial_cash_flow(self) -> Decimal:
        """Return net initial cash flow for this leg after subtracting transaction costs."""
        with calculation_decimal_context():
            return self.signed_premium_cash_flow - self.transaction_cost

    @classmethod
    def from_position(cls, position: OptionPosition) -> StrategyLeg:
        """Construct a StrategyLeg from an existing validated OptionPosition."""
        if not isinstance(position, OptionPosition):
            raise DomainValidationError("position must be an OptionPosition instance.")
        return cls(
            contract=position.contract,
            direction=position.direction,
            quantity=position.quantity,
            entry_premium=position.entry_premium,
            transaction_cost=position.transaction_cost,
        )


class Strategy(BaseModel):
    """Represents a validated multi-leg (or single-leg) options strategy.

    Invariants enforced at construction:
    - Must contain at least one `StrategyLeg` (empty strategies are rejected explicitly).
    - All legs must reference the same `underlying_asset_id`.
    - All legs must be denominated in the same `currency`.
    - Each `StrategyLeg` uses its own `contract.multiplier`; heterogeneous multipliers
      across legs on the same underlying and currency are permitted and indicated via
      `has_uniform_multiplier`. (Complex corporate-action deliverable baskets and
      multi-asset contracts are outside the single-underlying `Strategy` model.)
    - Legs are stored as an immutable `tuple[StrategyLeg, ...]` and `metadata` is stored
      as an immutable `MappingProxyType`.

    Note: Combined strategy expiry payoff and Greek aggregation are intentionally deferred
    to subsequent phases per Phase 1 boundaries.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str
    name: str
    description: str = ""
    legs: tuple[StrategyLeg, ...]
    created_at: datetime
    metadata: Mapping[str, str] = Field(default_factory=_empty_immutable_metadata)

    @field_validator("strategy_id", mode="before")
    @classmethod
    def _validate_strategy_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "strategy_id")

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: object) -> str:
        return validate_non_blank_text(value, "name")

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: object) -> str:
        if not isinstance(value, str):
            raise DomainValidationError("description must be a string.")
        return value.strip()

    @field_validator("legs", mode="before")
    @classmethod
    def _validate_legs_non_empty(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("legs must be a sequence of StrategyLeg items.")
        items = tuple(value)
        if len(items) == 0:
            raise StrategyConsistencyError("Strategy must contain at least one StrategyLeg.")
        return items

    @field_validator("created_at", mode="before")
    @classmethod
    def _validate_created_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "created_at")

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

    @model_validator(mode="after")
    def _validate_cross_leg_consistency(self) -> Strategy:
        first_contract = self.legs[0].contract
        base_underlying = first_contract.underlying_asset_id
        base_currency = first_contract.currency

        for idx, leg in enumerate(self.legs[1:], start=2):
            contract = leg.contract
            if contract.underlying_asset_id != base_underlying:
                raise StrategyConsistencyError(
                    f"Strategy leg {idx} references underlying '{contract.underlying_asset_id}', "
                    f"which is incompatible with strategy underlying '{base_underlying}'."
                )
            if contract.currency != base_currency:
                raise CurrencyMismatchError(
                    f"Strategy leg {idx} uses currency '{contract.currency}', "
                    f"which is incompatible with strategy currency '{base_currency}'."
                )
        return self

    @property
    def underlying_asset_id(self) -> str:
        """Return the common underlying_asset_id shared across all strategy legs."""
        return self.legs[0].contract.underlying_asset_id

    @property
    def currency(self) -> str:
        """Return the common ISO 4217 currency code shared across all strategy legs."""
        return self.legs[0].contract.currency

    @property
    def has_uniform_multiplier(self) -> bool:
        """Return True if all strategy legs share an identical contract multiplier."""
        first_multiplier = self.legs[0].contract.multiplier
        return all(leg.contract.multiplier == first_multiplier for leg in self.legs[1:])

    @property
    def has_uniform_expiration(self) -> bool:
        """Return True if all strategy legs share an identical contract expiration_date."""
        first_expiration = self.legs[0].contract.expiration_date
        return all(leg.contract.expiration_date == first_expiration for leg in self.legs[1:])

    @property
    def unique_strikes(self) -> tuple[Decimal, ...]:
        """Return the strictly ascending tuple of unique strike prices across all legs."""
        return tuple(sorted({leg.contract.strike_price for leg in self.legs}))

    @property
    def total_transaction_cost(self) -> Decimal:
        """Return the sum of transaction costs across all strategy legs (always >= 0)."""
        with calculation_decimal_context():
            return sum((leg.transaction_cost for leg in self.legs), start=Decimal("0.00"))

    @property
    def net_premium_cash_flow(self) -> Decimal:
        """Return aggregate signed entry premium cash flow across all legs (before fees)."""
        with calculation_decimal_context():
            return sum((leg.signed_premium_cash_flow for leg in self.legs), start=Decimal("0.00"))

    @property
    def net_initial_cash_flow(self) -> Decimal:
        """Return aggregate net initial cash flow across all legs (after transaction costs)."""
        with calculation_decimal_context():
            return sum((leg.net_initial_cash_flow for leg in self.legs), start=Decimal("0.00"))
