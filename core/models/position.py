"""Option position domain model."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import PositionDirection
from core.exceptions import CurrencyMismatchError
from core.models.option import OptionContract
from core.validators import (
    calculation_decimal_context,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)


class OptionPosition(BaseModel):
    """Represents a directional holding (LONG or SHORT) in a specific option contract.

    Unit and cash-flow conventions:
    - `quantity` is the strictly positive number of option contracts held (`> 0`).
      Short exposure is represented exclusively by `direction=PositionDirection.SHORT`,
      never by a negative quantity.
    - `entry_premium` is the gross option price per single underlying unit in `currency`
      (`>= 0`, before multiplying by `contract.multiplier` or `quantity`).
    - `premium_per_contract` is the unsigned gross premium for 1 contract (`>= 0`).
    - `total_entry_premium` is the unsigned gross premium across all contracts (`>= 0`).
    - `signed_premium_cash_flow` represents the initial premium cash flow at entry:
      negative (`-total_entry_premium`) for `LONG` (cash outflow / debit paid) and
      positive (`+total_entry_premium`) for `SHORT` (cash inflow / credit received).
    - `transaction_cost` is the total execution cost (commissions, exchange/clearing fees)
      for the position in `currency` (`>= 0`), always treated as a cash outflow.
    - `net_initial_cash_flow` is `signed_premium_cash_flow - transaction_cost`.
    - `currency` must match `contract.currency`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    position_id: str
    contract: OptionContract
    direction: PositionDirection
    quantity: Decimal
    entry_premium: Decimal
    transaction_cost: Decimal = Field(default=Decimal("0.00"))
    currency: str
    created_at: datetime

    @field_validator("position_id", mode="before")
    @classmethod
    def _validate_position_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "position_id")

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

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("created_at", mode="before")
    @classmethod
    def _validate_created_at(cls, value: object) -> datetime:
        return validate_utc_timestamp(value, "created_at")

    @model_validator(mode="after")
    def _validate_currency_consistency(self) -> OptionPosition:
        if self.currency != self.contract.currency:
            raise CurrencyMismatchError(
                f"Position currency '{self.currency}' does not match "
                f"contract currency '{self.contract.currency}'."
            )
        return self

    @property
    def direction_sign(self) -> int:
        """Return `+1` for LONG exposure and `-1` for SHORT exposure."""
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
        """Return net initial cash flow after subtracting transaction costs."""
        with calculation_decimal_context():
            return self.signed_premium_cash_flow - self.transaction_cost
