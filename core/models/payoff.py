"""Domain models for individual option expiry payoff and P&L analysis."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.enums import (
    BoundStatus,
    BreakEvenStatus,
    Moneyness,
    OptionType,
    PositionDirection,
)
from core.exceptions import DomainValidationError
from core.validators import (
    calculation_decimal_context,
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_optional_non_negative_decimal,
)


class PayoffPoint(BaseModel):
    """Represents the expiry payoff and net P&L of an option position at a single spot price.

    Field semantics:
    - `expiry_price`: Underlying asset price at expiration ($S_T \\ge 0$).
    - `intrinsic_value_per_unit`: Per-unit option intrinsic value at expiration ($\\ge 0$).
    - `gross_payoff`: Unsigned total intrinsic payoff across all contracts
      (`intrinsic_value_per_unit * quantity * multiplier >= 0`). Represents the option
      holder's gross payoff or the option writer's gross obligation magnitude.
    - `expiry_payoff`: Signed terminal payoff for the position (`+gross_payoff` for `LONG`,
      `-gross_payoff` for `SHORT`).
    - `net_pnl`: Signed net profit or loss including entry premium and transaction costs
      (`expiry_payoff + net_initial_cash_flow`).
    - `moneyness`: Expiration moneyness (`ITM`, `ATM`, or `OTM`) at `expiry_price`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    expiry_price: Decimal
    intrinsic_value_per_unit: Decimal
    gross_payoff: Decimal
    expiry_payoff: Decimal
    net_pnl: Decimal
    moneyness: Moneyness

    @field_validator("expiry_price", mode="before")
    @classmethod
    def _validate_expiry_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "expiry_price")

    @field_validator("intrinsic_value_per_unit", mode="before")
    @classmethod
    def _validate_intrinsic_value(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "intrinsic_value_per_unit")

    @field_validator("gross_payoff", mode="before")
    @classmethod
    def _validate_gross_payoff(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "gross_payoff")

    @field_validator("expiry_payoff", mode="before")
    @classmethod
    def _validate_expiry_payoff(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "expiry_payoff")

    @field_validator("net_pnl", mode="before")
    @classmethod
    def _validate_net_pnl(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "net_pnl")

    @model_validator(mode="after")
    def _validate_point_invariants(self) -> PayoffPoint:
        if self.expiry_payoff.copy_abs() != self.gross_payoff:
            raise DomainValidationError(
                f"PayoffPoint abs(expiry_payoff) ({self.expiry_payoff.copy_abs()}) must equal "
                f"gross_payoff ({self.gross_payoff})."
            )
        if self.intrinsic_value_per_unit == Decimal("0"):
            if self.gross_payoff != Decimal("0"):
                raise DomainValidationError(
                    "PayoffPoint with zero intrinsic_value_per_unit must have gross_payoff == 0."
                )
            if self.moneyness == Moneyness.ITM:
                raise DomainValidationError(
                    "PayoffPoint with zero intrinsic_value_per_unit cannot have moneyness 'ITM'."
                )
        else:
            if self.gross_payoff <= Decimal("0"):
                raise DomainValidationError(
                    "PayoffPoint with positive intrinsic_value_per_unit must have gross_payoff > 0."
                )
            if self.moneyness != Moneyness.ITM:
                raise DomainValidationError(
                    "PayoffPoint with positive intrinsic_value_per_unit must have moneyness 'ITM'."
                )
        if self.expiry_price == Decimal("0") and self.moneyness == Moneyness.ATM:
            raise DomainValidationError(
                "PayoffPoint at expiry_price == 0 cannot be 'ATM' because strike_price > 0."
            )
        return self


class BreakEvenResult(BaseModel):
    """Represents the break-even underlying price set for an option position at expiration.

    State invariants:
    - `UNIQUE`: `break_even_price` is a single finite non-negative `Decimal` ($S_T^* \\ge 0$)
      where net P&L equals zero; `lower_bound`, `upper_bound`, and `reason` must be `None`,
      and `upper_unbounded` must be `False`.
    - `RANGE`: Zero net P&L holds across a continuous interval of underlying prices (occurring
      when `net_initial_cash_flow == 0`); `break_even_price` must be `None`, `lower_bound`
      must be non-null ($\\ge 0$), and either `upper_unbounded` is `True` with
      `upper_bound=None` ($[K, \\infty)$ for puts) or `upper_unbounded` is `False` with
      `upper_bound >= lower_bound` ($[0, K]$ for calls).
    - `UNREACHABLE`: No non-negative underlying price ($S_T \\ge 0$) achieves zero net P&L;
      `break_even_price`, `lower_bound`, and `upper_bound` must be `None`,
      `upper_unbounded` must be `False`, and `reason` must explain why.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: BreakEvenStatus
    break_even_price: Decimal | None = None
    lower_bound: Decimal | None = None
    upper_bound: Decimal | None = None
    upper_unbounded: bool = False
    reason: str | None = None

    @field_validator("break_even_price", mode="before")
    @classmethod
    def _validate_break_even_price(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "break_even_price")

    @field_validator("lower_bound", mode="before")
    @classmethod
    def _validate_lower_bound(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "lower_bound")

    @field_validator("upper_bound", mode="before")
    @classmethod
    def _validate_upper_bound(cls, value: object) -> Decimal | None:
        return validate_optional_non_negative_decimal(value, "upper_bound")

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: object) -> str | None:
        if value is None:
            return None
        return validate_non_blank_text(value, "reason")

    @model_validator(mode="after")
    def _validate_break_even_invariants(self) -> BreakEvenResult:
        if self.status == BreakEvenStatus.UNIQUE:
            if self.break_even_price is None:
                raise DomainValidationError(
                    "BreakEvenResult with status 'UNIQUE' must provide a break_even_price."
                )
            if self.lower_bound is not None or self.upper_bound is not None or self.upper_unbounded:
                raise DomainValidationError(
                    "BreakEvenResult with status 'UNIQUE' must not specify range bounds."
                )
            if self.reason is not None:
                raise DomainValidationError(
                    "BreakEvenResult with status 'UNIQUE' must not include a reason."
                )
        elif self.status == BreakEvenStatus.RANGE:
            if self.break_even_price is not None:
                raise DomainValidationError(
                    "BreakEvenResult with status 'RANGE' must have break_even_price=None."
                )
            if self.lower_bound is None:
                raise DomainValidationError(
                    "BreakEvenResult with status 'RANGE' must specify a lower_bound."
                )
            if self.upper_unbounded:
                if self.upper_bound is not None:
                    raise DomainValidationError(
                        "BreakEvenResult with upper_unbounded=True must have upper_bound=None."
                    )
            else:
                if self.upper_bound is None:
                    raise DomainValidationError(
                        "BreakEvenResult with upper_unbounded=False must specify an upper_bound."
                    )
                if self.upper_bound < self.lower_bound:
                    raise DomainValidationError(
                        f"BreakEvenResult upper_bound ({self.upper_bound}) cannot be less than "
                        f"lower_bound ({self.lower_bound})."
                    )
        else:
            # Exhaustive branch for BreakEvenStatus.UNREACHABLE
            if self.break_even_price is not None:
                raise DomainValidationError(
                    "BreakEvenResult with status 'UNREACHABLE' must not carry a break_even_price."
                )
            if self.lower_bound is not None or self.upper_bound is not None or self.upper_unbounded:
                raise DomainValidationError(
                    "BreakEvenResult with status 'UNREACHABLE' must not specify range bounds."
                )
            if self.reason is None:
                raise DomainValidationError(
                    "BreakEvenResult with status 'UNREACHABLE' must provide an explanatory reason."
                )
        return self


class PayoffBound(BaseModel):
    """Represents a maximum profit or maximum loss extremum over $S_T \\in [0, \\infty)$.

    State invariants:
    - `FINITE`: `net_pnl` is the single authoritative signed net P&L extremum on the
      P&L curve ($\\sup_{S_T \\ge 0} \\text{net\\_pnl}(S_T)$ for `max_profit`, which is negative
      when a position loses money at all expiry prices; and
      $\\inf_{S_T \\ge 0} \\text{net\\_pnl}(S_T)$ for `max_loss`, which is positive when a
      position profits at all expiry prices).
    - `UNLIMITED`: `net_pnl` must be `None` so an unbounded extremum is never represented
      by a misleading finite number.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: BoundStatus
    net_pnl: Decimal | None = None

    @field_validator("net_pnl", mode="before")
    @classmethod
    def _validate_net_pnl(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return coerce_strict_decimal(value, "net_pnl")

    @model_validator(mode="after")
    def _validate_bound_invariants(self) -> PayoffBound:
        if self.status == BoundStatus.FINITE:
            if self.net_pnl is None:
                raise DomainValidationError(
                    "PayoffBound with status 'FINITE' must specify net_pnl."
                )
        else:
            # Exhaustive branch for BoundStatus.UNLIMITED
            if self.net_pnl is not None:
                raise DomainValidationError(
                    "PayoffBound with status 'UNLIMITED' must have net_pnl=None."
                )
        return self

    @property
    def is_unlimited(self) -> bool:
        """Return True if this profit or loss bound is unlimited."""
        return self.status == BoundStatus.UNLIMITED


class PositionPayoffReport(BaseModel):
    """Complete expiry payoff, break-even, and risk bound report for an OptionPosition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position_id: str
    contract_id: str
    option_type: OptionType
    direction: PositionDirection
    currency: str
    net_initial_cash_flow: Decimal
    break_even: BreakEvenResult
    max_profit: PayoffBound
    max_loss: PayoffBound
    series: tuple[PayoffPoint, ...] = Field(default=())

    @field_validator("position_id", mode="before")
    @classmethod
    def _validate_position_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "position_id")

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("net_initial_cash_flow", mode="before")
    @classmethod
    def _validate_net_initial_cash_flow(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "net_initial_cash_flow")

    @field_validator("series", mode="before")
    @classmethod
    def _validate_series(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise DomainValidationError("series must be a sequence of PayoffPoint items.")
        return tuple(value)

    @model_validator(mode="after")
    def _validate_report_invariants(self) -> PositionPayoffReport:
        if self.option_type == OptionType.CALL:
            if self.direction == PositionDirection.LONG and (
                not self.max_profit.is_unlimited or self.max_loss.is_unlimited
            ):
                raise DomainValidationError(
                    "Long CALL report must have UNLIMITED max_profit and FINITE max_loss."
                )
            if self.direction == PositionDirection.SHORT and (
                self.max_profit.is_unlimited or not self.max_loss.is_unlimited
            ):
                raise DomainValidationError(
                    "Short CALL report must have FINITE max_profit and UNLIMITED max_loss."
                )
        else:
            # OptionType.PUT has bounded underlying spot S_T >= 0 on the downside
            if self.max_profit.is_unlimited or self.max_loss.is_unlimited:
                raise DomainValidationError(
                    "PUT report on non-negative underlying prices must have FINITE "
                    "max_profit and FINITE max_loss."
                )

        if (
            self.max_profit.net_pnl is not None
            and self.max_loss.net_pnl is not None
            and self.max_loss.net_pnl > self.max_profit.net_pnl
        ):
            raise DomainValidationError(
                f"PositionPayoffReport max_loss.net_pnl ({self.max_loss.net_pnl}) cannot "
                f"exceed max_profit.net_pnl ({self.max_profit.net_pnl})."
            )

        with calculation_decimal_context():
            for idx, pt in enumerate(self.series):
                if self.direction == PositionDirection.LONG and pt.expiry_payoff < Decimal("0"):
                    raise DomainValidationError(
                        f"Series point {idx} has negative expiry_payoff on a LONG position."
                    )
                if self.direction == PositionDirection.SHORT and pt.expiry_payoff > Decimal("0"):
                    raise DomainValidationError(
                        f"Series point {idx} has positive expiry_payoff on a SHORT position."
                    )
                if pt.net_pnl != pt.expiry_payoff + self.net_initial_cash_flow:
                    raise DomainValidationError(
                        f"Series point {idx} net_pnl ({pt.net_pnl}) does not equal "
                        f"expiry_payoff + net_initial_cash_flow."
                    )
        return self

    @property
    def has_unlimited_profit(self) -> bool:
        """Return True if the position has unlimited upside profit potential."""
        return self.max_profit.is_unlimited

    @property
    def has_unlimited_loss(self) -> bool:
        """Return True if the position has unlimited downside/upside loss exposure."""
        return self.max_loss.is_unlimited
