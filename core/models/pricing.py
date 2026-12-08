"""Domain models for Black-Scholes-Merton theoretical option pricing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import (
    ROUND_HALF_EVEN,
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    FloatOperation,
    Inexact,
    InvalidOperation,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import OptionType
from core.exceptions import DomainValidationError
from core.validators import (
    CALCULATION_DECIMAL_PRECISION,
    coerce_strict_decimal,
    validate_non_negative_decimal,
    validate_positive_decimal,
)

_WORKING_DECIMAL_PRECISION: int = 50
_DECIMAL_EMIN: int = -999_999
_DECIMAL_EMAX: int = 999_999
_PUBLIC_ETINY: int = _DECIMAL_EMIN - (CALCULATION_DECIMAL_PRECISION - 1)
_WORKING_ETINY: int = _DECIMAL_EMIN - (_WORKING_DECIMAL_PRECISION - 1)
# Overflow stays untrapped during invariant checks so extreme field differences become Infinity
# and trigger DomainValidationError against finite ULP bounds instead of leaking Decimal Overflow.
_INVARIANT_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: False,
    DivisionByZero: True,
    Overflow: False,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}


@contextmanager
def _invariant_validation_context(*values: Decimal) -> Iterator[None]:
    """Isolated high-precision ROUND_HALF_EVEN context with pinned Decimal bounds and traps."""
    prec = max(100, *(len(val.as_tuple().digits) for val in values)) + CALCULATION_DECIMAL_PRECISION
    ctx = Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=_DECIMAL_EMIN,
        Emax=_DECIMAL_EMAX,
        traps=_INVARIANT_TRAPS,
    )
    with localcontext(ctx):
        yield


def _half_ulp(value: Decimal, precision: int, etiny: int) -> Decimal:
    """Return exact half-ULP quantization error bound for `ROUND_HALF_EVEN` at `precision`."""
    if value == Decimal("0"):
        return Decimal((0, (5,), etiny - 1))
    ulp_exp = max(value.adjusted() - (precision - 1), etiny)
    return Decimal((0, (5,), ulp_exp - 1))


def _rounding_consistency_bound(*values: Decimal) -> Decimal:
    """Upper bound on rounding gap from independent 50->28 digit `ROUND_HALF_EVEN` outputs."""
    bound = Decimal("0")
    for val in values:
        bound += _half_ulp(val, CALCULATION_DECIMAL_PRECISION, _PUBLIC_ETINY) + _half_ulp(
            val, _WORKING_DECIMAL_PRECISION, _WORKING_ETINY
        )
    return bound


def _validate_optional_decimal(value: object, field_name: str) -> Decimal | None:
    """Validate an optional finite Decimal field when provided."""
    if value is None:
        return None
    return coerce_strict_decimal(value, field_name)


def _validate_unit_probability(value: object, field_name: str) -> Decimal:
    """Validate a cumulative probability value in [0, 1]."""
    dec = validate_non_negative_decimal(value, field_name)
    if dec > Decimal("1"):
        raise DomainValidationError(f"{field_name} must lie in [0, 1]; received {dec}.")
    return dec


class BsmInputs(BaseModel):
    """Validated inputs for non-dividend-paying European Black-Scholes-Merton pricing.

    Units and domain conventions:
    - `option_type`: `OptionType.CALL` or `OptionType.PUT`.
    - `spot_price` ($S$): Strictly positive underlying spot price (`> 0`).
    - `strike_price` ($K$): Strictly positive exercise price (`> 0`).
    - `time_to_expiration` ($T$): Non-negative annualized time to expiration in years (`>= 0`).
    - `risk_free_rate` ($r$): Finite continuously compounded annual risk-free rate (may be
      negative, zero, or positive).
    - `volatility` ($\\sigma$): Non-negative annualized volatility in decimal form (`>= 0`,
      e.g., `Decimal("0.20")` represents 20% annualized volatility).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    option_type: OptionType
    spot_price: Decimal
    strike_price: Decimal
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    volatility: Decimal

    @field_validator("spot_price", mode="before")
    @classmethod
    def _validate_spot_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "spot_price")

    @field_validator("strike_price", mode="before")
    @classmethod
    def _validate_strike_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "strike_price")

    @field_validator("time_to_expiration", mode="before")
    @classmethod
    def _validate_time_to_expiration(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "time_to_expiration")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_risk_free_rate(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "risk_free_rate")

    @field_validator("volatility", mode="before")
    @classmethod
    def _validate_volatility(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "volatility")


class BsmD1D2(BaseModel):
    """Standardized Black-Scholes-Merton probability-space terms for T > 0 and sigma > 0.

    Fields:
    - `d1`: `[ln(S/K) + (r + sigma^2 / 2) * T] / (sigma * sqrt(T))`
    - `d2`: `d1 - sigma * sqrt(T)`
    - `n_d1`, `n_d2`, `n_neg_d1`, `n_neg_d2`: Standard normal CDF values in `[0, 1]`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    d1: Decimal
    d2: Decimal
    n_d1: Decimal
    n_d2: Decimal
    n_neg_d1: Decimal
    n_neg_d2: Decimal

    @field_validator("d1", mode="before")
    @classmethod
    def _validate_d1(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "d1")

    @field_validator("d2", mode="before")
    @classmethod
    def _validate_d2(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "d2")

    @field_validator("n_d1", mode="before")
    @classmethod
    def _validate_n_d1(cls, value: object) -> Decimal:
        return _validate_unit_probability(value, "n_d1")

    @field_validator("n_d2", mode="before")
    @classmethod
    def _validate_n_d2(cls, value: object) -> Decimal:
        return _validate_unit_probability(value, "n_d2")

    @field_validator("n_neg_d1", mode="before")
    @classmethod
    def _validate_n_neg_d1(cls, value: object) -> Decimal:
        return _validate_unit_probability(value, "n_neg_d1")

    @field_validator("n_neg_d2", mode="before")
    @classmethod
    def _validate_n_neg_d2(cls, value: object) -> Decimal:
        return _validate_unit_probability(value, "n_neg_d2")

    @model_validator(mode="after")
    def _validate_d1_d2_ordering(self) -> BsmD1D2:
        if self.d2 > self.d1:
            raise DomainValidationError(f"BsmD1D2 requires d2 ({self.d2}) <= d1 ({self.d1}).")
        return self


class BsmPricingResult(BaseModel):
    """Complete Black-Scholes-Merton theoretical price breakdown for a European option.

    Degenerate boundary conventions:
    - When `time_to_expiration == 0`: `theoretical_price == intrinsic_value`,
      `time_value == 0`, `discount_factor == 1`, `discounted_strike == strike_price`,
      and `d1 = d2 = None`.
    - When `volatility == 0` (and `time_to_expiration > 0`): deterministic discounted
      forward payoff (`max(S - K*exp(-rT), 0)` for CALL, `max(K*exp(-rT) - S, 0)` for PUT),
      and `d1 = d2 = None`.
    - When `time_to_expiration > 0` and `volatility > 0`: `d1` and `d2` are finite
      `Decimal` values with `d2 <= d1`.
    - Note that for European options, `time_value = theoretical_price - intrinsic_value`
      is a signed quantity that can legitimately be negative for deep in-the-money puts
      when `r > 0` (or deep in-the-money calls when `r < 0`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    option_type: OptionType
    spot_price: Decimal
    strike_price: Decimal
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    volatility: Decimal
    theoretical_price: Decimal
    intrinsic_value: Decimal
    time_value: Decimal
    discount_factor: Decimal
    discounted_strike: Decimal
    d1: Decimal | None = None
    d2: Decimal | None = None

    @field_validator("spot_price", mode="before")
    @classmethod
    def _validate_spot_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "spot_price")

    @field_validator("strike_price", mode="before")
    @classmethod
    def _validate_strike_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "strike_price")

    @field_validator("time_to_expiration", mode="before")
    @classmethod
    def _validate_time_to_expiration(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "time_to_expiration")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_risk_free_rate(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "risk_free_rate")

    @field_validator("volatility", mode="before")
    @classmethod
    def _validate_volatility(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "volatility")

    @field_validator("theoretical_price", mode="before")
    @classmethod
    def _validate_theoretical_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "theoretical_price")

    @field_validator("intrinsic_value", mode="before")
    @classmethod
    def _validate_intrinsic_value(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "intrinsic_value")

    @field_validator("time_value", mode="before")
    @classmethod
    def _validate_time_value(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "time_value")

    @field_validator("discount_factor", mode="before")
    @classmethod
    def _validate_discount_factor(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "discount_factor")

    @field_validator("discounted_strike", mode="before")
    @classmethod
    def _validate_discounted_strike(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "discounted_strike")

    @field_validator("d1", mode="before")
    @classmethod
    def _validate_d1(cls, value: object) -> Decimal | None:
        return _validate_optional_decimal(value, "d1")

    @field_validator("d2", mode="before")
    @classmethod
    def _validate_d2(cls, value: object) -> Decimal | None:
        return _validate_optional_decimal(value, "d2")

    @model_validator(mode="after")
    def _validate_pricing_invariants(self) -> BsmPricingResult:
        if self.time_to_expiration == Decimal("0"):
            if self.d1 is not None or self.d2 is not None:
                raise DomainValidationError(
                    "BsmPricingResult at time_to_expiration == 0 must have d1=None and d2=None."
                )
            if self.discount_factor != Decimal("1"):
                raise DomainValidationError(
                    "BsmPricingResult at time_to_expiration == 0 must have discount_factor == 1."
                )
            if self.discounted_strike != self.strike_price:
                raise DomainValidationError(
                    "BsmPricingResult at time_to_expiration == 0 must have "
                    "discounted_strike == strike_price."
                )
            if self.theoretical_price != self.intrinsic_value or self.time_value != Decimal("0"):
                raise DomainValidationError(
                    "BsmPricingResult at time_to_expiration == 0 must have "
                    "theoretical_price == intrinsic_value and time_value == 0."
                )
        elif self.volatility == Decimal("0"):
            if self.d1 is not None or self.d2 is not None:
                raise DomainValidationError(
                    "BsmPricingResult at volatility == 0 must have d1=None and d2=None."
                )
            with _invariant_validation_context(
                self.spot_price,
                self.strike_price,
                self.discount_factor,
                self.discounted_strike,
                self.theoretical_price,
            ):
                discounted_strike_gap = (
                    (self.strike_price * self.discount_factor) - self.discounted_strike
                ).copy_abs()
                discounted_strike_bound = (
                    self.strike_price * _rounding_consistency_bound(self.discount_factor)
                    + self.discount_factor * _rounding_consistency_bound(self.strike_price)
                    + _rounding_consistency_bound(self.discounted_strike)
                )
                is_disc_strike_consistent = (
                    discounted_strike_gap.is_finite()
                    and discounted_strike_gap <= discounted_strike_bound
                )

                raw_forward_payoff = (
                    self.spot_price - self.discounted_strike
                    if self.option_type == OptionType.CALL
                    else self.discounted_strike - self.spot_price
                )
                expected_zero_vol_price = max(raw_forward_payoff, Decimal("0"))
                zero_vol_price_gap = (expected_zero_vol_price - self.theoretical_price).copy_abs()
                zero_vol_price_bound = _rounding_consistency_bound(
                    self.spot_price,
                    self.discounted_strike,
                    self.theoretical_price,
                )
                is_zero_vol_price_consistent = (
                    zero_vol_price_gap.is_finite() and zero_vol_price_gap <= zero_vol_price_bound
                )
            if not is_disc_strike_consistent:
                raise DomainValidationError(
                    "BsmPricingResult at volatility == 0 has discounted_strike inconsistent "
                    "with strike_price * discount_factor (discrepancy "
                    f"{discounted_strike_gap} exceeds rounding bound {discounted_strike_bound})."
                )
            if not is_zero_vol_price_consistent:
                raise DomainValidationError(
                    "BsmPricingResult at volatility == 0 has theoretical_price inconsistent "
                    "with deterministic discounted-forward payoff (discrepancy "
                    f"{zero_vol_price_gap} exceeds rounding bound {zero_vol_price_bound})."
                )
        else:
            if self.d1 is None or self.d2 is None:
                raise DomainValidationError(
                    "BsmPricingResult with T > 0 and volatility > 0 must specify d1 and d2."
                )
            if self.d2 > self.d1:
                raise DomainValidationError(
                    f"BsmPricingResult requires d2 ({self.d2}) <= d1 ({self.d1})."
                )
        with _invariant_validation_context(
            self.theoretical_price, self.intrinsic_value, self.time_value
        ):
            time_value_gap = (
                (self.theoretical_price - self.intrinsic_value) - self.time_value
            ).copy_abs()
            time_value_bound = _rounding_consistency_bound(
                self.theoretical_price,
                self.intrinsic_value,
                self.time_value,
            )
            is_time_value_consistent = time_value_gap <= time_value_bound
        if not is_time_value_consistent:
            raise DomainValidationError(
                "BsmPricingResult time_value is inconsistent with theoretical_price - "
                f"intrinsic_value (discrepancy {time_value_gap} exceeds rounding bound "
                f"{time_value_bound})."
            )
        return self


class PutCallParityResult(BaseModel):
    """Put-call parity diagnostic for European options: C - P = S - K * exp(-rT)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_price: Decimal
    put_price: Decimal
    spot_price: Decimal
    strike_price: Decimal
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    discount_factor: Decimal
    discounted_strike: Decimal
    call_minus_put: Decimal
    forward_intrinsic_parity: Decimal
    residual: Decimal
    absolute_residual: Decimal
    tolerance: Decimal
    is_satisfied: bool

    @field_validator("call_price", mode="before")
    @classmethod
    def _validate_call_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "call_price")

    @field_validator("put_price", mode="before")
    @classmethod
    def _validate_put_price(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "put_price")

    @field_validator("spot_price", mode="before")
    @classmethod
    def _validate_spot_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "spot_price")

    @field_validator("strike_price", mode="before")
    @classmethod
    def _validate_strike_price(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "strike_price")

    @field_validator("time_to_expiration", mode="before")
    @classmethod
    def _validate_time_to_expiration(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "time_to_expiration")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_risk_free_rate(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "risk_free_rate")

    @field_validator("discount_factor", mode="before")
    @classmethod
    def _validate_discount_factor(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "discount_factor")

    @field_validator("discounted_strike", mode="before")
    @classmethod
    def _validate_discounted_strike(cls, value: object) -> Decimal:
        return validate_positive_decimal(value, "discounted_strike")

    @field_validator("call_minus_put", mode="before")
    @classmethod
    def _validate_call_minus_put(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "call_minus_put")

    @field_validator("forward_intrinsic_parity", mode="before")
    @classmethod
    def _validate_forward_intrinsic_parity(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "forward_intrinsic_parity")

    @field_validator("residual", mode="before")
    @classmethod
    def _validate_residual(cls, value: object) -> Decimal:
        return coerce_strict_decimal(value, "residual")

    @field_validator("absolute_residual", mode="before")
    @classmethod
    def _validate_absolute_residual(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "absolute_residual")

    @field_validator("tolerance", mode="before")
    @classmethod
    def _validate_tolerance(cls, value: object) -> Decimal:
        return validate_non_negative_decimal(value, "tolerance")

    @field_validator("is_satisfied", mode="before")
    @classmethod
    def _validate_is_satisfied(cls, value: object) -> bool:
        if not isinstance(value, bool):
            raise DomainValidationError("is_satisfied must be a boolean.")
        return value

    @model_validator(mode="after")
    def _validate_parity_invariants(self) -> PutCallParityResult:
        with _invariant_validation_context(
            self.call_minus_put, self.forward_intrinsic_parity, self.residual
        ):
            residual_gap = (
                (self.call_minus_put - self.forward_intrinsic_parity) - self.residual
            ).copy_abs()
            residual_bound = _rounding_consistency_bound(
                self.call_minus_put,
                self.forward_intrinsic_parity,
                self.residual,
            )
            is_residual_consistent = residual_gap <= residual_bound
        if not is_residual_consistent:
            raise DomainValidationError(
                "PutCallParityResult residual is inconsistent with "
                "call_minus_put - forward_intrinsic_parity (discrepancy "
                f"{residual_gap} exceeds rounding bound {residual_bound})."
            )
        if self.absolute_residual != self.residual.copy_abs():
            raise DomainValidationError(
                f"PutCallParityResult absolute_residual ({self.absolute_residual}) must equal "
                f"abs(residual) ({self.residual.copy_abs()})."
            )
        expected_satisfied = self.absolute_residual <= self.tolerance
        if self.is_satisfied != expected_satisfied:
            raise DomainValidationError(
                f"PutCallParityResult is_satisfied ({self.is_satisfied}) conflicts with "
                f"absolute_residual <= tolerance ({expected_satisfied})."
            )
        return self
