"""Domain models for analytical Black-Scholes-Merton option Greeks (Phase 5.1)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_CEILING,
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
    getcontext,
    localcontext,
)

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from core.enums import OptionType, PositionDirection
from core.exceptions import DomainValidationError, PricingCalculationError
from core.validators import (
    CALCULATION_DECIMAL_PRECISION,
    coerce_strict_decimal,
    validate_currency_code,
    validate_non_blank_text,
    validate_non_negative_decimal,
    validate_positive_decimal,
)

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_WORKING_PRECISION: int = 100
_MIN_SAFE_ADD_PRECISION: int = 170
_MAX_SAFE_ADD_PRECISION: int = 10_000
MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS: int = 1_000
_MAX_GREEKS_INVARIANT_PRECISION: int = MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS + 50
_PUBLIC_DECIMAL_EMIN: int = -999_999
_PUBLIC_DECIMAL_EMAX: int = 999_999
_PUBLIC_ETINY: int = _PUBLIC_DECIMAL_EMIN - (_PUBLIC_PRECISION - 1)
_CALENDAR_DAYS_PER_YEAR = Decimal("365")
_PERCENT_DIVISOR = Decimal("100")
_ZERO = Decimal("0.00")

_PUBLIC_PROPERTY_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: False,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}

# Overflow stays untrapped during invariant checks so extreme field products/differences
# become non-finite and fail finite-bound assertions with DomainValidationError instead of
# leaking raw decimal.Overflow.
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


def _validate_bounded_significand(value: Decimal, field_name: str) -> Decimal:
    """Enforce the explicit maximum Decimal significand length before invariant arithmetic."""
    digit_count = len(value.as_tuple().digits)
    if digit_count > MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS:
        raise DomainValidationError(
            f"{field_name} significand length ({digit_count} digits) exceeds maximum supported "
            f"precision ({MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS} digits)."
        )
    return value


def _validate_strict_greek_decimal(value: object, field_name: str) -> Decimal:
    return _validate_bounded_significand(coerce_strict_decimal(value, field_name), field_name)


def _validate_positive_greek_decimal(value: object, field_name: str) -> Decimal:
    return _validate_bounded_significand(validate_positive_decimal(value, field_name), field_name)


def _validate_non_negative_greek_decimal(value: object, field_name: str) -> Decimal:
    return _validate_bounded_significand(
        validate_non_negative_decimal(value, field_name), field_name
    )


def _invariant_precision(*values: Decimal) -> int:
    """Compute bounded internal invariant precision from validated Decimal significand lengths."""
    max_digits = max((len(val.as_tuple().digits) for val in values), default=0)
    if max_digits > MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS:
        raise DomainValidationError(
            f"Greeks invariant input significand length ({max_digits} digits) exceeds maximum "
            f"supported precision ({MAX_GREEKS_DECIMAL_SIGNIFICAND_DIGITS} digits)."
        )
    return max(120, max_digits) + 50


@contextmanager
def _invariant_validation_context(prec: int) -> Iterator[None]:
    """Isolated bounded wide-exponent ROUND_HALF_EVEN context for model invariant verification."""
    if prec < 1 or prec > _MAX_GREEKS_INVARIANT_PRECISION:
        raise DomainValidationError(
            f"Greeks invariant precision ({prec}) must lie within "
            f"[1, {_MAX_GREEKS_INVARIANT_PRECISION}]."
        )
    ctx = Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_INVARIANT_TRAPS,
    )
    with localcontext(ctx):
        yield


def _scale_public_property(value: Decimal, divisor: Decimal) -> Decimal:
    """Scale an analytical Greek into a public 28-digit convenience unit safely."""
    ctx = Context(
        prec=_PUBLIC_PRECISION,
        rounding=ROUND_HALF_EVEN,
        Emin=_PUBLIC_DECIMAL_EMIN,
        Emax=_PUBLIC_DECIMAL_EMAX,
        traps=_PUBLIC_PROPERTY_TRAPS,
    )
    try:
        with localcontext(ctx):
            scaled = value / divisor
            if scaled == Decimal("0"):
                return _ZERO
            return scaled
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError(
            "Scaled Greek convenience property overflows supported public numerical range."
        ) from exc


def _half_ulp(value: Decimal, precision: int, etiny: int | None) -> Decimal:
    """Return exact half-ULP quantization error bound for `ROUND_HALF_EVEN` at `precision`."""
    if value == Decimal("0"):
        return Decimal((0, (5,), etiny - 1)) if etiny is not None else Decimal("0")
    raw_exp = value.adjusted() - (precision - 1)
    ulp_exp = max(raw_exp, etiny) if etiny is not None else raw_exp
    return Decimal((0, (5,), max(ulp_exp - 1, MIN_EMIN)))


def _safe_upper_add(*terms: Decimal) -> Decimal:
    """Return a finite upper bound on the sum of non-negative terms in O(1).

    Evaluates arithmetic inside an isolated ``ROUND_CEILING`` wide-exponent
    context with active precision ``P = min(max(getcontext().prec, 170), 10_000)``
    and untrapped ``Overflow`` (returning ``Decimal('Infinity')`` explicitly on
    overflow). Bounding ``P`` at ``_MAX_SAFE_ADD_PRECISION = 10_000`` prevents
    caller-configured extreme precisions from forcing multi-megabyte digit
    alignment while keeping both the context precision and the shortcut threshold
    equal to ``P``, preserving the upper-bound proof.

    Threshold derivation for two positive terms ``L`` and ``S`` with adjusted
    exponents ``e_L >= e_S``:
    - Under ``ROUND_CEILING``, unary ``+L >= L`` and ``(+L).adjusted() >= e_L``,
      so ``(+L).next_plus() - (+L) >= 10^(e_L - P + 1)`` (including subnormals,
      since ``E_tiny > e_L - P + 1`` when ``e_L < E_min``).
    - Because ``S < 10^(e_S + 1)``, whenever ``e_L - e_S >= P`` we have
      ``e_S + 1 <= e_L - P + 1``, hence ``S < 10^(e_L - P + 1) <=
      (+L).next_plus() - (+L)``, proving ``(+L).next_plus() > L + S`` in O(1)
      without aligning huge exponent gaps.
    - Whenever ``|e_L - e_S| < P``, exponent alignment spans fewer than ``P``
      digits and ``ROUND_CEILING`` addition ``total + term`` directly returns an
      upper bound ``>= L + S``.
    """
    op_prec = min(max(getcontext().prec, _MIN_SAFE_ADD_PRECISION), _MAX_SAFE_ADD_PRECISION)
    ctx = Context(
        prec=op_prec,
        rounding=ROUND_CEILING,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=_INVARIANT_TRAPS,
    )
    with localcontext(ctx):
        total = Decimal("0")
        for term in terms:
            if not term.is_finite():
                return Decimal("Infinity")
            if term < Decimal("0"):
                raise ValueError(f"_safe_upper_add requires non-negative terms; received {term}.")
            if term == Decimal("0"):
                continue
            if total == Decimal("0"):
                total = term
                continue
            diff = total.adjusted() - term.adjusted()
            if diff >= op_prec:
                total = (+total).next_plus()
            elif diff <= -op_prec:
                total = (+term).next_plus()
            else:
                total = total + term
            if not total.is_finite():
                return Decimal("Infinity")
        return total


def _input_working_bound(value: Decimal, working_prec: int) -> Decimal:
    """Quantization bound for unrounded inputs inside an extended-exponent working context."""
    return _half_ulp(value, working_prec, None)


def _output_rounding_bound(value: Decimal, working_prec: int = _WORKING_PRECISION) -> Decimal:
    """Combined bound for 28-digit public ROUND_HALF_EVEN outputs plus working precision."""
    return _safe_upper_add(
        _half_ulp(value, _PUBLIC_PRECISION, _PUBLIC_ETINY),
        _half_ulp(value, working_prec, None),
    )


class BsmGreeksResult(BaseModel):
    """Per-unit analytical Black-Scholes-Merton Greeks for European options.

    Units & domain conventions (strictly interior: `T > 0` and `volatility > 0`):
    - `spot_price`, `strike_price`: Positive underlying and exercise prices in `currency`.
    - `time_to_expiration`: Strictly positive annualized time to expiration in years (`> 0`).
    - `risk_free_rate`: Finite continuously compounded annual risk-free rate.
    - `volatility`: Strictly positive annualized decimal volatility (`> 0`, e.g., `0.20`).
    - `delta`: Option price sensitivity per `1.00` unit move in spot (`[0, 1]` for CALL,
      `[-1, 0]` for PUT).
    - `gamma`: Delta curvature per squared underlying-price unit (`>= 0`).
    - `theta`: Signed calendar-time sensitivity `-dV/dT` in `currency` per `1.00` year.
    - `vega`: Sensitivity `dV/d(sigma)` in `currency` per `1.00` volatility unit (`>= 0`).
    - `rho`: Interest-rate sensitivity `dV/dr` in `currency` per `1.00` rate unit
      (`>= 0` for CALL, `<= 0` for PUT).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    option_type: OptionType
    spot_price: Decimal
    strike_price: Decimal
    time_to_expiration: Decimal
    risk_free_rate: Decimal
    volatility: Decimal
    delta: Decimal
    gamma: Decimal
    theta: Decimal
    vega: Decimal
    rho: Decimal
    d1: Decimal
    d2: Decimal

    @field_validator("spot_price", mode="before")
    @classmethod
    def _validate_spot_price(cls, value: object) -> Decimal:
        return _validate_positive_greek_decimal(value, "spot_price")

    @field_validator("strike_price", mode="before")
    @classmethod
    def _validate_strike_price(cls, value: object) -> Decimal:
        return _validate_positive_greek_decimal(value, "strike_price")

    @field_validator("time_to_expiration", mode="before")
    @classmethod
    def _validate_time_to_expiration(cls, value: object) -> Decimal:
        return _validate_positive_greek_decimal(value, "time_to_expiration")

    @field_validator("risk_free_rate", mode="before")
    @classmethod
    def _validate_risk_free_rate(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "risk_free_rate")

    @field_validator("volatility", mode="before")
    @classmethod
    def _validate_volatility(cls, value: object) -> Decimal:
        return _validate_positive_greek_decimal(value, "volatility")

    @field_validator("delta", mode="before")
    @classmethod
    def _validate_delta(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "delta")

    @field_validator("gamma", mode="before")
    @classmethod
    def _validate_gamma(cls, value: object) -> Decimal:
        return _validate_non_negative_greek_decimal(value, "gamma")

    @field_validator("theta", mode="before")
    @classmethod
    def _validate_theta(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "theta")

    @field_validator("vega", mode="before")
    @classmethod
    def _validate_vega(cls, value: object) -> Decimal:
        return _validate_non_negative_greek_decimal(value, "vega")

    @field_validator("rho", mode="before")
    @classmethod
    def _validate_rho(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "rho")

    @field_validator("d1", mode="before")
    @classmethod
    def _validate_d1(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "d1")

    @field_validator("d2", mode="before")
    @classmethod
    def _validate_d2(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "d2")

    @model_validator(mode="after")
    def _validate_greeks_invariants(self) -> BsmGreeksResult:
        if self.option_type == OptionType.CALL:
            if not (Decimal("0") <= self.delta <= Decimal("1")):
                raise DomainValidationError(
                    f"BsmGreeksResult CALL delta must lie in [0, 1]; received {self.delta}."
                )
            if self.rho < Decimal("0"):
                raise DomainValidationError(
                    f"BsmGreeksResult CALL rho must be non-negative (>= 0); received {self.rho}."
                )
        else:
            if not (Decimal("-1") <= self.delta <= Decimal("0")):
                raise DomainValidationError(
                    f"BsmGreeksResult PUT delta must lie in [-1, 0]; received {self.delta}."
                )
            if self.rho > Decimal("0"):
                raise DomainValidationError(
                    f"BsmGreeksResult PUT rho must be non-positive (<= 0); received {self.rho}."
                )

        if self.d2 > self.d1:
            raise DomainValidationError(
                f"BsmGreeksResult requires d2 ({self.d2}) <= d1 ({self.d1})."
            )

        prec = _invariant_precision(
            self.spot_price,
            self.strike_price,
            self.time_to_expiration,
            self.volatility,
            self.gamma,
            self.vega,
            self.d1,
            self.d2,
        )
        with _invariant_validation_context(prec):
            vol_sqrt_t = self.volatility * self.time_to_expiration.sqrt()
            d1_d2_gap = ((self.d1 - self.d2) - vol_sqrt_t).copy_abs()
            d1_d2_bound = _safe_upper_add(
                _output_rounding_bound(self.d1),
                _output_rounding_bound(self.d2),
                _input_working_bound(vol_sqrt_t, prec),
            )
            is_d1_d2_consistent = (
                d1_d2_gap.is_finite() and d1_d2_bound.is_finite() and d1_d2_gap <= d1_d2_bound
            )

            spot_vol_t = (self.spot_price * self.volatility) * self.time_to_expiration
            scale_factor = spot_vol_t * self.spot_price
            gamma_implied_vega = self.gamma * scale_factor
            gamma_vega_gap = (gamma_implied_vega - self.vega).copy_abs()
            gamma_vega_bound = _safe_upper_add(
                scale_factor * _output_rounding_bound(self.gamma),
                _output_rounding_bound(self.vega),
                _input_working_bound(gamma_implied_vega, prec) * Decimal("10"),
            )
            is_gamma_vega_consistent = (
                gamma_vega_gap.is_finite()
                and gamma_vega_bound.is_finite()
                and gamma_vega_gap <= gamma_vega_bound
            )

        if not is_d1_d2_consistent:
            raise DomainValidationError(
                "BsmGreeksResult d1 - d2 conflicts with volatility * sqrt(time_to_expiration) "
                f"(discrepancy {d1_d2_gap} exceeds rounding bound {d1_d2_bound})."
            )
        if not is_gamma_vega_consistent:
            raise DomainValidationError(
                "BsmGreeksResult violates Gamma-Vega identity vega = S^2 * sigma * T * gamma "
                f"(discrepancy {gamma_vega_gap} exceeds rounding bound {gamma_vega_bound})."
            )
        return self

    @property
    def theta_per_calendar_day(self) -> Decimal:
        """Return theta scaled to 1 calendar day (`theta / 365`, ACT/365 convention)."""
        return _scale_public_property(self.theta, _CALENDAR_DAYS_PER_YEAR)

    @property
    def vega_per_one_pct(self) -> Decimal:
        """Return vega scaled per +1 percentage-point volatility move (`vega / 100`)."""
        return _scale_public_property(self.vega, _PERCENT_DIVISOR)

    @property
    def rho_per_one_pct(self) -> Decimal:
        """Return rho scaled per +1 percentage-point interest-rate move (`rho / 100`)."""
        return _scale_public_property(self.rho, _PERCENT_DIVISOR)


class PositionGreeksResult(BaseModel):
    """Position-level analytical BSM Greeks scaled linearly by signed underlying exposure.

    Exposure convention:
    - `signed_exposure_units = direction_sign * quantity * multiplier` where `direction_sign`
      is `+1` for `LONG` and `-1` for `SHORT`.
    - `multiplier` is applied once; `entry_premium` and `transaction_cost` are excluded.
    - `SHORT` positions naturally carry negative `gamma` and `vega` when unit Greeks are positive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    position_id: str
    contract_id: str
    option_type: OptionType
    direction: PositionDirection
    quantity: Decimal
    multiplier: Decimal
    currency: str
    signed_exposure_units: Decimal
    unit_greeks: BsmGreeksResult
    delta: Decimal
    gamma: Decimal
    theta: Decimal
    vega: Decimal
    rho: Decimal

    @field_validator("position_id", mode="before")
    @classmethod
    def _validate_position_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "position_id")

    @field_validator("contract_id", mode="before")
    @classmethod
    def _validate_contract_id(cls, value: object) -> str:
        return validate_non_blank_text(value, "contract_id")

    @field_validator("quantity", mode="before")
    @classmethod
    def _validate_quantity(cls, value: object) -> Decimal:
        return _validate_positive_greek_decimal(value, "quantity")

    @field_validator("multiplier", mode="before")
    @classmethod
    def _validate_multiplier(cls, value: object) -> Decimal:
        return _validate_positive_greek_decimal(value, "multiplier")

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: object) -> str:
        return validate_currency_code(value, "currency")

    @field_validator("signed_exposure_units", mode="before")
    @classmethod
    def _validate_signed_exposure_units(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "signed_exposure_units")

    @field_validator("delta", mode="before")
    @classmethod
    def _validate_delta(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "delta")

    @field_validator("gamma", mode="before")
    @classmethod
    def _validate_gamma(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "gamma")

    @field_validator("theta", mode="before")
    @classmethod
    def _validate_theta(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "theta")

    @field_validator("vega", mode="before")
    @classmethod
    def _validate_vega(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "vega")

    @field_validator("rho", mode="before")
    @classmethod
    def _validate_rho(cls, value: object) -> Decimal:
        return _validate_strict_greek_decimal(value, "rho")

    @model_validator(mode="after")
    def _validate_position_invariants(self) -> PositionGreeksResult:
        if self.option_type != self.unit_greeks.option_type:
            raise DomainValidationError(
                f"PositionGreeksResult option_type '{self.option_type}' does not match "
                f"unit_greeks.option_type '{self.unit_greeks.option_type}'."
            )

        if self.direction == PositionDirection.LONG and self.signed_exposure_units <= Decimal("0"):
            raise DomainValidationError(
                "PositionGreeksResult LONG signed_exposure_units must be strictly positive (> 0); "
                f"received {self.signed_exposure_units}."
            )
        if self.direction == PositionDirection.SHORT and self.signed_exposure_units >= Decimal("0"):
            raise DomainValidationError(
                "PositionGreeksResult SHORT signed_exposure_units must be strictly negative (< 0); "
                f"received {self.signed_exposure_units}."
            )

        dir_sign = Decimal("1") if self.direction == PositionDirection.LONG else Decimal("-1")
        prec = _invariant_precision(
            self.quantity,
            self.multiplier,
            self.signed_exposure_units,
            self.unit_greeks.delta,
            self.unit_greeks.gamma,
            self.unit_greeks.theta,
            self.unit_greeks.vega,
            self.unit_greeks.rho,
            self.delta,
            self.gamma,
            self.theta,
            self.vega,
            self.rho,
        )
        with _invariant_validation_context(prec):
            expected_exposure = dir_sign * self.quantity * self.multiplier
            exposure_gap = (expected_exposure - self.signed_exposure_units).copy_abs()
            exposure_bound = _safe_upper_add(
                _output_rounding_bound(self.signed_exposure_units),
                _input_working_bound(expected_exposure, prec),
            )
            is_exposure_consistent = (
                exposure_gap.is_finite()
                and exposure_bound.is_finite()
                and exposure_gap <= exposure_bound
            )

            abs_exposure = expected_exposure.copy_abs()
            failed_greek: tuple[str, Decimal, Decimal] | None = None
            for field_name, unit_val, pos_val in (
                ("delta", self.unit_greeks.delta, self.delta),
                ("gamma", self.unit_greeks.gamma, self.gamma),
                ("theta", self.unit_greeks.theta, self.theta),
                ("vega", self.unit_greeks.vega, self.vega),
                ("rho", self.unit_greeks.rho, self.rho),
            ):
                scaled_expected = expected_exposure * unit_val
                gap = (scaled_expected - pos_val).copy_abs()
                bound = _safe_upper_add(
                    abs_exposure * _output_rounding_bound(unit_val),
                    _output_rounding_bound(pos_val),
                    _input_working_bound(scaled_expected, prec),
                )
                if not (gap.is_finite() and bound.is_finite() and gap <= bound):
                    failed_greek = (field_name, gap, bound)
                    break

        if not is_exposure_consistent:
            raise DomainValidationError(
                "PositionGreeksResult signed_exposure_units is inconsistent with "
                "direction_sign * quantity * multiplier (discrepancy "
                f"{exposure_gap} exceeds rounding bound {exposure_bound})."
            )
        if failed_greek is not None:
            greek_name, greek_gap, greek_bound = failed_greek
            raise DomainValidationError(
                f"PositionGreeksResult {greek_name} is inconsistent with "
                "signed_exposure_units * unit_greeks "
                f"(discrepancy {greek_gap} exceeds rounding bound {greek_bound})."
            )
        return self

    @property
    def theta_per_calendar_day(self) -> Decimal:
        """Return position theta scaled to 1 calendar day (`theta / 365`, ACT/365 convention)."""
        return _scale_public_property(self.theta, _CALENDAR_DAYS_PER_YEAR)

    @property
    def vega_per_one_pct(self) -> Decimal:
        """Return position vega scaled per +1 percentage-point volatility move (`vega / 100`)."""
        return _scale_public_property(self.vega, _PERCENT_DIVISOR)

    @property
    def rho_per_one_pct(self) -> Decimal:
        """Return position rho scaled per +1 percentage-point interest-rate move (`rho / 100`)."""
        return _scale_public_property(self.rho, _PERCENT_DIVISOR)
