"""Black-Scholes-Merton (BSM) Theoretical Option Pricing Engine (Phase 4).

Implements pure-Decimal numerical evaluation for non-dividend-paying European call and
put options without binary floating-point intermediate conversions or external numerical
dependencies:
- Standard normal CDF `standard_normal_cdf(x)` evaluated via positive-term Taylor
  series for |x / sqrt(2)| < 6 and modified Lentz continued fraction for |x / sqrt(2)| >= 6.
- Analytical probability terms `d1` and `d2` (`calculate_d1_d2`).
- Theoretical call, put, and contract pricing (`calculate_bsm_price`,
  `calculate_bsm_call_price`, `calculate_bsm_put_price`, `calculate_bsm_contract_price`)
  reusing Phase 2 intrinsic payoff and contract validation helpers.
- Put-call parity validation (`validate_put_call_parity`).
"""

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
from functools import lru_cache

from core.enums import OptionType
from core.exceptions import DomainValidationError, PricingCalculationError
from core.models.option import OptionContract
from core.models.pricing import (
    BsmD1D2,
    BsmPricingResult,
    PutCallParityResult,
)
from core.payoff import calculate_intrinsic_value_per_unit, validate_european_contract
from core.validators import (
    CALCULATION_DECIMAL_PRECISION,
    coerce_strict_decimal,
    validate_non_negative_decimal,
    validate_positive_decimal,
)

__all__ = [
    "calculate_bsm_call_price",
    "calculate_bsm_contract_price",
    "calculate_bsm_price",
    "calculate_bsm_put_price",
    "calculate_d1_d2",
    "calculate_discount_factor",
    "standard_normal_cdf",
    "validate_put_call_parity",
]

_WORKING_DECIMAL_PRECISION: int = 50
_DECIMAL_EMIN: int = -999_999
_DECIMAL_EMAX: int = 999_999
_DETERMINISTIC_TRAPS: dict[type[DecimalException], bool] = {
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
_SERIES_TAIL_THRESHOLD = Decimal("6")
_LENTZ_CONVERGENCE_TOL = Decimal("1e-48")
# For standard Decimal (Emin=-999,999, working prec=50 => Etiny=-1,000,048), Mills ratio
# shows 0.5 * erfc(u) < 0.5e-1,000,048 once u^2 > 1,000,048 * ln(10) - ln(sqrt(pi) * u),
# i.e. u > 1517.461 (|x| > 2146.014). The 28-digit public floor Etiny=-1,000,026 is
# already reached by |x| ~= 2145.991. Guarding |x| > 2200 prior to squaring prevents
# overflow on extreme arguments while preserving every representable tail probability.
_MAX_TAIL_ABS_X = Decimal("2200")
_DEFAULT_PARITY_TOLERANCE = Decimal("1e-12")
_ZERO = Decimal("0.00")
_ONE = Decimal("1")
_TWO = Decimal("2")
_HALF = Decimal("0.5")


def _build_pinned_context(prec: int) -> Context:
    """Create a fresh isolated Decimal context ignoring all caller flags and traps."""
    return Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=_DECIMAL_EMIN,
        Emax=_DECIMAL_EMAX,
        traps=_DETERMINISTIC_TRAPS,
    )


@contextmanager
def _working_decimal_context() -> Iterator[None]:
    """Execute internal BSM math in an isolated 50-digit ROUND_HALF_EVEN Decimal context."""
    with localcontext(_build_pinned_context(_WORKING_DECIMAL_PRECISION)):
        yield


@contextmanager
def _public_decimal_context() -> Iterator[None]:
    """Execute public 28-digit ROUND_HALF_EVEN rounding with pinned Decimal bounds."""
    with localcontext(_build_pinned_context(CALCULATION_DECIMAL_PRECISION)):
        yield


def _round_public_decimal(value: Decimal) -> Decimal:
    """Round an internal working Decimal once to CALCULATION_DECIMAL_PRECISION (28 digits)."""
    try:
        with _public_decimal_context():
            rounded = +value
            if rounded == Decimal("0"):
                return _ZERO
            return rounded
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError(
            "Public Decimal rounding overflows supported numerical range."
        ) from exc


@lru_cache(maxsize=1)
def _normal_constants_55() -> tuple[Decimal, Decimal]:
    """Compute cached 55-digit constants (sqrt(2), sqrt(pi)) in an isolated context."""
    with localcontext(_build_pinned_context(65)):

        def _atan_reciprocal(denom: int) -> Decimal:
            inv = Decimal(1) / Decimal(denom)
            inv2 = inv * inv
            term = inv
            total = term
            idx = 1
            while True:
                term = -term * inv2
                step = term / Decimal(2 * idx + 1)
                if step == 0:
                    break
                total += step
                idx += 1
            return total

        pi_val = Decimal(4) * (Decimal(4) * _atan_reciprocal(5) - _atan_reciprocal(239))
        sqrt2_raw = Decimal(2).sqrt()
        sqrt_pi_raw = pi_val.sqrt()

    with localcontext(_build_pinned_context(55)):
        return +sqrt2_raw, +sqrt_pi_raw


def _norm_cdf_working(x: Decimal) -> Decimal:
    """Evaluate N(x) inside an active 50-digit working Decimal context."""
    if x == Decimal("0"):
        return _HALF

    if x.copy_abs() > _MAX_TAIL_ABS_X:
        return _ONE if x > Decimal("0") else Decimal("0")

    sqrt2, sqrt_pi = _normal_constants_55()
    u = (x / sqrt2).copy_abs()

    if u < _SERIES_TAIL_THRESHOLD:
        # Positive-term Taylor series for erf(u): zero alternating cancellation.
        u2 = u * u
        two_u2 = _TWO * u2
        term = u
        total = term
        k = 1
        while True:
            term = (term * two_u2) / Decimal(2 * k + 1)
            next_total = total + term
            if next_total == total:
                break
            total = next_total
            k += 1
        erf_u = (_TWO / sqrt_pi) * (-u2).exp() * total
        return (_ONE + erf_u) / _TWO if x > Decimal("0") else (_ONE - erf_u) / _TWO

    # Modified Lentz continued fraction for erfc(u), u >= 6: prevents tail cancellation.
    u2 = u * u
    exp_neg_u2 = (-u2).exp()
    if exp_neg_u2 == Decimal("0"):
        return _ONE if x > Decimal("0") else Decimal("0")

    f = u
    c = f
    d = Decimal("0")
    k = 1
    while True:
        a_k = Decimal(k) / _TWO
        d = _ONE / (u + a_k * d)
        c = u + a_k / c
        delta = c * d
        f = f * delta
        if (delta - _ONE).copy_abs() <= _LENTZ_CONVERGENCE_TOL:
            break
        k += 1

    half_erfc = exp_neg_u2 / (_TWO * sqrt_pi * f)
    return _ONE - half_erfc if x > Decimal("0") else half_erfc


def standard_normal_cdf(x: Decimal | int | str) -> Decimal:
    """Calculate the standard normal cumulative distribution function N(x).

    Evaluates `0.5 * erfc(-x / sqrt(2))` purely in `Decimal` arithmetic at 50 internal
    significant digits before rounding once to `CALCULATION_DECIMAL_PRECISION` (`28`).
    """
    x_dec = coerce_strict_decimal(x, "x")
    with _working_decimal_context():
        result = _norm_cdf_working(x_dec)
    return _round_public_decimal(result)


def _discount_factor_working(rate: Decimal, time_to_exp: Decimal) -> Decimal:
    """Evaluate exp(-r * T) inside an active 50-digit working context."""
    if time_to_exp == Decimal("0") or rate == Decimal("0"):
        return _ONE
    try:
        exponent = -(rate * time_to_exp)
        df = exponent.exp()
    except (Overflow, InvalidOperation) as exc:
        if rate > Decimal("0"):
            raise PricingCalculationError(
                "Discount factor exp(-r * T) underflows to zero for extreme rate/time parameters."
            ) from exc
        raise PricingCalculationError(
            "Discount factor exp(-r * T) overflows supported numerical range."
        ) from exc
    if df <= Decimal("0"):
        raise PricingCalculationError(
            "Discount factor exp(-r * T) underflows to zero for extreme rate/time parameters."
        )
    return df


def calculate_discount_factor(
    risk_free_rate: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
) -> Decimal:
    """Calculate continuous present-value discount factor exp(-r * T)."""
    rate = coerce_strict_decimal(risk_free_rate, "risk_free_rate")
    time_exp = validate_non_negative_decimal(time_to_expiration, "time_to_expiration")
    with _working_decimal_context():
        df = _discount_factor_working(rate, time_exp)
    return _round_public_decimal(df)


def _d1_d2_working(
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    vol: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute working-precision `(d1, d2)` requiring T > 0 and sigma > 0."""
    try:
        vol_sqrt_t = vol * time_exp.sqrt()
        if vol_sqrt_t == Decimal("0"):
            raise PricingCalculationError(
                "Total volatility scale sigma * sqrt(T) underflows to zero."
            )
        log_moneyness = (spot / strike).ln()
        variance_half = (vol * vol) / _TWO
        d1 = (log_moneyness + (rate + variance_half) * time_exp) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise PricingCalculationError(
            "Black-Scholes-Merton d1/d2 calculation encountered numerical overflow or domain error."
        ) from exc
    return d1, d2


def calculate_d1_d2(
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> BsmD1D2:
    """Compute BSM d1, d2 and standard normal CDF probabilities N(±d1), N(±d2).

    Requires strictly positive `spot_price`, `strike_price`, `time_to_expiration`,
    and `volatility`. Degenerate limits `T == 0` and `volatility == 0` are rejected
    explicitly rather than dividing by zero; use `calculate_bsm_price` for boundary
    expiration or deterministic zero-volatility pricing.
    """
    spot = validate_positive_decimal(spot_price, "spot_price")
    strike = validate_positive_decimal(strike_price, "strike_price")
    time_exp = validate_positive_decimal(time_to_expiration, "time_to_expiration")
    rate = coerce_strict_decimal(risk_free_rate, "risk_free_rate")
    vol = validate_positive_decimal(volatility, "volatility")

    with _working_decimal_context():
        d1_w, d2_w = _d1_d2_working(spot, strike, time_exp, rate, vol)
        n_d1_w = _norm_cdf_working(d1_w)
        n_d2_w = _norm_cdf_working(d2_w)
        n_neg_d1_w = _norm_cdf_working(-d1_w)
        n_neg_d2_w = _norm_cdf_working(-d2_w)

    return BsmD1D2(
        d1=_round_public_decimal(d1_w),
        d2=_round_public_decimal(d2_w),
        n_d1=_round_public_decimal(n_d1_w),
        n_d2=_round_public_decimal(n_d2_w),
        n_neg_d1=_round_public_decimal(n_neg_d1_w),
        n_neg_d2=_round_public_decimal(n_neg_d2_w),
    )


def calculate_bsm_price(
    option_type: OptionType,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> BsmPricingResult:
    """Calculate theoretical Black-Scholes-Merton price and intrinsic/time decomposition.

    Supports non-dividend-paying European calls and puts, including:
    - Exact expiration limit `T == 0`: price equals Phase 2 `intrinsic_value`, time value is `0`.
    - Deterministic zero-volatility limit `volatility == 0` (`T > 0`):
      Call = `max(S - K * exp(-rT), 0)`, Put = `max(K * exp(-rT) - S, 0)`.
    - Negative, zero, or positive continuously compounded `risk_free_rate`.
    """
    if not isinstance(option_type, OptionType):
        raise DomainValidationError("option_type must be an OptionType enum member.")

    spot = validate_positive_decimal(spot_price, "spot_price")
    strike = validate_positive_decimal(strike_price, "strike_price")
    time_exp = validate_non_negative_decimal(time_to_expiration, "time_to_expiration")
    rate = coerce_strict_decimal(risk_free_rate, "risk_free_rate")
    vol = validate_non_negative_decimal(volatility, "volatility")

    try:
        with _public_decimal_context():
            intrinsic = calculate_intrinsic_value_per_unit(
                option_type=option_type,
                strike_price=strike,
                expiry_price=spot,
            )
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise PricingCalculationError(
            "Intrinsic value calculation overflows supported numerical range."
        ) from exc

    if time_exp == Decimal("0"):
        return BsmPricingResult(
            option_type=option_type,
            spot_price=spot,
            strike_price=strike,
            time_to_expiration=time_exp,
            risk_free_rate=rate,
            volatility=vol,
            theoretical_price=intrinsic,
            intrinsic_value=intrinsic,
            time_value=_ZERO,
            discount_factor=_ONE,
            discounted_strike=_round_public_decimal(strike),
            d1=None,
            d2=None,
        )

    with _working_decimal_context():
        df_w = _discount_factor_working(rate, time_exp)
        try:
            disc_strike_w = strike * df_w
        except (Overflow, InvalidOperation) as exc:
            raise PricingCalculationError(
                "Discounted strike K * exp(-r * T) overflows supported numerical range."
            ) from exc

        try:
            if vol == Decimal("0"):
                d1_pub: Decimal | None = None
                d2_pub: Decimal | None = None
                raw_price_w = (
                    spot - disc_strike_w if option_type == OptionType.CALL else disc_strike_w - spot
                )
                price_w = Decimal("0") if raw_price_w <= Decimal("0") else raw_price_w
            else:
                d1_w, d2_w = _d1_d2_working(spot, strike, time_exp, rate, vol)
                if option_type == OptionType.CALL:
                    price_w = spot * _norm_cdf_working(d1_w) - disc_strike_w * _norm_cdf_working(
                        d2_w
                    )
                else:
                    price_w = disc_strike_w * _norm_cdf_working(-d2_w) - spot * _norm_cdf_working(
                        -d1_w
                    )
                price_w = max(price_w, Decimal("0"))
                d1_pub = _round_public_decimal(d1_w)
                d2_pub = _round_public_decimal(d2_w)

            time_val_w = price_w - intrinsic
        except (Overflow, InvalidOperation, DivisionByZero) as exc:
            raise PricingCalculationError(
                "Black-Scholes-Merton option valuation overflows supported numerical range."
            ) from exc

    return BsmPricingResult(
        option_type=option_type,
        spot_price=spot,
        strike_price=strike,
        time_to_expiration=time_exp,
        risk_free_rate=rate,
        volatility=vol,
        theoretical_price=_round_public_decimal(price_w),
        intrinsic_value=intrinsic,
        time_value=_round_public_decimal(time_val_w),
        discount_factor=_round_public_decimal(df_w),
        discounted_strike=_round_public_decimal(disc_strike_w),
        d1=d1_pub,
        d2=d2_pub,
    )


def calculate_bsm_call_price(
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate the theoretical BSM price of a European call option."""
    return calculate_bsm_price(
        option_type=OptionType.CALL,
        spot_price=spot_price,
        strike_price=strike_price,
        time_to_expiration=time_to_expiration,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
    ).theoretical_price


def calculate_bsm_put_price(
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> Decimal:
    """Calculate the theoretical BSM price of a European put option."""
    return calculate_bsm_price(
        option_type=OptionType.PUT,
        spot_price=spot_price,
        strike_price=strike_price,
        time_to_expiration=time_to_expiration,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
    ).theoretical_price


def calculate_bsm_contract_price(
    contract: OptionContract,
    spot_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    volatility: Decimal | int | str,
) -> BsmPricingResult:
    """Price a validated European OptionContract per underlying unit using BSM."""
    validate_european_contract(contract)
    return calculate_bsm_price(
        option_type=contract.option_type,
        spot_price=spot_price,
        strike_price=contract.strike_price,
        time_to_expiration=time_to_expiration,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
    )


def validate_put_call_parity(
    call_price: Decimal | int | str,
    put_price: Decimal | int | str,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    tolerance: Decimal | int | str = _DEFAULT_PARITY_TOLERANCE,
) -> PutCallParityResult:
    """Verify European put-call parity: C - P = S - K * exp(-rT)."""
    call_dec = validate_non_negative_decimal(call_price, "call_price")
    put_dec = validate_non_negative_decimal(put_price, "put_price")
    spot_dec = validate_positive_decimal(spot_price, "spot_price")
    strike_dec = validate_positive_decimal(strike_price, "strike_price")
    time_dec = validate_non_negative_decimal(time_to_expiration, "time_to_expiration")
    rate_dec = coerce_strict_decimal(risk_free_rate, "risk_free_rate")
    tol_dec = validate_non_negative_decimal(tolerance, "tolerance")

    with _working_decimal_context():
        df_w = _discount_factor_working(rate_dec, time_dec)
        try:
            disc_strike_w = strike_dec * df_w
            call_minus_put_w = call_dec - put_dec
            forward_parity_w = spot_dec - disc_strike_w
            residual_w = call_minus_put_w - forward_parity_w
        except (Overflow, InvalidOperation, DivisionByZero) as exc:
            raise PricingCalculationError(
                "Put-call parity calculation encountered numerical overflow."
            ) from exc

    abs_res_pub = _round_public_decimal(residual_w.copy_abs())
    return PutCallParityResult(
        call_price=call_dec,
        put_price=put_dec,
        spot_price=spot_dec,
        strike_price=strike_dec,
        time_to_expiration=time_dec,
        risk_free_rate=rate_dec,
        discount_factor=_round_public_decimal(df_w),
        discounted_strike=_round_public_decimal(disc_strike_w),
        call_minus_put=_round_public_decimal(call_minus_put_w),
        forward_intrinsic_parity=_round_public_decimal(forward_parity_w),
        residual=_round_public_decimal(residual_w),
        absolute_residual=abs_res_pub,
        tolerance=tol_dec,
        is_satisfied=abs_res_pub <= tol_dec,
    )
