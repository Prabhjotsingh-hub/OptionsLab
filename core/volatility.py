"""Pure-Decimal Volatility Analytics Engine (Phase 6: Historical, Implied, Smile, Skew & Surface).

Implements deterministic quantitative volatility analytics without binary floating-point
arithmetic, `Decimal.ln()`, `Decimal.exp()`, or external numerical dependencies:
- Historical volatility and rolling historical volatility using log returns, unbiased
  sample variance (`n - 1`), and two-pass centered summation.
- European non-dividend-paying BSM implied volatility solver using safeguarded
  Newton-Raphson with unconditional bisection fallback, strict `f(lo) < 0 < f(hi)`
  bracket invariant, 28-digit flat-plateau detection, exact lower-bound convention,
  and post-rounding BSM revalidation.
- Volatility smile construction (`build_volatility_smile`), exact-strike skew and
  butterfly analytics (`calculate_volatility_skew`), and chronological multi-expiry
  surface assembly (`build_volatility_surface`) without interpolation or extrapolation.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, time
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

from core.enums import DataQualityStatus, OptionType, QuotePriceSource
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    PricingCalculationError,
    QuoteConsistencyError,
)
from core.greeks import calculate_vega
from core.models.volatility import (
    HistoricalVolatilityResult,
    ImpliedVolatilityConfig,
    ImpliedVolatilityResult,
    OptionQuoteInput,
    PriceObservation,
    RollingHistoricalVolatilityPoint,
    RollingHistoricalVolatilityResult,
    VolatilitySkewResult,
    VolatilitySmile,
    VolatilitySmilePoint,
    VolatilitySurface,
)
from core.pricing import calculate_bsm_price, calculate_discount_factor
from core.validators import (
    CALCULATION_DECIMAL_PRECISION,
    coerce_strict_decimal,
    validate_non_negative_decimal,
    validate_positive_decimal,
    validate_utc_timestamp,
)

__all__ = [
    "build_volatility_smile",
    "build_volatility_surface",
    "calculate_historical_volatility",
    "calculate_historical_volatility_from_observations",
    "calculate_historical_volatility_from_prices",
    "calculate_implied_volatility",
    "calculate_log_returns",
    "calculate_rolling_historical_volatility",
    "calculate_volatility_skew",
]

_PUBLIC_PRECISION: int = CALCULATION_DECIMAL_PRECISION
_DECIMAL_EMIN: int = -999_999
_DECIMAL_EMAX: int = 999_999
_PUBLIC_ETINY: int = _DECIMAL_EMIN - (_PUBLIC_PRECISION - 1)
_HV_WORKING_PRECISION: int = 70
_IV_WORKING_PRECISION: int = 50
_DEFAULT_ANNUALIZATION_FACTOR = Decimal("252")
_ZERO = Decimal("0")
_ZERO_PUB = Decimal("0.00")
_ONE = Decimal("1")
_TWO = Decimal("2")
_THREE = Decimal("3")
_FOUR = Decimal("4")

_ENGINE_TRAPS: dict[type[DecimalException], bool] = {
    InvalidOperation: True,
    FloatOperation: True,
    DivisionByZero: True,
    Overflow: True,
    Underflow: False,
    Subnormal: False,
    Inexact: False,
    Rounded: False,
    Clamped: False,
}


def _ctx(prec: int, rounding: str = ROUND_HALF_EVEN) -> Context:
    """Create a fresh isolated Decimal context ignoring all caller flags and traps."""
    return Context(
        prec=prec,
        rounding=rounding,
        Emin=_DECIMAL_EMIN,
        Emax=_DECIMAL_EMAX,
        traps=_ENGINE_TRAPS,
    )


@contextmanager
def _isolated_ctx(prec: int) -> Iterator[Context]:
    """Run arithmetic inside an isolated local Decimal context without mutating caller state."""
    ctx = _ctx(prec)
    with localcontext(ctx):
        yield ctx


def _round_public_28(value: Decimal) -> Decimal:
    """Round an internal working Decimal once to 28-digit ROUND_HALF_EVEN public precision."""
    try:
        rounded = _ctx(_PUBLIC_PRECISION).plus(value)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError(
            "Calculated volatility value overflows supported public Decimal exponent range."
        ) from exc
    if not rounded.is_finite():
        raise PricingCalculationError("Calculated volatility value is not finite.")
    return _ZERO_PUB if rounded == _ZERO else rounded


def _ulp_28(value: Decimal) -> Decimal:
    """Return the exact 28-digit public ULP for a finite Decimal."""
    if value == _ZERO:
        return Decimal((0, (1,), _PUBLIC_ETINY))
    ulp_exp = max(value.adjusted() - (_PUBLIC_PRECISION - 1), _PUBLIC_ETINY)
    return Decimal((0, (1,), ulp_exp))


def _elapsed_microseconds(later: datetime, earlier: datetime) -> int:
    """Compute exact integer microsecond difference `later - earlier` without float math."""
    delta = later - earlier
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


# ---------------------------------------------------------------------------
# Pure-Decimal logarithm (exponent-factored atanh reduction, zero Decimal.ln)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _ln2_ln10_working(prec: int) -> tuple[Decimal, Decimal]:
    """Compute high-precision `(ln(2), ln(10))` via `(1/5, 1/7, 1/9)` Machin identities."""
    p_hi = prec + 32
    c = _ctx(p_hi)

    def _atanh_inv(denom: int) -> Decimal:
        d, d2 = Decimal(denom), Decimal(denom * denom)
        iv = c.divide(_ONE, d)
        iv2 = c.divide(_ONE, d2)
        pw, tot, k = iv, _ZERO, 0
        tol = Decimal((0, (1,), -(p_hi - 6)))
        while True:
            term = c.divide(pw, Decimal(2 * k + 1))
            tot = c.add(tot, term)
            if term <= tol:
                return tot
            pw = c.multiply(pw, iv2)
            k += 1

    l5, l7, l9 = _atanh_inv(5), _atanh_inv(7), _atanh_inv(9)
    ln2 = c.multiply(_TWO, c.add(l5, l7))
    ln10 = c.add(c.multiply(_THREE, ln2), c.multiply(_TWO, l9))
    c_out = _ctx(prec)
    return c_out.plus(ln2), c_out.plus(ln10)


def _aligned_span(a: Decimal, b: Decimal) -> int:
    """Return decimal digit span covering aligned subtraction `a - b` without cancellation loss."""
    ta, tb = a.as_tuple(), b.as_tuple()
    return (
        max(int(ta.exponent) + len(ta.digits) - 1, int(tb.exponent) + len(tb.digits) - 1)
        - min(int(ta.exponent), int(tb.exponent))
        + 1
    )


def _two_atanh_series(z: Decimal, prec: int) -> Decimal:
    """Evaluate `2 * atanh(z)` in isolated pure Decimal for `|z| <= 0.2`."""
    if z == _ZERO:
        return _ZERO
    p_w = max(prec + 40, len(z.as_tuple().digits) + 25)
    c = _ctx(p_w)
    z2 = c.multiply(z, z)
    tol = Decimal((0, (1,), z.adjusted() - (prec + 30)))
    pw, tot, k = z, _ZERO, 0
    while True:
        term = c.divide(pw, Decimal(2 * k + 1))
        tot = c.add(tot, term)
        if term.copy_abs() <= tol:
            break
        pw = c.multiply(pw, z2)
        k += 1
    return _ctx(prec).multiply(_TWO, tot)


def _ln_ratio_working(curr_price: Decimal, prev_price: Decimal, prec: int) -> Decimal:
    """Compute pure-Decimal `ln(curr_price / prev_price)` at `prec` working digits."""
    if curr_price == prev_price:
        return _ZERO

    t_c, t_p = curr_price.as_tuple(), prev_price.as_tuple()
    e_c, e_p = curr_price.adjusted(), prev_price.adjusted()
    exp_diff = e_c - e_p

    c_cmp = _ctx(max(len(t_c.digits), len(t_p.digits)) + 16)
    # fmt: off
    if abs(exp_diff) <= 1:
        c_sc = Decimal((0, t_c.digits, int(t_c.exponent) - e_p))
        p_sc = Decimal((0, t_p.digits, int(t_p.exponent) - e_p))
        if (
            c_cmp.multiply(_TWO, p_sc)
            <= c_cmp.multiply(_THREE, c_sc)
            <= c_cmp.multiply(_FOUR, p_sc)
        ):
            p_diff = max(prec + 40, _aligned_span(c_sc, p_sc) + 16)
            diff = _ctx(p_diff).subtract(c_sc, p_sc)
            if diff == _ZERO:
                return _ZERO
            total = _ctx(p_diff).add(c_sc, p_sc)
            z = _ctx(prec + 40).divide(diff, total)
            return _two_atanh_series(z, prec)
    # fmt: on

    p_w = max(prec + 60, len(t_c.digits) + 30, len(t_p.digits) + 30)
    c_w = _ctx(p_w)
    c_norm = Decimal((0, t_c.digits, 1 - len(t_c.digits)))
    p_norm = Decimal((0, t_p.digits, 1 - len(t_p.digits)))
    q = c_w.divide(c_norm, p_norm)

    j = 0
    while q > Decimal("1.42"):
        q = c_w.divide(q, _TWO)
        j += 1
    while q < Decimal("0.70"):
        q = c_w.multiply(q, _TWO)
        j -= 1

    z = c_w.divide(c_w.subtract(q, _ONE), c_w.add(q, _ONE))
    ln_q = _two_atanh_series(z, p_w - 10)
    ln2, ln10 = _ln2_ln10_working(p_w)
    res = c_w.add(
        ln_q,
        c_w.add(c_w.multiply(Decimal(exp_diff), ln10), c_w.multiply(Decimal(j), ln2)),
    )
    return _ctx(prec).plus(res)


# ---------------------------------------------------------------------------
# Historical Volatility & Rolling Historical Volatility
# ---------------------------------------------------------------------------


def _validate_and_prepare_prices(
    prices: Sequence[Decimal | int | str],
    *,
    minimum_prices: int = 3,
) -> tuple[Decimal, ...]:
    """Validate a raw price sequence without sorting or modifying order."""
    if isinstance(prices, (str, bytes)) or not isinstance(prices, Sequence):
        raise DomainValidationError("prices must be a sequence of positive Decimal/int/str values.")
    if len(prices) < minimum_prices:
        raise DomainValidationError(
            f"At least {minimum_prices} price observations are required; received {len(prices)}."
        )
    validated: list[Decimal] = []
    for idx, raw in enumerate(prices):
        if isinstance(raw, PriceObservation):
            raise DomainValidationError(
                "Mixed PriceObservation and scalar prices are not allowed in raw price sequences."
            )
        validated.append(validate_positive_decimal(raw, f"prices[{idx}]"))
    return tuple(validated)


def _validate_and_prepare_observations(
    observations: Sequence[PriceObservation],
    *,
    minimum_observations: int = 3,
) -> tuple[tuple[PriceObservation, ...], Decimal]:
    """Validate strictly increasing UTC timestamps with exact equal timedelta spacing."""
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise DomainValidationError(
            "observations must be a sequence of PriceObservation instances."
        )
    if len(observations) < minimum_observations:
        raise DomainValidationError(
            f"At least {minimum_observations} PriceObservation entries are required; "
            f"received {len(observations)}."
        )
    parsed: list[PriceObservation] = []
    for idx, obs in enumerate(observations):
        if not isinstance(obs, PriceObservation):
            raise DomainValidationError(f"observations[{idx}] must be a PriceObservation instance.")
        parsed.append(obs)

    expected_delta_us: int | None = None
    for idx in range(1, len(parsed)):
        step_us = _elapsed_microseconds(parsed[idx].observed_at, parsed[idx - 1].observed_at)
        if step_us <= 0:
            raise DomainValidationError(
                f"observations[{idx}].observed_at ({parsed[idx].observed_at.isoformat()}) must be "
                f"strictly after observations[{idx - 1}].observed_at "
                f"({parsed[idx - 1].observed_at.isoformat()})."
            )
        if expected_delta_us is None:
            expected_delta_us = step_us
        elif step_us != expected_delta_us:
            raise DomainValidationError(
                f"Irregular observation timestamp spacing at index {idx}: "
                f"expected exact {expected_delta_us} microseconds, got {step_us} microseconds."
            )

    assert expected_delta_us is not None
    with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
        interval_seconds = ctx.divide(Decimal(expected_delta_us), Decimal("1000000"))
    return tuple(parsed), _round_public_28(interval_seconds)


def _compute_log_returns_working(prices: tuple[Decimal, ...], prec: int) -> tuple[Decimal, ...]:
    """Compute working-precision log returns `ln(P[i] / P[i - 1])`."""
    try:
        returns: list[Decimal] = []
        for idx in range(1, len(prices)):
            r_i = _ln_ratio_working(prices[idx], prices[idx - 1], prec)
            returns.append(r_i)
        return tuple(returns)
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise PricingCalculationError(
            "Log-return calculation encountered numerical overflow or domain error."
        ) from exc


_HV_STATS_EXTRA_PRECISION = 25


def _strip_pow10(coeff: int, exp: int) -> tuple[int, int]:
    """Divide trailing base-10 zeros out of ``coeff`` and add to ``exp``."""
    while coeff > 0 and coeff % 10 == 0:
        coeff //= 10
        exp += 1
    return coeff, exp


def _canonical_pos_dec_parts(value: Decimal) -> tuple[int, int]:
    """Return canonical `(coeff, exp)` for `value == coeff * 10**exp` (`coeff % 10 != 0`)."""
    tup = value.as_tuple()
    digits = tup.digits
    exp = tup.exponent
    if tup.sign != 0 or not isinstance(exp, int) or not any(digits):
        raise DomainValidationError("Price values must be strictly positive finite Decimals.")
    end = len(digits)
    while end > 0 and digits[end - 1] == 0:
        end -= 1
    canonical_exp = exp + (len(digits) - end)
    coeff = 0
    for digit in digits[:end]:
        coeff = coeff * 10 + digit
    return coeff, canonical_exp


def _has_exact_equal_ratios(prices_slice: Sequence[Decimal]) -> bool:
    """Return True iff P_1/P_0 == P_2/P_1 == ... == P_n/P_{n-1} by exact cross-multiplication."""
    if len(prices_slice) < 3:
        return len(prices_slice) == 2
    base_num_c, base_num_e = _canonical_pos_dec_parts(prices_slice[1])
    base_den_c, base_den_e = _canonical_pos_dec_parts(prices_slice[0])
    prev_c, prev_e = base_num_c, base_num_e
    for price in prices_slice[2:]:
        curr_c, curr_e = _canonical_pos_dec_parts(price)
        lhs = _strip_pow10(base_num_c * prev_c, base_num_e + prev_e)
        rhs = _strip_pow10(curr_c * base_den_c, curr_e + base_den_e)
        if lhs != rhs:
            return False
        prev_c, prev_e = curr_c, curr_e
    return True


def _compute_window_vols_working(
    returns_slice: Sequence[Decimal],
    sqrt_ann: Decimal,
    prec: int,
    *,
    exact_equal_ratios: bool = False,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Compute `(mean, sample_variance, periodic_vol, annualized_vol)` at working precision."""
    n = len(returns_slice)
    if n < 2:
        raise DomainValidationError(f"At least 2 returns are required; received {n}.")
    if exact_equal_ratios:
        return returns_slice[0], _ZERO, _ZERO, _ZERO
    stats_prec = prec + _HV_STATS_EXTRA_PRECISION
    try:
        with _isolated_ctx(stats_prec) as ctx:
            total = _ZERO
            for r in returns_slice:
                total = ctx.add(total, r)
            mean_w = ctx.divide(total, Decimal(n))

            sq_dev_sum = _ZERO
            for r in returns_slice:
                diff = ctx.subtract(r, mean_w)
                sq_dev_sum = ctx.add(sq_dev_sum, ctx.multiply(diff, diff))

            var_w = ctx.divide(sq_dev_sum, Decimal(n - 1))
            per_w = _ZERO if var_w == _ZERO else ctx.sqrt(var_w)
            ann_w = _ZERO if per_w == _ZERO else ctx.multiply(sqrt_ann, per_w)
            return mean_w, var_w, per_w, ann_w
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise PricingCalculationError(
            "Historical volatility sample-variance calculation overflowed supported Decimal range."
        ) from exc


def calculate_log_returns(prices: Sequence[Decimal | int | str]) -> tuple[Decimal, ...]:
    """Calculate 28-digit continuously compounded log returns `ln(P[i] / P[i-1])`."""
    if isinstance(prices, (str, bytes)) or not isinstance(prices, Sequence):
        raise DomainValidationError("prices must be a sequence of positive Decimal/int/str values.")
    if len(prices) < 2:
        raise DomainValidationError(
            f"At least 2 prices are required to compute log returns; received {len(prices)}."
        )
    validated = tuple(
        validate_positive_decimal(raw, f"prices[{i}]") for i, raw in enumerate(prices)
    )
    raw_returns = _compute_log_returns_working(validated, _HV_WORKING_PRECISION)
    return tuple(_round_public_28(r) for r in raw_returns)


def calculate_historical_volatility_from_prices(
    prices: Sequence[Decimal | int | str],
    *,
    annualization_factor: Decimal | int | str = _DEFAULT_ANNUALIZATION_FACTOR,
) -> HistoricalVolatilityResult:
    """Calculate annualized historical volatility from raw equally spaced prices."""
    ann = validate_positive_decimal(annualization_factor, "annualization_factor")
    validated_prices = _validate_and_prepare_prices(prices, minimum_prices=3)
    returns_w = _compute_log_returns_working(validated_prices, _HV_WORKING_PRECISION)
    try:
        with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
            sqrt_ann = ctx.sqrt(ann)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError("Annualization factor square root failed.") from exc

    mean_w, var_w, per_w, ann_w = _compute_window_vols_working(
        returns_w,
        sqrt_ann,
        _HV_WORKING_PRECISION,
        exact_equal_ratios=_has_exact_equal_ratios(validated_prices),
    )
    return HistoricalVolatilityResult(
        observation_count=len(validated_prices),
        return_count=len(returns_w),
        annualization_factor=_round_public_28(ann),
        observation_spacing_verified=False,
        observation_interval_seconds=None,
        mean_log_return=_round_public_28(mean_w),
        sample_variance=_round_public_28(var_w),
        periodic_volatility=_round_public_28(per_w),
        annualized_volatility=_round_public_28(ann_w),
        log_returns=tuple(_round_public_28(r) for r in returns_w),
    )


def calculate_historical_volatility_from_observations(
    observations: Sequence[PriceObservation],
    *,
    annualization_factor: Decimal | int | str = _DEFAULT_ANNUALIZATION_FACTOR,
) -> HistoricalVolatilityResult:
    """Calculate annualized historical volatility from strictly equal-spaced PriceObservations."""
    ann = validate_positive_decimal(annualization_factor, "annualization_factor")
    parsed_obs, interval_sec = _validate_and_prepare_observations(
        observations, minimum_observations=3
    )
    prices = tuple(obs.price for obs in parsed_obs)
    returns_w = _compute_log_returns_working(prices, _HV_WORKING_PRECISION)
    try:
        with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
            sqrt_ann = ctx.sqrt(ann)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError("Annualization factor square root failed.") from exc

    mean_w, var_w, per_w, ann_w = _compute_window_vols_working(
        returns_w,
        sqrt_ann,
        _HV_WORKING_PRECISION,
        exact_equal_ratios=_has_exact_equal_ratios(prices),
    )
    return HistoricalVolatilityResult(
        observation_count=len(parsed_obs),
        return_count=len(returns_w),
        annualization_factor=_round_public_28(ann),
        observation_spacing_verified=True,
        observation_interval_seconds=interval_sec,
        mean_log_return=_round_public_28(mean_w),
        sample_variance=_round_public_28(var_w),
        periodic_volatility=_round_public_28(per_w),
        annualized_volatility=_round_public_28(ann_w),
        log_returns=tuple(_round_public_28(r) for r in returns_w),
    )


def calculate_historical_volatility(
    observations: Sequence[PriceObservation] | Sequence[Decimal | int | str],
    *,
    annualization_factor: Decimal | int | str = _DEFAULT_ANNUALIZATION_FACTOR,
) -> HistoricalVolatilityResult:
    """Calculate annualized historical volatility from observations or raw equally spaced prices."""
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise DomainValidationError(
            "observations must be a sequence of prices or PriceObservations."
        )
    if len(observations) == 0:
        raise DomainValidationError("At least 3 observations are required; received 0.")
    if isinstance(observations[0], PriceObservation):
        return calculate_historical_volatility_from_observations(
            observations,  # type: ignore[arg-type]
            annualization_factor=annualization_factor,
        )
    return calculate_historical_volatility_from_prices(
        observations,  # type: ignore[arg-type]
        annualization_factor=annualization_factor,
    )


def calculate_rolling_historical_volatility(
    observations: Sequence[PriceObservation] | Sequence[Decimal | int | str],
    window: int,
    *,
    annualization_factor: Decimal | int | str = _DEFAULT_ANNUALIZATION_FACTOR,
) -> RollingHistoricalVolatilityResult:
    """Calculate rolling-window historical volatility over `window` returns (`window >= 2`)."""
    if isinstance(window, bool) or not isinstance(window, int):
        raise DomainValidationError("window must be an integer.")
    if window < 2:
        raise DomainValidationError(f"window must be >= 2 returns; received {window}.")

    ann = validate_positive_decimal(annualization_factor, "annualization_factor")
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise DomainValidationError(
            "observations must be a sequence of prices or PriceObservations."
        )
    if len(observations) < 3:
        raise DomainValidationError(
            f"At least 3 observations are required; received {len(observations)}."
        )

    if isinstance(observations[0], PriceObservation):
        parsed_obs, _ = _validate_and_prepare_observations(
            observations,  # type: ignore[arg-type]
            minimum_observations=3,
        )
        spacing_verified = True
        prices = tuple(obs.price for obs in parsed_obs)
        timestamps: tuple[datetime, ...] | None = tuple(obs.observed_at for obs in parsed_obs)
    else:
        spacing_verified = False
        prices = _validate_and_prepare_prices(
            observations,  # type: ignore[arg-type]
            minimum_prices=3,
        )
        timestamps = None

    num_returns = len(prices) - 1
    if window > num_returns:
        raise DomainValidationError(
            f"Rolling window ({window} returns) cannot exceed available returns ({num_returns})."
        )

    returns_w = _compute_log_returns_working(prices, _HV_WORKING_PRECISION)
    try:
        with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
            sqrt_ann = ctx.sqrt(ann)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError("Annualization factor square root failed.") from exc

    points: list[RollingHistoricalVolatilityPoint] = []
    for start in range(num_returns - window + 1):
        end_idx = start + window  # end price index in prices[0..len-1]
        _, _, per_w, ann_w = _compute_window_vols_working(
            returns_w[start : start + window],
            sqrt_ann,
            _HV_WORKING_PRECISION,
            exact_equal_ratios=_has_exact_equal_ratios(prices[start : end_idx + 1]),
        )
        points.append(
            RollingHistoricalVolatilityPoint(
                window_end_index=end_idx,
                observed_at=timestamps[end_idx] if timestamps is not None else None,
                periodic_volatility=_round_public_28(per_w),
                annualized_volatility=_round_public_28(ann_w),
            )
        )

    return RollingHistoricalVolatilityResult(
        window_size=window,
        annualization_factor=_round_public_28(ann),
        observation_spacing_verified=spacing_verified,
        points=tuple(points),
    )


# ---------------------------------------------------------------------------
# European Non-Dividend BSM Implied Volatility Engine
# ---------------------------------------------------------------------------


def _compute_combined_price_tolerance(
    market_price: Decimal,
    price_abs_tolerance: Decimal,
    price_rel_tolerance: Decimal,
) -> Decimal:
    """Compute `max(2*ULP_28(V_obs), rel_tol*|V_obs|, abs_tol*min(1, |V_obs|))` safely."""
    try:
        with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
            two_ulp = ctx.multiply(_TWO, _ulp_28(market_price))
            rel_term = ctx.multiply(price_rel_tolerance, market_price)
            abs_scale = min(_ONE, market_price)
            abs_term = ctx.multiply(price_abs_tolerance, abs_scale)
            return max(two_ulp, rel_term, abs_term)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError(
            "Implied volatility price tolerance calculation overflowed supported Decimal range."
        ) from exc


def _bsm_residual(
    option_type: OptionType,
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    sigma: Decimal,
    market_price: Decimal,
) -> Decimal:
    """Evaluate `V_BSM(sigma) - market_price` using existing `calculate_bsm_price`."""
    theo = calculate_bsm_price(
        option_type=option_type,
        spot_price=spot,
        strike_price=strike,
        time_to_expiration=time_exp,
        risk_free_rate=rate,
        volatility=sigma,
    ).theoretical_price
    with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
        return ctx.subtract(theo, market_price)


def _safe_vega_for_step(
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    sigma: Decimal,
) -> Decimal:
    """Evaluate analytical Vega for Newton step selection; return `0` when unusable."""
    try:
        vega = calculate_vega(spot, strike, time_exp, rate, sigma)
    except PricingCalculationError:
        return _ZERO
    return vega if vega.is_finite() and vega > _ZERO else _ZERO


def _validate_and_build_iv_result(
    *,
    option_type: OptionType,
    spot: Decimal,
    strike: Decimal,
    time_exp: Decimal,
    rate: Decimal,
    market_price: Decimal,
    v_min: Decimal,
    v_max: Decimal,
    cand: Decimal,
    lo: Decimal,
    hi: Decimal,
    iters: int,
    cfg: ImpliedVolatilityConfig,
    tol_v: Decimal,
) -> ImpliedVolatilityResult:
    """Validate final public rounding shift, bracket containment, and re-evaluated BSM price."""
    try:
        sigma_pub = _ctx(_PUBLIC_PRECISION).plus(cand)
    except (Overflow, InvalidOperation) as exc:
        raise PricingCalculationError(
            "Rounded implied volatility overflows supported public Decimal range."
        ) from exc

    if (
        not sigma_pub.is_finite()
        or sigma_pub < cfg.min_volatility
        or sigma_pub > cfg.max_volatility
    ):
        raise PricingCalculationError(
            f"Rounded implied volatility ({sigma_pub}) falls outside configured "
            f"[{cfg.min_volatility}, {cfg.max_volatility}] bounds."
        )

    with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
        half_ulp_pub = Decimal((0, (5,), max(sigma_pub.adjusted() - 28, _PUBLIC_ETINY - 1)))
        width = ctx.subtract(hi, lo)
        req_cand = ctx.multiply(cfg.vol_tolerance, max(_ONE, cand))
        req_pub = ctx.multiply(cfg.vol_tolerance, max(_ONE, sigma_pub))
        if width > req_cand or width > ctx.add(req_pub, half_ulp_pub):
            raise PricingCalculationError(
                f"Final bracket width ({width}) exceeds configured vol_tolerance ({req_cand})."
            )
        if ctx.subtract(sigma_pub, cand).copy_abs() > half_ulp_pub:
            raise PricingCalculationError(
                "Public 28-digit rounding shifted implied volatility beyond 0.5 ULP."
            )
        if sigma_pub < ctx.subtract(lo, half_ulp_pub) or sigma_pub > ctx.add(hi, half_ulp_pub):
            raise PricingCalculationError(
                "Returned public implied volatility lies outside the converged bracket."
            )

    reval_price = calculate_bsm_price(
        option_type=option_type,
        spot_price=spot,
        strike_price=strike,
        time_to_expiration=time_exp,
        risk_free_rate=rate,
        volatility=sigma_pub,
    ).theoretical_price
    with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
        final_res = ctx.subtract(reval_price, market_price)
        abs_final_res = final_res.copy_abs()

    if abs_final_res > tol_v:
        raise PricingCalculationError(
            f"Re-evaluated BSM price residual ({abs_final_res}) exceeds configured "
            f"price tolerance ({tol_v})."
        )

    return ImpliedVolatilityResult(
        option_type=option_type,
        spot_price=_round_public_28(spot),
        strike_price=_round_public_28(strike),
        time_to_expiration=_round_public_28(time_exp),
        risk_free_rate=_round_public_28(rate),
        market_price=_round_public_28(market_price),
        theoretical_price_at_iv=reval_price,
        residual=_round_public_28(final_res),
        implied_volatility=_ZERO_PUB if sigma_pub == _ZERO else sigma_pub,
        iterations=iters,
        converged=True,
        is_exact_lower_bound=False,
        lower_bound=v_min,
        upper_bound=v_max,
    )


def calculate_implied_volatility(
    option_type: OptionType,
    market_price: Decimal | int | str,
    spot_price: Decimal | int | str,
    strike_price: Decimal | int | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    *,
    config: ImpliedVolatilityConfig | None = None,
) -> ImpliedVolatilityResult:
    """Solve European non-dividend BSM implied volatility via safeguarded Newton-bisection.

    Enforces exact non-dividend European no-arbitrage bounds (`V_min <= market_price < V_max`),
    returns the documented zero-volatility convention when `market_price == V_min`, preserves
    strict `f(lo) < 0 < f(hi)` bracketing across iterations, detects flat 28-digit pricing
    plateaus, and re-evaluates `calculate_bsm_price` at the final 28-digit volatility.
    """
    if not isinstance(option_type, OptionType):
        raise DomainValidationError("option_type must be an OptionType enum member.")
    if config is not None and not isinstance(config, ImpliedVolatilityConfig):
        raise DomainValidationError("config must be an ImpliedVolatilityConfig instance or None.")
    cfg = config or ImpliedVolatilityConfig()

    v_obs = validate_non_negative_decimal(market_price, "market_price")
    v_obs_pub = _round_public_28(v_obs)
    spot = validate_positive_decimal(spot_price, "spot_price")
    strike = validate_positive_decimal(strike_price, "strike_price")
    time_exp = validate_positive_decimal(time_to_expiration, "time_to_expiration")
    rate = coerce_strict_decimal(risk_free_rate, "risk_free_rate")

    # Enforce strict no-arbitrage bounds using existing Phase 4 BSM & discount factor APIs
    v_min = calculate_bsm_price(
        option_type=option_type,
        spot_price=spot,
        strike_price=strike,
        time_to_expiration=time_exp,
        risk_free_rate=rate,
        volatility=_ZERO,
    ).theoretical_price

    if option_type == OptionType.CALL:
        v_max = _round_public_28(spot)
    else:
        df_pub = calculate_discount_factor(rate, time_exp)
        with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
            v_max_w = ctx.multiply(strike, df_pub)
        v_max = _round_public_28(v_max_w)

    if v_min >= v_max:
        raise PricingCalculationError(
            f"Degenerate public no-arbitrage interval [{v_min}, {v_max}) at 28-digit precision."
        )
    if v_obs < v_min or v_obs >= v_max:
        raise PricingCalculationError(
            f"Observed market_price ({v_obs}) is outside European BSM no-arbitrage bounds "
            f"[{v_min}, {v_max})."
        )
    if v_obs == v_min:
        return ImpliedVolatilityResult(
            option_type=option_type,
            spot_price=_round_public_28(spot),
            strike_price=_round_public_28(strike),
            time_to_expiration=_round_public_28(time_exp),
            risk_free_rate=_round_public_28(rate),
            market_price=v_obs_pub,
            theoretical_price_at_iv=v_min,
            residual=_ZERO_PUB,
            implied_volatility=_ZERO_PUB,
            iterations=0,
            converged=True,
            is_exact_lower_bound=True,
            lower_bound=v_min,
            upper_bound=v_max,
        )
    if v_obs_pub <= v_min:
        raise PricingCalculationError(
            f"Observed market_price ({v_obs}) strictly exceeds lower bound {v_min} but rounds "
            f"to {v_obs_pub} at 28-digit public precision; interior volatility cannot be "
            "uniquely represented."
        )
    if v_obs_pub >= v_max:
        raise PricingCalculationError(
            f"Observed market_price ({v_obs}) rounds to or above the 28-digit public upper "
            f"no-arbitrage bound {v_max} ({v_obs_pub}); implied volatility is unbounded."
        )

    # Establish strict initial bracket f(lo) < 0 < f(hi)
    with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
        lo = max(
            cfg.min_volatility,
            min(Decimal("1e-6"), ctx.divide(cfg.max_volatility, Decimal("10"))),
        )
        hi = min(cfg.max_volatility, _ONE)
        if lo >= hi:
            lo = cfg.min_volatility
            hi = cfg.max_volatility

    f_lo = _bsm_residual(option_type, spot, strike, time_exp, rate, lo, v_obs)
    while f_lo >= _ZERO:
        if f_lo > _ZERO and lo < hi:
            hi = lo
        if lo <= cfg.min_volatility:
            raise PricingCalculationError(
                f"Cannot establish strict negative residual at min_volatility "
                f"({cfg.min_volatility})."
            )
        with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
            lo = max(cfg.min_volatility, ctx.divide(lo, Decimal("10")))
        f_lo = _bsm_residual(option_type, spot, strike, time_exp, rate, lo, v_obs)

    f_hi = _bsm_residual(option_type, spot, strike, time_exp, rate, hi, v_obs)
    while f_hi <= _ZERO:
        if f_hi < _ZERO:
            lo = hi
        if hi >= cfg.max_volatility:
            raise PricingCalculationError(
                f"Cannot establish strict positive residual within max_volatility "
                f"({cfg.max_volatility})."
            )
        with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
            hi = min(cfg.max_volatility, ctx.multiply(hi, _TWO))
        f_hi = _bsm_residual(option_type, spot, strike, time_exp, rate, hi, v_obs)

    tol_v = _compute_combined_price_tolerance(
        v_obs, cfg.price_abs_tolerance, cfg.price_rel_tolerance
    )
    with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
        x = ctx.divide(ctx.add(lo, hi), _TWO)
        prev_step = ctx.subtract(hi, lo)
        init_req_width = ctx.multiply(cfg.vol_tolerance, max(_ONE, x))
        init_width = prev_step

    fx = _bsm_residual(option_type, spot, strike, time_exp, rate, x, v_obs)
    if init_width <= init_req_width and fx.copy_abs() <= tol_v:
        return _validate_and_build_iv_result(
            option_type=option_type,
            spot=spot,
            strike=strike,
            time_exp=time_exp,
            rate=rate,
            market_price=v_obs,
            v_min=v_min,
            v_max=v_max,
            cand=x,
            lo=lo,
            hi=hi,
            iters=0,
            cfg=cfg,
            tol_v=tol_v,
        )

    converged_state: tuple[Decimal, Decimal, Decimal, int] | None = None
    for it in range(1, cfg.max_iterations + 1):
        x_new: Decimal | None = None
        vega = _safe_vega_for_step(spot, strike, time_exp, rate, x)
        if vega > _ZERO:
            try:
                with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
                    x_cand = ctx.subtract(x, ctx.divide(fx, vega))
                    step_size = ctx.subtract(x_cand, x).copy_abs()
                    max_allowed_step = ctx.multiply(Decimal("0.9"), prev_step)
                if lo < x_cand < hi and step_size <= max_allowed_step:
                    x_new = x_cand
            except (Overflow, InvalidOperation, DivisionByZero):
                x_new = None

        if x_new is None:
            with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
                x_new = ctx.divide(ctx.add(lo, hi), _TWO)

        fx_new = _bsm_residual(option_type, spot, strike, time_exp, rate, x_new, v_obs)
        if fx_new < _ZERO:
            lo = x_new
        elif fx_new > _ZERO:
            hi = x_new
        else:
            with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
                req_w_new = ctx.multiply(cfg.vol_tolerance, max(_ONE, x_new))
                width_now = ctx.subtract(hi, lo)
            if width_now <= req_w_new:
                converged_state = (x_new, lo, hi, it)
                break

            with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
                half_req = ctx.divide(req_w_new, _TWO)
                margin = ctx.divide(ctx.subtract(width_now, req_w_new), _TWO)
                if ctx.subtract(x_new, half_req) > lo and ctx.add(x_new, half_req) < hi:
                    p_left = ctx.subtract(x_new, half_req)
                    p_right = ctx.add(x_new, half_req)
                elif ctx.subtract(x_new, half_req) <= lo:
                    eps = min(half_req, margin)
                    p_left = ctx.add(lo, eps)
                    p_right = ctx.add(p_left, req_w_new)
                else:
                    eps = min(half_req, margin)
                    p_right = ctx.subtract(hi, eps)
                    p_left = ctx.subtract(p_right, req_w_new)

            f_pl = _bsm_residual(option_type, spot, strike, time_exp, rate, p_left, v_obs)
            f_pr = _bsm_residual(option_type, spot, strike, time_exp, rate, p_right, v_obs)
            if f_pl == _ZERO and f_pr == _ZERO:
                raise PricingCalculationError(
                    "Observed market_price lies on a flat 28-digit BSM pricing plateau wider "
                    "than vol_tolerance; implied volatility cannot be uniquely resolved."
                )
            if f_pl < _ZERO:
                lo = p_left
            elif f_pl > _ZERO:
                hi = p_left
            if f_pr < _ZERO and p_right > lo:
                lo = p_right
            elif f_pr > _ZERO and p_right < hi:
                hi = p_right

        with _isolated_ctx(_IV_WORKING_PRECISION) as ctx:
            prev_step = ctx.subtract(x_new, x).copy_abs()
            x = ctx.divide(ctx.add(lo, hi), _TWO) if fx_new == _ZERO else x_new
            req_width = ctx.multiply(cfg.vol_tolerance, max(_ONE, x))
            cur_width = ctx.subtract(hi, lo)

        fx = (
            _bsm_residual(option_type, spot, strike, time_exp, rate, x, v_obs)
            if fx_new == _ZERO
            else fx_new
        )
        if cur_width <= req_width and fx.copy_abs() <= tol_v:
            converged_state = (x, lo, hi, it)
            break

    if converged_state is None:
        raise PricingCalculationError(
            f"Implied volatility solver did not converge within {cfg.max_iterations} iterations."
        )

    cand_final, lo_final, hi_final, iters_final = converged_state
    return _validate_and_build_iv_result(
        option_type=option_type,
        spot=spot,
        strike=strike,
        time_exp=time_exp,
        rate=rate,
        market_price=v_obs,
        v_min=v_min,
        v_max=v_max,
        cand=cand_final,
        lo=lo_final,
        hi=hi_final,
        iters=iters_final,
        cfg=cfg,
        tol_v=tol_v,
    )


# ---------------------------------------------------------------------------
# Volatility Smile Builder (Phase 6 Stage 6.3.1)
# ---------------------------------------------------------------------------


def _resolve_smile_quote_observation(
    item: OptionQuoteInput,
    smile_price_source: QuotePriceSource | None,
    valuation_timestamp: datetime,
    allow_stale_quotes: bool,
    max_age_us_dec: Decimal | None,
) -> tuple[Decimal, QuotePriceSource, datetime | None, DataQualityStatus]:
    """Resolve and validate market price, source, timestamp, and quality for one smile quote."""
    if item.explicit_price is not None:
        if smile_price_source is not None and smile_price_source != QuotePriceSource.EXPLICIT:
            raise QuoteConsistencyError(
                f"OptionQuoteInput uses explicit_price, conflicting with smile-level "
                f"price_source='{smile_price_source.value}'."
            )
        return item.explicit_price, QuotePriceSource.EXPLICIT, None, DataQualityStatus.VALID

    assert item.market_quote is not None
    quote = item.market_quote
    if (
        item.price_source is not None
        and smile_price_source is not None
        and item.price_source != smile_price_source
    ):
        raise QuoteConsistencyError(
            f"Item price_source='{item.price_source.value}' conflicts with smile-level "
            f"price_source='{smile_price_source.value}'."
        )

    eff_source = item.price_source or smile_price_source or QuotePriceSource.MID
    if eff_source == QuotePriceSource.EXPLICIT:
        raise QuoteConsistencyError(
            "price_source='EXPLICIT' cannot be used with a MarketQuote-backed OptionQuoteInput."
        )

    if quote.quality_status == DataQualityStatus.STALE:
        if not allow_stale_quotes:
            raise QuoteConsistencyError(
                "STALE MarketQuote is disallowed when allow_stale_quotes=False."
            )
    elif quote.quality_status != DataQualityStatus.VALID:
        raise QuoteConsistencyError(
            f"MarketQuote quality_status '{quote.quality_status.value}' is disallowed."
        )

    age_us = _elapsed_microseconds(valuation_timestamp, quote.quote_timestamp)
    if age_us < 0:
        raise QuoteConsistencyError(
            f"Quote timestamp ({quote.quote_timestamp.isoformat()}) cannot be after "
            f"valuation_timestamp ({valuation_timestamp.isoformat()})."
        )
    if max_age_us_dec is not None and Decimal(age_us) > max_age_us_dec:
        raise QuoteConsistencyError(
            f"Quote age ({age_us} us) exceeds configured max_quote_age_seconds."
        )

    if eff_source == QuotePriceSource.MID:
        extracted = quote.mid_price
    elif eff_source == QuotePriceSource.BID:
        extracted = quote.bid
    elif eff_source == QuotePriceSource.ASK:
        extracted = quote.ask
    else:
        extracted = quote.last_price

    if extracted is None:
        raise QuoteConsistencyError(
            f"MarketQuote is missing required price for price_source='{eff_source.value}'."
        )
    return extracted, eff_source, quote.quote_timestamp, quote.quality_status


def build_volatility_smile(
    quote_inputs: Sequence[OptionQuoteInput],
    *,
    spot_price: Decimal | int | str,
    valuation_timestamp: datetime | str,
    time_to_expiration: Decimal | int | str,
    risk_free_rate: Decimal | int | str,
    price_source: QuotePriceSource | None = None,
    iv_config: ImpliedVolatilityConfig | None = None,
    allow_stale_quotes: bool = False,
    max_quote_age_seconds: Decimal | int | str | None = None,
) -> VolatilitySmile:
    """Build an immutable VolatilitySmile from homogeneous European OptionQuoteInput items."""
    if isinstance(quote_inputs, (str, bytes)) or not isinstance(quote_inputs, Sequence):
        raise DomainValidationError(
            "quote_inputs must be a non-empty sequence of OptionQuoteInput."
        )
    if len(quote_inputs) == 0:
        raise DomainValidationError("quote_inputs must contain at least one OptionQuoteInput.")
    for idx, item in enumerate(quote_inputs):
        if not isinstance(item, OptionQuoteInput):
            raise DomainValidationError(
                f"quote_inputs[{idx}] must be an OptionQuoteInput instance."
            )

    spot = validate_positive_decimal(spot_price, "spot_price")
    val_ts = validate_utc_timestamp(valuation_timestamp, "valuation_timestamp")
    time_exp = validate_positive_decimal(time_to_expiration, "time_to_expiration")
    rate = coerce_strict_decimal(risk_free_rate, "risk_free_rate")
    if price_source is not None and not isinstance(price_source, QuotePriceSource):
        raise DomainValidationError("price_source must be a QuotePriceSource enum member or None.")
    if iv_config is not None and not isinstance(iv_config, ImpliedVolatilityConfig):
        raise DomainValidationError(
            "iv_config must be an ImpliedVolatilityConfig instance or None."
        )
    if not isinstance(allow_stale_quotes, bool):
        raise DomainValidationError("allow_stale_quotes must be a bool.")

    max_age_us_dec: Decimal | None = None
    if max_quote_age_seconds is not None:
        max_age_sec = validate_non_negative_decimal(max_quote_age_seconds, "max_quote_age_seconds")
        try:
            with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
                max_age_us_dec = ctx.multiply(max_age_sec, Decimal("1000000"))
        except (Overflow, InvalidOperation) as exc:
            raise PricingCalculationError(
                "max_quote_age_seconds overflows supported Decimal range."
            ) from exc

    first_contract = quote_inputs[0].contract
    underlying_id = first_contract.underlying_asset_id
    option_type = first_contract.option_type
    currency = first_contract.currency
    expiration_date = first_contract.expiration_date
    if val_ts.date() > expiration_date:
        raise DomainValidationError(
            f"valuation_timestamp date ({val_ts.date()}) cannot be after "
            f"expiration_date ({expiration_date})."
        )
    day_start = datetime.combine(expiration_date, time.min, tzinfo=UTC)
    day_end = datetime.combine(expiration_date, time(23, 59, 59, 999_999), tzinfo=UTC)
    min_us = max(0, _elapsed_microseconds(day_start, val_ts))
    max_us = _elapsed_microseconds(day_end, val_ts)
    with _isolated_ctx(_PUBLIC_PRECISION) as ctx:
        t_min = ctx.divide(Decimal(min_us), Decimal("31536000000000"))
        t_max = ctx.divide(Decimal(max_us), Decimal("31536000000000"))
        t_pub = _round_public_28(time_exp)
        t_slack = Decimal((0, (5,), max(t_pub.adjusted() - 28, _PUBLIC_ETINY - 1)))
        t_lo = ctx.subtract(t_min, t_slack)
        t_hi = ctx.add(t_max, t_slack)
    if t_pub < t_lo or t_pub > t_hi:
        raise DomainValidationError(
            f"time_to_expiration ({time_exp}) is inconsistent with ACT/365F window "
            f"[{t_min}, {t_max}] for valuation={val_ts.isoformat()} and "
            f"expiration_date={expiration_date.isoformat()}."
        )

    seen_strikes: set[Decimal] = set()
    prepared: list[
        tuple[Decimal, Decimal, QuotePriceSource, datetime | None, DataQualityStatus]
    ] = []
    for item in quote_inputs:
        c = item.contract
        if c.underlying_asset_id != underlying_id:
            raise DomainValidationError(
                f"Inconsistent underlying_asset_id '{c.underlying_asset_id}' "
                f"(expected '{underlying_id}')."
            )
        if c.option_type != option_type:
            raise DomainValidationError(
                f"Mixed option_type '{c.option_type.value}' (expected '{option_type.value}')."
            )
        if c.currency != currency:
            raise CurrencyMismatchError(
                f"Inconsistent contract currency '{c.currency}' (expected '{currency}')."
            )
        if c.expiration_date != expiration_date:
            raise DomainValidationError(
                f"Inconsistent expiration_date '{c.expiration_date}' "
                f"(expected '{expiration_date}')."
            )
        if c.strike_price in seen_strikes:
            raise DomainValidationError(
                f"Duplicate strike_price ({c.strike_price}) in quote_inputs."
            )
        seen_strikes.add(c.strike_price)
        mkt_price, eff_source, quote_ts, quality = _resolve_smile_quote_observation(
            item=item,
            smile_price_source=price_source,
            valuation_timestamp=val_ts,
            allow_stale_quotes=allow_stale_quotes,
            max_age_us_dec=max_age_us_dec,
        )
        prepared.append((c.strike_price, mkt_price, eff_source, quote_ts, quality))

    prepared.sort(key=lambda row: row[0])
    points: list[VolatilitySmilePoint] = []
    for strike, mkt_price, eff_source, quote_ts, quality in prepared:
        iv_res = calculate_implied_volatility(
            option_type=option_type,
            market_price=mkt_price,
            spot_price=spot,
            strike_price=strike,
            time_to_expiration=time_exp,
            risk_free_rate=rate,
            config=iv_config,
        )
        try:
            with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
                moneyness_w = ctx.divide(spot, strike)
                log_moneyness_w = _ln_ratio_working(spot, strike, _HV_WORKING_PRECISION)
        except (Overflow, InvalidOperation, DivisionByZero) as exc:
            raise PricingCalculationError(
                "Moneyness or log-moneyness calculation overflowed supported Decimal range."
            ) from exc

        points.append(
            VolatilitySmilePoint(
                strike_price=_round_public_28(strike),
                option_type=option_type,
                market_price=_round_public_28(mkt_price),
                price_source=eff_source,
                quote_timestamp=quote_ts,
                quality_status=quality,
                implied_volatility=iv_res.implied_volatility,
                moneyness=_round_public_28(moneyness_w),
                log_moneyness=_round_public_28(log_moneyness_w),
            )
        )

    return VolatilitySmile(
        underlying_asset_id=underlying_id,
        option_type=option_type,
        currency=currency,
        spot_price=_round_public_28(spot),
        valuation_timestamp=val_ts,
        expiration_date=expiration_date,
        time_to_expiration=_round_public_28(time_exp),
        risk_free_rate=_round_public_28(rate),
        allow_stale_quotes=allow_stale_quotes,
        points=tuple(points),
    )


# ---------------------------------------------------------------------------
# Volatility Skew Analytics (Phase 6 Stage 6.3.2)
# ---------------------------------------------------------------------------


def calculate_volatility_skew(
    smile: VolatilitySmile,
    *,
    low_strike: Decimal | int | str | None = None,
    high_strike: Decimal | int | str | None = None,
    atm_strike: Decimal | int | str | None = None,
) -> VolatilitySkewResult:
    """Compute exact strike skew, log-moneyness slope, and optional butterfly from a smile."""
    if not isinstance(smile, VolatilitySmile):
        raise DomainValidationError("smile must be a VolatilitySmile instance.")
    if (low_strike is None) != (high_strike is None):
        raise DomainValidationError(
            "low_strike and high_strike must both be provided or both be omitted."
        )

    points_by_strike = {pt.strike_price: pt for pt in smile.points}
    if low_strike is None:
        if len(smile.points) < 2:
            raise DomainValidationError(
                "At least 2 smile points are required to compute skew from wing endpoints."
            )
        low_pt = smile.points[0]
        high_pt = smile.points[-1]
    else:
        assert high_strike is not None
        low_k = validate_positive_decimal(low_strike, "low_strike")
        high_k = validate_positive_decimal(high_strike, "high_strike")
        if low_k >= high_k:
            raise DomainValidationError(
                f"low_strike ({low_k}) must be strictly less than high_strike ({high_k})."
            )
        if low_k not in points_by_strike:
            raise DomainValidationError(
                f"low_strike ({low_k}) does not exist as an exact point in smile."
            )
        if high_k not in points_by_strike:
            raise DomainValidationError(
                f"high_strike ({high_k}) does not exist as an exact point in smile."
            )
        low_pt = points_by_strike[low_k]
        high_pt = points_by_strike[high_k]

    if atm_strike is not None:
        atm_k = validate_positive_decimal(atm_strike, "atm_strike")
        if atm_k not in points_by_strike:
            raise DomainValidationError(
                f"atm_strike ({atm_k}) does not exist as an exact point in smile."
            )
        atm_pt: VolatilitySmilePoint | None = points_by_strike[atm_k]
    else:
        atm_pt = points_by_strike.get(smile.spot_price)

    low_iv = low_pt.implied_volatility
    high_iv = high_pt.implied_volatility
    try:
        with _isolated_ctx(_HV_WORKING_PRECISION) as ctx:
            strike_skew_w = ctx.subtract(low_iv, high_iv)
            ln_k_ratio = _ln_ratio_working(
                high_pt.strike_price, low_pt.strike_price, _HV_WORKING_PRECISION
            )
            if ln_k_ratio <= _ZERO:
                raise PricingCalculationError(
                    "Log-moneyness denominator ln(high_strike / low_strike) must be positive."
                )
            slope_w = ctx.divide(ctx.subtract(high_iv, low_iv), ln_k_ratio)
            butterfly_w: Decimal | None = None
            if atm_pt is not None:
                mid_wing = ctx.multiply(Decimal("0.5"), ctx.add(low_iv, high_iv))
                butterfly_w = ctx.subtract(mid_wing, atm_pt.implied_volatility)
    except (Overflow, InvalidOperation, DivisionByZero) as exc:
        raise PricingCalculationError(
            "Volatility skew calculation encountered numerical overflow or domain error."
        ) from exc

    return VolatilitySkewResult(
        underlying_asset_id=smile.underlying_asset_id,
        option_type=smile.option_type,
        currency=smile.currency,
        expiration_date=smile.expiration_date,
        time_to_expiration=smile.time_to_expiration,
        low_strike=low_pt.strike_price,
        high_strike=high_pt.strike_price,
        atm_strike=atm_pt.strike_price if atm_pt is not None else None,
        low_strike_iv=low_iv,
        high_strike_iv=high_iv,
        atm_iv=atm_pt.implied_volatility if atm_pt is not None else None,
        strike_skew=_round_public_28(strike_skew_w),
        log_moneyness_slope=_round_public_28(slope_w),
        butterfly_spread=(_round_public_28(butterfly_w) if butterfly_w is not None else None),
    )


# ---------------------------------------------------------------------------
# Volatility Surface Builder (Phase 6 Stage 6.3.3)
# ---------------------------------------------------------------------------


def build_volatility_surface(
    smiles: Sequence[VolatilitySmile],
) -> VolatilitySurface:
    """Assemble an immutable VolatilitySurface across homogeneous, strictly ordered expiries."""
    if isinstance(smiles, (str, bytes)) or not isinstance(smiles, Sequence):
        raise DomainValidationError("smiles must be a non-empty sequence of VolatilitySmile.")
    if len(smiles) == 0:
        raise DomainValidationError("smiles must contain at least one VolatilitySmile instance.")
    for idx, smile in enumerate(smiles):
        if not isinstance(smile, VolatilitySmile):
            raise DomainValidationError(f"smiles[{idx}] must be a VolatilitySmile instance.")

    first = smiles[0]
    underlying_id = first.underlying_asset_id
    option_type = first.option_type
    currency = first.currency
    spot_price = first.spot_price
    valuation_ts = first.valuation_timestamp

    seen_expiries: set[object] = set()
    for smile in smiles:
        if smile.underlying_asset_id != underlying_id:
            raise DomainValidationError(
                f"Smile underlying_asset_id '{smile.underlying_asset_id}' does not match "
                f"surface '{underlying_id}'."
            )
        if smile.option_type != option_type:
            raise DomainValidationError(
                f"Smile option_type '{smile.option_type.value}' does not match "
                f"surface '{option_type.value}'."
            )
        if smile.currency != currency:
            raise CurrencyMismatchError(
                f"Smile currency '{smile.currency}' does not match surface '{currency}'."
            )
        if smile.spot_price != spot_price:
            raise DomainValidationError(
                f"Smile spot_price ({smile.spot_price}) does not match surface ({spot_price})."
            )
        if smile.valuation_timestamp != valuation_ts:
            raise DomainValidationError(
                f"Smile valuation_timestamp ({smile.valuation_timestamp.isoformat()}) does not "
                f"match surface ({valuation_ts.isoformat()})."
            )
        if smile.expiration_date in seen_expiries:
            raise DomainValidationError(
                f"Duplicate expiration_date ({smile.expiration_date}) across surface smiles."
            )
        seen_expiries.add(smile.expiration_date)

    sorted_smiles = sorted(smiles, key=lambda s: s.expiration_date)
    prev_t: Decimal | None = None
    for smile in sorted_smiles:
        if prev_t is not None and smile.time_to_expiration <= prev_t:
            raise DomainValidationError(
                f"VolatilitySurface smiles must have strictly increasing time_to_expiration "
                f"(received {smile.time_to_expiration} after {prev_t})."
            )
        prev_t = smile.time_to_expiration

    return VolatilitySurface(
        underlying_asset_id=underlying_id,
        option_type=option_type,
        currency=currency,
        spot_price=spot_price,
        valuation_timestamp=valuation_ts,
        smiles=tuple(sorted_smiles),
    )
