"""Multi-leg Strategy Expiry Payoff & Risk Calculation Service (Phase 3 Step 2).

Implements compatibility validation, Phase 2 payoff delegation, exact rational (`Fraction`)
cash-flow and piecewise-linear P&L analysis, analytical multi-root and interval break-even
detection, and signed maximum profit / maximum loss classification for European-style
same-expiry option strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction

from core.enums import (
    BoundStatus,
    BreakEvenStructureKind,
    OptionType,
    StrategyBreakEvenStatus,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    PayoffCalculationError,
    StrategyConsistencyError,
)
from core.models.payoff import PayoffBound
from core.models.strategy import Strategy, StrategyLeg
from core.models.strategy_payoff import (
    LegPayoffPoint,
    StrategyBreakEvenResult,
    StrategyBreakEvenSegment,
    StrategyPayoffPoint,
    StrategyPayoffReport,
)
from core.payoff import calculate_contract_expiry_payoff, validate_european_contract
from core.validators import (
    calculation_decimal_context,
    validate_non_negative_decimal,
)

__all__ = [
    "ExactPublicBreakEvenCoordinate",
    "ExactStrategyCashFlows",
    "analyze_strategy_payoff",
    "calculate_exact_strategy_break_even_coordinates",
    "calculate_exact_strategy_cash_flows",
    "calculate_exact_strategy_pnl_at_price",
    "calculate_strategy_break_even",
    "calculate_strategy_expiry_payoff",
    "calculate_strategy_max_loss",
    "calculate_strategy_max_profit",
    "calculate_strategy_payoff_at_price",
    "validate_strategy_for_expiry_payoff",
]

_ZERO = Decimal("0.00")


@dataclass(frozen=True, slots=True)
class ExactStrategyCashFlows:
    """Exact rational initial cash-flow decomposition derived from validated leg inputs."""

    leg_premium_cash_flows: tuple[Fraction, ...]
    leg_transaction_costs: tuple[Fraction, ...]
    leg_net_initial_cash_flows: tuple[Fraction, ...]
    net_premium_cash_flow: Fraction
    total_transaction_cost: Fraction
    net_initial_cash_flow: Fraction


@dataclass(frozen=True, slots=True)
class _RationalLeg:
    """Internal exact rational representation of a validated European StrategyLeg."""

    option_type: OptionType
    direction_sign: int
    strike: Fraction
    units: Fraction
    signed_premium: Fraction
    transaction_cost: Fraction
    net_initial_cash_flow: Fraction


@dataclass(frozen=True, slots=True)
class ExactPublicBreakEvenCoordinate:
    """Validated mapping from an exact rational BE coordinate to its 28-digit Decimal."""

    exact_value: Fraction
    public_decimal: Decimal
    is_exact: bool


@dataclass(frozen=True, slots=True)
class _RawRationalSegment:
    """Internal unrounded connected zero-P&L component on [0, +infinity)."""

    lower: Fraction
    upper: Fraction | None
    upper_unbounded: bool


def _fraction_to_decimal(value: Fraction) -> Decimal:
    """Convert an exact Fraction to a 28-significant-digit Decimal (ROUND_HALF_EVEN)."""
    if value == 0:
        return _ZERO
    with calculation_decimal_context():
        return Decimal(value.numerator) / Decimal(value.denominator)


def validate_strategy_for_expiry_payoff(strategy: Strategy) -> date:
    """Validate that a Strategy is eligible for same-expiry European payoff analysis.

    Enforces before any partial calculation:
    1. `strategy` is a `Strategy` instance (`DomainValidationError`).
    2. `strategy.legs` is non-empty (`StrategyConsistencyError`).
    3. All legs share identical `underlying_asset_id` (`StrategyConsistencyError`).
    4. All legs share identical `currency` (`CurrencyMismatchError`).
    5. All legs share identical `expiration_date` (`StrategyConsistencyError`).
    6. Every leg contract uses `ExerciseStyle.EUROPEAN` (`UnsupportedContractError`).

    Returns:
        The common `expiration_date` shared across all strategy legs.
    """
    if not isinstance(strategy, Strategy):
        raise DomainValidationError("strategy must be a Strategy instance.")
    if len(strategy.legs) == 0:
        raise StrategyConsistencyError("Strategy must contain at least one StrategyLeg.")

    first_contract = strategy.legs[0].contract
    base_underlying = first_contract.underlying_asset_id
    base_currency = first_contract.currency
    base_expiration = first_contract.expiration_date

    for idx, leg in enumerate(strategy.legs[1:], start=2):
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
        if contract.expiration_date != base_expiration:
            raise StrategyConsistencyError(
                f"Strategy leg {idx} has expiration_date '{contract.expiration_date}', "
                f"which is incompatible with strategy expiration_date '{base_expiration}'; "
                f"expiry payoff analysis requires all legs to share an identical expiration_date."
            )

    for leg in strategy.legs:
        validate_european_contract(leg.contract)

    return base_expiration


def _build_rational_leg(leg: StrategyLeg) -> _RationalLeg:
    """Convert a validated StrategyLeg's original Decimal inputs individually to Fraction."""
    sign = leg.direction_sign
    strike_q = Fraction(leg.contract.strike_price)
    units_q = Fraction(leg.quantity) * Fraction(leg.contract.multiplier)
    signed_prem_q = -sign * Fraction(leg.entry_premium) * units_q
    cost_q = Fraction(leg.transaction_cost)
    cf0_q = signed_prem_q - cost_q
    return _RationalLeg(
        option_type=leg.contract.option_type,
        direction_sign=sign,
        strike=strike_q,
        units=units_q,
        signed_premium=signed_prem_q,
        transaction_cost=cost_q,
        net_initial_cash_flow=cf0_q,
    )


def _build_rational_legs(strategy: Strategy) -> tuple[_RationalLeg, ...]:
    """Convert all legs of a validated Strategy into exact rational representations."""
    return tuple(_build_rational_leg(leg) for leg in strategy.legs)


def _evaluate_exact_pnl(
    rational_legs: tuple[_RationalLeg, ...],
    cf0_q: Fraction,
    spot_q: Fraction,
) -> Fraction:
    """Evaluate exact rational strategy net P&L at underlying spot price `spot_q >= 0`."""
    payoff_q = Fraction(0)
    for rleg in rational_legs:
        if rleg.option_type == OptionType.CALL:
            intrinsic_q = spot_q - rleg.strike if spot_q > rleg.strike else Fraction(0)
        else:
            intrinsic_q = rleg.strike - spot_q if rleg.strike > spot_q else Fraction(0)
        if intrinsic_q > 0:
            payoff_q += rleg.direction_sign * rleg.units * intrinsic_q
    return payoff_q + cf0_q


def _regime_slope(
    rational_legs: tuple[_RationalLeg, ...],
    k_left: Fraction,
    k_right: Fraction,
) -> Fraction:
    """Compute exact rational derivative d(P&L)/dS on bounded interval [k_left, k_right]."""
    slope = Fraction(0)
    for rleg in rational_legs:
        if rleg.option_type == OptionType.CALL and rleg.strike <= k_left:
            slope += rleg.direction_sign * rleg.units
        elif rleg.option_type == OptionType.PUT and rleg.strike >= k_right:
            slope -= rleg.direction_sign * rleg.units
    return slope


def _asymptotic_upside_slope(rational_legs: tuple[_RationalLeg, ...]) -> Fraction:
    """Compute exact rational right-tail slope on [max_strike, +infinity)."""
    return sum(
        (
            rleg.direction_sign * rleg.units
            for rleg in rational_legs
            if rleg.option_type == OptionType.CALL
        ),
        start=Fraction(0),
    )


def calculate_exact_strategy_cash_flows(strategy: Strategy) -> ExactStrategyCashFlows:
    """Calculate exact rational per-leg and aggregate initial cash flows for a Strategy."""
    validate_strategy_for_expiry_payoff(strategy)
    rlegs = _build_rational_legs(strategy)
    leg_prems = tuple(rleg.signed_premium for rleg in rlegs)
    leg_costs = tuple(rleg.transaction_cost for rleg in rlegs)
    leg_cf0s = tuple(rleg.net_initial_cash_flow for rleg in rlegs)
    return ExactStrategyCashFlows(
        leg_premium_cash_flows=leg_prems,
        leg_transaction_costs=leg_costs,
        leg_net_initial_cash_flows=leg_cf0s,
        net_premium_cash_flow=sum(leg_prems, start=Fraction(0)),
        total_transaction_cost=sum(leg_costs, start=Fraction(0)),
        net_initial_cash_flow=sum(leg_cf0s, start=Fraction(0)),
    )


def calculate_exact_strategy_pnl_at_price(
    strategy: Strategy,
    expiry_price: Fraction | Decimal | int | str,
) -> Fraction:
    """Evaluate exact rational strategy net P&L at a non-negative underlying expiry price."""
    validate_strategy_for_expiry_payoff(strategy)
    if isinstance(expiry_price, Fraction):
        if expiry_price < 0:
            raise DomainValidationError(
                f"expiry_price cannot be negative (< 0); received {expiry_price}."
            )
        spot_q = expiry_price
    else:
        spot_q = Fraction(validate_non_negative_decimal(expiry_price, "expiry_price"))

    rlegs = _build_rational_legs(strategy)
    cf0_q = sum((rleg.net_initial_cash_flow for rleg in rlegs), start=Fraction(0))
    return _evaluate_exact_pnl(rlegs, cf0_q, spot_q)


def calculate_strategy_expiry_payoff(
    strategy: Strategy,
    expiry_price: Decimal | int | str,
) -> Decimal:
    """Calculate the aggregate signed expiry payoff of a Strategy at `expiry_price`.

    Delegates each leg's expiry payoff calculation directly to Phase 2's
    `calculate_contract_expiry_payoff` and sums in deterministic leg order (`0..n-1`)
    inside `calculation_decimal_context()`.
    """
    validate_strategy_for_expiry_payoff(strategy)
    spot = validate_non_negative_decimal(expiry_price, "expiry_price")
    with calculation_decimal_context():
        return sum(
            (
                calculate_contract_expiry_payoff(
                    contract=leg.contract,
                    expiry_price=spot,
                    quantity=leg.quantity,
                    direction=leg.direction,
                )
                for leg in strategy.legs
            ),
            start=_ZERO,
        )


def calculate_strategy_payoff_at_price(
    strategy: Strategy,
    expiry_price: Decimal | int | str,
    *,
    include_leg_payoffs: bool = True,
) -> StrategyPayoffPoint:
    """Calculate strategy expiry payoff and net P&L at a specific underlying expiry price.

    Follows the Phase 2 public Decimal convention per leg (`leg_expiry_payoff +
    leg.net_initial_cash_flow`) and aggregates in deterministic leg order (`0..n-1`)
    inside `calculation_decimal_context()`.
    """
    validate_strategy_for_expiry_payoff(strategy)
    if not isinstance(include_leg_payoffs, bool):
        raise DomainValidationError("include_leg_payoffs must be a boolean.")
    spot = validate_non_negative_decimal(expiry_price, "expiry_price")

    with calculation_decimal_context():
        total_expiry_payoff = _ZERO
        total_net_pnl = _ZERO
        leg_points: list[LegPayoffPoint] = []

        for idx, leg in enumerate(strategy.legs):
            leg_expiry_payoff = calculate_contract_expiry_payoff(
                contract=leg.contract,
                expiry_price=spot,
                quantity=leg.quantity,
                direction=leg.direction,
            )
            leg_net_pnl = leg_expiry_payoff + leg.net_initial_cash_flow
            total_expiry_payoff = total_expiry_payoff + leg_expiry_payoff
            total_net_pnl = total_net_pnl + leg_net_pnl

            if include_leg_payoffs:
                leg_points.append(
                    LegPayoffPoint(
                        leg_index=idx,
                        contract_id=leg.contract.contract_id,
                        expiry_price=spot,
                        expiry_payoff=leg_expiry_payoff,
                        net_pnl=leg_net_pnl,
                    )
                )

        return StrategyPayoffPoint(
            expiry_price=spot,
            expiry_payoff=total_expiry_payoff,
            net_pnl=total_net_pnl,
            leg_payoffs=tuple(leg_points) if include_leg_payoffs else (),
        )


def _coalesce_rational_break_even_segments(
    rlegs: tuple[_RationalLeg, ...],
    knots: tuple[Fraction, ...],
    knot_pnls: tuple[Fraction, ...],
    slope_inf: Fraction,
) -> tuple[_RawRationalSegment, ...]:
    """Extract and coalesce exact rational zero-P&L components over [0, +infinity)."""
    raw_segments: list[_RawRationalSegment] = []

    for idx in range(1, len(knots)):
        k_left = knots[idx - 1]
        k_right = knots[idx]
        y_left = knot_pnls[idx - 1]
        y_right = knot_pnls[idx]

        if y_left == 0 and y_right == 0:
            raw_segments.append(
                _RawRationalSegment(lower=k_left, upper=k_right, upper_unbounded=False)
            )
        elif y_left == 0:
            raw_segments.append(
                _RawRationalSegment(lower=k_left, upper=k_left, upper_unbounded=False)
            )
        elif y_right == 0:
            raw_segments.append(
                _RawRationalSegment(lower=k_right, upper=k_right, upper_unbounded=False)
            )
        elif (y_left < 0 < y_right) or (y_left > 0 > y_right):
            slope_q = _regime_slope(rlegs, k_left, k_right)
            root_q = k_left - (y_left / slope_q)
            raw_segments.append(
                _RawRationalSegment(lower=root_q, upper=root_q, upper_unbounded=False)
            )

    k_last = knots[-1]
    y_last = knot_pnls[-1]
    if y_last == 0 and slope_inf == 0:
        raw_segments.append(_RawRationalSegment(lower=k_last, upper=None, upper_unbounded=True))
    elif y_last == 0:
        raw_segments.append(_RawRationalSegment(lower=k_last, upper=k_last, upper_unbounded=False))
    elif (y_last < 0 and slope_inf > 0) or (y_last > 0 and slope_inf < 0):
        root_q = k_last - (y_last / slope_inf)
        raw_segments.append(_RawRationalSegment(lower=root_q, upper=root_q, upper_unbounded=False))

    coalesced: list[_RawRationalSegment] = []
    for seg in raw_segments:
        if coalesced and coalesced[-1].upper == seg.lower:
            coalesced[-1] = _RawRationalSegment(
                lower=coalesced[-1].lower,
                upper=seg.upper,
                upper_unbounded=seg.upper_unbounded,
            )
        else:
            coalesced.append(seg)

    return tuple(coalesced)


def _solve_break_even_with_coordinates(
    coalesced: tuple[_RawRationalSegment, ...],
    knot_pnls: tuple[Fraction, ...],
) -> tuple[StrategyBreakEvenResult, tuple[ExactPublicBreakEvenCoordinate, ...]]:
    """Convert coalesced rational BE segments into public Decimals and check collisions."""
    if len(coalesced) == 0:
        reason = (
            "Strategy net P&L is strictly negative across all non-negative underlying prices."
            if knot_pnls[0] < 0
            else "Strategy net P&L is strictly positive across all non-negative underlying prices."
        )
        return (
            StrategyBreakEvenResult(
                status=StrategyBreakEvenStatus.NONE,
                segments=(),
                reason=reason,
            ),
            (),
        )

    public_segments: list[StrategyBreakEvenSegment] = []
    coordinates: list[ExactPublicBreakEvenCoordinate] = []

    for seg in coalesced:
        if seg.upper_unbounded:
            low_dec = _fraction_to_decimal(seg.lower)
            is_exact = Fraction(low_dec) == seg.lower
            public_segments.append(
                StrategyBreakEvenSegment(
                    kind=BreakEvenStructureKind.INTERVAL,
                    lower_bound=low_dec,
                    upper_bound=None,
                    upper_unbounded=True,
                    is_exact=is_exact,
                )
            )
            coordinates.append(
                ExactPublicBreakEvenCoordinate(
                    exact_value=seg.lower,
                    public_decimal=low_dec,
                    is_exact=is_exact,
                )
            )
        elif seg.upper == seg.lower:
            price_dec = _fraction_to_decimal(seg.lower)
            is_exact = Fraction(price_dec) == seg.lower
            public_segments.append(
                StrategyBreakEvenSegment(
                    kind=BreakEvenStructureKind.POINT,
                    price=price_dec,
                    is_exact=is_exact,
                )
            )
            coordinates.append(
                ExactPublicBreakEvenCoordinate(
                    exact_value=seg.lower,
                    public_decimal=price_dec,
                    is_exact=is_exact,
                )
            )
        else:
            assert seg.upper is not None
            low_dec = _fraction_to_decimal(seg.lower)
            high_dec = _fraction_to_decimal(seg.upper)
            if high_dec <= low_dec:
                raise PayoffCalculationError(
                    "Analytical break-even interval endpoints collapse at "
                    "28-digit Decimal precision."
                )
            low_exact = Fraction(low_dec) == seg.lower
            high_exact = Fraction(high_dec) == seg.upper
            public_segments.append(
                StrategyBreakEvenSegment(
                    kind=BreakEvenStructureKind.INTERVAL,
                    lower_bound=low_dec,
                    upper_bound=high_dec,
                    upper_unbounded=False,
                    is_exact=low_exact and high_exact,
                )
            )
            coordinates.append(
                ExactPublicBreakEvenCoordinate(
                    exact_value=seg.lower,
                    public_decimal=low_dec,
                    is_exact=low_exact,
                )
            )
            coordinates.append(
                ExactPublicBreakEvenCoordinate(
                    exact_value=seg.upper,
                    public_decimal=high_dec,
                    is_exact=high_exact,
                )
            )

    for idx in range(len(public_segments) - 1):
        prev_seg = public_segments[idx]
        curr_seg = public_segments[idx + 1]
        prev_end: Decimal = (
            prev_seg.price  # type: ignore[assignment]
            if prev_seg.kind == BreakEvenStructureKind.POINT
            else prev_seg.upper_bound
        )
        if prev_end >= curr_seg.start_price:
            raise PayoffCalculationError(
                "Distinct analytical break-even segments collapse at 28-digit Decimal precision."
            )

    segments_tuple = tuple(public_segments)
    coords_tuple = tuple(coordinates)
    if any(s.kind == BreakEvenStructureKind.INTERVAL for s in segments_tuple):
        return (
            StrategyBreakEvenResult(
                status=StrategyBreakEvenStatus.INTERVAL,
                segments=segments_tuple,
                reason=(
                    "Strategy net P&L equals zero across at least one continuous "
                    "underlying price interval."
                ),
            ),
            coords_tuple,
        )
    if len(segments_tuple) == 1:
        return (
            StrategyBreakEvenResult(
                status=StrategyBreakEvenStatus.SINGLE_POINT,
                segments=segments_tuple,
            ),
            coords_tuple,
        )
    return (
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.MULTIPLE_POINTS,
            segments=segments_tuple,
        ),
        coords_tuple,
    )


def _solve_break_even_from_rational(
    rlegs: tuple[_RationalLeg, ...],
    knots: tuple[Fraction, ...],
    knot_pnls: tuple[Fraction, ...],
    slope_inf: Fraction,
) -> StrategyBreakEvenResult:
    """Solve all exact break-even roots and intervals over [0, +infinity) in Q."""
    coalesced = _coalesce_rational_break_even_segments(rlegs, knots, knot_pnls, slope_inf)
    result, _ = _solve_break_even_with_coordinates(coalesced, knot_pnls)
    return result


def calculate_exact_strategy_break_even_coordinates(
    strategy: Strategy,
) -> tuple[ExactPublicBreakEvenCoordinate, ...]:
    """Return collision-checked finite break-even coordinates with exactness provenance."""
    validate_strategy_for_expiry_payoff(strategy)
    rlegs = _build_rational_legs(strategy)
    cf0_q = sum((rleg.net_initial_cash_flow for rleg in rlegs), start=Fraction(0))
    knots = (Fraction(0), *sorted({rleg.strike for rleg in rlegs}))
    knot_pnls = tuple(_evaluate_exact_pnl(rlegs, cf0_q, k) for k in knots)
    slope_inf = _asymptotic_upside_slope(rlegs)
    coalesced = _coalesce_rational_break_even_segments(rlegs, knots, knot_pnls, slope_inf)
    _, coordinates = _solve_break_even_with_coordinates(coalesced, knot_pnls)
    return coordinates


def calculate_strategy_break_even(strategy: Strategy) -> StrategyBreakEvenResult:
    """Analytically compute all break-even points and intervals over [0, +infinity)."""
    validate_strategy_for_expiry_payoff(strategy)
    rlegs = _build_rational_legs(strategy)
    cf0_q = sum((rleg.net_initial_cash_flow for rleg in rlegs), start=Fraction(0))
    knots = (Fraction(0), *sorted({rleg.strike for rleg in rlegs}))
    knot_pnls = tuple(_evaluate_exact_pnl(rlegs, cf0_q, k) for k in knots)
    slope_inf = _asymptotic_upside_slope(rlegs)
    return _solve_break_even_from_rational(rlegs, knots, knot_pnls, slope_inf)


def calculate_strategy_max_profit(strategy: Strategy) -> PayoffBound:
    """Identify the maximum attainable signed net P&L over S_T in [0, +infinity)."""
    validate_strategy_for_expiry_payoff(strategy)
    rlegs = _build_rational_legs(strategy)
    slope_inf = _asymptotic_upside_slope(rlegs)
    if slope_inf > 0:
        return PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None)

    cf0_q = sum((rleg.net_initial_cash_flow for rleg in rlegs), start=Fraction(0))
    knots = (Fraction(0), *sorted({rleg.strike for rleg in rlegs}))
    max_pnl_q = max(_evaluate_exact_pnl(rlegs, cf0_q, k) for k in knots)
    return PayoffBound(status=BoundStatus.FINITE, net_pnl=_fraction_to_decimal(max_pnl_q))


def calculate_strategy_max_loss(strategy: Strategy) -> PayoffBound:
    """Identify the minimum attainable signed net P&L (maximum loss) over [0, +infinity)."""
    validate_strategy_for_expiry_payoff(strategy)
    rlegs = _build_rational_legs(strategy)
    slope_inf = _asymptotic_upside_slope(rlegs)
    if slope_inf < 0:
        return PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None)

    cf0_q = sum((rleg.net_initial_cash_flow for rleg in rlegs), start=Fraction(0))
    knots = (Fraction(0), *sorted({rleg.strike for rleg in rlegs}))
    min_pnl_q = min(_evaluate_exact_pnl(rlegs, cf0_q, k) for k in knots)
    return PayoffBound(status=BoundStatus.FINITE, net_pnl=_fraction_to_decimal(min_pnl_q))


def analyze_strategy_payoff(strategy: Strategy) -> StrategyPayoffReport:
    """Produce a complete analytical expiry payoff report for a European Strategy."""
    expiration_date = validate_strategy_for_expiry_payoff(strategy)
    rlegs = _build_rational_legs(strategy)

    net_prem_q = sum((rleg.signed_premium for rleg in rlegs), start=Fraction(0))
    total_cost_q = sum((rleg.transaction_cost for rleg in rlegs), start=Fraction(0))
    cf0_q = sum((rleg.net_initial_cash_flow for rleg in rlegs), start=Fraction(0))

    knots = (Fraction(0), *sorted({rleg.strike for rleg in rlegs}))
    knot_pnls = tuple(_evaluate_exact_pnl(rlegs, cf0_q, k) for k in knots)
    slope_inf = _asymptotic_upside_slope(rlegs)

    break_even = _solve_break_even_from_rational(rlegs, knots, knot_pnls, slope_inf)
    max_profit = (
        PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None)
        if slope_inf > 0
        else PayoffBound(status=BoundStatus.FINITE, net_pnl=_fraction_to_decimal(max(knot_pnls)))
    )
    max_loss = (
        PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None)
        if slope_inf < 0
        else PayoffBound(status=BoundStatus.FINITE, net_pnl=_fraction_to_decimal(min(knot_pnls)))
    )

    return StrategyPayoffReport(
        strategy_id=strategy.strategy_id,
        name=strategy.name,
        underlying_asset_id=strategy.underlying_asset_id,
        currency=strategy.currency,
        expiration_date=expiration_date,
        leg_count=len(strategy.legs),
        has_uniform_multiplier=strategy.has_uniform_multiplier,
        net_premium_cash_flow=_fraction_to_decimal(net_prem_q),
        total_transaction_cost=_fraction_to_decimal(total_cost_q),
        net_initial_cash_flow=_fraction_to_decimal(cf0_q),
        asymptotic_upside_slope=_fraction_to_decimal(slope_inf),
        break_even=break_even,
        max_profit=max_profit,
        max_loss=max_loss,
        series=(),
    )
