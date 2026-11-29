"""Core Options Payoff Engine for individual European-style option contracts and positions.

Implements deterministic, isolated-Decimal expiry payoff, net P&L, break-even, maximum
profit/loss, unlimited exposure classification, and price-grid evaluation without
any dependency on UI or infrastructure layers.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from core.enums import (
    BoundStatus,
    BreakEvenStatus,
    ExerciseStyle,
    Moneyness,
    OptionType,
    PositionDirection,
)
from core.exceptions import DomainValidationError, UnsupportedContractError
from core.models.option import OptionContract
from core.models.payoff import (
    BreakEvenResult,
    PayoffBound,
    PayoffPoint,
    PositionPayoffReport,
)
from core.models.position import OptionPosition
from core.validators import (
    CALCULATION_DECIMAL_PRECISION,
    calculation_decimal_context,
    validate_non_negative_decimal,
    validate_positive_decimal,
)

__all__ = [
    "CALCULATION_DECIMAL_PRECISION",
    "analyze_position_payoff",
    "calculate_break_even",
    "calculate_contract_expiry_payoff",
    "calculate_intrinsic_value_per_unit",
    "calculate_max_loss",
    "calculate_max_profit",
    "calculate_payoff_range",
    "calculate_payoff_series",
    "calculate_position_payoff_at_price",
    "classify_expiry_moneyness",
    "generate_price_grid",
    "validate_european_contract",
]

_ZERO = Decimal("0.00")
_calculation_decimal_context = calculation_decimal_context


def validate_european_contract(contract: OptionContract) -> None:
    """Verify that an OptionContract uses European exercise style.

    Raises:
        DomainValidationError: If `contract` is not a valid `OptionContract`.
        UnsupportedContractError: If `contract.exercise_style` is not `EUROPEAN`.
    """
    if not isinstance(contract, OptionContract):
        raise DomainValidationError("contract must be an OptionContract instance.")
    if contract.exercise_style != ExerciseStyle.EUROPEAN:
        raise UnsupportedContractError(
            f"Core expiry payoff engine supports only EUROPEAN option contracts; "
            f"received exercise_style='{contract.exercise_style}'."
        )


def _validate_position_input(position: OptionPosition) -> None:
    """Verify that `position` is an OptionPosition with a European OptionContract."""
    if not isinstance(position, OptionPosition):
        raise DomainValidationError("position must be an OptionPosition instance.")
    validate_european_contract(position.contract)


def classify_expiry_moneyness(
    option_type: OptionType,
    strike_price: Decimal | int | str,
    expiry_price: Decimal | int | str,
) -> Moneyness:
    """Classify an option as ITM, ATM, or OTM at a given underlying expiration price."""
    if not isinstance(option_type, OptionType):
        raise DomainValidationError("option_type must be an OptionType enum member.")
    strike = validate_positive_decimal(strike_price, "strike_price")
    spot = validate_non_negative_decimal(expiry_price, "expiry_price")

    if spot == strike:
        return Moneyness.ATM
    if option_type == OptionType.CALL:
        return Moneyness.ITM if spot > strike else Moneyness.OTM
    return Moneyness.ITM if spot < strike else Moneyness.OTM


def calculate_intrinsic_value_per_unit(
    option_type: OptionType,
    strike_price: Decimal | int | str,
    expiry_price: Decimal | int | str,
) -> Decimal:
    """Calculate the non-negative per-unit intrinsic value of an option at expiration.

    Formulas:
    - CALL: `max(expiry_price - strike_price, 0)`
    - PUT:  `max(strike_price - expiry_price, 0)`
    """
    if not isinstance(option_type, OptionType):
        raise DomainValidationError("option_type must be an OptionType enum member.")
    strike = validate_positive_decimal(strike_price, "strike_price")
    spot = validate_non_negative_decimal(expiry_price, "expiry_price")

    with _calculation_decimal_context():
        diff = (spot - strike) if option_type == OptionType.CALL else (strike - spot)
        if diff <= Decimal("0"):
            return _ZERO
        return diff


def calculate_contract_expiry_payoff(
    contract: OptionContract,
    expiry_price: Decimal | int | str,
    quantity: Decimal | int | str = Decimal("1"),
    direction: PositionDirection = PositionDirection.LONG,
) -> Decimal:
    """Calculate the signed terminal payoff of an OptionContract at expiration.

    For a LONG position:
        `expiry_payoff = +intrinsic_value * quantity * multiplier`
    For a SHORT position:
        `expiry_payoff = -intrinsic_value * quantity * multiplier`
    """
    validate_european_contract(contract)
    if not isinstance(direction, PositionDirection):
        raise DomainValidationError("direction must be a PositionDirection enum member.")
    qty = validate_positive_decimal(quantity, "quantity")
    intrinsic = calculate_intrinsic_value_per_unit(
        option_type=contract.option_type,
        strike_price=contract.strike_price,
        expiry_price=expiry_price,
    )
    with _calculation_decimal_context():
        gross_payoff = intrinsic * qty * contract.multiplier
        if gross_payoff == Decimal("0"):
            return gross_payoff
        return gross_payoff if direction == PositionDirection.LONG else gross_payoff.copy_negate()


def calculate_position_payoff_at_price(
    position: OptionPosition,
    expiry_price: Decimal | int | str,
) -> PayoffPoint:
    """Calculate expiry payoff, gross obligation, and net P&L for an OptionPosition.

    Uses Phase 1's `position.net_initial_cash_flow` (`signed_premium_cash_flow - transaction_cost`)
    so direction signs are never applied twice and transaction costs always reduce net P&L.
    """
    _validate_position_input(position)
    spot = validate_non_negative_decimal(expiry_price, "expiry_price")
    contract = position.contract

    intrinsic = calculate_intrinsic_value_per_unit(
        option_type=contract.option_type,
        strike_price=contract.strike_price,
        expiry_price=spot,
    )
    with _calculation_decimal_context():
        gross_payoff = intrinsic * position.quantity * contract.multiplier
        if gross_payoff == Decimal("0"):
            expiry_payoff = gross_payoff
        else:
            expiry_payoff = (
                gross_payoff
                if position.direction == PositionDirection.LONG
                else gross_payoff.copy_negate()
            )
        net_pnl = expiry_payoff + position.net_initial_cash_flow
        moneyness = classify_expiry_moneyness(
            option_type=contract.option_type,
            strike_price=contract.strike_price,
            expiry_price=spot,
        )
        return PayoffPoint(
            expiry_price=spot,
            intrinsic_value_per_unit=intrinsic,
            gross_payoff=gross_payoff,
            expiry_payoff=expiry_payoff,
            net_pnl=net_pnl,
            moneyness=moneyness,
        )


def generate_price_grid(
    min_price: Decimal | int | str,
    max_price: Decimal | int | str,
    steps: int = 101,
) -> tuple[Decimal, ...]:
    """Generate an evenly spaced sequence of non-negative underlying expiry prices.

    Args:
        min_price: Lower bound of the underlying price grid ($\\ge 0$).
        max_price: Upper bound of the underlying price grid ($> \\text{min\\_price}$).
        steps: Number of grid points inclusive of endpoints ($\\ge 2$, $\\le 10000$).
    """
    low = validate_non_negative_decimal(min_price, "min_price")
    high = validate_non_negative_decimal(max_price, "max_price")
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise DomainValidationError("steps must be an integer.")
    if steps < 2 or steps > 10000:
        raise DomainValidationError("steps must be between 2 and 10000 inclusive.")
    if high <= low:
        raise DomainValidationError(
            f"max_price ({high}) must be strictly greater than min_price ({low})."
        )

    with _calculation_decimal_context():
        span = high - low
        intervals = Decimal(steps - 1)
        points: list[Decimal] = []
        for idx in range(steps):
            if idx == 0:
                points.append(low)
            elif idx == steps - 1:
                points.append(high)
            else:
                points.append(low + (span * Decimal(idx)) / intervals)
        return tuple(points)


def calculate_payoff_series(
    position: OptionPosition,
    expiry_prices: Sequence[Decimal | int | str],
) -> tuple[PayoffPoint, ...]:
    """Evaluate option position expiry payoff and net P&L across an explicit sequence of prices."""
    _validate_position_input(position)
    if not isinstance(expiry_prices, Sequence) or isinstance(expiry_prices, (str, bytes)):
        raise DomainValidationError("expiry_prices must be a sequence of numeric price values.")
    if len(expiry_prices) == 0:
        raise DomainValidationError("expiry_prices must contain at least one expiry price.")
    return tuple(calculate_position_payoff_at_price(position, price) for price in expiry_prices)


def calculate_payoff_range(
    position: OptionPosition,
    min_price: Decimal | int | str,
    max_price: Decimal | int | str,
    steps: int = 101,
) -> tuple[PayoffPoint, ...]:
    """Evaluate option position expiry payoff and net P&L across a configurable price grid."""
    _validate_position_input(position)
    grid = generate_price_grid(min_price=min_price, max_price=max_price, steps=steps)
    return calculate_payoff_series(position=position, expiry_prices=grid)


def calculate_break_even(position: OptionPosition) -> BreakEvenResult:
    """Calculate the break-even underlying price or range ($S_T \\ge 0$) at expiration.

    Outcomes:
    - `BreakEvenStatus.RANGE`: When `net_initial_cash_flow == 0` (either zero premium and
      zero transaction cost, or a short position where gross premium equals transaction cost).
      For calls, the break-even set is $[0, K]$; for puts, the break-even set is $[K, \\infty)$.
    - `BreakEvenStatus.UNIQUE`: A single finite break-even root $S_T^* \\ge 0$ exists.
    - `BreakEvenStatus.UNREACHABLE`: No non-negative underlying price $S_T \\ge 0$ can
      achieve zero net P&L.
    """
    _validate_position_input(position)
    contract = position.contract
    strike = contract.strike_price

    with _calculation_decimal_context():
        total_units = position.quantity * contract.multiplier
        cf0 = position.net_initial_cash_flow

        if cf0 == Decimal("0"):
            if contract.option_type == OptionType.CALL:
                return BreakEvenResult(
                    status=BreakEvenStatus.RANGE,
                    break_even_price=None,
                    lower_bound=_ZERO,
                    upper_bound=strike,
                    upper_unbounded=False,
                    reason=(
                        f"Net initial cash flow is zero; call position breaks even across "
                        f"the closed underlying price interval [0.00, {strike}]."
                    ),
                )
            return BreakEvenResult(
                status=BreakEvenStatus.RANGE,
                break_even_price=None,
                lower_bound=strike,
                upper_bound=None,
                upper_unbounded=True,
                reason=(
                    f"Net initial cash flow is zero; put position breaks even across "
                    f"the unbounded underlying price interval [{strike}, infinity)."
                ),
            )

        if position.direction == PositionDirection.LONG:
            # For LONG positions with cf0 != 0, cf0 = -(total_entry_premium + transaction_cost) < 0
            unit_cost = (-cf0) / total_units
            if contract.option_type == OptionType.CALL:
                be_price = strike + unit_cost
                return BreakEvenResult(status=BreakEvenStatus.UNIQUE, break_even_price=be_price)

            # Long Put: S_T* = K - unit_cost; requires S_T* >= 0
            be_price = strike - unit_cost
            if be_price < Decimal("0"):
                return BreakEvenResult(
                    status=BreakEvenStatus.UNREACHABLE,
                    break_even_price=None,
                    reason=(
                        "Long put total cost per unit (entry premium plus transaction costs) "
                        "exceeds the strike price; position cannot break even at any S_T >= 0."
                    ),
                )
            return BreakEvenResult(status=BreakEvenStatus.UNIQUE, break_even_price=be_price)

        # SHORT positions with cf0 != 0: cf0 = total_entry_premium - transaction_cost
        if cf0 < Decimal("0"):
            return BreakEvenResult(
                status=BreakEvenStatus.UNREACHABLE,
                break_even_price=None,
                reason=(
                    "Short position transaction costs exceed gross entry premium received; "
                    "net initial cash flow is negative so maximum possible P&L is below zero."
                ),
            )

        unit_credit = cf0 / total_units
        if contract.option_type == OptionType.CALL:
            be_price = strike + unit_credit
            return BreakEvenResult(status=BreakEvenStatus.UNIQUE, break_even_price=be_price)

        # Short Put: S_T* = K - unit_credit; requires S_T* >= 0
        be_price = strike - unit_credit
        if be_price < Decimal("0"):
            return BreakEvenResult(
                status=BreakEvenStatus.UNREACHABLE,
                break_even_price=None,
                reason=(
                    "Short put net credit per unit exceeds the strike price; "
                    "position remains profitable even at S_T = 0."
                ),
            )
        return BreakEvenResult(status=BreakEvenStatus.UNIQUE, break_even_price=be_price)


def calculate_max_profit(position: OptionPosition) -> PayoffBound:
    """Identify the maximum attainable net P&L for an OptionPosition over $S_T \\in [0, \\infty)$.

    - Long Call: `BoundStatus.UNLIMITED` (`net_pnl=None`).
    - Short Call: `BoundStatus.FINITE` at $S_T \\le K$ (`net_pnl = net_initial_cash_flow`,
      which is negative when transaction costs exceed gross premium received).
    - Long Put: `BoundStatus.FINITE` at $S_T = 0$
      (`net_pnl = K * quantity * multiplier + net_initial_cash_flow`, which is negative
      when total entry cost per unit exceeds the strike price).
    - Short Put: `BoundStatus.FINITE` at $S_T \\ge K$ (`net_pnl = net_initial_cash_flow`).
    """
    _validate_position_input(position)
    contract = position.contract

    if position.direction == PositionDirection.LONG and contract.option_type == OptionType.CALL:
        return PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None)

    with _calculation_decimal_context():
        cf0 = position.net_initial_cash_flow
        if position.direction == PositionDirection.LONG and contract.option_type == OptionType.PUT:
            max_gross_payoff = contract.strike_price * position.quantity * contract.multiplier
            best_net_pnl = max_gross_payoff + cf0
            return PayoffBound(status=BoundStatus.FINITE, net_pnl=best_net_pnl)

        # SHORT Call (at S_T <= K) and SHORT Put (at S_T >= K) achieve max P&L = cf0
        return PayoffBound(status=BoundStatus.FINITE, net_pnl=cf0)


def calculate_max_loss(position: OptionPosition) -> PayoffBound:
    """Identify the minimum attainable net P&L (maximum loss) over $S_T \\in [0, \\infty)$.

    - Long Call: `BoundStatus.FINITE` at $S_T \\le K$ (`net_pnl = net_initial_cash_flow <= 0`).
    - Short Call: `BoundStatus.UNLIMITED` as $S_T \\to \\infty$ (`net_pnl=None`).
    - Long Put: `BoundStatus.FINITE` at $S_T \\ge K$ (`net_pnl = net_initial_cash_flow <= 0`).
    - Short Put: `BoundStatus.FINITE` at $S_T = 0$
      (`net_pnl = net_initial_cash_flow - K * quantity * multiplier`, which is positive
      when net initial credit per unit exceeds the strike price).
    """
    _validate_position_input(position)
    contract = position.contract

    if position.direction == PositionDirection.SHORT and contract.option_type == OptionType.CALL:
        return PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None)

    with _calculation_decimal_context():
        cf0 = position.net_initial_cash_flow
        if position.direction == PositionDirection.SHORT and contract.option_type == OptionType.PUT:
            max_obligation = contract.strike_price * position.quantity * contract.multiplier
            worst_net_pnl = cf0 - max_obligation
            return PayoffBound(status=BoundStatus.FINITE, net_pnl=worst_net_pnl)

        # LONG Call (S_T <= K) and LONG Put (S_T >= K) achieve worst P&L = cf0
        return PayoffBound(status=BoundStatus.FINITE, net_pnl=cf0)


def analyze_position_payoff(
    position: OptionPosition,
    expiry_prices: Sequence[Decimal | int | str] | None = None,
) -> PositionPayoffReport:
    """Produce a comprehensive expiry payoff report for a single European OptionPosition."""
    _validate_position_input(position)
    with _calculation_decimal_context():
        series: tuple[PayoffPoint, ...] = (
            calculate_payoff_series(position, expiry_prices) if expiry_prices is not None else ()
        )
        return PositionPayoffReport(
            position_id=position.position_id,
            contract_id=position.contract.contract_id,
            option_type=position.contract.option_type,
            direction=position.direction,
            currency=position.currency,
            net_initial_cash_flow=position.net_initial_cash_flow,
            break_even=calculate_break_even(position),
            max_profit=calculate_max_profit(position),
            max_loss=calculate_max_loss(position),
            series=series,
        )
