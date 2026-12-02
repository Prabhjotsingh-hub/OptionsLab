"""Deterministic Strategy Price Grid & Payoff Series Engine (Phase 3 Step 3).

Provides deterministic Decimal underlying-price grid construction (uniform custom grids,
automatic strategy-derived grids with critical strike/break-even inclusion, and validated
explicit price sequences) alongside atomic strategy payoff-series evaluation built strictly
on Step 2 (`core/strategy_payoff.py`) and Phase 2 (`core/payoff.py`) primitives.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from core.enums import GridGenerationMode
from core.exceptions import DomainValidationError, PayoffCalculationError
from core.models.price_grid import (
    MAX_BASE_GRID_POINTS,
    MAX_TOTAL_GRID_POINTS,
    MIN_GRID_POINTS,
    CriticalPricePoint,
    PriceGrid,
)
from core.models.strategy import Strategy
from core.models.strategy_payoff import StrategyPayoffPoint
from core.payoff import generate_price_grid
from core.strategy_payoff import (
    ExactPublicBreakEvenCoordinate,
    calculate_exact_strategy_break_even_coordinates,
    calculate_strategy_payoff_at_price,
    validate_strategy_for_expiry_payoff,
)
from core.validators import calculation_decimal_context, validate_non_negative_decimal

__all__ = [
    "MAX_BASE_GRID_POINTS",
    "MAX_TOTAL_GRID_POINTS",
    "MIN_GRID_POINTS",
    "build_strategy_price_grid",
    "calculate_strategy_payoff_range",
    "calculate_strategy_payoff_series",
    "compute_automatic_price_bounds",
    "generate_uniform_price_grid",
    "validate_explicit_price_sequence",
]

_ZERO = Decimal("0.00")
_AUTO_SPAN_EXTENSION_FACTOR = Decimal("0.25")
_AUTO_SCALE_EXTENSION_FACTOR = Decimal("0.20")
_MIN_NON_ZERO_FALLBACK_EXTENSION = Decimal("1.00")


@dataclass
class _CriticalFlagAccumulator:
    """Mutable builder helper used locally before freezing into CriticalPricePoint."""

    price: Decimal
    exact_value: Fraction
    is_strike: bool = False
    is_break_even: bool = False
    is_zero_bound: bool = False
    is_exact: bool = True


def _validate_steps_parameter(steps: object) -> int:
    """Validate base grid step count in [MIN_GRID_POINTS, MAX_BASE_GRID_POINTS]."""
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise DomainValidationError("steps must be an integer.")
    if steps < MIN_GRID_POINTS or steps > MAX_BASE_GRID_POINTS:
        raise DomainValidationError(
            f"steps must be between {MIN_GRID_POINTS} and {MAX_BASE_GRID_POINTS} inclusive; "
            f"received {steps}."
        )
    return steps


def generate_uniform_price_grid(
    min_price: Decimal | int | str,
    max_price: Decimal | int | str,
    steps: int = 101,
) -> PriceGrid:
    """Generate a deterministic, evenly spaced underlying price grid using Decimal arithmetic.

    Rules for bounds and single-point grids:
    - `min_price >= 0` and `max_price >= min_price`.
    - `1 <= steps <= MAX_BASE_GRID_POINTS` (`10_000`).
    - When `min_price == max_price`, `steps == 1` is required and returns `(min_price,)`;
      `steps > 1` is rejected because an evenly spaced multi-point grid cannot be strictly
      ascending on zero width.
    - When `min_price < max_price`, `steps >= 2` is required and returns `steps` strictly
      ascending prices inclusive of both `min_price` and `max_price`.
    """
    low = validate_non_negative_decimal(min_price, "min_price")
    high = validate_non_negative_decimal(max_price, "max_price")
    step_count = _validate_steps_parameter(steps)

    if high < low:
        raise DomainValidationError(f"max_price ({high}) cannot be less than min_price ({low}).")

    if low == high:
        if step_count != 1:
            raise DomainValidationError(
                f"max_price ({high}) equals min_price ({low}); a multi-point grid "
                f"(steps={step_count}) cannot be strictly ascending on equal bounds "
                f"(use steps=1 for a single-point grid)."
            )
        return PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=low,
            max_price=high,
            base_point_count=1,
            prices=(low,),
            critical_points=(),
        )

    if step_count == 1:
        raise DomainValidationError(
            "steps == 1 is valid only when min_price == max_price; at least 2 points are "
            "required when min_price < max_price."
        )

    points = generate_price_grid(min_price=low, max_price=high, steps=step_count)
    for idx in range(1, len(points)):
        if points[idx] <= points[idx - 1]:
            raise PayoffCalculationError(
                "Requested bounds and step count collapse into non-ascending values at "
                "28-digit Decimal precision."
            )

    return PriceGrid(
        mode=GridGenerationMode.CUSTOM,
        min_price=low,
        max_price=high,
        base_point_count=step_count,
        prices=points,
        critical_points=(),
    )


def validate_explicit_price_sequence(
    expiry_prices: Sequence[Decimal | int | str],
) -> PriceGrid:
    """Validate an explicit caller-supplied strictly ascending sequence of underlying prices.

    Contract:
    - Does NOT silently sort or deduplicate unsorted/duplicate inputs.
    - Rejects non-sequences, `str`/`bytes`, empty sequences, and lengths exceeding
      `MAX_TOTAL_GRID_POINTS` (`10_500`).
    - Rejects `bool`, `float`, `NaN`, `Infinity`, and negative prices.
    - Rejects duplicate and descending prices; preserves exact input `Decimal` values.
    """
    if not isinstance(expiry_prices, Sequence) or isinstance(expiry_prices, (str, bytes)):
        raise DomainValidationError("expiry_prices must be a sequence of underlying price values.")
    total = len(expiry_prices)
    if total == 0:
        raise DomainValidationError("expiry_prices must contain at least one underlying price.")
    if total > MAX_TOTAL_GRID_POINTS:
        raise DomainValidationError(
            f"Explicit expiry_prices length ({total}) exceeds maximum allowed grid size "
            f"({MAX_TOTAL_GRID_POINTS})."
        )

    validated: list[Decimal] = []
    for idx, raw_price in enumerate(expiry_prices):
        price = validate_non_negative_decimal(raw_price, f"expiry_prices[{idx}]")
        if idx > 0:
            prev_price = validated[idx - 1]
            if price == prev_price:
                raise DomainValidationError(
                    f"expiry_prices contains duplicate price ({price}) at index {idx}."
                )
            if price < prev_price:
                raise DomainValidationError(
                    f"expiry_prices must be strictly ascending; expiry_prices[{idx}] ({price}) "
                    f"is less than previous price ({prev_price})."
                )
        validated.append(price)

    prices_tuple = tuple(validated)
    return PriceGrid(
        mode=GridGenerationMode.EXPLICIT,
        min_price=prices_tuple[0],
        max_price=prices_tuple[-1],
        base_point_count=total,
        prices=prices_tuple,
        critical_points=(),
    )


def _extract_finite_break_even_coordinates(
    strategy: Strategy,
) -> tuple[ExactPublicBreakEvenCoordinate, ...]:
    """Return collision-checked finite break-even coordinates from Step 2.

    Upper-unbounded interval infinity endpoints are intentionally excluded so no synthetic
    coordinate is ever invented. Raises `PayoffCalculationError` if distinct exact
    rational break-even points or bounded interval endpoints collapse at 28-digit Decimal
    precision.
    """
    return calculate_exact_strategy_break_even_coordinates(strategy)


def compute_automatic_price_bounds(strategy: Strategy) -> tuple[Decimal, Decimal]:
    """Compute deterministic non-negative `(min_price, max_price)` bounds from a Strategy.

    Methodology:
    - Validates `strategy` via `validate_strategy_for_expiry_payoff(strategy)` first.
    - Combines all unique strategy strike prices and all finite break-even coordinates
      (discrete roots, bounded interval endpoints, and finite lower bounds of unbounded
      intervals) to form reference extrema `[P_min, P_max]`.
    - Computes a deterministic positive margin inside `calculation_decimal_context()`:
      `M = max((P_max - P_min) * 0.25, P_max * 0.20)`.
    - Sets `min_price = max(0.00, P_min - M)` and `max_price = P_max + M`, ensuring
      `0 <= min_price < max_price`.
    """
    validate_strategy_for_expiry_payoff(strategy)
    be_coords = _extract_finite_break_even_coordinates(strategy)
    ref_prices: list[Decimal] = list(strategy.unique_strikes)
    ref_prices.extend(coord.public_decimal for coord in be_coords)

    with calculation_decimal_context():
        p_min = min(ref_prices)
        p_max = max(ref_prices)
        span = p_max - p_min
        margin = max(
            span * _AUTO_SPAN_EXTENSION_FACTOR,
            p_max * _AUTO_SCALE_EXTENSION_FACTOR,
        )
        raw_low = p_min - margin
        low = _ZERO if raw_low <= Decimal("0") else raw_low
        high = p_max + margin
        return low, high


def _resolve_custom_bounds_and_grid(
    strategy: Strategy,
    min_price: Decimal | int | str | None,
    max_price: Decimal | int | str | None,
    step_count: int,
) -> tuple[GridGenerationMode, Decimal, Decimal]:
    """Resolve validated `(mode, low, high)` from optional caller-supplied bounds."""
    if min_price is None and max_price is None:
        if step_count == 1:
            raise DomainValidationError(
                "Automatic strategy price grid bounds span a non-degenerate range [low, high]; "
                "steps must be >= 2 (supply equal min_price and max_price with steps=1 for a "
                "single-point grid)."
            )
        auto_low, auto_high = compute_automatic_price_bounds(strategy)
        return GridGenerationMode.AUTO, auto_low, auto_high

    if min_price is not None and max_price is not None:
        low = validate_non_negative_decimal(min_price, "min_price")
        high = validate_non_negative_decimal(max_price, "max_price")
        return GridGenerationMode.CUSTOM, low, high

    if step_count == 1:
        raise DomainValidationError(
            "steps == 1 requires both min_price and max_price to be provided and equal."
        )

    auto_low, auto_high = compute_automatic_price_bounds(strategy)
    if min_price is not None:
        low = validate_non_negative_decimal(min_price, "min_price")
        with calculation_decimal_context():
            extension = max(
                (auto_high - auto_low) * _AUTO_SPAN_EXTENSION_FACTOR,
                low * _AUTO_SCALE_EXTENSION_FACTOR,
                _MIN_NON_ZERO_FALLBACK_EXTENSION,
            )
            high = max(auto_high, low + extension)
        return GridGenerationMode.CUSTOM, low, high

    # max_price is not None and min_price is None
    high = validate_non_negative_decimal(max_price, "max_price")
    if high == Decimal("0"):
        raise DomainValidationError(
            "max_price (0) cannot form a multi-point grid without min_price == 0 and steps == 1."
        )
    low = auto_low if auto_low < high else _ZERO
    return GridGenerationMode.CUSTOM, low, high


def _register_critical_point(
    registry: dict[Decimal, _CriticalFlagAccumulator],
    price: Decimal,
    exact_value: Fraction,
    *,
    is_strike: bool = False,
    is_break_even: bool = False,
    is_zero_bound: bool = False,
    is_exact: bool = True,
) -> None:
    """Record or merge critical-coordinate provenance at a Decimal price key.

    Raises `PayoffCalculationError` if two mathematically distinct exact rational
    coordinates collapse into the same 28-digit public Decimal coordinate.
    """
    acc = registry.get(price)
    if acc is None:
        registry[price] = _CriticalFlagAccumulator(
            price=price,
            exact_value=exact_value,
            is_strike=is_strike,
            is_break_even=is_break_even,
            is_zero_bound=is_zero_bound,
            is_exact=is_exact,
        )
        return
    if acc.exact_value != exact_value:
        raise PayoffCalculationError(
            f"Distinct exact rational critical coordinates ({acc.exact_value} and {exact_value}) "
            f"collapse to the same 28-digit Decimal coordinate ({price})."
        )
    acc.is_strike = acc.is_strike or is_strike
    acc.is_break_even = acc.is_break_even or is_break_even
    acc.is_zero_bound = acc.is_zero_bound or is_zero_bound
    acc.is_exact = acc.is_exact and is_exact


def build_strategy_price_grid(
    strategy: Strategy,
    min_price: Decimal | int | str | None = None,
    max_price: Decimal | int | str | None = None,
    steps: int = 101,
    *,
    include_strikes: bool = True,
    include_break_evens: bool = True,
    include_zero: bool = True,
) -> PriceGrid:
    """Build a deterministic, duplicate-free PriceGrid tailored to a compatible Strategy.

    Validates strategy compatibility before computing any bounds or coordinates, then
    generates a uniform base grid and merges any in-range critical coordinates requested
    (unique strikes, finite break-even coordinates, and zero bound) without ever silently
    dropping or truncating critical coordinates.
    """
    validate_strategy_for_expiry_payoff(strategy)
    for flag, flag_name in (
        (include_strikes, "include_strikes"),
        (include_break_evens, "include_break_evens"),
        (include_zero, "include_zero"),
    ):
        if not isinstance(flag, bool):
            raise DomainValidationError(f"{flag_name} must be a boolean.")

    step_count = _validate_steps_parameter(steps)
    mode, low, high = _resolve_custom_bounds_and_grid(
        strategy=strategy,
        min_price=min_price,
        max_price=max_price,
        step_count=step_count,
    )
    base_grid = generate_uniform_price_grid(min_price=low, max_price=high, steps=step_count)

    critical_registry: dict[Decimal, _CriticalFlagAccumulator] = {}

    if include_zero and low == Decimal("0"):
        _register_critical_point(
            critical_registry,
            base_grid.prices[0],
            Fraction(0),
            is_zero_bound=True,
            is_exact=True,
        )

    if include_strikes:
        for strike in strategy.unique_strikes:
            if low <= strike <= high:
                _register_critical_point(
                    critical_registry,
                    strike,
                    Fraction(strike),
                    is_strike=True,
                    is_exact=True,
                )

    if include_break_evens:
        for coord in _extract_finite_break_even_coordinates(strategy):
            if low <= coord.public_decimal <= high:
                _register_critical_point(
                    critical_registry,
                    coord.public_decimal,
                    coord.exact_value,
                    is_break_even=True,
                    is_exact=coord.is_exact,
                )

    # Deduplicate by Decimal value, preserving base grid endpoints/points when numeric values tie.
    merged_set: set[Decimal] = set(base_grid.prices)
    merged_set.update(critical_registry.keys())

    if len(merged_set) > MAX_TOTAL_GRID_POINTS:
        raise DomainValidationError(
            f"Merged strategy price grid size ({len(merged_set)}) exceeds maximum allowed limit "
            f"({MAX_TOTAL_GRID_POINTS}); reduce steps or narrow the price bounds rather than "
            f"omitting critical coordinates."
        )

    merged_prices = tuple(sorted(merged_set))
    base_price_by_value: dict[Decimal, Decimal] = {p: p for p in base_grid.prices}
    critical_points = tuple(
        CriticalPricePoint(
            price=base_price_by_value.get(acc.price, acc.price),
            is_strike=acc.is_strike,
            is_break_even=acc.is_break_even,
            is_zero_bound=acc.is_zero_bound,
            is_exact=acc.is_exact,
        )
        for acc in (critical_registry[k] for k in sorted(critical_registry.keys()))
    )

    return PriceGrid(
        mode=mode,
        min_price=low,
        max_price=high,
        base_point_count=step_count,
        prices=merged_prices,
        critical_points=critical_points,
    )


def calculate_strategy_payoff_series(
    strategy: Strategy,
    expiry_prices: Sequence[Decimal | int | str] | PriceGrid,
    *,
    include_leg_payoffs: bool = True,
) -> tuple[StrategyPayoffPoint, ...]:
    """Evaluate strategy expiry payoff and net P&L atomically across a validated price series.

    Validates strategy compatibility and the entire price sequence before evaluating any
    payoffs, reuses Step 2 `calculate_strategy_payoff_at_price`, preserves exact requested
    underlying prices and deterministic leg ordering, and never returns partial results on error.
    """
    validate_strategy_for_expiry_payoff(strategy)
    if not isinstance(include_leg_payoffs, bool):
        raise DomainValidationError("include_leg_payoffs must be a boolean.")

    if isinstance(expiry_prices, PriceGrid):
        validated_prices = expiry_prices.prices
    else:
        validated_prices = validate_explicit_price_sequence(expiry_prices).prices

    return tuple(
        calculate_strategy_payoff_at_price(
            strategy=strategy,
            expiry_price=price,
            include_leg_payoffs=include_leg_payoffs,
        )
        for price in validated_prices
    )


def calculate_strategy_payoff_range(
    strategy: Strategy,
    min_price: Decimal | int | str | None = None,
    max_price: Decimal | int | str | None = None,
    steps: int = 101,
    *,
    include_strikes: bool = True,
    include_break_evens: bool = True,
    include_zero: bool = True,
    include_leg_payoffs: bool = True,
) -> tuple[StrategyPayoffPoint, ...]:
    """Build a strategy price grid and evaluate the strategy payoff series across it."""
    validate_strategy_for_expiry_payoff(strategy)
    if not isinstance(include_leg_payoffs, bool):
        raise DomainValidationError("include_leg_payoffs must be a boolean.")

    grid = build_strategy_price_grid(
        strategy=strategy,
        min_price=min_price,
        max_price=max_price,
        steps=steps,
        include_strikes=include_strikes,
        include_break_evens=include_break_evens,
        include_zero=include_zero,
    )
    return calculate_strategy_payoff_series(
        strategy=strategy,
        expiry_prices=grid,
        include_leg_payoffs=include_leg_payoffs,
    )
