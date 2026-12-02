"""Independent unit, model invariant, and boundary tests for Phase 3 Step 3 Price Grid."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import pytest
from pydantic import ValidationError

from core.enums import (
    ExerciseStyle,
    GridGenerationMode,
    OptionType,
    PositionDirection,
    SettlementType,
)
from core.exceptions import (
    DomainValidationError,
    PayoffCalculationError,
    StrategyConsistencyError,
    UnsupportedContractError,
)
from core.models.option import OptionContract
from core.models.price_grid import (
    MAX_BASE_GRID_POINTS,
    MAX_TOTAL_GRID_POINTS,
    CriticalPricePoint,
    PriceGrid,
)
from core.models.strategy import Strategy, StrategyLeg
from core.price_grid import (
    build_strategy_price_grid,
    calculate_strategy_payoff_range,
    calculate_strategy_payoff_series,
    compute_automatic_price_bounds,
    generate_uniform_price_grid,
    validate_explicit_price_sequence,
)
from core.strategy_payoff import (
    calculate_exact_strategy_break_even_coordinates,
    calculate_exact_strategy_pnl_at_price,
    calculate_strategy_break_even,
    calculate_strategy_payoff_at_price,
)
from core.validators import calculation_decimal_context

_TS = datetime(2026, 3, 15, 14, 30, 0, tzinfo=UTC)
_EXP = date(2026, 6, 19)


def _contract(
    option_type: OptionType = OptionType.CALL,
    strike: str = "100.00",
    multiplier: str = "100",
    expiration_date: date = _EXP,
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> OptionContract:
    """Create a deterministic OptionContract for grid and series tests."""
    return OptionContract(
        contract_id=f"opt-{option_type.value.lower()}-{strike}-{multiplier}",
        underlying_asset_id="asset-aapl-001",
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=expiration_date,
        exercise_style=exercise_style,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=Decimal(multiplier),
        currency="USD",
    )


def _leg(
    option_type: OptionType = OptionType.CALL,
    direction: PositionDirection = PositionDirection.LONG,
    strike: str = "100.00",
    quantity: str = "1",
    multiplier: str = "100",
    entry_premium: str = "5.00",
    transaction_cost: str = "0.00",
    expiration_date: date = _EXP,
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> StrategyLeg:
    """Create a deterministic StrategyLeg for grid and series tests."""
    return StrategyLeg(
        contract=_contract(
            option_type=option_type,
            strike=strike,
            multiplier=multiplier,
            expiration_date=expiration_date,
            exercise_style=exercise_style,
        ),
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal(transaction_cost),
    )


def _strategy(legs: tuple[StrategyLeg, ...], name: str = "Grid Test Strategy") -> Strategy:
    """Create a validated Strategy for grid and series tests."""
    return Strategy(
        strategy_id="strat-grid-001",
        name=name,
        legs=legs,
        created_at=_TS,
    )


def test_price_grid_models_validation_immutability_and_round_trip() -> None:
    """Verify CriticalPricePoint and PriceGrid validators, properties, and JSON round-trip."""
    cp_zero = CriticalPricePoint(price="0.00", is_zero_bound=True)  # type: ignore[arg-type]
    cp_strike = CriticalPricePoint(
        price=Decimal("100.00"),
        is_strike=True,
        is_break_even=True,
        is_exact=True,
    )
    cp_rounded = CriticalPricePoint(
        price=Decimal("103.3333333333333333333333333"),
        is_break_even=True,
        is_exact=False,
    )

    grid = PriceGrid(
        mode=GridGenerationMode.AUTO,
        min_price=Decimal("0.00"),
        max_price=Decimal("125.00"),
        base_point_count=3,
        prices=(
            Decimal("0.00"),
            Decimal("62.50"),
            Decimal("100.00"),
            Decimal("103.3333333333333333333333333"),
            Decimal("125.00"),
        ),
        critical_points=[cp_zero, cp_strike, cp_rounded],  # type: ignore[arg-type]
    )
    assert grid.total_points == 5
    assert grid.has_rounded_critical_points is True
    assert grid.strikes_in_grid == (Decimal("100.00"),)
    assert grid.break_even_prices_in_grid == (
        Decimal("100.00"),
        Decimal("103.3333333333333333333333333"),
    )

    with pytest.raises(ValidationError):
        grid.prices = ()  # type: ignore[misc]

    dumped = grid.model_dump(mode="json")
    restored = PriceGrid.model_validate(dumped)
    assert restored == grid

    # Invalid CriticalPricePoint combinations
    with pytest.raises(ValidationError, match="must be a boolean"):
        CriticalPricePoint(
            price=Decimal("100"),
            is_strike="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="at least one classification flag set"):
        CriticalPricePoint(price=Decimal("100"))
    with pytest.raises(ValidationError, match="is_zero_bound=True must have price == 0"):
        CriticalPricePoint(price=Decimal("10"), is_zero_bound=True)
    with pytest.raises(ValidationError, match="for only the zero boundary must have is_exact=True"):
        CriticalPricePoint(price=Decimal("0"), is_zero_bound=True, is_exact=False)

    # Zero bound paired with a rounded break-even at 0 can have is_exact=False if flagged as BE
    cp_zero_plus_be = CriticalPricePoint(
        price=Decimal("0"),
        is_zero_bound=True,
        is_break_even=True,
        is_exact=False,
    )
    assert cp_zero_plus_be.price == Decimal("0")

    # Invalid PriceGrid fields and cross-field invariants
    with pytest.raises(ValidationError, match="base_point_count must be a positive integer"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("100"),
            base_point_count=True,
            prices=(Decimal("100"),),
        )
    with pytest.raises(ValidationError, match="base_point_count must be at least 1"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("100"),
            base_point_count=0,
            prices=(Decimal("100"),),
        )
    with pytest.raises(ValidationError, match="prices must be a sequence"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("100"),
            base_point_count=1,
            prices="100",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="prices must contain at least one"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("100"),
            base_point_count=1,
            prices=(),
        )
    with pytest.raises(ValidationError, match="exceeds maximum allowed limit"):
        PriceGrid(
            mode=GridGenerationMode.EXPLICIT,
            min_price=Decimal("1"),
            max_price=Decimal("10501"),
            base_point_count=10501,
            prices=tuple(Decimal(i) for i in range(1, 10502)),
        )
    with pytest.raises(ValidationError, match="critical_points must be a sequence"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("100"),
            base_point_count=1,
            prices=(Decimal("100"),),
            critical_points="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match=r"mode 'EXPLICIT' must have base_point_count"):
        PriceGrid(
            mode=GridGenerationMode.EXPLICIT,
            min_price=Decimal("100"),
            max_price=Decimal("110"),
            base_point_count=1,
            prices=(Decimal("100"), Decimal("110")),
        )
    with pytest.raises(ValidationError, match="exceeds maximum allowed base grid size"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("1"),
            max_price=Decimal("10001"),
            base_point_count=10001,
            prices=tuple(Decimal(i) for i in range(1, 10002)),
        )
    with pytest.raises(ValidationError, match=r"cannot be less than base_point_count"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("110"),
            base_point_count=5,
            prices=(Decimal("100"), Decimal("110")),
        )
    with pytest.raises(ValidationError, match="cannot be less than min_price"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("110"),
            max_price=Decimal("100"),
            base_point_count=2,
            prices=(Decimal("90"), Decimal("120")),
        )
    with pytest.raises(ValidationError, match="strictly ascending without duplicate prices"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("110"),
            base_point_count=2,
            prices=(Decimal("100"), Decimal("100"), Decimal("110")),
        )
    with pytest.raises(ValidationError, match="endpoints prices\\[0\\] and prices\\[-1\\]"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("120"),
            base_point_count=2,
            prices=(Decimal("100"), Decimal("110")),
        )
    with pytest.raises(ValidationError, match="min_price < max_price requires base_point_count"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("110"),
            base_point_count=1,
            prices=(Decimal("100"), Decimal("110")),
        )
    with pytest.raises(ValidationError, match=r"is not in PriceGrid\.prices"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("100"),
            max_price=Decimal("110"),
            base_point_count=2,
            prices=(Decimal("100"), Decimal("110")),
            critical_points=(CriticalPricePoint(price=Decimal("105"), is_strike=True),),
        )
    with pytest.raises(ValidationError, match="critical_points must be strictly ascending"):
        PriceGrid(
            mode=GridGenerationMode.CUSTOM,
            min_price=Decimal("90"),
            max_price=Decimal("110"),
            base_point_count=2,
            prices=(Decimal("90"), Decimal("100"), Decimal("110")),
            critical_points=(
                CriticalPricePoint(price=Decimal("110"), is_strike=True),
                CriticalPricePoint(price=Decimal("100"), is_strike=True),
            ),
        )


def test_uniform_price_grid_spacing_endpoints_single_point_and_limits() -> None:
    """Verify uniform Decimal grid generation, single-point equal bounds, and rejections."""
    # Evenly spaced multi-point grid including both endpoints
    grid = generate_uniform_price_grid("0.00", "100.00", steps=5)
    assert grid.mode == GridGenerationMode.CUSTOM
    assert grid.prices == (
        Decimal("0.00"),
        Decimal("25.00"),
        Decimal("50.00"),
        Decimal("75.00"),
        Decimal("100.00"),
    )
    assert grid.base_point_count == 5

    # Single-point grid with equal bounds
    single = generate_uniform_price_grid("100.00", "100.00", steps=1)
    assert single.prices == (Decimal("100.00"),)
    assert single.total_points == 1

    zero_single = generate_uniform_price_grid("-0.00", "0", steps=1)
    assert zero_single.prices == (Decimal("0.00"),)
    assert not zero_single.prices[0].is_signed()

    # Maximum base grid size succeeds cleanly (10,000 points)
    max_grid = generate_uniform_price_grid("0", "9999", steps=MAX_BASE_GRID_POINTS)
    assert max_grid.total_points == MAX_BASE_GRID_POINTS
    assert max_grid.prices[0] == Decimal("0")
    assert max_grid.prices[-1] == Decimal("9999")

    # Rejections: equal bounds with steps > 1, unequal bounds with steps == 1, inverted bounds
    with pytest.raises(DomainValidationError, match="cannot be strictly ascending on equal bounds"):
        generate_uniform_price_grid("100.00", "100.00", steps=2)
    with pytest.raises(DomainValidationError, match="steps == 1 is valid only when"):
        generate_uniform_price_grid("90.00", "100.00", steps=1)
    with pytest.raises(DomainValidationError, match="cannot be less than min_price"):
        generate_uniform_price_grid("110.00", "100.00", steps=5)

    # Rejections: invalid point counts, negative bounds, float/bool/NaN/Infinity
    for bad_steps in (0, -5, True, "5", MAX_BASE_GRID_POINTS + 1):
        with pytest.raises(DomainValidationError):
            generate_uniform_price_grid("0", "100", steps=bad_steps)  # type: ignore[arg-type]

    for bad_val in ("-0.01", "-100", 50.5, True, "NaN", "Infinity", "-Infinity"):
        with pytest.raises(DomainValidationError):
            generate_uniform_price_grid(bad_val, "100", steps=5)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError):
            generate_uniform_price_grid("0", bad_val, steps=5)  # type: ignore[arg-type]

    # 28-digit Decimal collapse on ultra-narrow non-zero span
    with pytest.raises(PayoffCalculationError, match="collapse into non-ascending"):
        generate_uniform_price_grid("100", "100.00000000000000000000000001", steps=100)


def test_automatic_price_bounds_and_strategy_grids() -> None:
    """Verify automatic bounds, critical coordinates, interval bounds, and no-BE strategies."""
    # 1. Bull Call Spread: strikes={100, 110}, BE={104} -> P_min=100, P_max=110, span=10
    #    M = max(10 * 0.25, 110 * 0.20) = 22.00 => low=78.00, high=132.00
    bcs = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100.00", "1", "100", "6.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110.00", "1", "100", "2.00"),
        ),
        name="Bull Call Spread",
    )
    low, high = compute_automatic_price_bounds(bcs)
    assert low == Decimal("78.00")
    assert high == Decimal("132.00")

    bcs_grid = build_strategy_price_grid(bcs, steps=5)
    # Base grid (78, 91.5, 105, 118.5, 132) + strikes {100, 110} + BE {104} = 8 points
    assert bcs_grid.mode == GridGenerationMode.AUTO
    assert bcs_grid.prices == (
        Decimal("78.00"),
        Decimal("91.50"),
        Decimal("100.00"),
        Decimal("104"),
        Decimal("105.00"),
        Decimal("110.00"),
        Decimal("118.50"),
        Decimal("132.00"),
    )
    assert bcs_grid.has_rounded_critical_points is False
    assert bcs_grid.strikes_in_grid == (Decimal("100.00"), Decimal("110.00"))
    assert bcs_grid.break_even_prices_in_grid == (Decimal("104"),)

    # 2. Zero-CF0 Call Ratio Spread: strikes={90, 100}, BE=[0.00, 90.00] and POINT {310/3}
    #    P_min=0, P_max=103.333... -> low clamped to 0.00; 310/3 has is_exact=False
    ratio = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "90.00", "1", "100", "9.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "4", "100", "2.25"),
        ),
        name="Zero-CF0 Call Ratio",
    )
    ratio_grid = build_strategy_price_grid(ratio, steps=5)
    assert ratio_grid.prices[0] == Decimal("0.00")
    assert Decimal("90.00") in ratio_grid.prices
    assert Decimal("100.00") in ratio_grid.prices
    be_rounded = Decimal("103.3333333333333333333333333")
    assert be_rounded in ratio_grid.prices
    assert ratio_grid.has_rounded_critical_points is True
    cp_by_price = {cp.price: cp for cp in ratio_grid.critical_points}
    assert cp_by_price[Decimal("0.00")].is_zero_bound is True
    assert cp_by_price[Decimal("0.00")].is_break_even is True
    assert cp_by_price[Decimal("0.00")].is_exact is True
    # Note 90.00 is both a strike and the upper bound of [0, 90] interval -> merged cleanly once!
    assert cp_by_price[Decimal("90.00")].is_strike is True
    assert cp_by_price[Decimal("90.00")].is_break_even is True
    assert cp_by_price[Decimal("90.00")].is_exact is True
    assert cp_by_price[be_rounded].is_break_even is True
    assert cp_by_price[be_rounded].is_exact is False

    # 3. Upper-unbounded break-even interval [100, +infinity) -> does NOT invent upper finite BE!
    #    Short Put K=100@5 (fee 350) + Long Put K=90@1.50 => CF0 = 0, BE = [100, +inf)
    #    strikes={90, 100}, finite BE coord={100} -> P_min=90, P_max=100, M=20 => [70, 120]
    unbounded_put = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.SHORT, "100.00", "1", "100", "5.00", "350.00"),
            _leg(OptionType.PUT, PositionDirection.LONG, "90.00", "1", "100", "1.50", "0.00"),
        ),
        name="Zero-CF0 Bull Put",
    )
    up_low, up_high = compute_automatic_price_bounds(unbounded_put)
    assert up_low == Decimal("70.00")
    assert up_high == Decimal("120.00")
    up_grid = build_strategy_price_grid(unbounded_put, steps=5)
    assert up_grid.break_even_prices_in_grid == (Decimal("100.00"),)

    # 4. Bounded interval with 1 exact endpoint (0.00) and 1 rounded endpoint (32-digit strike):
    #    zero-cost Call at K=100.0000...001 -> BE interval [0.00, 100.000...000]
    rounded_k = "100.00000000000000000000000000001"
    call_32 = _strategy(
        (_leg(OptionType.CALL, PositionDirection.LONG, rounded_k, "1", "1", "0.00"),),
        name="32-Digit Zero-Cost Call",
    )
    grid_32 = build_strategy_price_grid(call_32, steps=3)
    cp32 = {cp.price: cp for cp in grid_32.critical_points}
    assert cp32[Decimal("0.00")].is_exact is True
    assert cp32[Decimal("100.0000000000000000000000000")].is_break_even is True
    assert cp32[Decimal("100.0000000000000000000000000")].is_exact is False
    assert cp32[Decimal(rounded_k)].is_strike is True
    assert cp32[Decimal(rounded_k)].is_exact is True

    # 5. Strategy with NO finite break-even (always losing): strikes={100} only -> [80, 120]
    always_lose = _strategy(
        (_leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "1", "100", "1.00", "150.00"),),
        name="Always Losing Call",
    )
    lose_low, lose_high = compute_automatic_price_bounds(always_lose)
    assert lose_low == Decimal("80.00")
    assert lose_high == Decimal("120.00")
    lose_grid = build_strategy_price_grid(always_lose, steps=5)
    assert lose_grid.break_even_prices_in_grid == ()
    assert lose_grid.strikes_in_grid == (Decimal("100.00"),)

    # 6. Rejection when steps=1 in AUTO or one-sided mode
    with pytest.raises(DomainValidationError, match="steps must be >= 2"):
        build_strategy_price_grid(bcs, steps=1)
    with pytest.raises(
        DomainValidationError, match="steps == 1 requires both min_price and max_price"
    ):
        build_strategy_price_grid(bcs, min_price="80", steps=1)

    # 7. Reject non-boolean critical flags
    with pytest.raises(DomainValidationError, match="include_strikes must be a boolean"):
        build_strategy_price_grid(bcs, include_strikes="yes")  # type: ignore[arg-type]


def test_custom_price_ranges_and_critical_coordinate_filtering() -> None:
    """Verify custom ranges, one-sided bounds, duplicate elimination, and optional flags."""
    # Iron Condor: strikes={85, 90, 110, 115}, BE={87, 113}
    ic = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "85", "1", "100", "0.50"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "90", "1", "100", "2.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "1", "100", "2.20"),
            _leg(OptionType.CALL, PositionDirection.LONG, "115", "1", "100", "0.70"),
        ),
        name="Iron Condor",
    )

    # Narrow range [95, 105] excludes out-of-range strikes & BEs cleanly
    narrow = build_strategy_price_grid(ic, min_price="95", max_price="105", steps=3)
    assert narrow.prices == (Decimal("95"), Decimal("100"), Decimal("105"))
    assert narrow.critical_points == ()

    # Mid range [88, 112] includes in-range strikes {90, 110} while excluding {85, 87, 113, 115}
    mid = build_strategy_price_grid(ic, min_price="88", max_price="112", steps=3)
    assert mid.prices == (
        Decimal("88"),
        Decimal("90"),
        Decimal("100"),
        Decimal("110"),
        Decimal("112"),
    )
    assert mid.strikes_in_grid == (Decimal("90"), Decimal("110"))
    assert mid.break_even_prices_in_grid == ()

    # Opt-out flags exclude strikes and break-evens while keeping exact base grid
    plain = build_strategy_price_grid(
        ic,
        min_price="0",
        max_price="120",
        steps=5,
        include_strikes=False,
        include_break_evens=False,
        include_zero=False,
    )
    assert plain.prices == (
        Decimal("0"),
        Decimal("30"),
        Decimal("60"),
        Decimal("90"),
        Decimal("120"),
    )
    assert plain.critical_points == ()

    # Single-point equal custom bounds matching a strike -> len == 1, critical point included
    single_strike = build_strategy_price_grid(ic, min_price="90", max_price="90", steps=1)
    assert single_strike.prices == (Decimal("90"),)
    assert single_strike.strikes_in_grid == (Decimal("90"),)

    # One-sided min_price (above auto high) and one-sided max_price (both normal and <= auto_low)
    min_only = build_strategy_price_grid(ic, min_price="200", steps=3)
    assert min_only.min_price == Decimal("200")
    assert min_only.max_price > Decimal("200")
    assert min_only.base_point_count == 3

    max_only_high = build_strategy_price_grid(ic, max_price="130", steps=3)
    assert max_only_high.max_price == Decimal("130")
    assert max_only_high.min_price < Decimal("130")

    max_only_low = build_strategy_price_grid(ic, max_price="50", steps=3)
    assert max_only_low.min_price == Decimal("0.00")
    assert max_only_low.max_price == Decimal("50")

    with pytest.raises(DomainValidationError, match="max_price \\(0\\) cannot form a multi-point"):
        build_strategy_price_grid(ic, max_price="0", steps=3)


def test_grid_size_limit_after_merging_critical_points() -> None:
    """Verify merged grid enforces MAX_TOTAL_GRID_POINTS without silently dropping strikes."""
    # Construct 505 distinct strikes in [1000, 1504] (non-matching integer/decimal base grid)
    legs_505 = tuple(
        _leg(OptionType.CALL, PositionDirection.LONG, f"{1000 + i}.25", "1", "10", "5.00")
        for i in range(505)
    )
    many_leg_strategy = _strategy(legs_505, name="505-Strike Strategy")

    # With steps=101, 101 + 505 <= 10500 -> ALL 505 strikes are preserved without omission!
    grid_ok = build_strategy_price_grid(
        many_leg_strategy,
        min_price="500.00",
        max_price="2000.00",
        steps=101,
    )
    assert len(grid_ok.strikes_in_grid) == 505
    assert grid_ok.total_points >= 605

    # Offset bounds [500.07, 2000.07] with steps=10000 -> zero strike collisions -> 10505 > 10500!
    with pytest.raises(DomainValidationError, match="exceeds maximum allowed limit"):
        build_strategy_price_grid(
            many_leg_strategy,
            min_price="500.07",
            max_price="2000.07",
            steps=MAX_BASE_GRID_POINTS,
        )


def test_explicit_price_sequence_contract_and_rejections() -> None:
    """Verify strictly ascending contract, exact Decimal preservation, and invalid rejections."""
    seq = validate_explicit_price_sequence([Decimal("-0.00"), "95.50", 100, Decimal("100.0005")])
    assert seq.mode == GridGenerationMode.EXPLICIT
    assert seq.prices == (
        Decimal("0.00"),
        Decimal("95.50"),
        Decimal("100"),
        Decimal("100.0005"),
    )
    assert not seq.prices[0].is_signed()
    assert seq.prices[3].as_tuple().exponent == -4

    # Single explicit element and maximum capacity (10,500 elements) succeed cleanly
    one = validate_explicit_price_sequence(["42.50"])
    assert one.prices == (Decimal("42.50"),)

    at_limit = validate_explicit_price_sequence(tuple(range(1, MAX_TOTAL_GRID_POINTS + 1)))
    assert at_limit.total_points == MAX_TOTAL_GRID_POINTS

    # Rejections: non-sequence, str, bytes, empty, > 10500
    for bad_seq in (None, 100, "100,105", b"100"):
        with pytest.raises(DomainValidationError, match="must be a sequence"):
            validate_explicit_price_sequence(bad_seq)  # type: ignore[arg-type]

    with pytest.raises(DomainValidationError, match="at least one underlying price"):
        validate_explicit_price_sequence([])

    with pytest.raises(DomainValidationError, match="exceeds maximum allowed grid size"):
        validate_explicit_price_sequence(tuple(range(1, MAX_TOTAL_GRID_POINTS + 2)))

    # Rejections: duplicate prices (including equal scale variants 100 and 100.00) and descending
    with pytest.raises(DomainValidationError, match="duplicate price"):
        validate_explicit_price_sequence([Decimal("90"), Decimal("100"), Decimal("100.00")])
    with pytest.raises(DomainValidationError, match="strictly ascending"):
        validate_explicit_price_sequence([Decimal("90"), Decimal("110"), Decimal("105")])

    # Rejections: float, bool, NaN, Infinity, -Infinity, negative
    for bad_item in (100.5, True, "NaN", "Infinity", "-Infinity", "-0.01"):
        with pytest.raises(DomainValidationError):
            validate_explicit_price_sequence([Decimal("0"), bad_item])  # type: ignore[list-item]


def test_payoff_series_consistency_leg_ordering_and_heterogeneous_multipliers() -> None:
    """Verify payoff series matches independent expectations and Step 2 point evaluation."""
    # Mixed multipliers:
    # Leg 0: LONG 1 std call (m=100), K=100, p=5.00, c=1.00 -> CF0 = -501.00
    # Leg 1: SHORT 5 mini calls (m=10), K=110, p=3.00, c=2.50 -> CF0 = +147.50
    # Total CF0 = -353.50
    strat = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "100", "5.00", "1.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "5", "10", "3.00", "2.50"),
        ),
        name="Mixed Multiplier Spread",
    )

    prices = [Decimal("90.00"), Decimal("103.535"), Decimal("110.00"), Decimal("120.00")]
    series = calculate_strategy_payoff_series(strat, prices, include_leg_payoffs=True)

    expected = [
        # S_T = 90: payoff = 0, net_pnl = -353.50
        (Decimal("90.00"), Decimal("0.00"), Decimal("-353.50"), Decimal("0.00"), Decimal("0.00")),
        # S_T = 103.535 (BE): payoff = +353.50, net_pnl = 0.00
        (
            Decimal("103.535"),
            Decimal("353.50"),
            Decimal("0.00"),
            Decimal("353.50"),
            Decimal("0.00"),
        ),
        # S_T = 110: Leg0=+1000, Leg1=0 -> net_pnl = +646.50
        (
            Decimal("110.00"),
            Decimal("1000.00"),
            Decimal("646.50"),
            Decimal("1000.00"),
            Decimal("0.00"),
        ),
        # S_T = 120: Leg0=+2000, Leg1=-500 -> payoff=+1500, net_pnl=+1146.50
        (
            Decimal("120.00"),
            Decimal("1500.00"),
            Decimal("1146.50"),
            Decimal("2000.00"),
            Decimal("-500.00"),
        ),
    ]
    assert len(series) == len(expected)
    for point, (exp_spot, exp_payoff, exp_pnl, leg0_pay, leg1_pay) in zip(
        series, expected, strict=True
    ):
        assert point.expiry_price == exp_spot
        assert point.expiry_payoff == exp_payoff
        assert point.net_pnl == exp_pnl
        assert point.leg_payoffs[0].leg_index == 0
        assert point.leg_payoffs[1].leg_index == 1
        assert point.leg_payoffs[0].expiry_payoff == leg0_pay
        assert point.leg_payoffs[1].expiry_payoff == leg1_pay
        assert point == calculate_strategy_payoff_at_price(strat, exp_spot)

    # Verify range evaluation accepting PriceGrid directly and omitting leg breakdown when False
    range_points = calculate_strategy_payoff_range(
        strat,
        min_price="90.00",
        max_price="120.00",
        steps=4,
        include_leg_payoffs=False,
    )
    spot_set = {pt.expiry_price for pt in range_points}
    assert {
        Decimal("90.00"),
        Decimal("100.00"),
        Decimal("103.535"),
        Decimal("110.00"),
        Decimal("120.00"),
    }.issubset(spot_set)
    for pt in range_points:
        assert pt.leg_payoffs == ()
        assert pt == calculate_strategy_payoff_at_price(
            strat, pt.expiry_price, include_leg_payoffs=False
        )


def test_compatibility_atomicity_context_isolation_and_extreme_magnitudes() -> None:
    """Verify compatibility failures, failure atomicity, context isolation, and extreme scales."""
    cal_spread = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", expiration_date=date(2026, 6, 19)),
            _leg(
                OptionType.CALL, PositionDirection.SHORT, "100", expiration_date=date(2026, 9, 18)
            ),
        ),
        name="Calendar Spread",
    )
    american_strat = _strategy(
        (
            _leg(
                OptionType.CALL,
                PositionDirection.LONG,
                "100",
                exercise_style=ExerciseStyle.AMERICAN,
            ),
        ),
        name="American Call",
    )

    for bad_strat, exc_cls in (
        (cal_spread, StrategyConsistencyError),
        (american_strat, UnsupportedContractError),
    ):
        with pytest.raises(exc_cls):
            compute_automatic_price_bounds(bad_strat)
        with pytest.raises(exc_cls):
            build_strategy_price_grid(bad_strat)
        with pytest.raises(exc_cls):
            calculate_strategy_payoff_series(bad_strat, ["90", "100"])
        with pytest.raises(exc_cls):
            calculate_strategy_payoff_range(bad_strat)

    # Atomic failure when later price in explicit sequence is invalid or non-bool flag is passed
    valid_strat = _strategy((_leg(),))
    with pytest.raises(DomainValidationError, match="cannot be negative"):
        calculate_strategy_payoff_series(valid_strat, ["90", "100", "110", "-5"])
    with pytest.raises(DomainValidationError, match="include_leg_payoffs must be a boolean"):
        calculate_strategy_payoff_series(
            valid_strat,
            ["90", "100"],
            include_leg_payoffs="no",  # type: ignore[arg-type]
        )
    with pytest.raises(DomainValidationError, match="include_leg_payoffs must be a boolean"):
        calculate_strategy_payoff_range(
            valid_strat,
            include_leg_payoffs="no",  # type: ignore[arg-type]
        )

    # Extreme scales (1E-10 micro-scale & 1E+12 high-scale) and caller Decimal context isolation
    micro_strat = _strategy(
        (_leg(OptionType.PUT, PositionDirection.LONG, "1E-8", "3", "1", "1E-9", "0"),),
        name="Micro Scale Strategy",
    )
    macro_strat = _strategy(
        (_leg(OptionType.CALL, PositionDirection.LONG, "1E+11", "3", "1", "1E+9", "1"),),
        name="Macro Scale Strategy",
    )

    baseline_micro_grid = build_strategy_price_grid(micro_strat, steps=5)
    baseline_macro_grid = build_strategy_price_grid(macro_strat, steps=5)
    baseline_micro_series = calculate_strategy_payoff_series(micro_strat, baseline_micro_grid)
    baseline_macro_series = calculate_strategy_payoff_series(macro_strat, baseline_macro_grid)

    for caller_prec in (6, 50):
        with localcontext() as ctx:
            ctx.prec = caller_prec
            assert build_strategy_price_grid(micro_strat, steps=5) == baseline_micro_grid
            assert build_strategy_price_grid(macro_strat, steps=5) == baseline_macro_grid
            assert (
                calculate_strategy_payoff_series(micro_strat, baseline_micro_grid)
                == baseline_micro_series
            )
            assert (
                calculate_strategy_payoff_series(macro_strat, baseline_macro_grid)
                == baseline_macro_series
            )
            assert getcontext().prec == caller_prec


def test_break_even_coordinate_collision_protection_and_legitimate_merging() -> None:
    """P3-S3-F01 regression: distinct rational coordinates must never silently collapse.

    Uses exact Fraction arithmetic as the independent oracle.
    """
    # 1. Two distinct exact break-even roots that round to the same 28-digit Decimal:
    #    Long 1 Call K=100 (p=1E-31, m=1) + Long 1 Put K=100 (p=1E-31, m=1)
    #    Exact CF0 = -2E-31 -> exact roots 100 - 2E-31 and 100 + 2E-31 (both != in Q),
    #    yet both convert to Decimal("100.0000000000000000000000000") at 28 digits.
    root_1 = Fraction(100) - Fraction(2, 10**31)
    root_2 = Fraction(100) + Fraction(2, 10**31)
    assert root_1 < root_2

    colliding_points = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "1", "1E-31"),
            _leg(OptionType.PUT, PositionDirection.LONG, "100", "1", "1", "1E-31"),
        ),
        name="Colliding Distinct Break-Even Roots",
    )
    assert calculate_exact_strategy_pnl_at_price(colliding_points, root_1) == Fraction(0)
    assert calculate_exact_strategy_pnl_at_price(colliding_points, root_2) == Fraction(0)
    with calculation_decimal_context():
        dec_1 = Decimal(root_1.numerator) / Decimal(root_1.denominator)
        dec_2 = Decimal(root_2.numerator) / Decimal(root_2.denominator)
        assert dec_1 == dec_2 == Decimal("100.0000000000000000000000000")

    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        calculate_strategy_break_even(colliding_points)
    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        calculate_exact_strategy_break_even_coordinates(colliding_points)
    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        compute_automatic_price_bounds(colliding_points)
    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        build_strategy_price_grid(colliding_points, steps=5)
    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        build_strategy_price_grid(colliding_points, min_price="90", max_price="110", steps=5)
    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        calculate_strategy_payoff_range(colliding_points, min_price="90", max_price="110", steps=5)

    # 2. Bounded break-even interval whose distinct exact endpoints collapse to one Decimal:
    #    Long 1 Put K=100 (p=0, m=1) + Long 1 Call K=100.000...001 (32 digits, p=0, m=1)
    #    Exact zero interval is [100, 100 + 1E-29]; distinct in Q, collapsed at 28 digits.
    k_low_q = Fraction(100)
    k_high_str = "100.00000000000000000000000000001"
    k_high_q = Fraction(Decimal(k_high_str))
    assert k_low_q < k_high_q
    with calculation_decimal_context():
        assert (
            Decimal(k_low_q.numerator) / Decimal(k_low_q.denominator)
            == Decimal(k_high_q.numerator) / Decimal(k_high_q.denominator)
            == Decimal("100")
        )

    collapsed_interval = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "100", "1", "1", "0.00"),
            _leg(OptionType.CALL, PositionDirection.LONG, k_high_str, "1", "1", "0.00"),
        ),
        name="Collapsed Interval Endpoints",
    )
    assert calculate_exact_strategy_pnl_at_price(collapsed_interval, k_low_q) == Fraction(0)
    assert calculate_exact_strategy_pnl_at_price(collapsed_interval, k_high_q) == Fraction(0)

    with pytest.raises(PayoffCalculationError, match="interval endpoints collapse"):
        calculate_strategy_break_even(collapsed_interval)
    with pytest.raises(PayoffCalculationError, match="interval endpoints collapse"):
        calculate_exact_strategy_break_even_coordinates(collapsed_interval)
    with pytest.raises(PayoffCalculationError, match="interval endpoints collapse"):
        compute_automatic_price_bounds(collapsed_interval)
    with pytest.raises(PayoffCalculationError, match="interval endpoints collapse"):
        build_strategy_price_grid(collapsed_interval, steps=5)
    with pytest.raises(PayoffCalculationError, match="interval endpoints collapse"):
        build_strategy_price_grid(collapsed_interval, min_price="90", max_price="110", steps=5)

    # 3. Single distinct rational BE coordinate collapsing onto an unrelated strike:
    #    Long 1 Call K=100, p=1E-31 -> exact strike Fraction(100) != exact BE (100 + 1E-31),
    #    yet both convert to Decimal("100"). Grid rejects merging distinct critical coordinates,
    #    while Step 2's single-segment break-even solver still succeeds with is_exact=False.
    strike_vs_be_collision = _strategy(
        (_leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "1", "1E-31"),),
        name="Strike vs Rounded BE Collision",
    )
    be_single = calculate_strategy_break_even(strike_vs_be_collision)
    assert be_single.segments[0].price == Decimal("100.0000000000000000000000000")
    assert be_single.segments[0].is_exact is False

    with pytest.raises(
        PayoffCalculationError, match="Distinct exact rational critical coordinates"
    ):
        build_strategy_price_grid(strike_vs_be_collision, steps=5)

    # When strikes are excluded, only the single break-even coordinate exists -> valid!
    be_only_grid = build_strategy_price_grid(
        strike_vs_be_collision,
        min_price="90",
        max_price="110",
        steps=5,
        include_strikes=False,
    )
    be_only_cp = {cp.price: cp for cp in be_only_grid.critical_points}
    assert be_only_cp[Decimal("100.0000000000000000000000000")].is_break_even is True
    assert be_only_cp[Decimal("100.0000000000000000000000000")].is_exact is False

    # 4. Legitimate merging when exact rational coordinates are genuinely equal AND
    #    repeating rational root 310/3 remains supported with is_exact=False:
    ratio = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "90.00", "1", "100", "9.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "4", "100", "2.25"),
        ),
        name="Zero-CF0 Ratio With Equal Boundary And Repeating Root",
    )
    ratio_coords = calculate_exact_strategy_break_even_coordinates(ratio)
    assert ratio_coords[0].exact_value == Fraction(0)
    assert (
        ratio_coords[1].exact_value == Fraction(90) == Fraction(ratio.legs[0].contract.strike_price)
    )
    assert ratio_coords[2].exact_value == Fraction(310, 3)
    assert ratio_coords[2].public_decimal == Decimal("103.3333333333333333333333333")
    assert Fraction(ratio_coords[2].public_decimal) != Fraction(310, 3)
    assert ratio_coords[2].is_exact is False

    ratio_grid = build_strategy_price_grid(ratio, steps=5)
    cp_map = {cp.price: cp for cp in ratio_grid.critical_points}
    assert cp_map[Decimal("90.00")].is_strike is True
    assert cp_map[Decimal("90.00")].is_break_even is True
    assert cp_map[Decimal("90.00")].is_exact is True
    assert cp_map[Decimal("103.3333333333333333333333333")].is_break_even is True
    assert cp_map[Decimal("103.3333333333333333333333333")].is_exact is False
