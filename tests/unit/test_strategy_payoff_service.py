"""Comprehensive unit and mathematical property tests for Phase 3 Step 2 Strategy Payoff Service."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

import pytest

from core.enums import (
    BoundStatus,
    BreakEvenStatus,
    BreakEvenStructureKind,
    ExerciseStyle,
    OptionType,
    PositionDirection,
    SettlementType,
    StrategyBreakEvenStatus,
)
from core.exceptions import (
    CurrencyMismatchError,
    DomainValidationError,
    PayoffCalculationError,
    StrategyConsistencyError,
    UnsupportedContractError,
)
from core.models.option import OptionContract
from core.models.position import OptionPosition
from core.models.strategy import Strategy, StrategyLeg
from core.payoff import analyze_position_payoff, calculate_position_payoff_at_price
from core.strategy_payoff import (
    analyze_strategy_payoff,
    calculate_exact_strategy_cash_flows,
    calculate_exact_strategy_pnl_at_price,
    calculate_strategy_break_even,
    calculate_strategy_expiry_payoff,
    calculate_strategy_max_loss,
    calculate_strategy_max_profit,
    calculate_strategy_payoff_at_price,
    validate_strategy_for_expiry_payoff,
)

_TS = datetime(2026, 3, 15, 14, 30, 0, tzinfo=UTC)
_EXP = date(2026, 6, 19)


def _contract(
    option_type: OptionType = OptionType.CALL,
    strike: str = "100.00",
    multiplier: str = "100",
    expiration_date: date = _EXP,
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    underlying_asset_id: str = "asset-aapl-001",
    currency: str = "USD",
) -> OptionContract:
    """Create a deterministic OptionContract for strategy service tests."""
    return OptionContract(
        contract_id=f"opt-{option_type.value.lower()}-{strike}-{multiplier}",
        underlying_asset_id=underlying_asset_id,
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=expiration_date,
        exercise_style=exercise_style,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=Decimal(multiplier),
        currency=currency,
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
    underlying_asset_id: str = "asset-aapl-001",
    currency: str = "USD",
) -> StrategyLeg:
    """Create a deterministic StrategyLeg for strategy service tests."""
    return StrategyLeg(
        contract=_contract(
            option_type=option_type,
            strike=strike,
            multiplier=multiplier,
            expiration_date=expiration_date,
            exercise_style=exercise_style,
            underlying_asset_id=underlying_asset_id,
            currency=currency,
        ),
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal(transaction_cost),
    )


def _strategy(legs: tuple[StrategyLeg, ...], name: str = "Test Strategy") -> Strategy:
    """Create a validated Strategy for strategy service tests."""
    return Strategy(
        strategy_id="strat-test-001",
        name=name,
        legs=legs,
        created_at=_TS,
    )


@pytest.mark.parametrize(
    ("option_type", "direction", "strike", "qty", "mult", "prem", "cost"),
    [
        # Standard unique break-even cases across all 4 Long/Short Call/Put combinations
        (OptionType.CALL, PositionDirection.LONG, "100.00", "2", "100", "5.00", "10.00"),
        (OptionType.CALL, PositionDirection.SHORT, "100.00", "2", "100", "5.00", "10.00"),
        (OptionType.PUT, PositionDirection.LONG, "100.00", "2", "100", "5.00", "10.00"),
        (OptionType.PUT, PositionDirection.SHORT, "100.00", "2", "100", "5.00", "10.00"),
        # Zero initial cash flow (RANGE / INTERVAL parity)
        (OptionType.CALL, PositionDirection.LONG, "100.00", "1", "100", "0.00", "0.00"),
        (OptionType.PUT, PositionDirection.SHORT, "100.00", "1", "100", "0.50", "50.00"),
        # Unreachable break-even cases (always-losing and always-profitable)
        (OptionType.CALL, PositionDirection.SHORT, "100.00", "1", "100", "0.10", "15.00"),
        (OptionType.PUT, PositionDirection.LONG, "10.00", "1", "100", "11.00", "0.00"),
        (OptionType.PUT, PositionDirection.SHORT, "10.00", "1", "100", "11.00", "0.00"),
    ],
)
def test_single_leg_parity_against_phase2_engine(
    option_type: OptionType,
    direction: PositionDirection,
    strike: str,
    qty: str,
    mult: str,
    prem: str,
    cost: str,
) -> None:
    """Verify 1-leg Strategy results match Phase 2 OptionPosition reports identically."""
    contract = _contract(option_type=option_type, strike=strike, multiplier=mult)
    pos = OptionPosition(
        position_id="pos-parity",
        contract=contract,
        direction=direction,
        quantity=Decimal(qty),
        entry_premium=Decimal(prem),
        transaction_cost=Decimal(cost),
        currency="USD",
        created_at=_TS,
    )
    strat = _strategy((StrategyLeg.from_position(pos),), name="Single Leg Parity")

    p2_report = analyze_position_payoff(pos)
    p3_report = analyze_strategy_payoff(strat)

    assert p3_report.net_initial_cash_flow == p2_report.net_initial_cash_flow
    assert p3_report.max_profit == p2_report.max_profit
    assert p3_report.max_loss == p2_report.max_loss

    if p2_report.break_even.status == BreakEvenStatus.UNIQUE:
        assert p3_report.break_even.status == StrategyBreakEvenStatus.SINGLE_POINT
        assert p3_report.break_even.break_even_prices == (p2_report.break_even.break_even_price,)
    elif p2_report.break_even.status == BreakEvenStatus.RANGE:
        assert p3_report.break_even.status == StrategyBreakEvenStatus.INTERVAL
        seg = p3_report.break_even.segments[0]
        assert seg.lower_bound == p2_report.break_even.lower_bound
        assert seg.upper_bound == p2_report.break_even.upper_bound
        assert seg.upper_unbounded == p2_report.break_even.upper_unbounded
    else:
        assert p3_report.break_even.status == StrategyBreakEvenStatus.NONE
        assert p3_report.break_even.segments == ()

    for price in ("0.00", "50.00", "100.00", "105.05", "150.00"):
        p2_pt = calculate_position_payoff_at_price(pos, price)
        p3_pt = calculate_strategy_payoff_at_price(strat, price)
        assert p3_pt.expiry_payoff == p2_pt.expiry_payoff
        assert p3_pt.net_pnl == p2_pt.net_pnl
        assert calculate_strategy_expiry_payoff(strat, price) == p2_pt.expiry_payoff


def test_four_single_leg_cash_flow_signs_and_hand_calculations() -> None:
    """Verify independent hand-calculated cash flows, payoffs, and roots for all 4 leg types."""
    # K=100, q=2, m=100 (U=200), p=5.00 (gross=1000.00), c=10.00
    long_call = _strategy(
        (_leg(OptionType.CALL, PositionDirection.LONG, "100", "2", "100", "5.00", "10.00"),)
    )
    lc_cf = calculate_exact_strategy_cash_flows(long_call)
    assert lc_cf.net_premium_cash_flow == Fraction(-1000, 1)
    assert lc_cf.total_transaction_cost == Fraction(10, 1)
    assert lc_cf.net_initial_cash_flow == Fraction(-1010, 1)
    assert calculate_strategy_payoff_at_price(long_call, "112").net_pnl == Decimal("1390.00")
    assert calculate_strategy_break_even(long_call).break_even_prices == (Decimal("105.05"),)

    short_call = _strategy(
        (_leg(OptionType.CALL, PositionDirection.SHORT, "100", "2", "100", "5.00", "10.00"),)
    )
    sc_cf = calculate_exact_strategy_cash_flows(short_call)
    assert sc_cf.net_premium_cash_flow == Fraction(1000, 1)
    assert sc_cf.total_transaction_cost == Fraction(10, 1)
    assert sc_cf.net_initial_cash_flow == Fraction(990, 1)
    assert calculate_strategy_payoff_at_price(short_call, "112").net_pnl == Decimal("-1410.00")
    assert calculate_strategy_break_even(short_call).break_even_prices == (Decimal("104.95"),)

    long_put = _strategy(
        (_leg(OptionType.PUT, PositionDirection.LONG, "100", "2", "100", "5.00", "10.00"),)
    )
    lp_cf = calculate_exact_strategy_cash_flows(long_put)
    assert lp_cf.net_initial_cash_flow == Fraction(-1010, 1)
    assert calculate_strategy_payoff_at_price(long_put, "88").net_pnl == Decimal("1390.00")
    assert calculate_strategy_break_even(long_put).break_even_prices == (Decimal("94.95"),)

    short_put = _strategy(
        (_leg(OptionType.PUT, PositionDirection.SHORT, "100", "2", "100", "5.00", "10.00"),)
    )
    sp_cf = calculate_exact_strategy_cash_flows(short_put)
    assert sp_cf.net_initial_cash_flow == Fraction(990, 1)
    assert calculate_strategy_payoff_at_price(short_put, "88").net_pnl == Decimal("-1410.00")
    assert calculate_strategy_break_even(short_put).break_even_prices == (Decimal("95.05"),)


def test_ten_canonical_multi_leg_strategies_hand_calculated() -> None:
    """Verify all 10 canonical multi-leg strategies against independent hand calculations."""
    # 1. Bull Call Spread: L Call 100 @ 6, S Call 110 @ 2 -> CF0=-400, BE=104, MaxP=600, MaxL=-400
    bull_call = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "100", "6.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "1", "100", "2.00"),
        ),
        name="Bull Call Spread",
    )
    r1 = analyze_strategy_payoff(bull_call)
    assert r1.net_initial_cash_flow == Decimal("-400")
    assert r1.asymptotic_upside_slope == Decimal("0.00")
    assert r1.break_even.status == StrategyBreakEvenStatus.SINGLE_POINT
    assert r1.break_even.break_even_prices == (Decimal("104"),)
    assert r1.max_profit.net_pnl == Decimal("600")
    assert r1.max_loss.net_pnl == Decimal("-400")
    assert calculate_strategy_payoff_at_price(bull_call, "106").net_pnl == Decimal("200.00")

    # 2. Bear Call Spread: S Call 100 @ 6, L Call 110 @ 2 -> CF0=+400, BE=104, MaxP=400, MaxL=-600
    bear_call = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.SHORT, "100", "1", "100", "6.00"),
            _leg(OptionType.CALL, PositionDirection.LONG, "110", "1", "100", "2.00"),
        ),
        name="Bear Call Spread",
    )
    r2 = analyze_strategy_payoff(bear_call)
    assert r2.net_initial_cash_flow == Decimal("400")
    assert r2.break_even.break_even_prices == (Decimal("104"),)
    assert r2.max_profit.net_pnl == Decimal("400")
    assert r2.max_loss.net_pnl == Decimal("-600")

    # 3. Bull Put Spread: S Put 100 @ 5, L Put 90 @ 1.50 -> CF0=+350, BE=96.5, MaxP=350, MaxL=-650
    bull_put = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.SHORT, "100", "1", "100", "5.00"),
            _leg(OptionType.PUT, PositionDirection.LONG, "90", "1", "100", "1.50"),
        ),
        name="Bull Put Spread",
    )
    r3 = analyze_strategy_payoff(bull_put)
    assert r3.net_initial_cash_flow == Decimal("350")
    assert r3.break_even.break_even_prices == (Decimal("96.5"),)
    assert r3.max_profit.net_pnl == Decimal("350")
    assert r3.max_loss.net_pnl == Decimal("-650")

    # 4. Bear Put Spread: L Put 100 @ 5, S Put 90 @ 1.50 -> CF0=-350, BE=96.5, MaxP=650, MaxL=-350
    bear_put = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "100", "1", "100", "5.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "90", "1", "100", "1.50"),
        ),
        name="Bear Put Spread",
    )
    r4 = analyze_strategy_payoff(bear_put)
    assert r4.net_initial_cash_flow == Decimal("-350")
    assert r4.break_even.break_even_prices == (Decimal("96.5"),)
    assert r4.max_profit.net_pnl == Decimal("650")
    assert r4.max_loss.net_pnl == Decimal("-350")

    # 5. Long Straddle: L Call 100 @ 4.50, L Put 100 @ 4.00 -> CF0=-850, BE=(91.5, 108.5)
    long_straddle = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "100", "4.50"),
            _leg(OptionType.PUT, PositionDirection.LONG, "100", "1", "100", "4.00"),
        ),
        name="Long Straddle",
    )
    r5 = analyze_strategy_payoff(long_straddle)
    assert r5.break_even.status == StrategyBreakEvenStatus.MULTIPLE_POINTS
    assert r5.break_even.break_even_prices == (Decimal("91.5"), Decimal("108.5"))
    assert r5.max_profit.status == BoundStatus.UNLIMITED
    assert r5.max_loss.net_pnl == Decimal("-850")

    # 6. Short Straddle: S Call 100 @ 4.50, S Put 100 @ 4.00 -> CF0=+850, BE=(91.5, 108.5)
    short_straddle = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.SHORT, "100", "1", "100", "4.50"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "100", "1", "100", "4.00"),
        ),
        name="Short Straddle",
    )
    r6 = analyze_strategy_payoff(short_straddle)
    assert r6.break_even.break_even_prices == (Decimal("91.5"), Decimal("108.5"))
    assert r6.max_profit.net_pnl == Decimal("850")
    assert r6.max_loss.status == BoundStatus.UNLIMITED

    # 7. Long Strangle: L Put 90 @ 2.00, L Call 110 @ 2.50 -> CF0=-450, BE=(85.5, 114.5)
    long_strangle = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "90", "1", "100", "2.00"),
            _leg(OptionType.CALL, PositionDirection.LONG, "110", "1", "100", "2.50"),
        ),
        name="Long Strangle",
    )
    r7 = analyze_strategy_payoff(long_strangle)
    assert r7.break_even.break_even_prices == (Decimal("85.5"), Decimal("114.5"))
    assert r7.max_profit.status == BoundStatus.UNLIMITED
    assert r7.max_loss.net_pnl == Decimal("-450")

    # 8. Short Strangle: S Put 90 @ 2.00, S Call 110 @ 2.50 -> CF0=+450, BE=(85.5, 114.5)
    short_strangle = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.SHORT, "90", "1", "100", "2.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "1", "100", "2.50"),
        ),
        name="Short Strangle",
    )
    r8 = analyze_strategy_payoff(short_strangle)
    assert r8.break_even.break_even_prices == (Decimal("85.5"), Decimal("114.5"))
    assert r8.max_profit.net_pnl == Decimal("450")
    assert r8.max_loss.status == BoundStatus.UNLIMITED

    # 9. Iron Condor: LP 85@.50, SP 90@2.00, SC 110@2.20, LC 115@.70 -> CF0=+300, BE=(87, 113)
    iron_condor = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "85", "1", "100", "0.50"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "90", "1", "100", "2.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "1", "100", "2.20"),
            _leg(OptionType.CALL, PositionDirection.LONG, "115", "1", "100", "0.70"),
        ),
        name="Iron Condor",
    )
    r9 = analyze_strategy_payoff(iron_condor)
    assert r9.net_initial_cash_flow == Decimal("300")
    assert r9.break_even.break_even_prices == (Decimal("87"), Decimal("113"))
    assert r9.max_profit.net_pnl == Decimal("300")
    assert r9.max_loss.net_pnl == Decimal("-200")

    # 10. Iron Butterfly: LP 90@1, SP 100@4.50, SC 100@4.50, LC 110@1 -> CF0=+700, BE=(93, 107)
    iron_butterfly = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "90", "1", "100", "1.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "100", "1", "100", "4.50"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100", "1", "100", "4.50"),
            _leg(OptionType.CALL, PositionDirection.LONG, "110", "1", "100", "1.00"),
        ),
        name="Iron Butterfly",
    )
    r10 = analyze_strategy_payoff(iron_butterfly)
    assert r10.net_initial_cash_flow == Decimal("700")
    assert r10.break_even.break_even_prices == (Decimal("93"), Decimal("107"))
    assert r10.max_profit.net_pnl == Decimal("700")
    assert r10.max_loss.net_pnl == Decimal("-300")


def test_heterogeneous_multipliers_across_legs() -> None:
    """Verify heterogeneous contract multipliers (standard 100 vs mini 10) aggregate accurately."""
    # Leg 0: LONG 1 standard call (m=100), K=100, p=5.00, c=1.00 -> U=100, CF0=-501.00
    # Leg 1: SHORT 5 mini calls (m=10), K=110, p=3.00, c=2.50 -> U=50, CF0=+147.50
    # Net CF0 = -353.50; slope on [100, 110] is +100 => BE = 100 + 353.50/100 = 103.535
    # Asymptotic upside slope on [110, +inf) is +100 - 50 = +50 > 0 => UNLIMITED max_profit!
    mixed = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "100", "5.00", "1.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "5", "10", "3.00", "2.50"),
        ),
        name="Standard vs Mini Call Spread",
    )
    report = analyze_strategy_payoff(mixed)
    assert report.has_uniform_multiplier is False
    assert report.net_initial_cash_flow == Decimal("-353.5")
    assert report.asymptotic_upside_slope == Decimal("50")
    assert report.break_even.break_even_prices == (Decimal("103.535"),)
    assert report.max_profit.status == BoundStatus.UNLIMITED
    assert report.max_loss.net_pnl == Decimal("-353.5")
    assert calculate_strategy_max_profit(mixed).status == BoundStatus.UNLIMITED

    # At S_T = 120: Leg 0 payoff = +2000, Leg 1 payoff = -500 -> payoff = +1500, P&L = +1146.50
    pt_with_legs = calculate_strategy_payoff_at_price(mixed, "120.00", include_leg_payoffs=True)
    assert pt_with_legs.expiry_payoff == Decimal("1500.00")
    assert pt_with_legs.net_pnl == Decimal("1146.50")
    assert len(pt_with_legs.leg_payoffs) == 2
    assert pt_with_legs.leg_payoffs[0].expiry_payoff == Decimal("2000.00")
    assert pt_with_legs.leg_payoffs[1].expiry_payoff == Decimal("-500.00")

    pt_no_legs = calculate_strategy_payoff_at_price(mixed, "120.00", include_leg_payoffs=False)
    assert pt_no_legs.leg_payoffs == ()
    assert pt_no_legs.net_pnl == Decimal("1146.50")


def test_mandatory_zero_cf0_call_ratio_regression() -> None:
    """Verify Long 1 Call K=90@9 + Short 4 Calls K=100@2.25 yields [0, 90] and {310/3}."""
    ratio = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "90.00", "1", "100", "9.00", "0.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "4", "100", "2.25", "0.00"),
        ),
        name="Zero-CF0 Call Ratio Spread",
    )
    cf = calculate_exact_strategy_cash_flows(ratio)
    assert cf.net_initial_cash_flow == Fraction(0)

    # Zero throughout [0, 90], positive on (90, 100], exact zero at 310/3
    assert calculate_exact_strategy_pnl_at_price(ratio, "0") == Fraction(0)
    assert calculate_exact_strategy_pnl_at_price(ratio, "45") == Fraction(0)
    assert calculate_exact_strategy_pnl_at_price(ratio, "90") == Fraction(0)
    assert calculate_exact_strategy_pnl_at_price(ratio, "95") == Fraction(500)
    assert calculate_exact_strategy_pnl_at_price(ratio, "100") == Fraction(1000)
    assert calculate_exact_strategy_pnl_at_price(ratio, Fraction(310, 3)) == Fraction(0)
    assert calculate_exact_strategy_pnl_at_price(ratio, "110") == Fraction(-2000)

    report = analyze_strategy_payoff(ratio)
    be = report.break_even
    assert be.status == StrategyBreakEvenStatus.INTERVAL
    assert len(be.segments) == 2

    # First component: bounded INTERVAL [0.00, 90.00], NOT a separate point at 90
    seg0 = be.segments[0]
    assert seg0.kind == BreakEvenStructureKind.INTERVAL
    assert seg0.lower_bound == Decimal("0.00")
    assert seg0.upper_bound == Decimal("90.00")
    assert seg0.upper_unbounded is False
    assert seg0.is_exact is True

    # Second component: rounded non-terminating POINT {310/3}
    seg1 = be.segments[1]
    assert seg1.kind == BreakEvenStructureKind.POINT
    assert seg1.price == Decimal("103.3333333333333333333333333")
    assert seg1.is_exact is False
    assert be.break_even_prices == (Decimal("103.3333333333333333333333333"),)

    # Max profit is +1000 at K=100; max loss is UNLIMITED on the upside (slope = -300)
    assert report.max_profit.net_pnl == Decimal("1000")
    assert report.max_loss.status == BoundStatus.UNLIMITED
    assert calculate_strategy_max_loss(ratio).status == BoundStatus.UNLIMITED


def test_upper_unbounded_interval_and_overlapping_itm_isolated_root() -> None:
    """Verify zero-CF0 upper-unbounded interval [K, +inf) and overlapping ITM single root."""
    # 1. Bull Put Spread where fees equal net credit -> CF0 = 0, flat 0 on [100, +inf)
    # Short Put K=100 @ 5.00 (credit +500), Long Put K=90 @ 1.50 (debit -150), fee = 350 -> CF0 = 0
    zero_cf_put_spread = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.SHORT, "100.00", "1", "100", "5.00", "350.00"),
            _leg(OptionType.PUT, PositionDirection.LONG, "90.00", "1", "100", "1.50", "0.00"),
        ),
        name="Zero-CF0 Put Spread",
    )
    be_unbounded = calculate_strategy_break_even(zero_cf_put_spread)
    assert be_unbounded.status == StrategyBreakEvenStatus.INTERVAL
    assert len(be_unbounded.segments) == 1
    assert be_unbounded.segments[0].kind == BreakEvenStructureKind.INTERVAL
    assert be_unbounded.segments[0].lower_bound == Decimal("100")
    assert be_unbounded.segments[0].upper_bound is None
    assert be_unbounded.segments[0].upper_unbounded is True
    assert be_unbounded.segments[0].is_exact is True

    # 2. Overlapping ITM Call/Put Gut Risk Reversal with CF0 = 0 -> isolated SINGLE_POINT at 100
    # Long 1 Call K=90 @ 6.00 (-600) + Short 1 Put K=110 @ 6.00 (+600) => CF0 = 0
    # On [90, 110], P&L = 100(S-90) - 100(110-S) = 200(S-100) => unique root S* = 100
    gut_rr = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "90.00", "1", "100", "6.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "110.00", "1", "100", "6.00"),
        ),
        name="Zero-CF0 Overlapping ITM Gut Risk Reversal",
    )
    be_gut = calculate_strategy_break_even(gut_rr)
    assert be_gut.status == StrategyBreakEvenStatus.SINGLE_POINT
    assert len(be_gut.segments) == 1
    assert be_gut.segments[0].price == Decimal("100")
    assert be_gut.segments[0].is_exact is True
    pt_at_100 = calculate_strategy_payoff_at_price(gut_rr, "100.00")
    assert pt_at_100.leg_payoffs[0].expiry_payoff == Decimal("1000.00")
    assert pt_at_100.leg_payoffs[1].expiry_payoff == Decimal("-1000.00")
    assert pt_at_100.net_pnl == Decimal("0.00")


def test_shared_strike_boundary_deduplication_adjacent_interval_merge_and_three_roots() -> None:
    """Verify strike-boundary deduplication, adjacent zero-interval merging, and 3-root solving."""
    # 1. Zero-cost Synthetic Forward at K=100 (shared root between [0, 100] and [100, +inf))
    syn_fwd = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100.00", "1", "100", "4.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "100.00", "1", "100", "4.00"),
        ),
        name="Zero-Cost Synthetic Forward",
    )
    be_syn = calculate_strategy_break_even(syn_fwd)
    assert be_syn.status == StrategyBreakEvenStatus.SINGLE_POINT
    assert be_syn.break_even_prices == (Decimal("100"),)

    # 2. Adjacent zero-P&L regimes [0, 90] and [90, 100] merging into [0, 100]:
    # Long 1 Call K=90 @ 0 + Short 1 Call K=90 @ 0 + Long 1 Call K=100 @ 0 -> zero on [0, 100]
    adj_zero = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "90.00", "1", "100", "0.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "90.00", "1", "100", "0.00"),
            _leg(OptionType.CALL, PositionDirection.LONG, "100.00", "1", "100", "0.00"),
        ),
        name="Adjacent Zero Intervals",
    )
    be_adj = calculate_strategy_break_even(adj_zero)
    assert be_adj.status == StrategyBreakEvenStatus.INTERVAL
    assert len(be_adj.segments) == 1
    assert be_adj.segments[0].lower_bound == Decimal("0.00")
    assert be_adj.segments[0].upper_bound == Decimal("100")

    # 3a. Disjoint bounded + upper-unbounded intervals on Iron Butterfly (credit = wing width):
    # P&L is 0 across [0, 90] AND across [110, +inf), and strictly positive on (90, 110).
    dual_interval_ib = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "90.00", "1", "100", "0.50"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "100.00", "1", "100", "5.50"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "1", "100", "5.50"),
            _leg(OptionType.CALL, PositionDirection.LONG, "110.00", "1", "100", "0.50"),
        ),
        name="Dual Zero-Wing Iron Butterfly",
    )
    be_dual_ib = calculate_strategy_break_even(dual_interval_ib)
    assert be_dual_ib.status == StrategyBreakEvenStatus.INTERVAL
    assert len(be_dual_ib.segments) == 2
    assert be_dual_ib.segments[0].lower_bound == Decimal("0.00")
    assert be_dual_ib.segments[0].upper_bound == Decimal("90")
    assert be_dual_ib.segments[1].lower_bound == Decimal("110")
    assert be_dual_ib.segments[1].upper_unbounded is True

    # 3b. Isolated point roots exactly on shared strike knots K=90 and K=110 (zero duplicates):
    # Short Straddle K=100 (credit +1000) + Short Strangle 90/110 @ 0 -> crosses 0 at 90 and 110!
    knot_roots = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.SHORT, "90.00", "1", "100", "0.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "100.00", "1", "100", "5.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "1", "100", "5.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110.00", "1", "100", "0.00"),
        ),
        name="Shared-Strike Knot Roots",
    )
    be_knots = calculate_strategy_break_even(knot_roots)
    assert be_knots.status == StrategyBreakEvenStatus.MULTIPLE_POINTS
    assert be_knots.break_even_prices == (Decimal("90"), Decimal("110"))

    # 4. Three isolated break-even points (oscillating 3-strike call ladder):
    # L 1 Call K=90 @ 3.00 (-300)
    # S 3 Calls K=100 @ 1.20 (+360)
    # L 3 Calls K=110 @ 0.70 (-210)
    # CF0 = -300 + 360 - 210 = -150
    # Knot P&Ls:
    # - S <= 90: -150
    # - S = 100: -150 + 100*(10) = +850 => Root 1 in (90, 100): 90 + 150/100 = 91.50
    # - S = 110: +850 - 200*(10) = -1150 => Root 2 in (100, 110): 100 + 850/200 = 104.25
    # - S > 110: slope = +100 - 300 + 300 = +100 => Root 3 in (110, inf): 110 + 1150/100 = 121.50
    three_roots = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "90.00", "1", "100", "3.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100.00", "3", "100", "1.20"),
            _leg(OptionType.CALL, PositionDirection.LONG, "110.00", "3", "100", "0.70"),
        ),
        name="Three-Root Oscillating Call Ladder",
    )
    be_three = calculate_strategy_break_even(three_roots)
    assert be_three.status == StrategyBreakEvenStatus.MULTIPLE_POINTS
    assert be_three.break_even_prices == (
        Decimal("91.5"),
        Decimal("104.25"),
        Decimal("121.5"),
    )


def test_always_losing_and_always_profitable_strategies() -> None:
    """Verify negative max_profit on always-losing and positive max_loss on always-profitable."""
    # 1. Always-losing offsetting pair with fees: L Call 100 @ 5 + S Call 100 @ 5 (fees 2.50 each)
    # Net P&L == -5.00 identically for all S_T >= 0
    always_lose = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "100", "5.00", "2.50"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "100", "1", "100", "5.00", "2.50"),
        ),
        name="Always Losing Offset",
    )
    lose_rep = analyze_strategy_payoff(always_lose)
    assert calculate_strategy_max_profit(always_lose).net_pnl == Decimal("-5")
    assert calculate_strategy_max_loss(always_lose).net_pnl == Decimal("-5")
    assert lose_rep.max_profit.net_pnl == Decimal("-5")
    assert lose_rep.max_loss.net_pnl == Decimal("-5")
    assert lose_rep.break_even.status == StrategyBreakEvenStatus.NONE
    assert "strictly negative" in (lose_rep.break_even.reason or "")

    # 2. Always-profitable Box Spread (100/110 width = 1000) entered at debit -975 -> +25 always:
    # L Call 100 @ 6 (-600), S Call 110 @ 2 (+200), L Put 110 @ 6 (-600), S Put 100 @ 0.25 (+25)
    always_win_box = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "100", "6.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110", "1", "100", "2.00"),
            _leg(OptionType.PUT, PositionDirection.LONG, "110", "1", "100", "6.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "100", "1", "100", "0.25"),
        ),
        name="Arbitrage Box Spread",
    )
    win_rep = analyze_strategy_payoff(always_win_box)
    assert calculate_strategy_max_profit(always_win_box).net_pnl == Decimal("25")
    assert calculate_strategy_max_loss(always_win_box).net_pnl == Decimal("25")
    assert win_rep.max_profit.net_pnl == Decimal("25")
    assert win_rep.max_loss.net_pnl == Decimal("25")
    assert win_rep.break_even.status == StrategyBreakEvenStatus.NONE
    assert "strictly positive" in (win_rep.break_even.reason or "")


def test_compatibility_rejections_and_no_partial_results() -> None:
    """Verify expiration, exercise style, underlying, currency, and input rejections."""
    # 1. Different expiration dates (valid general Strategy, rejected by Phase 3 service)
    cal_spread = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", expiration_date=date(2026, 6, 19)),
            _leg(
                OptionType.CALL,
                PositionDirection.SHORT,
                "100",
                expiration_date=date(2026, 9, 18),
            ),
        ),
        name="Calendar Spread",
    )
    assert cal_spread.has_uniform_expiration is False

    for fn in (
        validate_strategy_for_expiry_payoff,
        calculate_exact_strategy_cash_flows,
        calculate_strategy_break_even,
        calculate_strategy_max_profit,
        calculate_strategy_max_loss,
        analyze_strategy_payoff,
    ):
        with pytest.raises(StrategyConsistencyError, match="incompatible with strategy expiration"):
            fn(cal_spread)

    with pytest.raises(StrategyConsistencyError, match="incompatible with strategy expiration"):
        calculate_strategy_expiry_payoff(cal_spread, "100")
    with pytest.raises(StrategyConsistencyError, match="incompatible with strategy expiration"):
        calculate_strategy_payoff_at_price(cal_spread, "100")
    with pytest.raises(StrategyConsistencyError, match="incompatible with strategy expiration"):
        calculate_exact_strategy_pnl_at_price(cal_spread, "100")

    # 2. American and Bermudan exercise style rejection
    for bad_style in (ExerciseStyle.AMERICAN, ExerciseStyle.BERMUDAN):
        non_euro = _strategy(
            (
                _leg(OptionType.CALL, PositionDirection.LONG, "100"),
                _leg(OptionType.CALL, PositionDirection.SHORT, "110", exercise_style=bad_style),
            ),
            name=f"Non-European {bad_style.value}",
        )
        with pytest.raises(UnsupportedContractError, match="supports only EUROPEAN"):
            analyze_strategy_payoff(non_euro)
        with pytest.raises(UnsupportedContractError, match="supports only EUROPEAN"):
            calculate_strategy_payoff_at_price(non_euro, "105")

    # 3. Defense-in-depth safeguards against unvalidated Strategy.model_construct bypasses
    with pytest.raises(DomainValidationError, match="strategy must be a Strategy instance"):
        validate_strategy_for_expiry_payoff("not-a-strategy")  # type: ignore[arg-type]

    empty_bypass = Strategy.model_construct(
        strategy_id="s-empty",
        name="Empty",
        description="",
        legs=(),
        created_at=_TS,
        metadata={},
    )
    with pytest.raises(StrategyConsistencyError, match="at least one StrategyLeg"):
        validate_strategy_for_expiry_payoff(empty_bypass)

    underlying_bypass = Strategy.model_construct(
        strategy_id="s-und",
        name="Mismatched Underlying",
        description="",
        legs=(
            _leg(underlying_asset_id="asset-aapl-001"),
            _leg(underlying_asset_id="asset-msft-002"),
        ),
        created_at=_TS,
        metadata={},
    )
    with pytest.raises(StrategyConsistencyError, match="incompatible with strategy underlying"):
        validate_strategy_for_expiry_payoff(underlying_bypass)

    currency_bypass = Strategy.model_construct(
        strategy_id="s-cur",
        name="Mismatched Currency",
        description="",
        legs=(
            _leg(currency="USD"),
            _leg(currency="EUR"),
        ),
        created_at=_TS,
        metadata={},
    )
    with pytest.raises(CurrencyMismatchError, match="incompatible with strategy currency"):
        validate_strategy_for_expiry_payoff(currency_bypass)


def test_invalid_expiry_prices_and_flags_rejected() -> None:
    """Verify negative, float, bool, NaN, Infinity expiry prices and non-bool flags fail."""
    strat = _strategy((_leg(),))

    for bad_price in ("-0.01", "-100", "NaN", "Infinity", "-Infinity", 105.5, True):
        with pytest.raises(DomainValidationError):
            calculate_strategy_expiry_payoff(strat, bad_price)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError):
            calculate_strategy_payoff_at_price(strat, bad_price)  # type: ignore[arg-type]
        with pytest.raises(DomainValidationError):
            calculate_exact_strategy_pnl_at_price(strat, bad_price)  # type: ignore[arg-type]

    with pytest.raises(DomainValidationError, match="expiry_price cannot be negative"):
        calculate_exact_strategy_pnl_at_price(strat, Fraction(-1, 3))

    with pytest.raises(DomainValidationError, match="include_leg_payoffs must be a boolean"):
        calculate_strategy_payoff_at_price(
            strat,
            "105",
            include_leg_payoffs="yes",  # type: ignore[arg-type]
        )


def test_caller_decimal_context_isolation_and_extreme_magnitudes() -> None:
    """Verify invariance to caller getcontext().prec and extreme-magnitude precision handling."""
    # High-magnitude K=10^8 with 3-contract repeating-decimal root + micro-magnitude K=0.0005
    high_mag = _strategy(
        (
            _leg(
                OptionType.CALL,
                PositionDirection.LONG,
                "100000000.00",
                "3",
                "100",
                "150000.00",
                "1.00",
            ),
            _leg(
                OptionType.CALL,
                PositionDirection.SHORT,
                "110000000.00",
                "1",
                "100",
                "50000.00",
                "0.00",
            ),
        ),
        name="High Magnitude Ratio",
    )
    micro_mag = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "0.0005", "3", "1", "0.0001", "0.00"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "0.0002", "1", "1", "0.00001", "0.00"),
        ),
        name="Micro Magnitude Put Spread",
    )

    baseline_high = analyze_strategy_payoff(high_mag)
    baseline_micro = analyze_strategy_payoff(micro_mag)
    baseline_pt = calculate_strategy_payoff_at_price(high_mag, "105000000.00")

    for caller_prec in (6, 50):
        with localcontext() as ctx:
            ctx.prec = caller_prec
            assert getcontext().prec == caller_prec
            assert analyze_strategy_payoff(high_mag) == baseline_high
            assert analyze_strategy_payoff(micro_mag) == baseline_micro
            assert calculate_strategy_payoff_at_price(high_mag, "105000000.00") == baseline_pt
            assert getcontext().prec == caller_prec

    # Rounded bounded and upper-unbounded interval endpoints (32-digit strikes -> is_exact=False)
    rounded_strike = "100.00000000000000000000000000001"
    bounded_32 = _strategy(
        (_leg(OptionType.CALL, PositionDirection.LONG, rounded_strike, "1", "1", "0.00"),)
    )
    be_b32 = calculate_strategy_break_even(bounded_32)
    assert be_b32.segments[0].is_exact is False

    unbounded_32 = _strategy(
        (_leg(OptionType.PUT, PositionDirection.LONG, rounded_strike, "1", "1", "0.00"),)
    )
    be_u32 = calculate_strategy_break_even(unbounded_32)
    assert be_u32.segments[0].upper_unbounded is True
    assert be_u32.segments[0].is_exact is False

    # Precision-collapse guards when ultra-close 32-digit strikes collapse at 28-digit precision:
    # 1) Collapsed zero-P&L interval [100, 100 + 1e-30]
    collapsed_interval = _strategy(
        (
            _leg(OptionType.PUT, PositionDirection.LONG, "100", "1", "1", "0.00"),
            _leg(OptionType.CALL, PositionDirection.LONG, rounded_strike, "1", "1", "0.00"),
        )
    )
    with pytest.raises(PayoffCalculationError, match="interval endpoints collapse"):
        calculate_strategy_break_even(collapsed_interval)

    # 2) Two distinct analytical point roots around K=100 differing at the 32nd digit
    collapsed_points = _strategy(
        (
            _leg(OptionType.CALL, PositionDirection.LONG, "100", "1", "1", "1E-31"),
            _leg(OptionType.PUT, PositionDirection.LONG, "100", "1", "1", "1E-31"),
        )
    )
    with pytest.raises(PayoffCalculationError, match="segments collapse at 28-digit"):
        calculate_strategy_break_even(collapsed_points)
