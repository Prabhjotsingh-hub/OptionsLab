"""Unit, boundary, and algebraic property tests for the Core Options Payoff Engine."""

from __future__ import annotations

import itertools
from datetime import UTC, date, datetime
from decimal import Decimal, getcontext, localcontext

import pytest
from pydantic import ValidationError

from core.enums import (
    BoundStatus,
    BreakEvenStatus,
    ExerciseStyle,
    Moneyness,
    OptionType,
    PositionDirection,
    SettlementType,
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
from core.payoff import (
    CALCULATION_DECIMAL_PRECISION,
    analyze_position_payoff,
    calculate_break_even,
    calculate_contract_expiry_payoff,
    calculate_intrinsic_value_per_unit,
    calculate_max_loss,
    calculate_max_profit,
    calculate_payoff_range,
    calculate_payoff_series,
    calculate_position_payoff_at_price,
    classify_expiry_moneyness,
    generate_price_grid,
    validate_european_contract,
)


def _make_contract(
    option_type: OptionType = OptionType.CALL,
    strike: str = "100.00",
    multiplier: str = "100",
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    currency: str = "USD",
) -> OptionContract:
    """Create a deterministic OptionContract for payoff tests."""
    return OptionContract(
        contract_id=f"opt-{option_type.value.lower()}-{strike}",
        underlying_asset_id="asset-test-001",
        option_type=option_type,
        strike_price=Decimal(strike),
        expiration_date=date(2026, 6, 19),
        exercise_style=exercise_style,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=Decimal(multiplier),
        currency=currency,
    )


def _make_position(
    option_type: OptionType = OptionType.CALL,
    direction: PositionDirection = PositionDirection.LONG,
    strike: str = "100.00",
    quantity: str = "1",
    multiplier: str = "100",
    entry_premium: str = "5.00",
    transaction_cost: str = "0.00",
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
) -> OptionPosition:
    """Create a deterministic OptionPosition for payoff tests."""
    contract = _make_contract(
        option_type=option_type,
        strike=strike,
        multiplier=multiplier,
        exercise_style=exercise_style,
    )
    return OptionPosition(
        position_id=f"pos-{direction.value.lower()}-{option_type.value.lower()}",
        contract=contract,
        direction=direction,
        quantity=Decimal(quantity),
        entry_premium=Decimal(entry_premium),
        transaction_cost=Decimal(transaction_cost),
        currency="USD",
        created_at=datetime(2026, 3, 15, 14, 30, 0, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    ("expiry_price", "expected_moneyness", "expected_intrinsic", "expected_gross", "expected_pnl"),
    [
        # OTM (S_T = 90 < K = 100): intrinsic = 0, gross = 0, net_pnl = -500 - 1.50 = -501.50
        ("90.00", Moneyness.OTM, "0.00", "0.00", "-501.50"),
        # ATM (S_T = 100 == K = 100): intrinsic = 0, gross = 0, net_pnl = -501.50
        ("100.00", Moneyness.ATM, "0.00", "0.00", "-501.50"),
        # ITM below break-even (S_T = 103): intrinsic = 3, gross = 300, net_pnl = -201.50
        ("103.00", Moneyness.ITM, "3.00", "300.00", "-201.50"),
        # Exact break-even (S_T = 105.015): intrinsic = 5.015, gross = 501.50, net_pnl = 0.00
        ("105.015", Moneyness.ITM, "5.015", "501.500", "0.000"),
        # Deep ITM (S_T = 120): intrinsic = 20, gross = 2000, net_pnl = 2000 - 501.50 = +1498.50
        ("120.00", Moneyness.ITM, "20.00", "2000.00", "1498.50"),
    ],
)
def test_long_call_itm_atm_otm_payoff_and_pnl(
    expiry_price: str,
    expected_moneyness: Moneyness,
    expected_intrinsic: str,
    expected_gross: str,
    expected_pnl: str,
) -> None:
    """Verify Long Call ITM, ATM, and OTM intrinsic value, gross payoff, and net P&L."""
    position = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.LONG,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="5.00",
        transaction_cost="1.50",
    )
    point = calculate_position_payoff_at_price(position, expiry_price)
    assert point.moneyness == expected_moneyness
    assert point.intrinsic_value_per_unit == Decimal(expected_intrinsic)
    assert point.gross_payoff == Decimal(expected_gross)
    assert point.expiry_payoff == Decimal(expected_gross)
    assert point.net_pnl == Decimal(expected_pnl)
    assert not (point.net_pnl == Decimal("0") and point.net_pnl.is_signed())


@pytest.mark.parametrize(
    (
        "expiry_price",
        "expected_moneyness",
        "expected_intrinsic",
        "expected_gross",
        "expected_expiry_payoff",
        "expected_pnl",
    ),
    [
        # OTM (S_T = 85 < K = 100): gross = 0, expiry_payoff = 0, net_pnl = +500 - 1.50 = +498.50
        ("85.00", Moneyness.OTM, "0.00", "0.00", "0.00", "498.50"),
        # ATM (S_T = 100 == K = 100): gross = 0, expiry_payoff = 0, net_pnl = +498.50
        ("100.00", Moneyness.ATM, "0.00", "0.00", "0.00", "498.50"),
        # Exact break-even (S_T = 104.985): gross = 498.50, expiry = -498.50, net_pnl = 0.00
        ("104.985", Moneyness.ITM, "4.985", "498.500", "-498.500", "0.000"),
        # Deep ITM (S_T = 120): gross = 2000, expiry = -2000, net_pnl = -2000 + 498.50 = -1501.50
        ("120.00", Moneyness.ITM, "20.00", "2000.00", "-2000.00", "-1501.50"),
    ],
)
def test_short_call_itm_atm_otm_payoff_and_pnl(
    expiry_price: str,
    expected_moneyness: Moneyness,
    expected_intrinsic: str,
    expected_gross: str,
    expected_expiry_payoff: str,
    expected_pnl: str,
) -> None:
    """Verify Short Call ITM, ATM, and OTM obligation and net P&L with fees reducing P&L."""
    position = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="5.00",
        transaction_cost="1.50",
    )
    point = calculate_position_payoff_at_price(position, expiry_price)
    assert point.moneyness == expected_moneyness
    assert point.intrinsic_value_per_unit == Decimal(expected_intrinsic)
    assert point.gross_payoff == Decimal(expected_gross)
    assert point.expiry_payoff == Decimal(expected_expiry_payoff)
    assert point.net_pnl == Decimal(expected_pnl)


@pytest.mark.parametrize(
    ("expiry_price", "expected_moneyness", "expected_intrinsic", "expected_gross", "expected_pnl"),
    [
        # OTM (S_T = 115 > K = 100): intrinsic = 0, gross = 0, net_pnl = -400 - 2.00 = -402.00
        ("115.00", Moneyness.OTM, "0.00", "0.00", "-402.00"),
        # ATM (S_T = 100 == K = 100): intrinsic = 0, gross = 0, net_pnl = -402.00
        ("100.00", Moneyness.ATM, "0.00", "0.00", "-402.00"),
        # Exact break-even (S_T = 95.98): intrinsic = 4.02, gross = 402.00, net_pnl = 0.00
        ("95.98", Moneyness.ITM, "4.02", "402.00", "0.00"),
        # Deep ITM (S_T = 75): intrinsic = 25, gross = 2500, net_pnl = 2500 - 402.00 = +2098.00
        ("75.00", Moneyness.ITM, "25.00", "2500.00", "2098.00"),
        # Zero underlying price (S_T = 0): intrinsic = 100, gross = 10000, net_pnl = +9598.00
        ("0.00", Moneyness.ITM, "100.00", "10000.00", "9598.00"),
    ],
)
def test_long_put_itm_atm_otm_payoff_and_pnl(
    expiry_price: str,
    expected_moneyness: Moneyness,
    expected_intrinsic: str,
    expected_gross: str,
    expected_pnl: str,
) -> None:
    """Verify Long Put ITM, ATM, and OTM intrinsic value, gross payoff, and net P&L."""
    position = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="4.00",
        transaction_cost="2.00",
    )
    point = calculate_position_payoff_at_price(position, expiry_price)
    assert point.moneyness == expected_moneyness
    assert point.intrinsic_value_per_unit == Decimal(expected_intrinsic)
    assert point.gross_payoff == Decimal(expected_gross)
    assert point.expiry_payoff == Decimal(expected_gross)
    assert point.net_pnl == Decimal(expected_pnl)


@pytest.mark.parametrize(
    (
        "expiry_price",
        "expected_moneyness",
        "expected_intrinsic",
        "expected_gross",
        "expected_expiry_payoff",
        "expected_pnl",
    ),
    [
        # OTM (S_T = 115 > K = 100): gross = 0, expiry = 0, net_pnl = +400 - 2.00 = +398.00
        ("115.00", Moneyness.OTM, "0.00", "0.00", "0.00", "398.00"),
        # ATM (S_T = 100 == K = 100): gross = 0, expiry = 0, net_pnl = +398.00
        ("100.00", Moneyness.ATM, "0.00", "0.00", "0.00", "398.00"),
        # Exact break-even (S_T = 96.02): gross = 398.00, expiry = -398.00, net_pnl = 0.00
        ("96.02", Moneyness.ITM, "3.98", "398.00", "-398.00", "0.00"),
        # Deep ITM (S_T = 75): gross = 2500, expiry = -2500, net_pnl = -2500 + 398.00 = -2102.00
        ("75.00", Moneyness.ITM, "25.00", "2500.00", "-2500.00", "-2102.00"),
        # Zero underlying price (S_T = 0): gross = 10000, expiry = -10000, net_pnl = -9602.00
        ("0.00", Moneyness.ITM, "100.00", "10000.00", "-10000.00", "-9602.00"),
    ],
)
def test_short_put_itm_atm_otm_payoff_and_pnl(
    expiry_price: str,
    expected_moneyness: Moneyness,
    expected_intrinsic: str,
    expected_gross: str,
    expected_expiry_payoff: str,
    expected_pnl: str,
) -> None:
    """Verify Short Put ITM, ATM, and OTM obligation and net P&L."""
    position = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="4.00",
        transaction_cost="2.00",
    )
    point = calculate_position_payoff_at_price(position, expiry_price)
    assert point.moneyness == expected_moneyness
    assert point.intrinsic_value_per_unit == Decimal(expected_intrinsic)
    assert point.gross_payoff == Decimal(expected_gross)
    assert point.expiry_payoff == Decimal(expected_expiry_payoff)
    assert point.net_pnl == Decimal(expected_pnl)


def test_multiple_contracts_and_non_standard_multipliers() -> None:
    """Verify payoff scaling across multiple contracts and non-100 multipliers (e.g. 75, 10, 1)."""
    # 4 contracts, multiplier 75 (300 total units), strike 24000, premium 150, fee 60
    pos = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.LONG,
        strike="24000.00",
        quantity="4",
        multiplier="75",
        entry_premium="150.00",
        transaction_cost="60.00",
    )
    # Total gross premium = 150 * 75 * 4 = 45000.00; net_initial_cash_flow = -45060.00
    assert pos.net_initial_cash_flow == Decimal("-45060.00")

    # Break-even: 24000 + 45060 / 300 = 24000 + 150.20 = 24150.20
    be = calculate_break_even(pos)
    assert be.status == BreakEvenStatus.UNIQUE
    assert be.break_even_price == Decimal("24150.20")

    point_at_be = calculate_position_payoff_at_price(pos, "24150.20")
    assert point_at_be.net_pnl == Decimal("0.00")

    # Contract-only payoff check with direction=SHORT and multiplier=75
    short_contract_payoff = calculate_contract_expiry_payoff(
        contract=pos.contract,
        expiry_price="24200.00",
        quantity="4",
        direction=PositionDirection.SHORT,
    )
    assert short_contract_payoff == Decimal("-60000.00")

    otm_contract_payoff = calculate_contract_expiry_payoff(
        contract=pos.contract,
        expiry_price="23900.00",
        quantity="4",
        direction=PositionDirection.SHORT,
    )
    assert otm_contract_payoff == Decimal("0.00")
    assert not otm_contract_payoff.is_signed()


def test_non_terminating_decimal_break_even_and_context_isolation() -> None:
    """Verify P2-F01 non-terminating rational break-even precision and caller context isolation."""
    # Quantity = 3, Multiplier = 100 (300 units), Strike = 100, Premium = 5, Transaction cost = 1
    # Exact analytical break-even: 100 + 1501 / 300 = 105 + 1/300 = 105.0033333333333333333333333...
    pos = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.LONG,
        strike="100.00",
        quantity="3",
        multiplier="100",
        entry_premium="5.00",
        transaction_cost="1.00",
    )
    expected_be = Decimal("105.0033333333333333333333333")
    assert len(expected_be.as_tuple().digits) == CALCULATION_DECIMAL_PRECISION

    # Verify engine results are invariant across caller ambient Decimal precisions 6, 28, and 50
    for caller_prec in (6, 28, 50):
        with localcontext() as outer_ctx:
            outer_ctx.prec = caller_prec
            be = calculate_break_even(pos)
            assert getcontext().prec == caller_prec
            assert be.status == BreakEvenStatus.UNIQUE
            assert be.break_even_price == expected_be

            pt = calculate_position_payoff_at_price(pos, expected_be)
            assert getcontext().prec == caller_prec
            # Residual is (105.0033333333333333333333333 - 100) * 300 - 1501 = -1.0E-23
            assert pt.net_pnl == Decimal("-1.0E-23")
            # Mathematically justified 1-ULP bound: |residual| <= (q * m) * 10^-(prec - 4) = 3E-22
            max_theoretical_residual = (
                pos.quantity
                * pos.contract.multiplier
                * Decimal(10) ** -(CALCULATION_DECIMAL_PRECISION - 4)
            )
            assert abs(pt.net_pnl) <= max_theoretical_residual

            grid = generate_price_grid("90.00", "120.00", steps=4)
            assert grid == (
                Decimal("90.00"),
                Decimal("100.00"),
                Decimal("110.00"),
                Decimal("120.00"),
            )

            # Verify 7-significant-digit position report under caller_prec = 6, 28, 50
            large_pos = _make_position(
                option_type=OptionType.CALL,
                direction=PositionDirection.LONG,
                strike="24000.00",
                quantity="4",
                multiplier="75",
                entry_premium="150.00",
                transaction_cost="60.25",
            )
            large_report = analyze_position_payoff(large_pos, expiry_prices=["24200.00"])
            assert large_report.net_initial_cash_flow == Decimal("-45060.25")
            assert large_report.series[0].net_pnl == Decimal("14939.75")


def test_zero_initial_cash_flow_break_even_ranges() -> None:
    """Verify P2-F03 BreakEvenStatus.RANGE for calls ([0, K]) and puts ([K, inf)) when CF0 == 0."""
    # 1. Long Call with zero premium and zero transaction cost -> [0.00, 100.00]
    zero_long_call = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.LONG,
        strike="100.00",
        entry_premium="0.00",
        transaction_cost="0.00",
    )
    be_zlc = calculate_break_even(zero_long_call)
    assert be_zlc.status == BreakEvenStatus.RANGE
    assert be_zlc.break_even_price is None
    assert be_zlc.lower_bound == Decimal("0.00")
    assert be_zlc.upper_bound == Decimal("100.00")
    assert be_zlc.upper_unbounded is False
    assert calculate_position_payoff_at_price(zero_long_call, "0.00").net_pnl == Decimal("0.00")
    assert calculate_position_payoff_at_price(zero_long_call, "100.00").net_pnl == Decimal("0.00")
    assert calculate_position_payoff_at_price(zero_long_call, "101.00").net_pnl == Decimal("100.00")

    # 2. Long Put with zero premium and zero transaction cost -> [100.00, infinity)
    zero_long_put = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="100.00",
        entry_premium="0.00",
        transaction_cost="0.00",
    )
    be_zlp = calculate_break_even(zero_long_put)
    assert be_zlp.status == BreakEvenStatus.RANGE
    assert be_zlp.break_even_price is None
    assert be_zlp.lower_bound == Decimal("100.00")
    assert be_zlp.upper_bound is None
    assert be_zlp.upper_unbounded is True
    assert calculate_position_payoff_at_price(zero_long_put, "100.00").net_pnl == Decimal("0.00")
    assert calculate_position_payoff_at_price(zero_long_put, "250.00").net_pnl == Decimal("0.00")
    assert calculate_position_payoff_at_price(zero_long_put, "0.00").net_pnl == Decimal("10000.00")

    # 3. Short Call where gross premium ($5.00) equals fee ($5.00) -> CF0 == 0 -> [0, 100]
    fee_equal_short_call = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="0.05",
        transaction_cost="5.00",
    )
    assert fee_equal_short_call.net_initial_cash_flow == Decimal("0.00")
    be_fesc = calculate_break_even(fee_equal_short_call)
    assert be_fesc.status == BreakEvenStatus.RANGE
    assert be_fesc.break_even_price is None
    assert be_fesc.lower_bound == Decimal("0.00")
    assert be_fesc.upper_bound == Decimal("100.00")
    assert be_fesc.upper_unbounded is False
    assert calculate_position_payoff_at_price(fee_equal_short_call, "0.00").net_pnl == Decimal(
        "0.00"
    )
    assert calculate_position_payoff_at_price(fee_equal_short_call, "100.00").net_pnl == Decimal(
        "0.00"
    )
    assert calculate_position_payoff_at_price(fee_equal_short_call, "105.00").net_pnl == Decimal(
        "-500.00"
    )

    # 4. Short Put where gross premium ($5.00) equals fee ($5.00) -> CF0 == 0 -> [100, inf)
    fee_equal_short_put = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="0.05",
        transaction_cost="5.00",
    )
    assert fee_equal_short_put.net_initial_cash_flow == Decimal("0.00")
    be_fesp = calculate_break_even(fee_equal_short_put)
    assert be_fesp.status == BreakEvenStatus.RANGE
    assert be_fesp.break_even_price is None
    assert be_fesp.lower_bound == Decimal("100.00")
    assert be_fesp.upper_bound is None
    assert be_fesp.upper_unbounded is True
    assert calculate_position_payoff_at_price(fee_equal_short_put, "100.00").net_pnl == Decimal(
        "0.00"
    )
    assert calculate_position_payoff_at_price(fee_equal_short_put, "150.00").net_pnl == Decimal(
        "0.00"
    )
    assert calculate_position_payoff_at_price(fee_equal_short_put, "0.00").net_pnl == Decimal(
        "-10000.00"
    )


def test_break_even_unreachable_cases() -> None:
    """Verify explicit BreakEvenStatus.UNREACHABLE when no S_T >= 0 can achieve net_pnl == 0."""
    # 1. Short Call where transaction_cost (15.00) > total_entry_premium (10.00)
    short_call_high_fee = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="0.10",
        transaction_cost="15.00",
    )
    be_sc = calculate_break_even(short_call_high_fee)
    assert be_sc.status == BreakEvenStatus.UNREACHABLE
    assert be_sc.break_even_price is None
    assert be_sc.reason is not None

    # 2. Short Put where transaction_cost (15.00) > total_entry_premium (10.00)
    short_put_high_fee = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="0.10",
        transaction_cost="15.00",
    )
    be_sp_fee = calculate_break_even(short_put_high_fee)
    assert be_sp_fee.status == BreakEvenStatus.UNREACHABLE
    assert be_sp_fee.break_even_price is None

    # 3. Long Put where per-unit cost (strike 10.00, premium 10.50) > strike
    long_put_excess_cost = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="10.00",
        quantity="1",
        multiplier="100",
        entry_premium="10.50",
        transaction_cost="0.00",
    )
    be_lp = calculate_break_even(long_put_excess_cost)
    assert be_lp.status == BreakEvenStatus.UNREACHABLE
    assert be_lp.break_even_price is None

    # 4. Short Put where net credit per unit (strike 10.00, premium 11.00) > strike
    short_put_excess_credit = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="10.00",
        quantity="1",
        multiplier="100",
        entry_premium="11.00",
        transaction_cost="0.00",
    )
    be_sp_credit = calculate_break_even(short_put_excess_credit)
    assert be_sp_credit.status == BreakEvenStatus.UNREACHABLE
    assert be_sp_credit.break_even_price is None

    # 5. Boundary where break-even is S_T* = 0.00 (Long Put with premium == strike, fee == 0)
    long_put_zero_be = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="10.00",
        quantity="1",
        multiplier="100",
        entry_premium="10.00",
        transaction_cost="0.00",
    )
    be_lp_zero = calculate_break_even(long_put_zero_be)
    assert be_lp_zero.status == BreakEvenStatus.UNIQUE
    assert be_lp_zero.break_even_price == Decimal("0.00")
    assert not be_lp_zero.break_even_price.is_signed()

    # 6. Boundary where Short Put break-even is exactly S_T* = 0.00 (premium == strike, fee == 0)
    short_put_zero_be = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="10.00",
        quantity="1",
        multiplier="100",
        entry_premium="10.00",
        transaction_cost="0.00",
    )
    be_sp_zero = calculate_break_even(short_put_zero_be)
    assert be_sp_zero.status == BreakEvenStatus.UNIQUE
    assert be_sp_zero.break_even_price == Decimal("0.00")
    assert not be_sp_zero.break_even_price.is_signed()


def test_max_profit_and_max_loss_across_all_four_position_types() -> None:
    """Verify max profit, max loss, and unlimited classification for all 4 position types."""
    # 1. Long Call: unlimited profit, finite loss (-501.25)
    long_call = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.LONG,
        strike="100.00",
        entry_premium="5.00",
        transaction_cost="1.25",
    )
    lc_report = analyze_position_payoff(long_call, expiry_prices=["90.00", "100.00", "110.00"])
    assert lc_report.has_unlimited_profit is True
    assert lc_report.has_unlimited_loss is False
    assert lc_report.max_profit.status == BoundStatus.UNLIMITED
    assert lc_report.max_profit.net_pnl is None
    assert lc_report.max_loss.status == BoundStatus.FINITE
    assert lc_report.max_loss.net_pnl == Decimal("-501.25")
    assert len(lc_report.series) == 3

    # 2. Short Call: finite profit (+498.75), unlimited loss
    short_call = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.SHORT,
        strike="100.00",
        entry_premium="5.00",
        transaction_cost="1.25",
    )
    sc_report = analyze_position_payoff(short_call)
    assert sc_report.has_unlimited_profit is False
    assert sc_report.has_unlimited_loss is True
    assert sc_report.max_profit.status == BoundStatus.FINITE
    assert sc_report.max_profit.net_pnl == Decimal("498.75")
    assert sc_report.max_loss.status == BoundStatus.UNLIMITED
    assert sc_report.max_loss.net_pnl is None
    assert sc_report.series == ()

    # 3. Long Put: finite profit at S_T=0 (10000 - 401.00 = 9599.00), finite loss (-401.00)
    long_put = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="100.00",
        entry_premium="4.00",
        transaction_cost="1.00",
    )
    lp_report = analyze_position_payoff(long_put)
    assert lp_report.has_unlimited_profit is False
    assert lp_report.has_unlimited_loss is False
    assert lp_report.max_profit.status == BoundStatus.FINITE
    assert lp_report.max_profit.net_pnl == Decimal("9599.00")
    assert lp_report.max_loss.status == BoundStatus.FINITE
    assert lp_report.max_loss.net_pnl == Decimal("-401.00")

    # 4. Short Put: finite profit (+399.00), finite loss at S_T=0 (399.00 - 10000 = -9601.00)
    short_put = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="100.00",
        entry_premium="4.00",
        transaction_cost="1.00",
    )
    sp_report = analyze_position_payoff(short_put)
    assert sp_report.has_unlimited_profit is False
    assert sp_report.has_unlimited_loss is False
    assert sp_report.max_profit.status == BoundStatus.FINITE
    assert sp_report.max_profit.net_pnl == Decimal("399.00")
    assert sp_report.max_loss.status == BoundStatus.FINITE
    assert sp_report.max_loss.net_pnl == Decimal("-9601.00")


def test_max_profit_and_max_loss_always_losing_and_always_profitable_positions() -> None:
    """Verify P2-F02 signed extrema when a position always loses money or always profits."""
    # Case A: Always-losing Short Call (Strike=100, Qty=1, Mult=100, Premium=0.10, Fee=15.00)
    # Gross credit = +10.00, fee = -15.00 -> CF0 = -5.00. Max attainable P&L must be -5.00.
    always_losing_sc = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.SHORT,
        strike="100.00",
        quantity="1",
        multiplier="100",
        entry_premium="0.10",
        transaction_cost="15.00",
    )
    sc_max_profit = calculate_max_profit(always_losing_sc)
    sc_max_loss = calculate_max_loss(always_losing_sc)
    assert sc_max_profit.status == BoundStatus.FINITE
    assert sc_max_profit.net_pnl == Decimal("-5.00")
    assert sc_max_loss.status == BoundStatus.UNLIMITED
    assert sc_max_loss.net_pnl is None

    # Case B: Always-profitable Short Put (Strike=10, Qty=1, Mult=100, Premium=11.00, Fee=0.00)
    # CF0 = +1100.00; max obligation at S_T=0 is 1000.00 -> minimum attainable P&L is +100.00.
    always_profitable_sp = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.SHORT,
        strike="10.00",
        quantity="1",
        multiplier="100",
        entry_premium="11.00",
        transaction_cost="0.00",
    )
    sp_max_profit = calculate_max_profit(always_profitable_sp)
    sp_max_loss = calculate_max_loss(always_profitable_sp)
    assert sp_max_profit.status == BoundStatus.FINITE
    assert sp_max_profit.net_pnl == Decimal("1100.00")
    assert sp_max_loss.status == BoundStatus.FINITE
    assert sp_max_loss.net_pnl == Decimal("100.00")

    # Case C: Always-losing Long Put (Strike=10, Qty=1, Mult=100, Premium=10.50, Fee=2.00)
    # CF0 = -1052.00; max gross payoff at S_T=0 is +1000.00 -> max attainable P&L is -52.00.
    always_losing_lp = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="10.00",
        quantity="1",
        multiplier="100",
        entry_premium="10.50",
        transaction_cost="2.00",
    )
    lp_max_profit = calculate_max_profit(always_losing_lp)
    lp_max_loss = calculate_max_loss(always_losing_lp)
    assert lp_max_profit.status == BoundStatus.FINITE
    assert lp_max_profit.net_pnl == Decimal("-52.00")
    assert lp_max_loss.status == BoundStatus.FINITE
    assert lp_max_loss.net_pnl == Decimal("-1052.00")

    # Zero-boundary checks
    zero_long_put = _make_position(
        option_type=OptionType.PUT,
        direction=PositionDirection.LONG,
        strike="10.00",
        entry_premium="0.00",
        transaction_cost="0.00",
    )
    zlp_loss = calculate_max_loss(zero_long_put)
    assert zlp_loss.net_pnl == Decimal("0.00")
    assert not zlp_loss.net_pnl.is_signed()


def test_price_grid_and_payoff_range_generation() -> None:
    """Verify generate_price_grid and calculate_payoff_range produce exact endpoints and steps."""
    grid = generate_price_grid(min_price="80.00", max_price="120.00", steps=5)
    assert grid == (
        Decimal("80.00"),
        Decimal("90.00"),
        Decimal("100.00"),
        Decimal("110.00"),
        Decimal("120.00"),
    )

    pos = _make_position(
        option_type=OptionType.CALL,
        direction=PositionDirection.LONG,
        strike="100.00",
        entry_premium="5.00",
    )
    series = calculate_payoff_range(pos, min_price="80.00", max_price="120.00", steps=5)
    assert len(series) == 5
    assert [pt.expiry_price for pt in series] == list(grid)
    assert [pt.net_pnl for pt in series] == [
        Decimal("-500.00"),
        Decimal("-500.00"),
        Decimal("-500.00"),
        Decimal("500.00"),
        Decimal("1500.00"),
    ]


def test_payoff_engine_rejects_unsupported_contracts_and_invalid_inputs() -> None:
    """Verify clear error handling for American/Bermudan options and invalid arguments."""
    american_pos = _make_position(exercise_style=ExerciseStyle.AMERICAN)
    bermudan_contract = _make_contract(exercise_style=ExerciseStyle.BERMUDAN)

    with pytest.raises(UnsupportedContractError, match="supports only EUROPEAN"):
        calculate_position_payoff_at_price(american_pos, "100.00")

    with pytest.raises(UnsupportedContractError, match="supports only EUROPEAN"):
        validate_european_contract(bermudan_contract)

    with pytest.raises(DomainValidationError, match="contract must be an OptionContract"):
        validate_european_contract("not_a_contract")  # type: ignore[arg-type]

    with pytest.raises(DomainValidationError, match="position must be an OptionPosition"):
        calculate_break_even("not_a_position")  # type: ignore[arg-type]

    with pytest.raises(DomainValidationError, match="option_type must be an OptionType"):
        classify_expiry_moneyness("CALL", "100.00", "100.00")  # type: ignore[arg-type]

    with pytest.raises(DomainValidationError, match="option_type must be an OptionType"):
        calculate_intrinsic_value_per_unit("CALL", "100.00", "100.00")  # type: ignore[arg-type]

    euro_contract = _make_contract()
    with pytest.raises(DomainValidationError, match="direction must be a PositionDirection"):
        calculate_contract_expiry_payoff(
            euro_contract,
            "100.00",
            direction="LONG",  # type: ignore[arg-type]
        )

    euro_pos = _make_position()
    with pytest.raises(DomainValidationError, match="cannot be negative"):
        calculate_position_payoff_at_price(euro_pos, "-1.00")

    with pytest.raises(DomainValidationError, match="raw float inputs are disallowed"):
        calculate_position_payoff_at_price(euro_pos, 100.0)  # type: ignore[arg-type]

    with pytest.raises(DomainValidationError, match="steps must be an integer"):
        generate_price_grid("80.00", "120.00", steps=True)

    with pytest.raises(DomainValidationError, match="steps must be between 2 and 10000"):
        generate_price_grid("80.00", "120.00", steps=1)

    with pytest.raises(DomainValidationError, match="strictly greater than min_price"):
        generate_price_grid("100.00", "100.00", steps=5)

    with pytest.raises(DomainValidationError, match="expiry_prices must be a sequence"):
        calculate_payoff_series(euro_pos, "100.00")

    with pytest.raises(DomainValidationError, match="at least one expiry price"):
        calculate_payoff_series(euro_pos, ())


def test_payoff_domain_models_direct_validation_invariants() -> None:
    """Verify P2-F04 direct construction cross-field invariants on all payoff models."""
    valid_point = PayoffPoint(
        expiry_price=Decimal("100.00"),
        intrinsic_value_per_unit=Decimal("0.00"),
        gross_payoff=Decimal("0.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("-500.00"),
        moneyness=Moneyness.ATM,
    )
    assert valid_point.expiry_price == Decimal("100.00")

    # PayoffPoint cross-field rejections
    with pytest.raises(ValidationError, match=r"abs\(expiry_payoff\).*must equal gross_payoff"):
        PayoffPoint(
            expiry_price=Decimal("110.00"),
            intrinsic_value_per_unit=Decimal("10.00"),
            gross_payoff=Decimal("1000.00"),
            expiry_payoff=Decimal("500.00"),
            net_pnl=Decimal("0.00"),
            moneyness=Moneyness.ITM,
        )

    with pytest.raises(ValidationError, match="zero intrinsic_value_per_unit must have"):
        PayoffPoint(
            expiry_price=Decimal("100.00"),
            intrinsic_value_per_unit=Decimal("0.00"),
            gross_payoff=Decimal("100.00"),
            expiry_payoff=Decimal("100.00"),
            net_pnl=Decimal("-400.00"),
            moneyness=Moneyness.ATM,
        )

    with pytest.raises(ValidationError, match="cannot have moneyness 'ITM'"):
        PayoffPoint(
            expiry_price=Decimal("100.00"),
            intrinsic_value_per_unit=Decimal("0.00"),
            gross_payoff=Decimal("0.00"),
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-500.00"),
            moneyness=Moneyness.ITM,
        )

    with pytest.raises(ValidationError, match="positive intrinsic_value_per_unit must have gross"):
        PayoffPoint(
            expiry_price=Decimal("110.00"),
            intrinsic_value_per_unit=Decimal("10.00"),
            gross_payoff=Decimal("0.00"),
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-500.00"),
            moneyness=Moneyness.ITM,
        )

    with pytest.raises(ValidationError, match="must have moneyness 'ITM'"):
        PayoffPoint(
            expiry_price=Decimal("110.00"),
            intrinsic_value_per_unit=Decimal("10.00"),
            gross_payoff=Decimal("1000.00"),
            expiry_payoff=Decimal("1000.00"),
            net_pnl=Decimal("500.00"),
            moneyness=Moneyness.OTM,
        )

    with pytest.raises(ValidationError, match="expiry_price == 0 cannot be 'ATM'"):
        PayoffPoint(
            expiry_price=Decimal("0.00"),
            intrinsic_value_per_unit=Decimal("0.00"),
            gross_payoff=Decimal("0.00"),
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-500.00"),
            moneyness=Moneyness.ATM,
        )

    # BreakEvenResult state rejections
    with pytest.raises(ValidationError, match="must provide a break_even_price"):
        BreakEvenResult(status=BreakEvenStatus.UNIQUE, break_even_price=None)

    with pytest.raises(ValidationError, match="must not specify range bounds"):
        BreakEvenResult(
            status=BreakEvenStatus.UNIQUE,
            break_even_price=Decimal("105.00"),
            lower_bound=Decimal("0.00"),
        )

    with pytest.raises(ValidationError, match="must not include a reason"):
        BreakEvenResult(
            status=BreakEvenStatus.UNIQUE,
            break_even_price=Decimal("105.00"),
            reason="Should not be set",
        )

    with pytest.raises(ValidationError, match="must have break_even_price=None"):
        BreakEvenResult(
            status=BreakEvenStatus.RANGE,
            break_even_price=Decimal("100.00"),
            lower_bound=Decimal("0.00"),
            upper_bound=Decimal("100.00"),
        )

    with pytest.raises(ValidationError, match="must specify a lower_bound"):
        BreakEvenResult(
            status=BreakEvenStatus.RANGE,
            lower_bound=None,
            upper_unbounded=True,
        )

    with pytest.raises(ValidationError, match="upper_unbounded=True must have upper_bound=None"):
        BreakEvenResult(
            status=BreakEvenStatus.RANGE,
            lower_bound=Decimal("100.00"),
            upper_bound=Decimal("200.00"),
            upper_unbounded=True,
        )

    with pytest.raises(ValidationError, match="upper_unbounded=False must specify an upper_bound"):
        BreakEvenResult(
            status=BreakEvenStatus.RANGE,
            lower_bound=Decimal("0.00"),
            upper_bound=None,
            upper_unbounded=False,
        )

    with pytest.raises(ValidationError, match="cannot be less than lower_bound"):
        BreakEvenResult(
            status=BreakEvenStatus.RANGE,
            lower_bound=Decimal("100.00"),
            upper_bound=Decimal("50.00"),
            upper_unbounded=False,
        )

    with pytest.raises(ValidationError, match="must not carry a break_even_price"):
        BreakEvenResult(
            status=BreakEvenStatus.UNREACHABLE,
            break_even_price=Decimal("105.00"),
            reason="Unreachable",
        )

    with pytest.raises(ValidationError, match="must not specify range bounds"):
        BreakEvenResult(
            status=BreakEvenStatus.UNREACHABLE,
            lower_bound=Decimal("0.00"),
            reason="Unreachable",
        )

    with pytest.raises(ValidationError, match="must provide an explanatory reason"):
        BreakEvenResult(
            status=BreakEvenStatus.UNREACHABLE,
            break_even_price=None,
            reason=None,
        )

    # PayoffBound state rejections
    with pytest.raises(ValidationError, match="must specify net_pnl"):
        PayoffBound(status=BoundStatus.FINITE, net_pnl=None)

    with pytest.raises(ValidationError, match="must have net_pnl=None"):
        PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=Decimal("100.00"))


def test_position_payoff_report_direct_cross_field_invariants() -> None:
    """Verify PositionPayoffReport rejects contradictory bounds and inconsistent series points."""
    valid_be = BreakEvenResult(status=BreakEvenStatus.UNIQUE, break_even_price=Decimal("105.00"))

    # 1. Long Call with FINITE max_profit must be rejected
    with pytest.raises(ValidationError, match="Long CALL report must have UNLIMITED max_profit"):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.CALL,
            direction=PositionDirection.LONG,
            currency="USD",
            net_initial_cash_flow=Decimal("-500.00"),
            break_even=valid_be,
            max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("1000.00")),
            max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
        )

    # 2. Short Call with FINITE max_loss must be rejected
    with pytest.raises(ValidationError, match="Short CALL report must have FINITE max_profit"):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.CALL,
            direction=PositionDirection.SHORT,
            currency="USD",
            net_initial_cash_flow=Decimal("500.00"),
            break_even=valid_be,
            max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("500.00")),
            max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-1000.00")),
        )

    # 3. Put with UNLIMITED bound must be rejected
    with pytest.raises(ValidationError, match="PUT report on non-negative underlying prices"):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.PUT,
            direction=PositionDirection.LONG,
            currency="USD",
            net_initial_cash_flow=Decimal("-500.00"),
            break_even=BreakEvenResult(
                status=BreakEvenStatus.UNIQUE,
                break_even_price=Decimal("95.00"),
            ),
            max_profit=PayoffBound(status=BoundStatus.UNLIMITED),
            max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
        )

    # 4. Put where max_loss.net_pnl > max_profit.net_pnl must be rejected
    with pytest.raises(
        ValidationError, match=r"max_loss\.net_pnl .* cannot exceed max_profit\.net_pnl"
    ):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.PUT,
            direction=PositionDirection.LONG,
            currency="USD",
            net_initial_cash_flow=Decimal("-500.00"),
            break_even=BreakEvenResult(
                status=BreakEvenStatus.UNIQUE,
                break_even_price=Decimal("95.00"),
            ),
            max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
            max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("100.00")),
        )

    # 5. Series point with negative expiry_payoff on LONG position
    bad_short_point = PayoffPoint(
        expiry_price=Decimal("110.00"),
        intrinsic_value_per_unit=Decimal("10.00"),
        gross_payoff=Decimal("1000.00"),
        expiry_payoff=Decimal("-1000.00"),
        net_pnl=Decimal("-1500.00"),
        moneyness=Moneyness.ITM,
    )
    with pytest.raises(ValidationError, match="negative expiry_payoff on a LONG position"):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.CALL,
            direction=PositionDirection.LONG,
            currency="USD",
            net_initial_cash_flow=Decimal("-500.00"),
            break_even=valid_be,
            max_profit=PayoffBound(status=BoundStatus.UNLIMITED),
            max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
            series=(bad_short_point,),
        )

    # 6. Series point with positive expiry_payoff on SHORT position
    bad_long_point = PayoffPoint(
        expiry_price=Decimal("110.00"),
        intrinsic_value_per_unit=Decimal("10.00"),
        gross_payoff=Decimal("1000.00"),
        expiry_payoff=Decimal("1000.00"),
        net_pnl=Decimal("1500.00"),
        moneyness=Moneyness.ITM,
    )
    with pytest.raises(ValidationError, match="positive expiry_payoff on a SHORT position"):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.CALL,
            direction=PositionDirection.SHORT,
            currency="USD",
            net_initial_cash_flow=Decimal("500.00"),
            break_even=valid_be,
            max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("500.00")),
            max_loss=PayoffBound(status=BoundStatus.UNLIMITED),
            series=(bad_long_point,),
        )

    # 7. Series point with inconsistent net_pnl != expiry_payoff + net_initial_cash_flow
    bad_pnl_point = PayoffPoint(
        expiry_price=Decimal("110.00"),
        intrinsic_value_per_unit=Decimal("10.00"),
        gross_payoff=Decimal("1000.00"),
        expiry_payoff=Decimal("1000.00"),
        net_pnl=Decimal("999.00"),
        moneyness=Moneyness.ITM,
    )
    with pytest.raises(ValidationError, match="does not equal expiry_payoff"):
        PositionPayoffReport(
            position_id="p1",
            contract_id="c1",
            option_type=OptionType.CALL,
            direction=PositionDirection.LONG,
            currency="USD",
            net_initial_cash_flow=Decimal("-500.00"),
            break_even=valid_be,
            max_profit=PayoffBound(status=BoundStatus.UNLIMITED),
            max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
            series=(bad_pnl_point,),
        )

    # 8. Non-sequence series rejection
    with pytest.raises(ValidationError, match="series must be a sequence"):
        PositionPayoffReport.model_validate(
            {
                "position_id": "p1",
                "contract_id": "c1",
                "option_type": OptionType.CALL,
                "direction": PositionDirection.LONG,
                "currency": "USD",
                "net_initial_cash_flow": Decimal("-500.00"),
                "break_even": valid_be,
                "max_profit": PayoffBound(status=BoundStatus.UNLIMITED),
                "max_loss": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
                "series": "not_a_sequence",
            }
        )


@pytest.mark.parametrize("option_type", [OptionType.CALL, OptionType.PUT])
@pytest.mark.parametrize(("qty", "mult"), [("2", "50"), ("3", "100")])
@pytest.mark.parametrize("strike", ["50.00", "100.00"])
@pytest.mark.parametrize("premium", ["0.00", "2.50", "12.75"])
@pytest.mark.parametrize(("fee_long", "fee_short"), [("0.00", "0.00"), ("1.25", "2.00")])
def test_property_long_short_duality_and_break_even_invariants(
    option_type: OptionType,
    qty: str,
    mult: str,
    strike: str,
    premium: str,
    fee_long: str,
    fee_short: str,
) -> None:
    """Property test verifying Long/Short duality, monotonicity, bounds, and break-even accuracy."""
    long_pos = _make_position(
        option_type=option_type,
        direction=PositionDirection.LONG,
        strike=strike,
        quantity=qty,
        multiplier=mult,
        entry_premium=premium,
        transaction_cost=fee_long,
    )
    short_pos = _make_position(
        option_type=option_type,
        direction=PositionDirection.SHORT,
        strike=strike,
        quantity=qty,
        multiplier=mult,
        entry_premium=premium,
        transaction_cost=fee_short,
    )

    grid = generate_price_grid("0.00", "300.00", steps=16)
    long_series = calculate_payoff_series(long_pos, grid)
    short_series = calculate_payoff_series(short_pos, grid)

    total_fees = Decimal(fee_long) + Decimal(fee_short)
    long_max_profit = calculate_max_profit(long_pos)
    long_max_loss = calculate_max_loss(long_pos)
    short_max_profit = calculate_max_profit(short_pos)
    short_max_loss = calculate_max_loss(short_pos)

    for l_pt, s_pt in zip(long_series, short_series, strict=True):
        # 1. Holder gross payoff equals writer obligation magnitude at every spot price
        assert l_pt.gross_payoff == s_pt.gross_payoff
        # 2. Signed expiry payoffs sum to zero at every spot price
        assert l_pt.expiry_payoff + s_pt.expiry_payoff == Decimal("0.00")
        # 3. Net P&Ls sum to negative total transaction costs at every spot price
        assert l_pt.net_pnl + s_pt.net_pnl == -total_fees

        # 4. Extrema dominance property
        if not long_max_profit.is_unlimited and long_max_profit.net_pnl is not None:
            assert l_pt.net_pnl <= long_max_profit.net_pnl
        if not long_max_loss.is_unlimited and long_max_loss.net_pnl is not None:
            assert l_pt.net_pnl >= long_max_loss.net_pnl
        if not short_max_profit.is_unlimited and short_max_profit.net_pnl is not None:
            assert s_pt.net_pnl <= short_max_profit.net_pnl
        if not short_max_loss.is_unlimited and short_max_loss.net_pnl is not None:
            assert s_pt.net_pnl >= short_max_loss.net_pnl

    # 5. Monotonicity property along the underlying price grid
    long_pnls = [pt.net_pnl for pt in long_series]
    short_pnls = [pt.net_pnl for pt in short_series]
    if option_type == OptionType.CALL:
        assert all(a <= b for a, b in itertools.pairwise(long_pnls))
        assert all(a >= b for a, b in itertools.pairwise(short_pnls))
    else:
        assert all(a >= b for a, b in itertools.pairwise(long_pnls))
        assert all(a <= b for a, b in itertools.pairwise(short_pnls))

    # 6. Break-even root accuracy property
    total_units = Decimal(qty) * Decimal(mult)
    tolerance = total_units * (Decimal(10) ** -(CALCULATION_DECIMAL_PRECISION - 4))
    for pos in (long_pos, short_pos):
        be = calculate_break_even(pos)
        if be.status == BreakEvenStatus.UNIQUE and be.break_even_price is not None:
            be_point = calculate_position_payoff_at_price(pos, be.break_even_price)
            if total_units == Decimal("100"):
                # Terminating base-10 denominator (2^2 * 5^2) produces exact zero P&L
                assert be_point.net_pnl == Decimal("0.00")
            else:
                # Non-terminating rational denominator bounded by 1-ULP precision tolerance
                assert abs(be_point.net_pnl) <= tolerance
        elif be.status == BreakEvenStatus.RANGE and be.lower_bound is not None:
            lower_pt = calculate_position_payoff_at_price(pos, be.lower_bound)
            assert lower_pt.net_pnl == Decimal("0.00")
            if be.upper_bound is not None:
                upper_pt = calculate_position_payoff_at_price(pos, be.upper_bound)
                assert upper_pt.net_pnl == Decimal("0.00")
