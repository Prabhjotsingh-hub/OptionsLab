"""Integration tests verifying Step 2 & Step 3 strategy grid/series end-to-end pipeline."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from core import (
    ExerciseStyle,
    OptionContract,
    OptionType,
    PositionDirection,
    SettlementType,
    Strategy,
    StrategyBreakEvenStatus,
    StrategyLeg,
    analyze_strategy_payoff,
    build_strategy_price_grid,
    calculate_strategy_payoff_range,
    calculate_strategy_payoff_series,
)


def test_strategy_grid_series_and_analytical_report_integration() -> None:
    """Verify root package exports work seamlessly together on an Iron Condor pipeline."""
    exp = date(2026, 6, 19)
    ts = datetime(2026, 3, 15, 14, 30, 0, tzinfo=UTC)

    def _leg(
        opt_type: OptionType, direction: PositionDirection, strike: str, prem: str
    ) -> StrategyLeg:
        return StrategyLeg(
            contract=OptionContract(
                contract_id=f"opt-spy-{opt_type.value.lower()}-{strike}",
                underlying_asset_id="asset-spy-001",
                option_type=opt_type,
                strike_price=Decimal(strike),
                expiration_date=exp,
                exercise_style=ExerciseStyle.EUROPEAN,
                settlement_type=SettlementType.CASH,
                multiplier=Decimal("100"),
                currency="USD",
            ),
            direction=direction,
            quantity=Decimal("1"),
            entry_premium=Decimal(prem),
            transaction_cost=Decimal("0.00"),
        )

    iron_condor = Strategy(
        strategy_id="strat-int-ic",
        name="SPY Iron Condor 85/90/110/115",
        legs=(
            _leg(OptionType.PUT, PositionDirection.LONG, "85.00", "0.50"),
            _leg(OptionType.PUT, PositionDirection.SHORT, "90.00", "2.00"),
            _leg(OptionType.CALL, PositionDirection.SHORT, "110.00", "2.20"),
            _leg(OptionType.CALL, PositionDirection.LONG, "115.00", "0.70"),
        ),
        created_at=ts,
    )

    report = analyze_strategy_payoff(iron_condor)
    assert report.break_even.status == StrategyBreakEvenStatus.MULTIPLE_POINTS
    assert report.break_even.break_even_prices == (Decimal("87"), Decimal("113"))

    grid = build_strategy_price_grid(iron_condor, steps=21)
    assert grid.strikes_in_grid == (
        Decimal("85.00"),
        Decimal("90.00"),
        Decimal("110.00"),
        Decimal("115.00"),
    )
    assert grid.break_even_prices_in_grid == (Decimal("87"), Decimal("113"))

    series = calculate_strategy_payoff_series(iron_condor, grid)
    range_series = calculate_strategy_payoff_range(iron_condor, steps=21)
    assert series == range_series

    pnl_by_spot = {pt.expiry_price: pt.net_pnl for pt in series}
    assert pnl_by_spot[Decimal("85.00")] == Decimal("-200.00")
    assert pnl_by_spot[Decimal("87")] == Decimal("0.00")
    assert pnl_by_spot[Decimal("90.00")] == Decimal("300.00")
    assert pnl_by_spot[Decimal("110.00")] == Decimal("300.00")
    assert pnl_by_spot[Decimal("113")] == Decimal("0.00")
    assert pnl_by_spot[Decimal("115.00")] == Decimal("-200.00")
