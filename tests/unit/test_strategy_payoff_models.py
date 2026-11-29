"""Unit tests for Phase 3 multi-leg strategy payoff domain models and enums."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction

import pytest
from pydantic import ValidationError

from core.enums import (
    BoundStatus,
    BreakEvenStructureKind,
    ExerciseStyle,
    OptionType,
    PositionDirection,
    StrategyBreakEvenStatus,
)
from core.models.option import OptionContract
from core.models.payoff import PayoffBound
from core.models.strategy import Strategy, StrategyLeg
from core.models.strategy_payoff import (
    LegPayoffPoint,
    StrategyBreakEvenResult,
    StrategyBreakEvenSegment,
    StrategyPayoffPoint,
    StrategyPayoffReport,
)
from core.validators import calculation_decimal_context


def test_leg_payoff_point_valid_and_invalid_construction() -> None:
    """Verify LegPayoffPoint validation, Decimal coercion, immutability, and serialization."""
    pt = LegPayoffPoint(
        leg_index=0,
        contract_id="opt-c100",
        expiry_price="105.00",  # type: ignore[arg-type]
        expiry_payoff="-0.00",  # type: ignore[arg-type]
        net_pnl="-500.00",  # type: ignore[arg-type]
    )
    assert pt.leg_index == 0
    assert pt.contract_id == "opt-c100"
    assert pt.expiry_price == Decimal("105.00")
    assert pt.expiry_payoff == Decimal("0.00")
    assert not pt.expiry_payoff.is_signed()
    assert pt.net_pnl == Decimal("-500.00")

    with pytest.raises(ValidationError):
        pt.net_pnl = Decimal("0.00")  # type: ignore[misc]

    dumped = pt.model_dump(mode="json")
    restored = LegPayoffPoint.model_validate(dumped)
    assert restored == pt

    # Reject bool or negative leg_index
    with pytest.raises(ValidationError, match="leg_index must be a non-negative integer"):
        LegPayoffPoint(
            leg_index=True,
            contract_id="opt-c100",
            expiry_price=Decimal("100.00"),
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-100.00"),
        )
    with pytest.raises(ValidationError, match="leg_index must be a non-negative integer"):
        LegPayoffPoint(
            leg_index=-1,
            contract_id="opt-c100",
            expiry_price=Decimal("100.00"),
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-100.00"),
        )

    # Reject float inputs and negative expiry_price
    with pytest.raises(ValidationError, match="raw float inputs are disallowed"):
        LegPayoffPoint(
            leg_index=0,
            contract_id="opt-c100",
            expiry_price=100.0,  # type: ignore[arg-type]
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-100.00"),
        )
    with pytest.raises(ValidationError, match="expiry_price cannot be negative"):
        LegPayoffPoint(
            leg_index=0,
            contract_id="opt-c100",
            expiry_price=Decimal("-1.00"),
            expiry_payoff=Decimal("0.00"),
            net_pnl=Decimal("-100.00"),
        )


def test_strategy_payoff_point_valid_and_invalid_invariants() -> None:
    """Verify StrategyPayoffPoint cross-field sum, index, and price invariants."""
    lp0 = LegPayoffPoint(
        leg_index=0,
        contract_id="opt-c100",
        expiry_price=Decimal("106.00"),
        expiry_payoff=Decimal("600.00"),
        net_pnl=Decimal("0.00"),
    )
    lp1 = LegPayoffPoint(
        leg_index=1,
        contract_id="opt-c110",
        expiry_price=Decimal("106.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("200.00"),
    )

    spt = StrategyPayoffPoint(
        expiry_price=Decimal("106.00"),
        expiry_payoff=Decimal("600.00"),
        net_pnl=Decimal("200.00"),
        leg_payoffs=[lp0, lp1],  # type: ignore[arg-type]
    )
    assert isinstance(spt.leg_payoffs, tuple)
    assert len(spt.leg_payoffs) == 2

    # Valid without per-leg breakdown
    spt_no_legs = StrategyPayoffPoint(
        expiry_price=Decimal("106.00"),
        expiry_payoff=Decimal("600.00"),
        net_pnl=Decimal("200.00"),
    )
    assert spt_no_legs.leg_payoffs == ()

    # Invalid non-sequence leg_payoffs
    with pytest.raises(ValidationError, match="leg_payoffs must be a sequence"):
        StrategyPayoffPoint(
            expiry_price=Decimal("106.00"),
            expiry_payoff=Decimal("600.00"),
            net_pnl=Decimal("200.00"),
            leg_payoffs="invalid",  # type: ignore[arg-type]
        )

    # Non-sequential leg_index
    bad_idx_lp = LegPayoffPoint(
        leg_index=2,
        contract_id="opt-c110",
        expiry_price=Decimal("106.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("200.00"),
    )
    with pytest.raises(ValidationError, match="sequential leg_index"):
        StrategyPayoffPoint(
            expiry_price=Decimal("106.00"),
            expiry_payoff=Decimal("600.00"),
            net_pnl=Decimal("200.00"),
            leg_payoffs=(lp0, bad_idx_lp),
        )

    # Mismatched leg expiry_price
    bad_price_lp = LegPayoffPoint(
        leg_index=1,
        contract_id="opt-c110",
        expiry_price=Decimal("107.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("200.00"),
    )
    with pytest.raises(ValidationError, match="does not match StrategyPayoffPoint expiry_price"):
        StrategyPayoffPoint(
            expiry_price=Decimal("106.00"),
            expiry_payoff=Decimal("600.00"),
            net_pnl=Decimal("200.00"),
            leg_payoffs=(lp0, bad_price_lp),
        )

    # Mismatched sum of expiry_payoff
    with pytest.raises(ValidationError, match="must equal sum of leg_payoffs expiry_payoff"):
        StrategyPayoffPoint(
            expiry_price=Decimal("106.00"),
            expiry_payoff=Decimal("550.00"),
            net_pnl=Decimal("200.00"),
            leg_payoffs=(lp0, lp1),
        )

    # Mismatched sum of net_pnl
    with pytest.raises(ValidationError, match="must equal sum of leg_payoffs net_pnl"):
        StrategyPayoffPoint(
            expiry_price=Decimal("106.00"),
            expiry_payoff=Decimal("600.00"),
            net_pnl=Decimal("150.00"),
            leg_payoffs=(lp0, lp1),
        )


def test_strategy_break_even_segment_all_shapes_and_invariants() -> None:
    """Verify POINT, bounded INTERVAL, and upper-unbounded INTERVAL segment shapes and rules."""
    # 1. Exact POINT and Rounded POINT
    pt_exact = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.POINT,
        price=Decimal("104.00"),
        is_exact=True,
    )
    assert pt_exact.start_price == Decimal("104.00")
    assert pt_exact.contains_price(Decimal("104.00")) is True
    assert pt_exact.contains_price(Decimal("104.01")) is False

    pt_rounded = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.POINT,
        price=Decimal("103.3333333333333333333333333"),
        is_exact=False,
    )
    assert pt_rounded.is_exact is False

    # 2. Bounded INTERVAL (exact and rounded)
    bounded_exact = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("0.00"),
        upper_bound=Decimal("90.00"),
        upper_unbounded=False,
        is_exact=True,
    )
    assert bounded_exact.start_price == Decimal("0.00")
    assert bounded_exact.contains_price(Decimal("0.00")) is True
    assert bounded_exact.contains_price(Decimal("45.00")) is True
    assert bounded_exact.contains_price(Decimal("90.00")) is True
    assert bounded_exact.contains_price(Decimal("90.01")) is False

    bounded_rounded = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("0.00"),
        upper_bound=Decimal("100.0000000000000000000000000"),
        upper_unbounded=False,
        is_exact=False,
    )
    assert bounded_rounded.is_exact is False

    # 3. Upper-unbounded INTERVAL (exact and rounded)
    unbounded_exact = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("100.00"),
        upper_bound=None,
        upper_unbounded=True,
        is_exact=True,
    )
    assert unbounded_exact.start_price == Decimal("100.00")
    assert unbounded_exact.contains_price(Decimal("99.99")) is False
    assert unbounded_exact.contains_price(Decimal("100.00")) is True
    assert unbounded_exact.contains_price(Decimal("1000000.00")) is True

    unbounded_rounded = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("100.0000000000000000000000000"),
        upper_bound=None,
        upper_unbounded=True,
        is_exact=False,
    )
    assert unbounded_rounded.is_exact is False

    # Invalid boolean flags
    with pytest.raises(ValidationError, match="upper_unbounded must be a boolean"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.INTERVAL,
            lower_bound=Decimal("0.00"),
            upper_unbounded="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="is_exact must be a boolean"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.POINT,
            price=Decimal("100.00"),
            is_exact="yes",  # type: ignore[arg-type]
        )

    # Invalid POINT combinations
    with pytest.raises(ValidationError, match="kind 'POINT' must specify a non-negative price"):
        StrategyBreakEvenSegment(kind=BreakEvenStructureKind.POINT, price=None)

    with pytest.raises(ValidationError, match="kind 'POINT' must not specify interval bounds"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.POINT,
            price=Decimal("100.00"),
            lower_bound=Decimal("90.00"),
        )
    with pytest.raises(ValidationError, match="kind 'POINT' must not specify interval bounds"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.POINT,
            price=Decimal("100.00"),
            upper_unbounded=True,
        )

    # Invalid INTERVAL combinations
    with pytest.raises(ValidationError, match="kind 'INTERVAL' must have price=None"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.INTERVAL,
            price=Decimal("90.00"),
            lower_bound=Decimal("90.00"),
            upper_bound=Decimal("100.00"),
        )
    with pytest.raises(
        ValidationError, match="kind 'INTERVAL' must specify a non-negative lower_bound"
    ):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.INTERVAL,
            lower_bound=None,
            upper_bound=Decimal("100.00"),
        )
    with pytest.raises(ValidationError, match="upper_unbounded=True must have upper_bound=None"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.INTERVAL,
            lower_bound=Decimal("90.00"),
            upper_bound=Decimal("100.00"),
            upper_unbounded=True,
        )
    with pytest.raises(ValidationError, match="upper_unbounded=False must specify an upper_bound"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.INTERVAL,
            lower_bound=Decimal("90.00"),
            upper_bound=None,
            upper_unbounded=False,
        )
    with pytest.raises(ValidationError, match="must be strictly greater than lower_bound"):
        StrategyBreakEvenSegment(
            kind=BreakEvenStructureKind.INTERVAL,
            lower_bound=Decimal("90.00"),
            upper_bound=Decimal("90.00"),
            upper_unbounded=False,
        )


def test_strategy_break_even_result_states_and_disjoint_ordering() -> None:
    """Verify StrategyBreakEvenResult status invariants, ordering, and disjointness."""
    seg_pt1 = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.POINT,
        price=Decimal("87.00"),
    )
    seg_pt2 = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.POINT,
        price=Decimal("113.00"),
    )
    seg_int_low = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("0.00"),
        upper_bound=Decimal("90.00"),
        upper_unbounded=False,
    )
    seg_pt_high = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.POINT,
        price=Decimal("103.3333333333333333333333333"),
        is_exact=False,
    )

    # 1. NONE
    res_none = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.NONE,
        segments=(),
        reason="Strategy net P&L is strictly negative at all expiry prices.",
    )
    assert res_none.break_even_prices == ()
    assert res_none.has_intervals is False

    # 2. SINGLE_POINT
    res_single = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.SINGLE_POINT,
        segments=(seg_pt1,),
    )
    assert res_single.break_even_prices == (Decimal("87.00"),)
    assert res_single.has_intervals is False

    # 3. MULTIPLE_POINTS
    res_multi = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.MULTIPLE_POINTS,
        segments=[seg_pt1, seg_pt2],  # type: ignore[arg-type]
    )
    assert res_multi.break_even_prices == (Decimal("87.00"), Decimal("113.00"))
    assert res_multi.has_intervals is False

    # 4. INTERVAL (Mixed INTERVAL [0, 90] + POINT {310/3})
    res_interval = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.INTERVAL,
        segments=(seg_int_low, seg_pt_high),
        reason="Zero initial cash flow on [0, 90] and upper root at 310/3.",
    )
    assert res_interval.break_even_prices == (Decimal("103.3333333333333333333333333"),)
    assert res_interval.has_intervals is True

    # Invalid non-sequence segments
    with pytest.raises(ValidationError, match="segments must be a sequence"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.NONE,
            segments="not-a-sequence",  # type: ignore[arg-type]
            reason="Invalid segments.",
        )

    # Invalid NONE with segments or missing reason
    with pytest.raises(ValidationError, match="status 'NONE' must have empty segments"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.NONE,
            segments=(seg_pt1,),
            reason="Should not have segments.",
        )
    with pytest.raises(ValidationError, match="status 'NONE' must provide an explanatory reason"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.NONE,
            segments=(),
            reason=None,
        )

    # Invalid SINGLE_POINT
    with pytest.raises(
        ValidationError, match="status 'SINGLE_POINT' must contain exactly one 'POINT'"
    ):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.SINGLE_POINT,
            segments=(seg_int_low,),
        )
    with pytest.raises(ValidationError, match="status 'SINGLE_POINT' must not include a reason"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.SINGLE_POINT,
            segments=(seg_pt1,),
            reason="Unexpected reason.",
        )

    # Invalid MULTIPLE_POINTS
    with pytest.raises(
        ValidationError, match="status 'MULTIPLE_POINTS' must contain at least two segments"
    ):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.MULTIPLE_POINTS,
            segments=(seg_pt1,),
        )
    with pytest.raises(ValidationError, match="status 'MULTIPLE_POINTS' must not include a reason"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.MULTIPLE_POINTS,
            segments=(seg_pt1, seg_pt2),
            reason="Unexpected reason.",
        )

    # Invalid INTERVAL without any INTERVAL segment
    with pytest.raises(
        ValidationError, match="status 'INTERVAL' must contain at least one 'INTERVAL'"
    ):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.INTERVAL,
            segments=(seg_pt1,),
        )

    # Invalid ordering / duplicate / touching / segment after upper_unbounded
    with pytest.raises(ValidationError, match="segments must be strictly ascending and disjoint"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.MULTIPLE_POINTS,
            segments=(seg_pt2, seg_pt1),
        )
    with pytest.raises(ValidationError, match="segments must be strictly ascending and disjoint"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.MULTIPLE_POINTS,
            segments=(seg_pt1, seg_pt1),
        )
    touching_pt = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.POINT,
        price=Decimal("90.00"),
    )
    with pytest.raises(ValidationError, match="segments must be strictly ascending and disjoint"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.INTERVAL,
            segments=(seg_int_low, touching_pt),
        )

    unbounded_seg = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("90.00"),
        upper_bound=None,
        upper_unbounded=True,
    )
    with pytest.raises(ValidationError, match="is upper_unbounded and cannot be followed"):
        StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.INTERVAL,
            segments=(unbounded_seg, seg_pt2),
        )


def test_strategy_payoff_report_valid_construction_and_invariants() -> None:
    """Verify StrategyPayoffReport structural, slope, IVT, and series invariants."""
    be_single = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.SINGLE_POINT,
        segments=(
            StrategyBreakEvenSegment(
                kind=BreakEvenStructureKind.POINT,
                price=Decimal("104.00"),
                is_exact=True,
            ),
        ),
    )
    pt1 = StrategyPayoffPoint(
        expiry_price=Decimal("100.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("-400.00"),
    )
    pt_be = StrategyPayoffPoint(
        expiry_price=Decimal("104.00"),
        expiry_payoff=Decimal("400.00"),
        net_pnl=Decimal("0.00"),
    )
    pt2 = StrategyPayoffPoint(
        expiry_price=Decimal("110.00"),
        expiry_payoff=Decimal("1000.00"),
        net_pnl=Decimal("600.00"),
    )

    report = StrategyPayoffReport(
        strategy_id="strat-bcs-001",
        name="Bull Call Spread 100/110",
        underlying_asset_id="asset-aapl-001",
        currency="USD",
        expiration_date=date(2026, 6, 19),
        leg_count=2,
        has_uniform_multiplier=True,
        net_premium_cash_flow=Decimal("-398.00"),
        total_transaction_cost=Decimal("2.00"),
        net_initial_cash_flow=Decimal("-400.00"),
        asymptotic_upside_slope=Decimal("0.00"),
        break_even=be_single,
        max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("600.00")),
        max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-400.00")),
        series=[pt1, pt_be, pt2],  # type: ignore[arg-type]
    )
    assert report.has_unlimited_profit is False
    assert report.has_unlimited_loss is False
    assert len(report.series) == 3

    dumped = report.model_dump(mode="json")
    restored = StrategyPayoffReport.model_validate(dumped)
    assert restored == report

    # Valid unlimited profit report (asymptotic_upside_slope > 0)
    unlimited_up = StrategyPayoffReport(
        strategy_id="strat-ls-001",
        name="Long Straddle",
        underlying_asset_id="asset-aapl-001",
        currency="USD",
        expiration_date=date(2026, 6, 19),
        leg_count=2,
        has_uniform_multiplier=True,
        net_premium_cash_flow=Decimal("-850.00"),
        total_transaction_cost=Decimal("0.00"),
        net_initial_cash_flow=Decimal("-850.00"),
        asymptotic_upside_slope=Decimal("100.00"),
        break_even=be_single,
        max_profit=PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
        max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-850.00")),
    )
    assert unlimited_up.has_unlimited_profit is True
    assert unlimited_up.has_unlimited_loss is False

    # Valid unlimited loss report (asymptotic_upside_slope < 0)
    unlimited_down = StrategyPayoffReport(
        strategy_id="strat-ss-001",
        name="Short Straddle",
        underlying_asset_id="asset-aapl-001",
        currency="USD",
        expiration_date=date(2026, 6, 19),
        leg_count=2,
        has_uniform_multiplier=True,
        net_premium_cash_flow=Decimal("850.00"),
        total_transaction_cost=Decimal("0.00"),
        net_initial_cash_flow=Decimal("850.00"),
        asymptotic_upside_slope=Decimal("-100.00"),
        break_even=be_single,
        max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("850.00")),
        max_loss=PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
    )
    assert unlimited_down.has_unlimited_profit is False
    assert unlimited_down.has_unlimited_loss is True

    # Valid always-losing report (max_profit < 0 -> break_even.status == NONE)
    be_none = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.NONE,
        segments=(),
        reason="No break-even exists.",
    )
    always_losing_report = StrategyPayoffReport(
        strategy_id="strat-lose",
        name="Always Losing",
        underlying_asset_id="asset-aapl-001",
        currency="USD",
        expiration_date=date(2026, 6, 19),
        leg_count=2,
        has_uniform_multiplier=True,
        net_premium_cash_flow=Decimal("0.00"),
        total_transaction_cost=Decimal("5.00"),
        net_initial_cash_flow=Decimal("-5.00"),
        asymptotic_upside_slope=Decimal("0.00"),
        break_even=be_none,
        max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-5.00")),
        max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-5.00")),
    )
    assert always_losing_report.max_profit.net_pnl == Decimal("-5.00")


def test_strategy_payoff_report_rejection_cases() -> None:
    """Verify StrategyPayoffReport rejects invalid field types and cross-field contradictions."""
    be_single = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.SINGLE_POINT,
        segments=(
            StrategyBreakEvenSegment(
                kind=BreakEvenStructureKind.POINT,
                price=Decimal("104.00"),
                is_exact=True,
            ),
        ),
    )
    be_none = StrategyBreakEvenResult(
        status=StrategyBreakEvenStatus.NONE,
        segments=(),
        reason="No break-even.",
    )
    base_kwargs: dict[str, object] = {
        "strategy_id": "strat-001",
        "name": "Test Strategy",
        "underlying_asset_id": "asset-aapl-001",
        "currency": "USD",
        "expiration_date": date(2026, 6, 19),
        "leg_count": 2,
        "has_uniform_multiplier": True,
        "net_premium_cash_flow": Decimal("-398.00"),
        "total_transaction_cost": Decimal("2.00"),
        "net_initial_cash_flow": Decimal("-400.00"),
        "asymptotic_upside_slope": Decimal("0.00"),
        "break_even": be_single,
        "max_profit": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("600.00")),
        "max_loss": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-400.00")),
    }

    # Invalid leg_count, has_uniform_multiplier, series type
    with pytest.raises(ValidationError, match="leg_count must be a positive integer"):
        StrategyPayoffReport.model_validate({**base_kwargs, "leg_count": True})
    with pytest.raises(ValidationError, match="leg_count must be a positive integer"):
        StrategyPayoffReport.model_validate({**base_kwargs, "leg_count": 0})
    with pytest.raises(ValidationError, match="has_uniform_multiplier must be a boolean"):
        StrategyPayoffReport.model_validate({**base_kwargs, "has_uniform_multiplier": 1})
    with pytest.raises(ValidationError, match="series must be a sequence"):
        StrategyPayoffReport.model_validate({**base_kwargs, "series": "not-a-seq"})

    # 1. Slope vs. unlimited bound mismatches
    with pytest.raises(
        ValidationError,
        match="positive asymptotic_upside_slope must have UNLIMITED max_profit",
    ):
        StrategyPayoffReport.model_validate(
            {**base_kwargs, "asymptotic_upside_slope": Decimal("100.00")}
        )
    with pytest.raises(
        ValidationError,
        match="negative asymptotic_upside_slope must have FINITE max_profit and UNLIMITED max_loss",
    ):
        StrategyPayoffReport.model_validate(
            {**base_kwargs, "asymptotic_upside_slope": Decimal("-100.00")}
        )
    with pytest.raises(
        ValidationError,
        match="zero asymptotic_upside_slope must have FINITE max_profit and FINITE max_loss",
    ):
        StrategyPayoffReport.model_validate(
            {
                **base_kwargs,
                "max_profit": PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
            }
        )

    # 2. Finite max_loss > max_profit (same analytical source ordering)
    with pytest.raises(ValidationError, match=r"max_loss\.net_pnl .* cannot exceed max_profit"):
        StrategyPayoffReport.model_validate(
            {
                **base_kwargs,
                "max_profit": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-500.00")),
                "max_loss": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-400.00")),
            }
        )

    # 3. IVT break-even status contradictions
    with pytest.raises(
        ValidationError,
        match=r"strictly negative max_profit or strictly positive max_loss must have "
        r"break_even\.status == 'NONE'",
    ):
        StrategyPayoffReport.model_validate(
            {
                **base_kwargs,
                "max_profit": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-10.00")),
                "max_loss": PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("-400.00")),
                "break_even": be_single,
            }
        )
    with pytest.raises(
        ValidationError,
        match=r"whose profit/loss range spans or touches zero cannot have "
        r"break_even\.status == 'NONE'",
    ):
        StrategyPayoffReport.model_validate({**base_kwargs, "break_even": be_none})

    # 4. Series structural invariants: strictly ascending prices and matching leg_count
    pt100 = StrategyPayoffPoint(
        expiry_price=Decimal("100.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("-400.00"),
    )
    pt110 = StrategyPayoffPoint(
        expiry_price=Decimal("110.00"),
        expiry_payoff=Decimal("1000.00"),
        net_pnl=Decimal("600.00"),
    )
    with pytest.raises(ValidationError, match="series must be strictly ascending"):
        StrategyPayoffReport.model_validate({**base_kwargs, "series": (pt100, pt100)})
    with pytest.raises(ValidationError, match="series must be strictly ascending"):
        StrategyPayoffReport.model_validate({**base_kwargs, "series": (pt110, pt100)})

    one_leg_pt = StrategyPayoffPoint(
        expiry_price=Decimal("100.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("-400.00"),
        leg_payoffs=(
            LegPayoffPoint(
                leg_index=0,
                contract_id="opt-c100",
                expiry_price=Decimal("100.00"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("-400.00"),
            ),
        ),
    )
    with pytest.raises(ValidationError, match="does not match report leg_count"):
        StrategyPayoffReport.model_validate({**base_kwargs, "series": (one_leg_pt,)})

    # P3-I01: non-zero public Decimal series value at an exact break-even coordinate is accepted.
    nonzero_at_exact_be_pt = StrategyPayoffPoint(
        expiry_price=Decimal("104.00"),
        expiry_payoff=Decimal("410.00"),
        net_pnl=Decimal("10.00"),
    )
    accepted = StrategyPayoffReport.model_validate(
        {**base_kwargs, "series": (nonzero_at_exact_be_pt,)}
    )
    assert accepted.series[0].net_pnl == Decimal("10.00")


def test_report_accepts_rounded_decimal_series_outside_exact_zero_extrema(
    sample_utc_timestamp: datetime,
) -> None:
    """P3-I01 & P3-I02 regression: exact zero extrema coexist with rounded public series values.

    Three same-strike calls (K=100, multiplier=1, zero fees):
    - Leg 0 (SHORT): premium 10.000000000000000000000000004 (29 significant digits)
    - Leg 1 (LONG):  premium  1.000000000000000000000000004 (28 significant digits)
    - Leg 2 (LONG):  premium  9
    Hand-calculated exact rational analysis:
    - Exact CF0 = +10.000...004 - 1.000...004 - 9 = 0.
    - Asymptotic upside slope = -1 + 1 + 1 = +1 > 0.
    - Exact P&L on [0, 100] is 0, so exact break-even is INTERVAL [0.00, 100.00]
      (is_exact=True) and exact analytical max_loss is FINITE 0.00 (never altered to -4E-27).
    Hand-calculated Phase 1 / Phase 2 public Decimal series values:
    - Leg 0 signed_premium_cash_flow rounds to +10.00000000000000000000000000 (28 digits,
      ROUND_HALF_EVEN).
    - Leg 1 signed_premium_cash_flow = -1.000000000000000000000000004.
    - Leg 2 signed_premium_cash_flow = -9.
    - At S_T = 50 and S_T = 100 (all calls OTM/ATM, expiry_payoff = 0):
      deterministic left-to-right sum of leg net_pnls is:
      ((+10.000...000) + (-1.000...004)) + (-9) = 8.999999999999999999999999996 - 9 = -4E-27,
      which falls slightly below exact max_loss = 0.00.
    - At S_T = 110 (all calls ITM by 10):
      Leg 0 net_pnl = -10 + 10.000...000 = 0
      Leg 1 net_pnl = +10 - 1.000...004 = 8.999999999999999999999999996
      Leg 2 net_pnl = +10 - 9 = 1
      deterministic sum = 9.999999999999999999999999996.
    """

    def _call(contract_id: str) -> OptionContract:
        return OptionContract(
            contract_id=contract_id,
            underlying_asset_id="asset-x",
            option_type=OptionType.CALL,
            strike_price=Decimal("100"),
            expiration_date=date(2026, 6, 19),
            exercise_style=ExerciseStyle.EUROPEAN,
            multiplier=Decimal("1"),
            currency="USD",
        )

    legs = (
        StrategyLeg(
            contract=_call("c100-a"),
            direction=PositionDirection.SHORT,
            quantity=Decimal("1"),
            entry_premium=Decimal("10.000000000000000000000000004"),
        ),
        StrategyLeg(
            contract=_call("c100-b"),
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("1.000000000000000000000000004"),
        ),
        StrategyLeg(
            contract=_call("c100-c"),
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("9"),
        ),
    )
    strategy = Strategy(
        strategy_id="strat-extreme",
        name="Extreme Precision Calls",
        legs=legs,
        created_at=sample_utc_timestamp,
    )

    # Exact rational totals from individually converted validated inputs.
    exact_cf0 = (
        +Fraction(Decimal("10.000000000000000000000000004"))
        - Fraction(Decimal("1.000000000000000000000000004"))
        - Fraction(9)
    )
    assert exact_cf0 == Fraction(0)

    # Phase 1 public Decimal properties carry the 28-digit rounding residual (-4E-27).
    assert legs[0].total_entry_premium == Decimal("10.00000000000000000000000000")
    assert strategy.net_initial_cash_flow == Decimal("-4E-27")
    assert Fraction(strategy.net_initial_cash_flow) != exact_cf0

    # Independently hand-calculated public Decimal series points (no production oracle).
    pt_50 = StrategyPayoffPoint(
        expiry_price=Decimal("50"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("-4E-27"),
        leg_payoffs=(
            LegPayoffPoint(
                leg_index=0,
                contract_id="c100-a",
                expiry_price=Decimal("50"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("10.00000000000000000000000000"),
            ),
            LegPayoffPoint(
                leg_index=1,
                contract_id="c100-b",
                expiry_price=Decimal("50"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("-1.000000000000000000000000004"),
            ),
            LegPayoffPoint(
                leg_index=2,
                contract_id="c100-c",
                expiry_price=Decimal("50"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("-9"),
            ),
        ),
    )
    pt_100 = StrategyPayoffPoint(
        expiry_price=Decimal("100"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("-4E-27"),
    )
    pt_110 = StrategyPayoffPoint(
        expiry_price=Decimal("110"),
        expiry_payoff=Decimal("10"),
        net_pnl=Decimal("9.999999999999999999999999996"),
    )

    exact_interval = StrategyBreakEvenSegment(
        kind=BreakEvenStructureKind.INTERVAL,
        lower_bound=Decimal("0.00"),
        upper_bound=Decimal("100.00"),
        is_exact=True,
    )

    # Exact analytical cash-flow totals and exact analytical max_loss = 0.00 are preserved
    # unaltered while public Decimal series points carry -4E-27 < 0.00.
    report = StrategyPayoffReport(
        strategy_id=strategy.strategy_id,
        name=strategy.name,
        underlying_asset_id=strategy.underlying_asset_id,
        currency=strategy.currency,
        expiration_date=date(2026, 6, 19),
        leg_count=3,
        has_uniform_multiplier=True,
        net_premium_cash_flow=Decimal("0.00"),
        total_transaction_cost=Decimal("0.00"),
        net_initial_cash_flow=Decimal("0.00"),
        asymptotic_upside_slope=Decimal("1"),
        break_even=StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.INTERVAL,
            segments=(exact_interval,),
        ),
        max_profit=PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
        max_loss=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("0.00")),
        series=(pt_50, pt_100, pt_110),
    )
    assert report.max_loss.net_pnl == Decimal("0.00")
    assert report.series[0].net_pnl == Decimal("-4E-27")
    assert report.series[0].net_pnl < report.max_loss.net_pnl

    # Mirror case: rounded positive series value (+4E-27) above exact max_profit=0.00
    mirror_report = StrategyPayoffReport(
        strategy_id="strat-extreme-mirror",
        name="Mirror Extreme Precision Calls",
        underlying_asset_id="asset-x",
        currency="USD",
        expiration_date=date(2026, 6, 19),
        leg_count=3,
        has_uniform_multiplier=True,
        net_premium_cash_flow=Decimal("0.00"),
        total_transaction_cost=Decimal("0.00"),
        net_initial_cash_flow=Decimal("0.00"),
        asymptotic_upside_slope=Decimal("-1"),
        break_even=StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.INTERVAL,
            segments=(exact_interval,),
        ),
        max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=Decimal("0.00")),
        max_loss=PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
        series=(
            StrategyPayoffPoint(
                expiry_price=Decimal("50"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("4E-27"),
            ),
        ),
    )
    assert mirror_report.max_profit.net_pnl == Decimal("0.00")
    assert mirror_report.series[0].net_pnl > mirror_report.max_profit.net_pnl


def test_two_short_legs_extreme_cash_flow_provenance_and_independent_conversion(
    sample_utc_timestamp: datetime,
) -> None:
    """P3-I03 regression: two SHORT legs with 28-digit premium and 0.4 transaction cost each.

    Independently hand-calculated values:
    - Per leg (SHORT, q=1, m=1, p=1234567890123456789012345678, c=0.4):
      * Exact signed premium = +1234567890123456789012345678
      * Exact fee            = 2/5
      * Exact net CF0        = 6172839450617283945061728388 / 5
                               (= 1234567890123456789012345677.6)
      * Phase 1 leg.net_initial_cash_flow rounds .6 -> +1234567890123456789012345678
    - Aggregate across 2 legs:
      * Exact premium        = +2469135780246913578024691356
      * Exact fee            = 4/5 (= 0.8)
      * Exact net CF0        = 12345678901234567890123456776 / 5
                               (= 2469135780246913578024691355.2)
      * Phase 1 strategy.net_initial_cash_flow = 2469135780246913578024691356
      * Independently rounded 28-digit exact CF0 = 2469135780246913578024691355
    """
    contract = OptionContract(
        contract_id="c100-big",
        underlying_asset_id="asset-x",
        option_type=OptionType.CALL,
        strike_price=Decimal("100"),
        expiration_date=date(2026, 6, 19),
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal("1"),
        currency="USD",
    )
    leg_a = StrategyLeg(
        contract=contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("1"),
        entry_premium=Decimal("1234567890123456789012345678"),
        transaction_cost=Decimal("0.4"),
    )
    leg_b = StrategyLeg(
        contract=contract,
        direction=PositionDirection.SHORT,
        quantity=Decimal("1"),
        entry_premium=Decimal("1234567890123456789012345678"),
        transaction_cost=Decimal("0.4"),
    )
    strategy = Strategy(
        strategy_id="strat-p3-i03",
        name="Two Extreme Short Calls",
        legs=(leg_a, leg_b),
        created_at=sample_utc_timestamp,
    )

    # 1. Exact rational per-leg and aggregate totals from validated Decimal inputs
    exact_leg_premiums = [
        -leg.direction_sign
        * Fraction(leg.entry_premium)
        * Fraction(leg.quantity)
        * Fraction(leg.contract.multiplier)
        for leg in strategy.legs
    ]
    exact_leg_costs = [Fraction(leg.transaction_cost) for leg in strategy.legs]
    exact_leg_cf0s = [p - c for p, c in zip(exact_leg_premiums, exact_leg_costs, strict=True)]

    assert exact_leg_premiums == [
        Fraction(1234567890123456789012345678, 1),
        Fraction(1234567890123456789012345678, 1),
    ]
    assert exact_leg_costs == [Fraction(2, 5), Fraction(2, 5)]
    assert exact_leg_cf0s == [
        Fraction(6172839450617283945061728388, 5),
        Fraction(6172839450617283945061728388, 5),
    ]

    exact_agg_premium = sum(exact_leg_premiums, start=Fraction(0))
    exact_agg_cost = sum(exact_leg_costs, start=Fraction(0))
    exact_agg_cf0 = sum(exact_leg_cf0s, start=Fraction(0))

    assert exact_agg_premium == Fraction(2469135780246913578024691356, 1)
    assert exact_agg_cost == Fraction(4, 5)
    assert exact_agg_cf0 == Fraction(12345678901234567890123456776, 5)

    # 2. Difference between Phase 1 public Decimal properties and exact rational totals
    assert leg_a.signed_premium_cash_flow == Decimal("1234567890123456789012345678")
    assert leg_a.net_initial_cash_flow == Decimal("1234567890123456789012345678")
    assert Fraction(leg_a.net_initial_cash_flow) != exact_leg_cf0s[0]

    assert strategy.net_premium_cash_flow == Decimal("2469135780246913578024691356")
    assert strategy.total_transaction_cost == Decimal("0.80")
    assert strategy.net_initial_cash_flow == Decimal("2469135780246913578024691356")
    assert Fraction(strategy.net_initial_cash_flow) != exact_agg_cf0

    # 3. Independent conversion of each exact rational aggregate total to 28-digit Decimal
    def _to_public_decimal(val: Fraction) -> Decimal:
        with calculation_decimal_context():
            return Decimal(val.numerator) / Decimal(val.denominator)

    report_net_premium = _to_public_decimal(exact_agg_premium)
    report_total_cost = _to_public_decimal(exact_agg_cost)
    report_net_initial = _to_public_decimal(exact_agg_cf0)

    assert report_net_premium == Decimal("2469135780246913578024691356")
    assert report_total_cost == Decimal("0.8")
    assert report_net_initial == Decimal("2469135780246913578024691355")
    assert report_net_initial != strategy.net_initial_cash_flow

    # Public Decimal series at S_T = 50 (OTM) sums Phase 2 leg-level public net_pnl (...356),
    # while report net_initial_cash_flow and max_profit come from exact rational (...355).
    otm_series_point = StrategyPayoffPoint(
        expiry_price=Decimal("50.00"),
        expiry_payoff=Decimal("0.00"),
        net_pnl=Decimal("2469135780246913578024691356"),
        leg_payoffs=(
            LegPayoffPoint(
                leg_index=0,
                contract_id="c100-big",
                expiry_price=Decimal("50.00"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("1234567890123456789012345678"),
            ),
            LegPayoffPoint(
                leg_index=1,
                contract_id="c100-big",
                expiry_price=Decimal("50.00"),
                expiry_payoff=Decimal("0.00"),
                net_pnl=Decimal("1234567890123456789012345678"),
            ),
        ),
    )

    # Exact rational break-even for 2 SHORT calls at K=100:
    # -2 * (S* - 100) + 12345678901234567890123456776/5 = 0
    # => S* = 100 + 6172839450617283945061728388/5 = 6172839450617283945061728888/5
    #       = 1234567890123456789012345777.6 -> rounds to 1234567890123456789012345778
    exact_be = Fraction(6172839450617283945061728888, 5)
    be_dec = _to_public_decimal(exact_be)
    assert be_dec == Decimal("1234567890123456789012345778")

    report = StrategyPayoffReport(
        strategy_id=strategy.strategy_id,
        name=strategy.name,
        underlying_asset_id=strategy.underlying_asset_id,
        currency=strategy.currency,
        expiration_date=date(2026, 6, 19),
        leg_count=2,
        has_uniform_multiplier=True,
        net_premium_cash_flow=report_net_premium,
        total_transaction_cost=report_total_cost,
        net_initial_cash_flow=report_net_initial,
        asymptotic_upside_slope=Decimal("-2"),
        break_even=StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.SINGLE_POINT,
            segments=(
                StrategyBreakEvenSegment(
                    kind=BreakEvenStructureKind.POINT,
                    price=be_dec,
                    is_exact=False,
                ),
            ),
        ),
        max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=report_net_initial),
        max_loss=PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
        series=(otm_series_point,),
    )
    assert report.net_initial_cash_flow == Decimal("2469135780246913578024691355")
    assert report.series[0].net_pnl == Decimal("2469135780246913578024691356")

    # Also verify independent conversion when fl_28(CF0) != fl_28(CF_prem) - fl_28(cost):
    # CF_prem = 10 + 4E-28 -> fl_28 = 10.00000000000000000000000000
    # cost    = 6E-28      -> fl_28 = 6E-28
    # CF0     = 10 - 2E-28 -> fl_28 = 10.00000000000000000000000000
    # whereas in 28-digit Decimal: 10.000...000 - 6E-28 = 9.999999999999999999999999999
    indep_prem = _to_public_decimal(Fraction(Decimal("10.000000000000000000000000004")))
    indep_cost = _to_public_decimal(Fraction(Decimal("6E-28")))
    indep_cf0 = _to_public_decimal(
        Fraction(Decimal("10.000000000000000000000000004")) - Fraction(Decimal("6E-28"))
    )
    with calculation_decimal_context():
        assert indep_prem - indep_cost == Decimal("9.999999999999999999999999999")
    assert indep_cf0 == Decimal("10.00000000000000000000000000")
    assert indep_cf0 != indep_prem - indep_cost

    indep_report = StrategyPayoffReport(
        strategy_id="strat-indep-cf",
        name="Independently Rounded Cash Flows",
        underlying_asset_id="asset-x",
        currency="USD",
        expiration_date=date(2026, 6, 19),
        leg_count=1,
        has_uniform_multiplier=True,
        net_premium_cash_flow=indep_prem,
        total_transaction_cost=indep_cost,
        net_initial_cash_flow=indep_cf0,
        asymptotic_upside_slope=Decimal("-1"),
        break_even=StrategyBreakEvenResult(
            status=StrategyBreakEvenStatus.SINGLE_POINT,
            segments=(
                StrategyBreakEvenSegment(
                    kind=BreakEvenStructureKind.POINT,
                    price=Decimal("110.0000000000000000000000000"),
                    is_exact=False,
                ),
            ),
        ),
        max_profit=PayoffBound(status=BoundStatus.FINITE, net_pnl=indep_cf0),
        max_loss=PayoffBound(status=BoundStatus.UNLIMITED, net_pnl=None),
    )
    assert indep_report.net_initial_cash_flow == Decimal("10.00000000000000000000000000")


def test_strategy_payoff_point_deterministic_decimal_summation_convention() -> None:
    """P3-I03 regression: StrategyPayoffPoint enforces left-to-right 0..n-1 Decimal summation.

    With 28-digit ROUND_HALF_EVEN precision:
    - Left-to-right ((1E+28 + 0.4) + 0.4) = 1.000000000000000000000000000E+28
    - Right-to-left ((0.4 + 0.4) + 1E+28) = 1.000000000000000000000000001E+28
    StrategyPayoffPoint accepts the deterministic 0..n-1 sum and rejects the reversed-order sum.
    """
    legs = (
        LegPayoffPoint(
            leg_index=0,
            contract_id="leg-0",
            expiry_price=Decimal("100.00"),
            expiry_payoff=Decimal("1E+28"),
            net_pnl=Decimal("1E+28"),
        ),
        LegPayoffPoint(
            leg_index=1,
            contract_id="leg-1",
            expiry_price=Decimal("100.00"),
            expiry_payoff=Decimal("0.4"),
            net_pnl=Decimal("0.4"),
        ),
        LegPayoffPoint(
            leg_index=2,
            contract_id="leg-2",
            expiry_price=Decimal("100.00"),
            expiry_payoff=Decimal("0.4"),
            net_pnl=Decimal("0.4"),
        ),
    )

    valid_point = StrategyPayoffPoint(
        expiry_price=Decimal("100.00"),
        expiry_payoff=Decimal("1.000000000000000000000000000E+28"),
        net_pnl=Decimal("1.000000000000000000000000000E+28"),
        leg_payoffs=legs,
    )
    assert valid_point.net_pnl == Decimal("1.000000000000000000000000000E+28")

    with pytest.raises(ValidationError, match="must equal sum of leg_payoffs net_pnl"):
        StrategyPayoffPoint(
            expiry_price=Decimal("100.00"),
            expiry_payoff=Decimal("1.000000000000000000000000000E+28"),
            net_pnl=Decimal("1.000000000000000000000000001E+28"),
            leg_payoffs=legs,
        )
