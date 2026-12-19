"""Comprehensive tests for Stage 8.3 scenario models, grids, and Taylor P&L attribution."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import ROUND_FLOOR, Decimal, getcontext, setcontext

import pytest
from pydantic import ValidationError

import core
import core.models as core_models
import core.scenario as scenario_mod
from core.enums import (
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    PositionDirection,
    RateShockUnit,
    RiskEstimationFlag,
    SettlementType,
    ShockMode,
)
from core.exceptions import (
    QuoteConsistencyError,
    RiskCalculationError,
    RiskConsistencyError,
    RiskResourceLimitError,
    RiskValidationError,
    StrategyConsistencyError,
    UnsupportedContractError,
)
from core.greeks import calculate_bsm_contract_greeks
from core.models.option import OptionContract
from core.models.risk import MAX_STRATEGY_RISK_LEGS, LegMarketContext
from core.models.scenario import (
    CANONICAL_OMITTED_CROSS_TERMS,
    MAX_SCENARIO_AXIS_LENGTH,
    MAX_SCENARIO_GRID_POINTS,
    LegScenarioValuation,
    ScenarioEvaluationResult,
    ScenarioGridResult,
    ScenarioGridSpec,
    ScenarioShockSpec,
    ShockedMarketAssumptions,
    TaylorPnlAttributionResult,
)
from core.models.strategy import Strategy, StrategyLeg
from core.payoff import calculate_contract_expiry_payoff
from core.pricing import calculate_bsm_contract_price
from core.risk import calculate_strategy_greeks
from core.scenario import (
    build_scenario_grid_shocks,
    calculate_taylor_pnl_attribution,
    evaluate_strategy_scenario,
    evaluate_strategy_scenario_grid,
)

TS_UTC = datetime(2026, 4, 1, 14, 0, 0, tzinfo=UTC)
EXP_JUNE = date(2026, 7, 1)
EXP_SEPT = date(2026, 9, 18)


def _make_contract(
    contract_id: str,
    *,
    option_type: OptionType = OptionType.CALL,
    strike: Decimal = Decimal("100.00"),
    expiration_date: date = EXP_JUNE,
    exercise_style: ExerciseStyle = ExerciseStyle.EUROPEAN,
    multiplier: Decimal = Decimal("100"),
    currency: str = "USD",
    underlying: str = "UNDER-1",
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id=underlying,
        option_type=option_type,
        strike_price=strike,
        expiration_date=expiration_date,
        exercise_style=exercise_style,
        settlement_type=SettlementType.PHYSICAL,
        multiplier=multiplier,
        currency=currency,
    )


def _ctx(
    contract_id: str,
    t: str = "0.25",
    r: str = "0.05",
    vol: str = "0.20",
    *,
    data_quality: DataQualityStatus = DataQualityStatus.VALID,
) -> LegMarketContext:
    return LegMarketContext(
        contract_id=contract_id,
        time_to_expiration=Decimal(t),
        risk_free_rate=Decimal(r),
        volatility=Decimal(vol),
        data_quality=data_quality,
    )


class TestScenarioModelsAndResourceBounds:
    """Verify frozen scenario models, unit validations, cross-field invariants, and caps."""

    def test_exports_and_shock_spec_validation(self) -> None:
        assert len(core.__all__) == len(set(core.__all__))
        assert len(core_models.__all__) == len(set(core_models.__all__))
        assert set(scenario_mod.__all__) == {
            "build_scenario_grid_shocks",
            "calculate_taylor_pnl_attribution",
            "evaluate_strategy_scenario",
            "evaluate_strategy_scenario_grid",
        }
        for name in (
            "ShockMode",
            "RateShockUnit",
            "CANONICAL_OMITTED_CROSS_TERMS",
            "MAX_SCENARIO_AXIS_LENGTH",
            "MAX_SCENARIO_GRID_POINTS",
            "LegScenarioValuation",
            "ScenarioEvaluationResult",
            "ScenarioGridResult",
            "ScenarioGridSpec",
            "ScenarioShockSpec",
            "ShockedMarketAssumptions",
            "TaylorPnlAttributionResult",
            "build_scenario_grid_shocks",
            "calculate_taylor_pnl_attribution",
            "evaluate_strategy_scenario",
            "evaluate_strategy_scenario_grid",
        ):
            assert name in core.__all__

        spec = ScenarioShockSpec(
            scenario_id="s-1",
            spot_shock_value=Decimal("-0.00"),
            spot_shock_mode=ShockMode.RELATIVE,
            vol_shock_value=Decimal("0.05"),
            vol_shock_mode=ShockMode.ABSOLUTE,
            rate_shock_value=Decimal("100"),
            rate_shock_unit=RateShockUnit.BASIS_POINTS,
            horizon_calendar_days=Decimal("10"),
        )
        assert str(spec.spot_shock_value) == "0.00"
        with pytest.raises(ValidationError):
            spec.spot_shock_value = Decimal("1")  # type: ignore[misc]
        with pytest.raises(ValidationError):
            ScenarioShockSpec.model_validate({"scenario_id": "s", "unknown_field": 1})

        for bad_payload in (
            {"scenario_id": "  "},
            {"spot_shock_value": 1.0},
            {"spot_shock_mode": ShockMode.RELATIVE, "spot_shock_value": Decimal("-1")},
            {"spot_shock_mode": ShockMode.RELATIVE, "spot_shock_value": Decimal("-1.5")},
            {"vol_shock_mode": ShockMode.RELATIVE, "vol_shock_value": Decimal("-1.01")},
            {"horizon_calendar_days": Decimal("-0.0001")},
            {"rate_shock_value": Decimal("NaN")},
        ):
            with pytest.raises(ValidationError):
                ScenarioShockSpec.model_validate(bad_payload)

    def test_grid_spec_duplicates_empty_and_preallocation_limits(self) -> None:
        spec = ScenarioGridSpec(
            grid_id="g-ok",
            spot_shocks=(Decimal("-0.10"), Decimal("0"), Decimal("0.10")),
            vol_shocks=(Decimal("-0.05"), Decimal("0.05")),
            rate_shocks=(Decimal("-50"), Decimal("50")),
            horizon_calendar_days_list=(Decimal("0"), Decimal("5")),
        )
        assert spec.total_points == 3 * 2 * 2 * 2

        shocks = build_scenario_grid_shocks(spec)
        assert len(shocks) == 24
        assert shocks[0].scenario_id == "g-ok__s0_v0_r0_t0"
        assert shocks[-1].scenario_id == "g-ok__s2_v1_r1_t1"
        assert shocks[1].horizon_calendar_days == Decimal("5")
        assert shocks[2].rate_shock_value == Decimal("50")

        max_spec = ScenarioGridSpec(
            grid_id="g-max",
            spot_shocks=tuple(Decimal(i) / Decimal("1000") for i in range(100)),
            vol_shocks=tuple(Decimal(i) / Decimal("1000") for i in range(100)),
        )
        assert max_spec.total_points == MAX_SCENARIO_GRID_POINTS
        assert len(build_scenario_grid_shocks(max_spec)) == MAX_SCENARIO_GRID_POINTS

        with pytest.raises(RiskResourceLimitError):
            ScenarioGridSpec(
                spot_shocks=tuple(Decimal(i) for i in range(101)),
                vol_shocks=tuple(Decimal(i) for i in range(100)),
            )

        with pytest.raises(RiskResourceLimitError):
            ScenarioGridSpec(
                spot_shocks=tuple(Decimal(i) for i in range(MAX_SCENARIO_AXIS_LENGTH + 1))
            )

        with pytest.raises(RiskResourceLimitError):
            ScenarioGridSpec(
                spot_shocks=tuple(Decimal(i) for i in range(1_000)),
                vol_shocks=tuple(Decimal(i) for i in range(1_000)),
                rate_shocks=tuple(Decimal(i) for i in range(1_000)),
                horizon_calendar_days_list=tuple(Decimal(i) for i in range(1_000)),
            )

        with pytest.raises(ValidationError):
            ScenarioGridSpec(spot_shocks=())
        with pytest.raises(ValidationError):
            ScenarioGridSpec.model_validate({"spot_shocks": "bad"})
        with pytest.raises(ValidationError):
            ScenarioGridSpec(spot_shocks=(Decimal("0.05"), Decimal("0.0500")))
        with pytest.raises(ValidationError):
            ScenarioGridSpec(
                spot_shocks=(Decimal("-1.0"), Decimal("0")),
                spot_shock_mode=ShockMode.RELATIVE,
            )
        with pytest.raises(ValidationError):
            ScenarioGridSpec(
                spot_shocks=(Decimal("0"),),
                vol_shocks=(Decimal("-1.1"),),
                vol_shock_mode=ShockMode.RELATIVE,
            )
        with pytest.raises(ValidationError):
            ScenarioGridSpec(
                spot_shocks=(Decimal("0"),),
                horizon_calendar_days_list=(Decimal("-1"),),
            )


class TestTaylorAttributionAndUnits:
    """Verify second-order Taylor P&L attribution formulas, units, and exact regression."""

    def test_single_factor_and_combined_worked_example_exact(self) -> None:
        """Verify Phase 8.1 worked Long 2x Call scenario to exact 28-digit precision."""
        contract = _make_contract("c-worked", strike=Decimal("100"), multiplier=Decimal("10"))
        strat = Strategy(
            strategy_id="s-worked",
            name="Worked Long Call",
            legs=(
                StrategyLeg(
                    contract=contract,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("6.00"),
                    transaction_cost=Decimal("5.00"),
                ),
            ),
            created_at=TS_UTC,
        )
        greeks = calculate_strategy_greeks(strat, spot_price="100", leg_contexts=[_ctx("c-worked")])

        # Delta & Gamma symmetry
        up = calculate_taylor_pnl_attribution(
            greeks, ScenarioShockSpec(scenario_id="up5", spot_shock_value=Decimal("5"))
        )
        down = calculate_taylor_pnl_attribution(
            greeks, ScenarioShockSpec(scenario_id="dn5", spot_shock_value=Decimal("-5"))
        )
        assert up.delta_pnl == -down.delta_pnl
        assert up.gamma_pnl == down.gamma_pnl
        assert up.gamma_pnl > Decimal("0")
        assert up.vega_pnl == Decimal("0.00")
        assert up.theta_pnl == Decimal("0.00")
        assert up.rho_pnl == Decimal("0.00")

        # Vega only (+0.05 absolute vol == +5 percentage points)
        vega_shock = calculate_taylor_pnl_attribution(
            greeks,
            ScenarioShockSpec(
                scenario_id="vega5",
                vol_shock_value=Decimal("0.05"),
                vol_shock_mode=ShockMode.ABSOLUTE,
            ),
        )
        assert abs(vega_shock.vega_pnl - greeks.net_vega_per_one_pct * Decimal("5")) <= Decimal(
            "1e-24"
        )

        # Theta only (+10 calendar days decreases Long Call value)
        theta_shock = calculate_taylor_pnl_attribution(
            greeks,
            ScenarioShockSpec(scenario_id="theta10", horizon_calendar_days=Decimal("10")),
        )
        assert theta_shock.theta_pnl < Decimal("0")
        assert abs(
            theta_shock.theta_pnl - greeks.net_theta_per_calendar_day * Decimal("10")
        ) <= Decimal("1e-23")

        # Rho equivalence: 100 BASIS_POINTS == 0.01 DECIMAL
        rho_bps = calculate_taylor_pnl_attribution(
            greeks,
            ScenarioShockSpec(
                scenario_id="rho-bps",
                rate_shock_value=Decimal("100"),
                rate_shock_unit=RateShockUnit.BASIS_POINTS,
            ),
        )
        rho_dec = calculate_taylor_pnl_attribution(
            greeks,
            ScenarioShockSpec(
                scenario_id="rho-dec",
                rate_shock_value=Decimal("0.01"),
                rate_shock_unit=RateShockUnit.DECIMAL,
            ),
        )
        assert rho_bps.rho_pnl == rho_dec.rho_pnl
        assert abs(rho_bps.rho_pnl - greeks.net_rho_per_one_pct) <= Decimal("1e-24")

        # Full combined worked scenario
        combined = ScenarioShockSpec(
            scenario_id="worked-combined",
            spot_shock_value=Decimal("5"),
            spot_shock_mode=ShockMode.ABSOLUTE,
            vol_shock_value=Decimal("0.05"),
            vol_shock_mode=ShockMode.ABSOLUTE,
            rate_shock_value=Decimal("0"),
            rate_shock_unit=RateShockUnit.BASIS_POINTS,
            horizon_calendar_days=Decimal("10"),
        )
        res = evaluate_strategy_scenario(
            strat, spot_price="100", leg_contexts=[_ctx("c-worked")], shock=combined
        )
        assert res.baseline_theoretical_value == Decimal("92.29994259205730739146211240")
        assert res.shocked_theoretical_value == Decimal("169.0519064453427000014991641")
        assert res.mark_to_model_pnl == Decimal("76.75196385328539261003705172")
        assert res.net_initial_cash_flow == Decimal("-125.00")
        assert res.inception_net_pnl == Decimal("44.05190644534270000149916412")
        assert res.taylor_attribution is not None
        assert res.higher_order_residual is not None
        assert res.taylor_attribution.total_estimated_pnl == Decimal(
            "80.67275807123543831051906080"
        )
        assert res.taylor_attribution.omitted_cross_terms == CANONICAL_OMITTED_CROSS_TERMS
        assert RiskEstimationFlag.TAYLOR_CROSS_TERMS_OMITTED in res.estimation_flags
        assert abs(
            res.higher_order_residual
            - (res.mark_to_model_pnl - res.taylor_attribution.total_estimated_pnl)
        ) <= Decimal("1e-24")

    def test_heterogeneous_relative_vol_and_cubic_taylor_convergence(self) -> None:
        """Verify per-leg relative vol attribution and O(dS^3) convergence rate."""
        c1 = _make_contract(
            "c1", strike=Decimal("100"), multiplier=Decimal("10"), expiration_date=EXP_JUNE
        )
        c2 = _make_contract(
            "c2", strike=Decimal("110"), multiplier=Decimal("100"), expiration_date=EXP_SEPT
        )
        strat = Strategy(
            strategy_id="diag-het",
            name="Diagonal Het",
            legs=(
                StrategyLeg(
                    contract=c1,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("3"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=c2,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("4"),
                ),
            ),
            created_at=TS_UTC,
        )
        ctxs = [_ctx("c1", t="0.25", vol="0.20"), _ctx("c2", t="0.50", vol="0.35")]
        greeks = calculate_strategy_greeks(strat, spot_price="100", leg_contexts=ctxs)

        rel_vol = calculate_taylor_pnl_attribution(
            greeks,
            ScenarioShockSpec(
                scenario_id="rel-vol",
                vol_shock_value=Decimal("0.10"),
                vol_shock_mode=ShockMode.RELATIVE,
            ),
        )
        assert RiskEstimationFlag.HETEROGENEOUS_VOLATILITY_SHOCK in rel_vol.estimation_flags
        assert RiskEstimationFlag.NON_UNIFORM_EXPIRATION in rel_vol.estimation_flags
        assert RiskEstimationFlag.NON_UNIFORM_MULTIPLIER in rel_vol.estimation_flags
        expected_vega_pnl = greeks.leg_greeks[0].vega * Decimal("0.02") + greeks.leg_greeks[
            1
        ].vega * Decimal("0.035")
        assert abs(rel_vol.vega_pnl - expected_vega_pnl) <= Decimal("1e-23")

        single = Strategy(
            strategy_id="conv",
            name="Conv",
            legs=(
                StrategyLeg(
                    contract=c1,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        r4 = evaluate_strategy_scenario(
            single,
            "100",
            [_ctx("c1")],
            ScenarioShockSpec(scenario_id="s4", spot_shock_value=Decimal("4")),
        )
        r2 = evaluate_strategy_scenario(
            single,
            "100",
            [_ctx("c1")],
            ScenarioShockSpec(scenario_id="s2", spot_shock_value=Decimal("2")),
        )
        assert r4.higher_order_residual is not None
        assert r2.higher_order_residual is not None
        ratio = abs(r4.higher_order_residual) / abs(r2.higher_order_residual)
        assert Decimal("6.5") < ratio < Decimal("9.5")

    def test_short_straddle_bull_call_gamma_neutral_and_flat_strategies(self) -> None:
        c_low = _make_contract("c100", strike=Decimal("100"), multiplier=Decimal("100"))
        c_high = _make_contract("c110", strike=Decimal("110"), multiplier=Decimal("100"))
        p_atm = _make_contract(
            "p100", option_type=OptionType.PUT, strike=Decimal("100"), multiplier=Decimal("100")
        )

        # Short Straddle: positive theta decay over 5 days, negative gamma on spot jump
        short_straddle = Strategy(
            strategy_id="short-strad",
            name="Short Straddle",
            legs=(
                StrategyLeg(
                    contract=c_low,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=p_atm,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("4"),
                ),
            ),
            created_at=TS_UTC,
        )
        strad_theta = evaluate_strategy_scenario(
            short_straddle,
            "100",
            [_ctx("c100"), _ctx("p100")],
            ScenarioShockSpec(scenario_id="strad-5d", horizon_calendar_days=Decimal("5")),
        )
        assert strad_theta.taylor_attribution is not None
        assert strad_theta.taylor_attribution.theta_pnl > Decimal("0")
        assert strad_theta.mark_to_model_pnl > Decimal("0")

        # Gamma-neutral ratio spread: gamma_pnl == ~0
        g1 = calculate_bsm_contract_greeks(c_low, "100", "0.25", "0.05", "0.20").gamma
        g2 = calculate_bsm_contract_greeks(c_high, "100", "0.25", "0.05", "0.20").gamma
        gn = Strategy(
            strategy_id="gn",
            name="Gamma Neutral",
            legs=(
                StrategyLeg(
                    contract=c_low,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("4"),
                ),
                StrategyLeg(
                    contract=c_high,
                    direction=PositionDirection.SHORT,
                    quantity=g1 / g2,
                    entry_premium=Decimal("2"),
                ),
            ),
            created_at=TS_UTC,
        )
        gn_res = evaluate_strategy_scenario(
            gn,
            "100",
            [_ctx("c100"), _ctx("c110")],
            ScenarioShockSpec(scenario_id="gn-up", spot_shock_value=Decimal("2")),
        )
        assert gn_res.taylor_attribution is not None
        assert abs(gn_res.taylor_attribution.gamma_pnl) <= Decimal("1e-22")

        # Bull call spread + zero-exposure offsetting pair
        bull = Strategy(
            strategy_id="bull",
            name="Bull",
            legs=(
                StrategyLeg(
                    contract=c_low,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=c_high,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("2"),
                ),
            ),
            created_at=TS_UTC,
        )
        shock = ScenarioShockSpec(
            scenario_id="up10",
            spot_shock_value=Decimal("0.10"),
            spot_shock_mode=ShockMode.RELATIVE,
            vol_shock_value=Decimal("-0.02"),
            rate_shock_value=Decimal("25"),
        )
        res = evaluate_strategy_scenario(bull, "100", [_ctx("c100"), _ctx("c110")], shock)
        assert res.shocked_assumptions.shocked_spot == Decimal("110.00")
        assert res.mark_to_model_pnl > Decimal("0")

        flat = Strategy(
            strategy_id="flat",
            name="Flat",
            legs=(
                StrategyLeg(
                    contract=c_low,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
                StrategyLeg(
                    contract=c_low,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        flat_res = evaluate_strategy_scenario(flat, "100", [_ctx("c100"), _ctx("c100")], shock)
        assert flat_res.baseline_theoretical_value == Decimal("0.00")
        assert flat_res.shocked_theoretical_value == Decimal("0.00")
        assert flat_res.mark_to_model_pnl == Decimal("0.00")
        assert flat_res.taylor_attribution is not None
        assert flat_res.taylor_attribution.total_estimated_pnl == Decimal("0.00")
        assert flat_res.higher_order_residual == Decimal("0.00")


class TestTimeExpirationBoundariesAndSafety:
    """Verify exact expiry boundaries, calendar mismatches, grid execution, and safety."""

    def test_exact_expiration_equality_shorter_zero_and_beyond(self) -> None:
        c_short = _make_contract(
            "c-short", strike=Decimal("100"), expiration_date=EXP_JUNE, multiplier=Decimal("10")
        )
        c_long = _make_contract(
            "c-long", strike=Decimal("105"), expiration_date=EXP_SEPT, multiplier=Decimal("10")
        )
        cal = Strategy(
            strategy_id="cal-exp",
            name="Calendar",
            legs=(
                StrategyLeg(
                    contract=c_short,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("4"),
                ),
                StrategyLeg(
                    contract=c_long,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("7"),
                ),
            ),
            created_at=TS_UTC,
        )
        ctxs = [_ctx("c-short", t="0.20"), _ctx("c-long", t="0.50")]

        r0 = evaluate_strategy_scenario(
            cal,
            "100",
            ctxs,
            ScenarioShockSpec(scenario_id="d0", horizon_calendar_days=Decimal("0")),
        )
        assert r0.mark_to_model_pnl == Decimal("0.00")
        assert r0.leg_valuations[0].settled_at_expiry is False

        r50 = evaluate_strategy_scenario(
            cal,
            "102",
            ctxs,
            ScenarioShockSpec(scenario_id="d50", horizon_calendar_days=Decimal("50")),
        )
        assert r50.leg_valuations[0].settled_at_expiry is False
        assert r50.leg_valuations[0].remaining_time_to_expiration > Decimal("0")

        r73 = evaluate_strategy_scenario(
            cal,
            "100",
            ctxs,
            ScenarioShockSpec(
                scenario_id="d73-exact",
                spot_shock_value=Decimal("12"),
                spot_shock_mode=ShockMode.ABSOLUTE,
                horizon_calendar_days=Decimal("73"),
            ),
        )
        leg0, leg1 = r73.leg_valuations
        assert leg0.settled_at_expiry is True
        assert leg0.remaining_time_to_expiration == Decimal("0.00")
        assert leg0.shocked_signed_value == calculate_contract_expiry_payoff(
            c_short, "112", Decimal("1"), PositionDirection.SHORT
        )
        assert leg1.settled_at_expiry is False
        assert leg1.remaining_time_to_expiration == Decimal("0.30")
        assert (
            leg1.shocked_unit_price
            == calculate_bsm_contract_price(c_long, "112", "0.30", "0.05", "0.20").theoretical_price
        )
        assert RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in r73.estimation_flags

        with pytest.raises(StrategyConsistencyError):
            evaluate_strategy_scenario(
                cal,
                "100",
                ctxs,
                ScenarioShockSpec(scenario_id="over", horizon_calendar_days=Decimal("73.0001")),
            )

        bad_grid = ScenarioGridSpec(
            spot_shocks=(Decimal("0"),),
            horizon_calendar_days_list=(Decimal("0"), Decimal("74")),
        )
        with pytest.raises(RiskConsistencyError):
            evaluate_strategy_scenario_grid(cal, "100", ctxs, bad_grid)

        r_t0 = evaluate_strategy_scenario(
            cal,
            "100",
            [_ctx("c-short", t="0"), _ctx("c-long", t="0.50")],
            ScenarioShockSpec(scenario_id="t0", horizon_calendar_days=Decimal("0")),
            include_taylor_attribution=False,
        )
        assert r_t0.leg_valuations[0].settled_at_expiry is True
        assert r_t0.taylor_attribution is None
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario(
                cal,
                "100",
                [_ctx("c-short", t="0"), _ctx("c-long", t="0.50")],
                ScenarioShockSpec(scenario_id="t0-taylor"),
                include_taylor_attribution=True,
            )

    def test_grid_execution_worst_best_and_context_isolation(self) -> None:
        c = _make_contract("c-grid", strike=Decimal("100"), multiplier=Decimal("50"))
        strat = Strategy(
            strategy_id="s-grid",
            name="Long Call",
            legs=(
                StrategyLeg(
                    contract=c,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )
        ctxs = [_ctx("c-grid")]
        grid_spec = ScenarioGridSpec(
            grid_id="grid-1",
            spot_shocks=(Decimal("-0.10"), Decimal("0"), Decimal("0.10")),
            spot_shock_mode=ShockMode.RELATIVE,
            vol_shocks=(Decimal("-0.05"), Decimal("0.05")),
            vol_shock_mode=ShockMode.ABSOLUTE,
            rate_shocks=(Decimal("-25"), Decimal("25")),
            rate_shock_unit=RateShockUnit.BASIS_POINTS,
            horizon_calendar_days_list=(Decimal("0"), Decimal("5")),
        )
        grid = evaluate_strategy_scenario_grid(
            strat, "100", ctxs, grid_spec, include_taylor_attribution=True
        )
        assert grid.point_count == 24
        # Point matches single-scenario evaluation identically
        assert grid.points[0] == evaluate_strategy_scenario(
            strat, "100", ctxs, build_scenario_grid_shocks(grid_spec)[0]
        )
        assert grid.worst_case_mtm_pnl < Decimal("0") < grid.best_case_mtm_pnl

        orig = getcontext().copy()
        try:
            getcontext().prec = 5
            getcontext().rounding = ROUND_FLOOR
            perturbed = evaluate_strategy_scenario_grid(
                strat, "100", ctxs, grid_spec, include_taylor_attribution=True
            )
            assert getcontext().prec == 5
            assert getcontext().rounding == ROUND_FLOOR
        finally:
            setcontext(orig)
        assert perturbed == grid

    def test_invalid_states_guards_and_tamper_invariants(self) -> None:
        c = _make_contract("c-err")
        strat = Strategy(
            strategy_id="s-err",
            name="Err",
            legs=(
                StrategyLeg(
                    contract=c,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("5"),
                ),
            ),
            created_at=TS_UTC,
        )

        # Invalid top-level args
        with pytest.raises(RiskValidationError):
            build_scenario_grid_shocks("bad")  # type: ignore[arg-type]
        with pytest.raises(RiskValidationError):
            calculate_taylor_pnl_attribution("bad", ScenarioShockSpec())  # type: ignore[arg-type]
        greeks = calculate_strategy_greeks(strat, "100", [_ctx("c-err")])
        with pytest.raises(RiskValidationError):
            calculate_taylor_pnl_attribution(greeks, "bad")  # type: ignore[arg-type]
        with pytest.raises(RiskValidationError):
            calculate_taylor_pnl_attribution(
                greeks,
                ScenarioShockSpec(),
                baseline_assumptions="bad",  # type: ignore[arg-type]
            )
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario(strat, "100", [_ctx("c-err")], "bad")  # type: ignore[arg-type]
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario(
                strat,
                "100",
                [_ctx("c-err")],
                ScenarioShockSpec(),
                include_taylor_attribution="yes",  # type: ignore[arg-type]
            )
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario_grid(strat, "100", [_ctx("c-err")], "bad")  # type: ignore[arg-type]
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario_grid(
                strat,
                "100",
                [_ctx("c-err")],
                ScenarioGridSpec(spot_shocks=(Decimal("0"),)),
                include_taylor_attribution="yes",  # type: ignore[arg-type]
            )

        # Non-positive shocked spot & negative shocked volatility (fails fast before Greeks)
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario(
                strat, "100", [_ctx("c-err")], ScenarioShockSpec(spot_shock_value=Decimal("-100"))
            )
        with pytest.raises(RiskValidationError):
            evaluate_strategy_scenario(
                strat, "100", [_ctx("c-err")], ScenarioShockSpec(vol_shock_value=Decimal("-0.25"))
            )

        # American & Stale/Suspect
        amer = _make_contract("c-am", exercise_style=ExerciseStyle.AMERICAN)
        with pytest.raises(UnsupportedContractError):
            evaluate_strategy_scenario(
                Strategy(
                    strategy_id="s-am",
                    name="AM",
                    legs=(
                        StrategyLeg(
                            contract=amer,
                            direction=PositionDirection.LONG,
                            quantity=Decimal("1"),
                            entry_premium=Decimal("5"),
                        ),
                    ),
                    created_at=TS_UTC,
                ),
                "100",
                [_ctx("c-am")],
                ScenarioShockSpec(),
            )
        with pytest.raises(QuoteConsistencyError):
            evaluate_strategy_scenario(
                strat,
                "100",
                [_ctx("c-err", data_quality=DataQualityStatus.STALE)],
                ScenarioShockSpec(),
            )
        with pytest.raises(QuoteConsistencyError):
            evaluate_strategy_scenario(
                strat,
                "100",
                [_ctx("c-err", data_quality=DataQualityStatus.SUSPECT)],
                ScenarioShockSpec(),
                allow_stale_contexts=True,
            )

        # Huge exponent comparison, valid subnormal 1e-1000000, and Etiny underflow 1e-1000027
        with pytest.raises((RiskConsistencyError, RiskCalculationError)):
            evaluate_strategy_scenario(
                strat,
                "100",
                [_ctx("c-err", t="0.25")],
                ScenarioShockSpec(horizon_calendar_days=Decimal("1e5000000")),
            )
        sub_res = evaluate_strategy_scenario(
            strat,
            "100",
            [_ctx("c-err", t="1e-1000000")],
            ScenarioShockSpec(horizon_calendar_days=Decimal("0")),
            include_taylor_attribution=False,
        )
        assert sub_res.leg_valuations[0].remaining_time_to_expiration == Decimal("1e-1000000")
        with pytest.raises(RiskCalculationError):
            evaluate_strategy_scenario(
                strat,
                "100",
                [_ctx("c-err", t="1e-1000027")],
                ScenarioShockSpec(horizon_calendar_days=Decimal("0")),
                include_taylor_attribution=False,
            )

        # Model tamper invariants across ShockedMarketAssumptions, Taylor, Leg, Scenario, Grid
        good = evaluate_strategy_scenario(strat, "100", [_ctx("c-err")], ScenarioShockSpec())
        sa_dump = good.shocked_assumptions.model_dump()
        for bad_sa in (
            {"spot_delta": Decimal("999")},
            {"time_advancement_years": Decimal("0.5")},
            {"volatility_deltas": (Decimal("999"),)},
            {"rate_delta": Decimal("999")},
            {"times_to_expiration_shocked": (Decimal("0.99"),)},
            {"volatilities_shocked": (Decimal("0.2"), Decimal("0.3"))},
            {"volatilities_baseline": ()},
        ):
            with pytest.raises(ValidationError):
                ShockedMarketAssumptions.model_validate(dict(sa_dump, **bad_sa))

        with pytest.raises(ValidationError):
            ScenarioEvaluationResult.model_validate(
                dict(good.model_dump(), mark_to_model_pnl=Decimal("9999"))
            )
        with pytest.raises(ValidationError):
            ScenarioEvaluationResult.model_validate(
                dict(good.model_dump(), inception_net_pnl=Decimal("9999"))
            )
        with pytest.raises(ValidationError):
            ScenarioEvaluationResult.model_validate(
                dict(good.model_dump(), higher_order_residual=Decimal("9999"))
            )
        with pytest.raises(ValidationError):
            ScenarioEvaluationResult.model_validate(
                dict(good.model_dump(), taylor_attribution=None)
            )
        assert good.taylor_attribution is not None
        with pytest.raises(ValidationError):
            ScenarioEvaluationResult.model_validate(dict(good.model_dump(), strategy_id="other-id"))
        with pytest.raises(ValidationError):
            ScenarioEvaluationResult.model_validate(dict(good.model_dump(), currency="EUR"))
        with pytest.raises(ValidationError):
            TaylorPnlAttributionResult.model_validate(
                dict(good.taylor_attribution.model_dump(), total_estimated_pnl=Decimal("9999"))
            )
        with pytest.raises(ValidationError):
            TaylorPnlAttributionResult.model_validate(
                dict(good.taylor_attribution.model_dump(), omitted_cross_terms=())
            )
        with pytest.raises(ValidationError):
            TaylorPnlAttributionResult.model_validate(
                dict(good.taylor_attribution.model_dump(), currency="EUR")
            )
        with pytest.raises(ValidationError):
            LegScenarioValuation.model_validate(
                dict(good.leg_valuations[0].model_dump(), settled_at_expiry=True)
            )
        with pytest.raises(ValidationError):
            LegScenarioValuation.model_validate(
                dict(good.leg_valuations[0].model_dump(), leg_index=-1)
            )
        with pytest.raises(ValidationError):
            LegScenarioValuation.model_validate(
                dict(
                    good.leg_valuations[0].model_dump(),
                    remaining_time_to_expiration=Decimal("0"),
                    settled_at_expiry=False,
                )
            )

        # ScenarioGridResult tamper checks & resource limit
        grid_spec = ScenarioGridSpec(
            spot_shocks=(Decimal("0"), Decimal("5")), spot_shock_mode=ShockMode.ABSOLUTE
        )
        grid = evaluate_strategy_scenario_grid(
            strat, "100", [_ctx("c-err")], grid_spec, include_taylor_attribution=False
        )
        g_dump = grid.model_dump()
        with pytest.raises(ValidationError):
            ScenarioGridResult.model_validate(dict(g_dump, point_count=1))
        with pytest.raises(ValidationError):
            ScenarioGridResult.model_validate(dict(g_dump, worst_case_mtm_pnl=Decimal("9999")))
        with pytest.raises(ValidationError):
            ScenarioGridResult.model_validate(dict(g_dump, best_case_mtm_pnl=Decimal("-9999")))
        with pytest.raises(ValidationError):
            ScenarioGridResult.model_validate(dict(g_dump, points=(good, good)))

        # Exceeding leg limit fails cleanly
        many_legs = tuple(
            StrategyLeg(
                contract=_make_contract(f"c-{i}"),
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=Decimal("5"),
            )
            for i in range(MAX_STRATEGY_RISK_LEGS + 1)
        )
        with pytest.raises(RiskResourceLimitError):
            evaluate_strategy_scenario(
                Strategy(strategy_id="huge", name="Huge", legs=many_legs, created_at=TS_UTC),
                "100",
                {},
                ScenarioShockSpec(),
            )
