"""Comprehensive tests for Phase 9.6 Portfolio Stress Testing & Integration."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal, FloatOperation, Inexact, getcontext, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from core import (
    CANONICAL_OMITTED_CROSS_TERMS,
    MAX_REVERSE_STRESS_ITERATIONS,
    MAX_REVERSE_STRESS_SCAN_POINTS,
    MAX_STRESS_SCENARIOS_PER_BATCH,
    MAX_STRESS_SENSITIVITY_GRID_POINTS,
    MAX_STRESS_SHOCKS_PER_SCENARIO,
    AlignmentPolicy,
    AssetCategory,
    CalculationAssumptions,
    CovarianceDiagnostics,
    CovarianceMatrixSpec,
    CurrencyMismatchError,
    DataQualityStatus,
    ExerciseStyle,
    FxRateQuote,
    HistoricalCrisisMetadata,
    HistoricalReplayCoverage,
    LegMarketContext,
    MarketQuote,
    OptionContract,
    OptionPosition,
    OptionType,
    Portfolio,
    PortfolioAssetMarketInput,
    PortfolioCashBalance,
    PortfolioConsistencyError,
    PortfolioMarketSnapshot,
    PortfolioPosition,
    PortfolioPositionStatus,
    PortfolioResourceLimitError,
    PortfolioStrategy,
    PortfolioStressScenario,
    PortfolioValidationError,
    PortfolioValuationMethod,
    PositionDirection,
    RateShockUnit,
    ReverseStressResult,
    ReverseStressStatus,
    RiskConsistencyError,
    RiskEstimationFlag,
    RiskFactorKey,
    RiskFactorObservation,
    RiskFactorObservationSeries,
    RiskFactorType,
    RiskResourceLimitError,
    RiskValidationError,
    ShockMode,
    Strategy,
    StrategyLeg,
    StressComparisonResult,
    StressFactorShock,
    StressScenarioAssumptions,
    StressScenarioCategory,
    StressScenarioEvaluation,
    StressScenarioSet,
    StressSensitivityResult,
    UnderlyingAsset,
    align_risk_factor_observations,
    build_historical_crisis_scenario,
    build_historical_crisis_scenario_from_returns,
    evaluate_portfolio_scenario,
    evaluate_portfolio_stress_batch,
    evaluate_portfolio_stress_scenario,
    evaluate_portfolio_stress_sensitivity,
    find_reverse_stress_scenario,
    value_portfolio,
)
from core.models.portfolio_valuation import (
    AssetScenarioShock,
    CurrencyRateScenarioShock,
    FxScenarioShock,
    PortfolioScenarioSpec,
)

_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
_T_OPEN = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
_EXP_NEAR = date(2026, 4, 15)  # ~73 days -> T = 0.2 ACT/365
_EXP_FAR = date(2026, 6, 30)


def _asset(asset_id: str, symbol: str, ccy: str) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol=symbol,
        display_name=f"{symbol} Underlying",
        category=AssetCategory.INDEX,
        currency=ccy,
    )


def _contract(
    cid: str,
    asset_id: str,
    strike: str,
    ccy: str,
    opt_type: OptionType = OptionType.CALL,
    mult: str = "10",
    exp: date = _EXP_FAR,
) -> OptionContract:
    return OptionContract(
        contract_id=cid,
        underlying_asset_id=asset_id,
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        multiplier=Decimal(mult),
        currency=ccy,
    )


def _opt_pos(
    pid: str,
    contract: OptionContract,
    direction: PositionDirection,
    qty: str,
    prem: str = "12.50",
) -> OptionPosition:
    return OptionPosition(
        position_id=pid,
        contract=contract,
        direction=direction,
        quantity=Decimal(qty),
        entry_premium=Decimal(prem),
        transaction_cost=Decimal("0"),
        currency=contract.currency,
        created_at=_T_OPEN,
    )


def _spot_factor(asset_id: str) -> RiskFactorKey:
    return RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id=asset_id)


def _vol_factor(asset_id: str, tenor_bucket: str | None = None) -> RiskFactorKey:
    return RiskFactorKey(
        factor_type=RiskFactorType.IMPLIED_VOL_CHANGE,
        target_id=asset_id,
        tenor_bucket=tenor_bucket,
    )


def _rate_factor(ccy: str) -> RiskFactorKey:
    return RiskFactorKey(factor_type=RiskFactorType.INTEREST_RATE_CHANGE, target_id=ccy)


def _fx_factor(ccy: str, quote_ccy: str = "INR") -> RiskFactorKey:
    return RiskFactorKey(
        factor_type=RiskFactorType.FX_LOG_RETURN,
        target_id=ccy,
        quote_currency=quote_ccy,
    )


def _make_multicurrency_fixture(
    *,
    usd_cash: str = "2000.00",
    inr_cash: str = "50000.00",
) -> tuple[Portfolio, PortfolioMarketSnapshot]:
    """Multi-currency INR-base portfolio holding US index call + IN index put."""
    spx = _asset("SPX", "SPX", "USD")
    nifty = _asset("NIFTY", "NIFTY", "INR")
    c_spx = _contract("SPX_C_5000", "SPX", "5000", "USD", OptionType.CALL, mult="10", exp=_EXP_FAR)
    c_nif = _contract(
        "NIFTY_P_22000", "NIFTY", "22000", "INR", OptionType.PUT, mult="25", exp=_EXP_FAR
    )

    p1 = PortfolioPosition(
        portfolio_position_id="pp_spx_call",
        portfolio_id="pf_mc_stress",
        position=_opt_pos("op_spx", c_spx, PositionDirection.LONG, "2", "180.00"),
        lifecycle_status=PortfolioPositionStatus.OPEN,
        opened_at=_T_OPEN,
    )
    p2 = PortfolioPosition(
        portfolio_position_id="pp_nif_put",
        portfolio_id="pf_mc_stress",
        position=_opt_pos("op_nif", c_nif, PositionDirection.SHORT, "1", "420.00"),
        lifecycle_status=PortfolioPositionStatus.OPEN,
        opened_at=_T_OPEN,
    )
    portfolio = Portfolio(
        portfolio_id="pf_mc_stress",
        name="Multi-Currency Stress Book",
        base_currency="INR",
        as_of=_T0,
        assets=(spx, nifty),
        standalone_positions=(p1, p2),
        strategies=(),
        cash_balances=(
            PortfolioCashBalance(currency="INR", amount=Decimal(inr_cash), as_of=_T0),
            PortfolioCashBalance(currency="USD", amount=Decimal(usd_cash), as_of=_T0),
        ),
    )
    snapshot = PortfolioMarketSnapshot(
        valuation_timestamp=_T0,
        asset_inputs=(
            PortfolioAssetMarketInput(asset_id="SPX", spot_price=Decimal("5050")),
            PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=Decimal("22100")),
        ),
        leg_contexts=(
            LegMarketContext(
                contract_id="SPX_C_5000",
                time_to_expiration=Decimal("0.4"),
                risk_free_rate=Decimal("0.045"),
                volatility=Decimal("0.22"),
                data_quality=DataQualityStatus.VALID,
            ),
            LegMarketContext(
                contract_id="NIFTY_P_22000",
                time_to_expiration=Decimal("0.4"),
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.17"),
                data_quality=DataQualityStatus.VALID,
            ),
        ),
        fx_quotes=(
            FxRateQuote(
                base_currency="USD",
                quote_currency="INR",
                rate=Decimal("84.00"),
                as_of=_T0,
                quality_status=DataQualityStatus.VALID,
                source="test-fx",
            ),
        ),
    )
    return portfolio, snapshot


def _make_single_asset_strategy_fixture(
    *,
    include_near_far: bool = False,
) -> tuple[Portfolio, PortfolioMarketSnapshot]:
    """Single-currency USD portfolio with a multi-leg strategy (vertical or calendar)."""
    aapl = _asset("AAPL", "AAPL", "USD")
    c_long = _contract(
        "AAPL_C_100", "AAPL", "100", "USD", OptionType.CALL, mult="100", exp=_EXP_FAR
    )
    exp_short = _EXP_NEAR if include_near_far else _EXP_FAR
    c_short = _contract(
        "AAPL_C_110", "AAPL", "110", "USD", OptionType.CALL, mult="100", exp=exp_short
    )

    strat = Strategy(
        strategy_id="strat_bull",
        name="Bull Call Spread",
        legs=(
            StrategyLeg(
                contract=c_long,
                direction=PositionDirection.LONG,
                quantity=Decimal("1"),
                entry_premium=Decimal("11.00"),
            ),
            StrategyLeg(
                contract=c_short,
                direction=PositionDirection.SHORT,
                quantity=Decimal("1"),
                entry_premium=Decimal("5.00"),
            ),
        ),
        created_at=_T_OPEN,
    )
    member_positions = (
        PortfolioPosition(
            portfolio_position_id="pp_l100",
            portfolio_id="pf_strat",
            position=_opt_pos("op_l100", c_long, PositionDirection.LONG, "1", "11.00"),
            parent_strategy_id="ps_bull",
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        ),
        PortfolioPosition(
            portfolio_position_id="pp_s110",
            portfolio_id="pf_strat",
            position=_opt_pos("op_s110", c_short, PositionDirection.SHORT, "1", "5.00"),
            parent_strategy_id="ps_bull",
            lifecycle_status=PortfolioPositionStatus.OPEN,
            opened_at=_T_OPEN,
        ),
    )
    portfolio = Portfolio(
        portfolio_id="pf_strat",
        name="Strategy Book",
        base_currency="USD",
        as_of=_T0,
        assets=(aapl,),
        standalone_positions=(),
        strategies=(
            PortfolioStrategy(
                portfolio_strategy_id="ps_bull",
                portfolio_id="pf_strat",
                strategy=strat,
                member_positions=member_positions,
                opened_at=_T_OPEN,
            ),
        ),
        cash_balances=(
            PortfolioCashBalance(currency="USD", amount=Decimal("10000.00"), as_of=_T0),
        ),
    )
    t_short = Decimal("0.2") if include_near_far else Decimal("0.4")  # 0.2 == 73/365 ACT/365 exact
    snapshot = PortfolioMarketSnapshot(
        valuation_timestamp=_T0,
        asset_inputs=(PortfolioAssetMarketInput(asset_id="AAPL", spot_price=Decimal("105")),),
        leg_contexts=(
            LegMarketContext(
                contract_id="AAPL_C_100",
                time_to_expiration=Decimal("0.4"),
                risk_free_rate=Decimal("0.04"),
                volatility=Decimal("0.25"),
                data_quality=DataQualityStatus.VALID,
            ),
            LegMarketContext(
                contract_id="AAPL_C_110",
                time_to_expiration=t_short,
                risk_free_rate=Decimal("0.04"),
                volatility=Decimal("0.24"),
                data_quality=DataQualityStatus.VALID,
            ),
        ),
        option_market_quotes=(
            MarketQuote(
                instrument_id="AAPL_C_100",
                bid=Decimal("11.90"),
                ask=Decimal("12.10"),
                last_price=Decimal("12.00"),
                quote_timestamp=_T0,
                source="test-quote",
                currency="USD",
            ),
            MarketQuote(
                instrument_id="AAPL_C_110",
                bid=Decimal("5.40"),
                ask=Decimal("5.60"),
                last_price=Decimal("5.50"),
                quote_timestamp=_T0,
                source="test-quote",
                currency="USD",
            ),
        ),
        use_observed_option_quotes=True,
        fx_quotes=(),
    )
    return portfolio, snapshot


class TestStressDomainModelsAndValidation:
    """Domain contract invariants, strict numeric/bool typing, resource bounds, and JSON."""

    def test_valid_scenario_set_and_json_roundtrip(self) -> None:
        scen = PortfolioStressScenario(
            scenario_id="crash_2008_proxy",
            name="Global Equity Shock",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.35")),
                StressFactorShock(
                    factor=_vol_factor("SPX", "2026-06-30"), shock_value=Decimal("0.25")
                ),
                StressFactorShock(factor=_fx_factor("USD"), shock_value=Decimal("0.08")),
                StressFactorShock(factor=_rate_factor("USD"), shock_value=Decimal("-0.015")),
            ),
            assumptions=StressScenarioAssumptions(
                horizon_calendar_days=Decimal("5"),
                liquidity_slippage_penalty_base=Decimal("150.00"),
                include_cash_in_fx_risk=True,
                allow_unused_factors=True,
                allow_approximate_reference=True,
                notes=("Stress review",),
            ),
        )
        sset = StressScenarioSet(set_id="set_q1", scenarios=(scen,))
        raw = sset.model_dump_json()
        rebuilt = StressScenarioSet.model_validate_json(raw)
        assert rebuilt == sset
        assert scen.has_statistical_probability is False

    def test_rejects_float_bool_nan_probability_and_bad_invariants(self) -> None:
        with pytest.raises((PortfolioValidationError, ValidationError)):
            StressFactorShock(factor=_spot_factor("SPX"), shock_value=0.1)  # type: ignore[arg-type]
        with pytest.raises((PortfolioValidationError, ValidationError)):
            StressFactorShock(factor=_spot_factor("SPX"), shock_value=True)  # type: ignore[arg-type]
        with pytest.raises((PortfolioValidationError, ValidationError)):
            StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("NaN"))
        with pytest.raises((PortfolioConsistencyError, ValidationError)):
            StressFactorShock(
                factor=_spot_factor("SPX"),
                shock_value=Decimal("-0.10"),
                contract_id="SPX_C_5000",
            )
        with pytest.raises((PortfolioValidationError, ValidationError)):
            StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-21.0"))
        with pytest.raises((PortfolioValidationError, ValidationError)):
            StressFactorShock(factor=_vol_factor("SPX"), shock_value=Decimal("-5.5"))
        with pytest.raises((PortfolioValidationError, ValidationError)):
            StressFactorShock(factor=_rate_factor("USD"), shock_value=Decimal("-1.5"))

        with pytest.raises((PortfolioConsistencyError, ValidationError)):
            PortfolioStressScenario(
                scenario_id="bad_prob",
                name="Bad Prob",
                category=StressScenarioCategory.HYPOTHETICAL,
                factor_shocks=(
                    StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("0")),
                ),
                has_statistical_probability=True,
            )
        with pytest.raises((RiskConsistencyError, ValidationError)):
            PortfolioStressScenario(
                scenario_id="bad_method",
                name="Bad Method",
                category=StressScenarioCategory.HYPOTHETICAL,
                assumptions=StressScenarioAssumptions(
                    valuation_method=PortfolioValuationMethod.APPROXIMATE_TAYLOR
                ),
            )
        with pytest.raises((PortfolioConsistencyError, ValidationError)):
            PortfolioStressScenario(
                scenario_id="bad_hist",
                name="Missing Metadata",
                category=StressScenarioCategory.HISTORICAL,
                factor_shocks=(
                    StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.1")),
                ),
            )
        with pytest.raises((PortfolioConsistencyError, ValidationError)):
            PortfolioStressScenario(
                scenario_id="bad_combined",
                name="Too Few Shocks",
                category=StressScenarioCategory.COMBINED,
                factor_shocks=(
                    StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.1")),
                ),
            )
        with pytest.raises((PortfolioConsistencyError, ValidationError)):
            PortfolioStressScenario(
                scenario_id="dup_shock",
                name="Duplicate",
                category=StressScenarioCategory.COMBINED,
                factor_shocks=(
                    StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.1")),
                    StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.2")),
                ),
            )
        with pytest.raises(ValidationError):
            StressScenarioAssumptions(unknown_field="x")  # type: ignore[call-arg]

    def test_resource_limits_and_immutability(self) -> None:
        too_many_shocks = [
            StressFactorShock(factor=_spot_factor(f"A{i}"), shock_value=Decimal("-0.01"))
            for i in range(MAX_STRESS_SHOCKS_PER_SCENARIO + 1)
        ]
        with pytest.raises(PortfolioResourceLimitError):
            PortfolioStressScenario(
                scenario_id="too_many",
                name="Too Many Shocks",
                category=StressScenarioCategory.HYPOTHETICAL,
                factor_shocks=tuple(too_many_shocks),
            )

        hist_meta = HistoricalCrisisMetadata(
            crisis_name="Test",
            crisis_start_date=date(2020, 3, 1),
            crisis_end_date=date(2020, 3, 10),
            source="unit",
        )
        with pytest.raises(ValidationError):
            hist_meta.source = "mutated"  # type: ignore[misc]
        with pytest.raises((PortfolioConsistencyError, ValidationError)):
            HistoricalCrisisMetadata(
                crisis_name="Reversed Dates",
                crisis_start_date=date(2020, 3, 10),
                crisis_end_date=date(2020, 3, 1),
                source="unit",
            )


class TestStressFactorResolutionAndFullRevaluation:
    """Factor matching precedence, FX/cash/rate math, Phase 9.4 parity, and attribution."""

    def test_phase94_parity_fx_cross_term_and_cash_toggle(self) -> None:
        portfolio, snapshot = _make_multicurrency_fixture(usd_cash="2000.00", inr_cash="50000.00")
        shocks = (
            StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.20")),
            StressFactorShock(factor=_vol_factor("SPX"), shock_value=Decimal("0.10")),
            StressFactorShock(factor=_rate_factor("USD"), shock_value=Decimal("-0.01")),
            StressFactorShock(factor=_fx_factor("USD"), shock_value=Decimal("0.12")),
        )
        scen_cash_in = PortfolioStressScenario(
            scenario_id="mc_cash_in",
            name="US Crash + INR Depreciation",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=shocks,
            assumptions=StressScenarioAssumptions(
                liquidity_slippage_penalty_base=Decimal("250.00"),
                include_cash_in_fx_risk=True,
                allow_approximate_reference=True,
            ),
        )
        ev_in = evaluate_portfolio_stress_scenario(
            portfolio, market_snapshot=snapshot, scenario=scen_cash_in
        )
        assert isinstance(ev_in, StressScenarioEvaluation)
        assert ev_in.summary.has_statistical_probability is False
        assert ev_in.summary.liquidity_slippage_penalty_base == Decimal("250.00")
        assert ev_in.summary.fx_mtm_cross_pnl_base != Decimal("0")
        assert ev_in.summary.cash_fx_pnl_base > Decimal("0")
        assert ev_in.attribution.reconciliation_residual_base == Decimal("0")
        assert ev_in.summary.approximate_taylor_pnl_base is not None
        assert ev_in.summary.omitted_cross_terms == CANONICAL_OMITTED_CROSS_TERMS
        assert ev_in.attribution.linear_delta_taylor_pnl_base is not None
        assert ev_in.attribution.nonlinear_convexity_impact_base is not None
        assert _spot_factor("NIFTY") in ev_in.summary.unshocked_active_factors
        inr_ccy = next(c for c in ev_in.currency_outcomes if c.currency == "INR")
        assert inr_ccy.total_pnl_base == Decimal("0")

        # Phase 9.4 parity check (uniform vol, cash FX included)
        assert ev_in.summary.scenario_result is not None
        p94 = ev_in.summary.scenario_result
        assert abs(p94.portfolio_mtm_pnl_base - ev_in.summary.portfolio_mtm_pnl_base) <= Decimal(
            "1E-20"
        )
        assert abs(p94.total_stressed_pnl_base - ev_in.summary.total_stressed_pnl_base) <= Decimal(
            "1E-20"
        )

        base_val = value_portfolio(portfolio, snapshot)
        spx_shock = next(a for a in ev_in.asset_outcomes if a.asset_id == "SPX")
        usd_ccy = next(c for c in ev_in.currency_outcomes if c.currency == "USD")
        rel_spot = (spx_shock.shocked_spot - spx_shock.baseline_spot) / spx_shock.baseline_spot
        rel_fx = (usd_ccy.fx_rate_shocked - usd_ccy.fx_rate_baseline) / usd_ccy.fx_rate_baseline
        direct_p94 = evaluate_portfolio_scenario(
            portfolio,
            snapshot,
            PortfolioScenarioSpec(
                scenario_id="direct_check",
                asset_shocks=(
                    AssetScenarioShock(
                        asset_id="SPX",
                        spot_shock_value=rel_spot,
                        spot_shock_mode=ShockMode.RELATIVE,
                        vol_shock_value=Decimal("0.10"),
                        vol_shock_mode=ShockMode.ABSOLUTE,
                    ),
                ),
                rate_shocks=(
                    CurrencyRateScenarioShock(
                        currency="USD",
                        rate_shock_value=Decimal("-0.01"),
                        rate_shock_unit=RateShockUnit.DECIMAL,
                    ),
                ),
                fx_shocks=(
                    FxScenarioShock(
                        currency="USD",
                        fx_shock_value=rel_fx,
                        fx_shock_mode=ShockMode.RELATIVE,
                    ),
                ),
                liquidity_slippage_penalty_base=Decimal("250.00"),
            ),
            baseline_valuation=base_val,
        )
        assert abs(
            ev_in.summary.portfolio_mtm_pnl_base - direct_p94.scenario_result.portfolio_mtm_pnl_base
        ) <= Decimal("1E-12")

        # Cash FX excluded check
        scen_cash_out = PortfolioStressScenario(
            scenario_id="mc_cash_out",
            name="Cash FX Excluded",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=shocks,
            assumptions=StressScenarioAssumptions(
                liquidity_slippage_penalty_base=Decimal("250.00"),
                include_cash_in_fx_risk=False,
            ),
        )
        ev_out = evaluate_portfolio_stress_scenario(
            portfolio, market_snapshot=snapshot, scenario=scen_cash_out, baseline_valuation=base_val
        )
        assert ev_out.summary.cash_fx_pnl_base == Decimal("0")
        assert ev_out.summary.portfolio_mtm_pnl_base == (
            ev_in.summary.portfolio_mtm_pnl_base - ev_in.summary.cash_fx_pnl_base
        )

    def test_heterogeneous_vol_precedence_and_unused_and_invalid_fx(self) -> None:
        portfolio, snapshot = _make_single_asset_strategy_fixture(include_near_far=False)

        # Contract override > tenor_bucket > asset fallback
        scen_hetero = PortfolioStressScenario(
            scenario_id="hetero_vol",
            name="Wing Skew Twist",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.10")),
                StressFactorShock(factor=_vol_factor("AAPL", "FRONT"), shock_value=Decimal("0.08")),
                StressFactorShock(
                    factor=_vol_factor("AAPL"),
                    contract_id="AAPL_C_110",
                    shock_value=Decimal("-0.04"),
                ),
            ),
        )
        ev = evaluate_portfolio_stress_scenario(
            portfolio,
            market_snapshot=snapshot,
            scenario=scen_hetero,
            contract_tenor_buckets={"AAPL_C_100": "FRONT", "AAPL_C_110": "FRONT"},
        )
        assert RiskEstimationFlag.HETEROGENEOUS_VOLATILITY_SHOCK in ev.summary.estimation_flags
        leg_map = {pos.contract_id: pos for pos in ev.strategy_outcomes[0].leg_outcomes}
        assert ev.position_outcomes == ()
        assert leg_map["AAPL_C_100"].applied_vol_shock == Decimal("0.08")
        assert leg_map["AAPL_C_110"].applied_vol_shock == Decimal("-0.04")
        assert len(ev.strategy_outcomes) == 1
        assert ev.strategy_outcomes[0].stress_mtm_pnl_base == (
            leg_map["AAPL_C_100"].stress_mtm_pnl_base + leg_map["AAPL_C_110"].stress_mtm_pnl_base
        )
        assert leg_map["AAPL_C_100"].net_initial_cash_flow_local == Decimal("-1100.00")
        assert leg_map["AAPL_C_100"].current_market_value_local == Decimal("1200.00")

        # Unused factor rejection vs allowance
        scen_unused = PortfolioStressScenario(
            scenario_id="unused_reject",
            name="Unused Factor",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("MSFT"), shock_value=Decimal("-0.10")),
            ),
            assumptions=StressScenarioAssumptions(allow_unused_factors=False),
        )
        with pytest.raises(PortfolioConsistencyError):
            evaluate_portfolio_stress_scenario(
                portfolio, market_snapshot=snapshot, scenario=scen_unused
            )

        scen_unused_ok = scen_unused.model_copy(
            update={"assumptions": StressScenarioAssumptions(allow_unused_factors=True)}
        )
        ev_ok = evaluate_portfolio_stress_scenario(
            portfolio, market_snapshot=snapshot, scenario=scen_unused_ok
        )
        assert _spot_factor("MSFT") in ev_ok.summary.ignored_unheld_factors

        # Invalid FX direction (INR/USD when portfolio base is INR) must be rejected
        bad_fx_scen = PortfolioStressScenario(
            scenario_id="bad_fx_dir",
            name="Bad FX",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_fx_factor("INR", "USD"), shock_value=Decimal("0.05")),
            ),
        )
        mc_pf, mc_snap = _make_multicurrency_fixture()
        with pytest.raises(CurrencyMismatchError):
            evaluate_portfolio_stress_scenario(mc_pf, market_snapshot=mc_snap, scenario=bad_fx_scen)

        # Vol shock causing negative volatility rejected
        neg_vol_scen = PortfolioStressScenario(
            scenario_id="neg_vol",
            name="Negative Vol",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_vol_factor("AAPL"), shock_value=Decimal("-0.30")),
            ),
        )
        with pytest.raises(RiskValidationError):
            evaluate_portfolio_stress_scenario(
                portfolio, market_snapshot=snapshot, scenario=neg_vol_scen
            )

    def test_horizon_expiry_settlement_mixed_legs_and_covariance_zscores(self) -> None:
        # Near leg expires in exactly 73 days (T = 0.2 ACT/365); far leg stays alive via BSM
        portfolio, snapshot = _make_single_asset_strategy_fixture(include_near_far=True)
        scen_expiry = PortfolioStressScenario(
            scenario_id="exp_73d",
            name="Spot Rally Through Short Strike At Near Expiry",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("0.20")),
            ),
            assumptions=StressScenarioAssumptions(horizon_calendar_days=Decimal("73")),
        )
        cov = CovarianceMatrixSpec(
            factors=(_spot_factor("AAPL"),),
            mean_vector=(Decimal("0"),),
            covariance_matrix=((Decimal("0.04"),),),
            correlation_matrix=((Decimal("1"),),),
            estimator=None,
            diagnostics=CovarianceDiagnostics(
                factor_count=1,
                observation_count=None,
                rank=None,
                min_variance=Decimal("0.04"),
                max_variance=Decimal("0.04"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=Decimal("0"),
            ),
            assumptions=CalculationAssumptions(
                model_name="TEST_COV",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        ev = evaluate_portfolio_stress_scenario(
            portfolio, market_snapshot=snapshot, scenario=scen_expiry, covariance_spec=cov
        )
        assert RiskEstimationFlag.AT_EXPIRATION_BOUNDARY in ev.summary.estimation_flags
        assert ev.summary.covariance_z_scores == ((_spot_factor("AAPL").label, Decimal("1")),)
        pos_by_id = {p.contract_id: p for p in ev.strategy_outcomes[0].leg_outcomes}
        assert pos_by_id["AAPL_C_100"].settled_at_expiry is False
        assert pos_by_id["AAPL_C_110"].settled_at_expiry is True
        assert pos_by_id["AAPL_C_110"].stressed_value_local < Decimal("0")

        # Post-expiry horizon (> 73 days for near leg) must raise RiskValidationError
        scen_past_exp = scen_expiry.model_copy(
            update={"assumptions": StressScenarioAssumptions(horizon_calendar_days=Decimal("74"))}
        )
        with pytest.raises(RiskValidationError):
            evaluate_portfolio_stress_scenario(
                portfolio, market_snapshot=snapshot, scenario=scen_past_exp
            )


class TestHistoricalCrisisReplayBatchAndSensitivity:
    """Historical replay builders, batch comparison ranking, and 1D sensitivity curves."""

    def test_historical_crisis_builders_and_replay_coverage(self) -> None:
        portfolio, snapshot = _make_multicurrency_fixture()
        spx_k = _spot_factor("SPX")
        fx_k = _fx_factor("USD")
        nif_k = _spot_factor("NIFTY")
        obs = [
            RiskFactorObservationSeries(
                factor_key=spx_k,
                observations=(
                    RiskFactorObservation(
                        observed_at=_T0 - timedelta(days=3), value=Decimal("5000")
                    ),
                    RiskFactorObservation(
                        observed_at=_T0 - timedelta(days=2), value=Decimal("4500")
                    ),
                    RiskFactorObservation(
                        observed_at=_T0 - timedelta(days=1),
                        value=Decimal("4200"),
                        quality_status=DataQualityStatus.STALE,
                    ),
                ),
                source="unit_aligned_fixture",
            ),
            RiskFactorObservationSeries(
                factor_key=fx_k,
                observations=(
                    RiskFactorObservation(observed_at=_T0 - timedelta(days=3), value=Decimal("80")),
                    RiskFactorObservation(observed_at=_T0 - timedelta(days=2), value=Decimal("82")),
                    RiskFactorObservation(
                        observed_at=_T0 - timedelta(days=1),
                        value=Decimal("84"),
                        quality_status=DataQualityStatus.STALE,
                    ),
                ),
                source="unit_aligned_fixture",
            ),
        ]
        aligned = align_risk_factor_observations(
            obs,
            policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
            allow_stale_quotes=True,
        )
        crisis_partial = build_historical_crisis_scenario_from_returns(
            aligned,
            scenario_id="hist_2020_window",
            name="Window Replay",
            crisis_name="COVID Crash Window",
            source="unit_aligned_fixture",
            omitted_market_factors=(nif_k,),
        )
        assert crisis_partial.category == StressScenarioCategory.HISTORICAL
        assert crisis_partial.historical_metadata is not None
        assert crisis_partial.historical_metadata.source_data_quality == DataQualityStatus.STALE
        ev_partial = evaluate_portfolio_stress_scenario(
            portfolio, market_snapshot=snapshot, scenario=crisis_partial
        )
        assert ev_partial.summary.replay_coverage == HistoricalReplayCoverage.PARTIAL_FACTOR_REPLAY
        assert RiskEstimationFlag.STALE_INPUT_ALLOWED in ev_partial.summary.estimation_flags

        # Complete coverage on single-asset portfolio
        aapl_pf, aapl_snap = _make_single_asset_strategy_fixture()
        full_hist = build_historical_crisis_scenario(
            scenario_id="hist_full_aapl",
            name="Full Single-Asset Replay",
            crisis_name="Gap Down",
            crisis_start_date=date(2020, 3, 9),
            crisis_end_date=date(2020, 3, 16),
            source="unit_curated",
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.20")),
                StressFactorShock(factor=_vol_factor("AAPL"), shock_value=Decimal("0.15")),
                StressFactorShock(factor=_rate_factor("USD"), shock_value=Decimal("-0.01")),
            ),
        )
        ev_full = evaluate_portfolio_stress_scenario(
            aapl_pf, market_snapshot=aapl_snap, scenario=full_hist
        )
        assert ev_full.summary.replay_coverage == HistoricalReplayCoverage.FULL_FACTOR_REPLAY

    def test_batch_comparison_and_sensitivity_sweep(self) -> None:
        portfolio, snapshot = _make_single_asset_strategy_fixture()
        s_mild = PortfolioStressScenario(
            scenario_id="s_mild",
            name="Mild Drop",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.05")),
            ),
        )
        s_severe = PortfolioStressScenario(
            scenario_id="s_severe",
            name="Severe Drop",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.35")),
            ),
        )
        s_rally = PortfolioStressScenario(
            scenario_id="s_rally",
            name="Strong Rally",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("0.20")),
            ),
        )
        batch = evaluate_portfolio_stress_batch(
            portfolio,
            market_snapshot=snapshot,
            scenarios=(s_mild, s_severe, s_rally),
        )
        assert isinstance(batch, StressComparisonResult)
        assert batch.worst_scenario_id == "s_severe"
        assert batch.best_scenario_id == "s_rally"
        assert [e.scenario_id for e in batch.entries] == ["s_severe", "s_mild", "s_rally"]
        assert [e.rank_worst_to_best for e in batch.entries] == [1, 2, 3]

        # Sensitivity sweep with unsorted shock inputs gets sorted canonically
        sens = evaluate_portfolio_stress_sensitivity(
            portfolio,
            market_snapshot=snapshot,
            base_scenario=s_mild,
            target_factor=_spot_factor("AAPL"),
            shock_values=(Decimal("0.10"), Decimal("-0.20"), Decimal("0.00")),
        )
        assert isinstance(sens, StressSensitivityResult)
        assert [pt.shock_value for pt in sens.points] == [
            Decimal("-0.20"),
            Decimal("0.00"),
            Decimal("0.10"),
        ]
        assert sens.min_stressed_pnl_base < sens.max_stressed_pnl_base

        # Sensitivity exceeding max grid points raises PortfolioResourceLimitError
        too_many_pts = tuple(
            Decimal(i) * Decimal("0.01") for i in range(MAX_STRESS_SENSITIVITY_GRID_POINTS + 1)
        )
        with pytest.raises(PortfolioResourceLimitError):
            evaluate_portfolio_stress_sensitivity(
                portfolio,
                market_snapshot=snapshot,
                base_scenario=s_mild,
                target_factor=_spot_factor("AAPL"),
                shock_values=too_many_pts,
            )

        # Batch exceeding max scenarios raises PortfolioResourceLimitError
        many_scens = tuple(
            s_mild.model_copy(update={"scenario_id": f"sc_{i}"})
            for i in range(MAX_STRESS_SCENARIOS_PER_BATCH + 1)
        )
        with pytest.raises(PortfolioResourceLimitError):
            evaluate_portfolio_stress_batch(
                portfolio, market_snapshot=snapshot, scenarios=many_scens
            )


class TestReverseStressSearch:
    """Bounded 1D-ray reverse stress: converged, boundary, multi-root, exact hit, discontinuity."""

    def test_converged_and_boundary_reached(self) -> None:
        portfolio, snapshot = _make_single_asset_strategy_fixture()
        direction = (StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.30")),)

        # Target loss = $150 on long bull call spread as spot crashes down toward -30%
        res = find_reverse_stress_scenario(
            portfolio,
            market_snapshot=snapshot,
            scenario_id="rev_conv",
            target_loss_base=Decimal("150.00"),
            direction_shocks=direction,
            min_scale=Decimal("0"),
            max_scale=Decimal("1"),
            loss_tolerance=Decimal("0.01"),
            scale_tolerance=Decimal("1e-6"),
        )
        assert isinstance(res, ReverseStressResult)
        assert res.has_statistical_probability is False
        assert res.status == ReverseStressStatus.CONVERGED
        assert res.solved_scale is not None
        assert Decimal("0") < res.solved_scale < Decimal("1")
        assert abs(res.achieved_loss_base - Decimal("150.00")) <= Decimal("0.01")
        assert res.winning_scenario is not None
        assert res.winning_evaluation is not None
        assert "1D ray" in res.limitations[0]

        # Target loss unrealistically high ($100,000) -> BOUNDARY_REACHED
        res_bnd = find_reverse_stress_scenario(
            portfolio,
            market_snapshot=snapshot,
            scenario_id="rev_bnd",
            target_loss_base=Decimal("100000.00"),
            direction_shocks=direction,
        )
        assert res_bnd.status == ReverseStressStatus.BOUNDARY_REACHED
        assert res_bnd.solved_scale == Decimal("1")

        # Parameter limits enforced
        with pytest.raises(RiskResourceLimitError):
            find_reverse_stress_scenario(
                portfolio,
                market_snapshot=snapshot,
                scenario_id="rev_iter_cap",
                target_loss_base=Decimal("150.00"),
                direction_shocks=direction,
                max_iterations=MAX_REVERSE_STRESS_ITERATIONS + 1,
            )
        with pytest.raises(RiskResourceLimitError):
            find_reverse_stress_scenario(
                portfolio,
                market_snapshot=snapshot,
                scenario_id="rev_scan_cap",
                target_loss_base=Decimal("150.00"),
                direction_shocks=direction,
                scan_points=MAX_REVERSE_STRESS_SCAN_POINTS + 1,
            )

    def test_multiple_solutions_and_exact_grid_hit_not_misclassified(self) -> None:
        # W-shaped payoff (-1*C(105) + 3*C(115) - 4*C(130)) crosses a positive loss target
        # multiple times as spot increases from 100 toward ~149 across s in [0, 1].
        xyz = _asset("XYZ", "XYZ", "USD")
        c105 = _contract(
            "XYZ_C_105", "XYZ", "105", "USD", OptionType.CALL, mult="100", exp=_EXP_NEAR
        )
        c115 = _contract(
            "XYZ_C_115", "XYZ", "115", "USD", OptionType.CALL, mult="100", exp=_EXP_NEAR
        )
        c130 = _contract(
            "XYZ_C_130", "XYZ", "130", "USD", OptionType.CALL, mult="100", exp=_EXP_NEAR
        )
        strat = Strategy(
            strategy_id="strat_w",
            name="W-Shaped Condor",
            legs=(
                StrategyLeg(
                    contract=c105,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("2.0"),
                ),
                StrategyLeg(
                    contract=c115,
                    direction=PositionDirection.LONG,
                    quantity=Decimal("3"),
                    entry_premium=Decimal("0.5"),
                ),
                StrategyLeg(
                    contract=c130,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("4"),
                    entry_premium=Decimal("0.2"),
                ),
            ),
            created_at=_T_OPEN,
        )
        member_positions = (
            PortfolioPosition(
                portfolio_position_id="pp_w1",
                portfolio_id="pf_multi_root",
                position=_opt_pos("op_w1", c105, PositionDirection.SHORT, "1", "2.0"),
                parent_strategy_id="ps_w",
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_T_OPEN,
            ),
            PortfolioPosition(
                portfolio_position_id="pp_w2",
                portfolio_id="pf_multi_root",
                position=_opt_pos("op_w2", c115, PositionDirection.LONG, "3", "0.5"),
                parent_strategy_id="ps_w",
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_T_OPEN,
            ),
            PortfolioPosition(
                portfolio_position_id="pp_w3",
                portfolio_id="pf_multi_root",
                position=_opt_pos("op_w3", c130, PositionDirection.SHORT, "4", "0.2"),
                parent_strategy_id="ps_w",
                lifecycle_status=PortfolioPositionStatus.OPEN,
                opened_at=_T_OPEN,
            ),
        )
        pf = Portfolio(
            portfolio_id="pf_multi_root",
            name="Multi-Root",
            base_currency="USD",
            as_of=_T0,
            assets=(xyz,),
            standalone_positions=(),
            strategies=(
                PortfolioStrategy(
                    portfolio_strategy_id="ps_w",
                    portfolio_id="pf_multi_root",
                    strategy=strat,
                    member_positions=member_positions,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="USD", amount=Decimal("10000.00"), as_of=_T0),
            ),
        )
        snap = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="XYZ", spot_price=Decimal("100")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="XYZ_C_105",
                    time_to_expiration=Decimal("0.2"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.15"),
                ),
                LegMarketContext(
                    contract_id="XYZ_C_115",
                    time_to_expiration=Decimal("0.2"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.15"),
                ),
                LegMarketContext(
                    contract_id="XYZ_C_130",
                    time_to_expiration=Decimal("0.2"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.15"),
                ),
            ),
        )
        # Evaluate at exact expiry horizon (73 days) where W-shape transitions crisply
        ev_at_112 = evaluate_portfolio_stress_scenario(
            pf,
            market_snapshot=snap,
            scenario=PortfolioStressScenario(
                scenario_id="probe_loss",
                name="Probe",
                category=StressScenarioCategory.HYPOTHETICAL,
                factor_shocks=(
                    StressFactorShock(factor=_spot_factor("XYZ"), shock_value=Decimal("0.12")),
                ),
                assumptions=StressScenarioAssumptions(horizon_calendar_days=Decimal("73")),
            ),
        )
        target = -ev_at_112.summary.total_stressed_pnl_base
        assert target > Decimal("50")

        res_multi = find_reverse_stress_scenario(
            pf,
            market_snapshot=snap,
            scenario_id="rev_multi",
            target_loss_base=target,
            direction_shocks=(
                StressFactorShock(factor=_spot_factor("XYZ"), shock_value=Decimal("0.40")),
            ),
            horizon_calendar_days=Decimal("73"),
            scan_points=25,
        )
        assert res_multi.status == ReverseStressStatus.MULTIPLE_SOLUTIONS
        assert res_multi.is_globally_unique is False
        assert len(res_multi.alternate_crossing_intervals) >= 1
        assert res_multi.has_discontinuity_near_solution is True

        # Exact interior grid hit test on strictly monotonic downside!
        aapl_pf, aapl_snap = _make_single_asset_strategy_fixture()
        dir_dn = (StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.30")),)
        mid_scen = PortfolioStressScenario(
            scenario_id="exact_mid_probe",
            name="Exact Mid",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.15")),
            ),
        )
        exact_mid_ev = evaluate_portfolio_stress_scenario(
            aapl_pf, market_snapshot=aapl_snap, scenario=mid_scen
        )
        exact_mid_loss = -exact_mid_ev.summary.total_stressed_pnl_base
        # With scan_points=11 on [0, 1], grid index 5 is EXACTLY scale = 0.5 (-0.15 spot shock)!
        res_exact = find_reverse_stress_scenario(
            aapl_pf,
            market_snapshot=aapl_snap,
            scenario_id="rev_exact_grid",
            target_loss_base=exact_mid_loss,
            direction_shocks=dir_dn,
            scan_points=11,
        )
        assert res_exact.status == ReverseStressStatus.CONVERGED
        assert res_exact.is_globally_unique is True
        assert res_exact.alternate_crossing_intervals == ()
        assert res_exact.residual_loss_error_base <= Decimal("0.01")


class TestPhase96PurityAndDecimalIsolation:
    """AST static purity scan and contaminated caller Decimal context isolation."""

    def test_ast_pure_decimal_and_zero_forbidden_imports(self) -> None:
        forbidden_modules = {
            "numpy",
            "scipy",
            "pandas",
            "streamlit",
            "market_data",
            "requests",
            "httpx",
            "sqlite3",
            "sqlalchemy",
            "math",
            "cmath",
            "statistics",
            "random",
        }
        for rel_path in (
            "core/models/portfolio_stress.py",
            "core/_portfolio_stress.py",
        ):
            src = (_ROOT / rel_path).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden_modules, f"{rel_path} imports forbidden {top}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden_modules, f"{rel_path} imports forbidden {top}"
                elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                    raise AssertionError(f"{rel_path} contains float literal {node.value!r}")
                elif isinstance(node, ast.Name) and node.id == "float":
                    raise AssertionError(f"{rel_path} references built-in 'float'")

    def test_caller_decimal_context_contamination_isolation(self) -> None:
        portfolio, snapshot = _make_multicurrency_fixture()
        scen = PortfolioStressScenario(
            scenario_id="iso_check",
            name="Context Isolation",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("SPX"), shock_value=Decimal("-0.15")),
                StressFactorShock(factor=_fx_factor("USD"), shock_value=Decimal("0.07")),
                StressFactorShock(factor=_vol_factor("SPX"), shock_value=Decimal("0.05")),
            ),
        )
        clean_res = evaluate_portfolio_stress_scenario(
            portfolio, market_snapshot=snapshot, scenario=scen
        )
        caller_before = getcontext().copy()
        with localcontext() as dirty:
            dirty.prec = 6
            dirty.rounding = ROUND_DOWN
            dirty.traps[FloatOperation] = True
            dirty.traps[Inexact] = True
            dirty_res = evaluate_portfolio_stress_scenario(
                portfolio, market_snapshot=snapshot, scenario=scen
            )
            assert getcontext().prec == 6
            assert getcontext().rounding == ROUND_DOWN
        assert getcontext().prec == caller_before.prec
        assert dirty_res == clean_res


class TestStressAuditEdgeCasesAndBoundaryGuards:
    """Audit-driven adversarial edge cases, failure paths, and invariant checks."""

    def test_unused_factor_diagnostics_across_all_factor_types(self) -> None:
        aapl = _asset("AAPL", "AAPL", "USD")
        msft = _asset("MSFT", "MSFT", "USD")  # registered but zero active positions
        c_aapl = _contract("AAPL_C_100", "AAPL", "100", "USD", OptionType.CALL, mult="10")
        pf = Portfolio(
            portfolio_id="pf_unused_diag",
            name="Unused Diag",
            base_currency="USD",
            as_of=_T0,
            assets=(aapl, msft),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_a",
                    portfolio_id="pf_unused_diag",
                    position=_opt_pos("op_a", c_aapl, PositionDirection.LONG, "1", "8.00"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(PortfolioCashBalance(currency="USD", amount=Decimal("100"), as_of=_T0),),
        )
        snap = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(
                PortfolioAssetMarketInput(asset_id="AAPL", spot_price=Decimal("102")),
                PortfolioAssetMarketInput(asset_id="MSFT", spot_price=Decimal("300")),
            ),
            leg_contexts=(
                LegMarketContext(
                    contract_id="AAPL_C_100",
                    time_to_expiration=Decimal("0.4"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )

        # Registered spot with no active positions -> rejected unless allow_unused_factors=True
        for fk, cid in (
            (_spot_factor("MSFT"), None),
            (_fx_factor("EUR", "USD"), None),
            (_vol_factor("MSFT"), None),
            (_vol_factor("MSFT", "FRONT"), None),
            (_vol_factor("AAPL", "BACK"), None),
            (_rate_factor("JPY"), None),
        ):
            bad_scen = PortfolioStressScenario(
                scenario_id="u_reject",
                name="Unused",
                category=StressScenarioCategory.HYPOTHETICAL,
                factor_shocks=(
                    StressFactorShock(factor=fk, shock_value=Decimal("0.01"), contract_id=cid),
                ),
                assumptions=StressScenarioAssumptions(allow_unused_factors=False),
            )
            with pytest.raises(PortfolioConsistencyError):
                evaluate_portfolio_stress_scenario(pf, market_snapshot=snap, scenario=bad_scen)

            ok_scen = bad_scen.model_copy(
                update={
                    "scenario_id": "u_allow",
                    "assumptions": StressScenarioAssumptions(allow_unused_factors=True),
                }
            )
            ev_ok = evaluate_portfolio_stress_scenario(pf, market_snapshot=snap, scenario=ok_scen)
            assert fk in ev_ok.summary.ignored_unheld_factors

        # Contract vol override referencing wrong asset or unknown contract_id -> always rejected
        for fk_bad, bad_cid in (
            (_vol_factor("AAPL"), "UNKNOWN_CONTRACT"),
            (_vol_factor("MSFT"), "AAPL_C_100"),
        ):
            bad_c_scen = PortfolioStressScenario(
                scenario_id="bad_cid",
                name="Bad CID",
                category=StressScenarioCategory.HYPOTHETICAL,
                factor_shocks=(
                    StressFactorShock(
                        factor=fk_bad, shock_value=Decimal("0.02"), contract_id=bad_cid
                    ),
                ),
                assumptions=StressScenarioAssumptions(allow_unused_factors=True),
            )
            with pytest.raises(PortfolioConsistencyError):
                evaluate_portfolio_stress_scenario(pf, market_snapshot=snap, scenario=bad_c_scen)

        # Ambiguous multiple tenor_bucket rate shocks on same currency -> rejected
        ambig_rate = PortfolioStressScenario(
            scenario_id="ambig_r",
            name="Ambiguous Rate Tenors",
            category=StressScenarioCategory.COMBINED,
            factor_shocks=(
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.INTEREST_RATE_CHANGE,
                        target_id="USD",
                        tenor_bucket="1Y",
                    ),
                    shock_value=Decimal("0.01"),
                ),
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.INTEREST_RATE_CHANGE,
                        target_id="USD",
                        tenor_bucket="5Y",
                    ),
                    shock_value=Decimal("0.02"),
                ),
            ),
        )
        with pytest.raises(PortfolioConsistencyError):
            evaluate_portfolio_stress_scenario(pf, market_snapshot=snap, scenario=ambig_rate)

    def test_cash_only_and_negative_baseline_theoretical_total_and_slippage(self) -> None:
        # Negative theoretical net baseline omits percentage_change_on_theoretical_baseline.
        aapl = _asset("AAPL", "AAPL", "USD")
        c_call = _contract("AAPL_C_90", "AAPL", "90", "USD", OptionType.CALL, mult="10")
        pf_neg = Portfolio(
            portfolio_id="pf_neg_base",
            name="Negative Theo Base",
            base_currency="USD",
            as_of=_T0,
            assets=(aapl,),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_short",
                    portfolio_id="pf_neg_base",
                    position=_opt_pos("op_short", c_call, PositionDirection.SHORT, "5", "12.00"),
                    lifecycle_status=PortfolioPositionStatus.OPEN,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="USD", amount=Decimal("10.00"), as_of=_T0),
            ),
        )
        snap = PortfolioMarketSnapshot(
            valuation_timestamp=_T0,
            asset_inputs=(PortfolioAssetMarketInput(asset_id="AAPL", spot_price=Decimal("105")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="AAPL_C_90",
                    time_to_expiration=Decimal("0.5"),
                    risk_free_rate=Decimal("0.04"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        scen = PortfolioStressScenario(
            scenario_id="neg_base_taylor_skipped",
            name="Hetero Skip Taylor",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("0.10")),
            ),
            assumptions=StressScenarioAssumptions(
                include_cash_in_fx_risk=False,
                allow_approximate_reference=True,
                liquidity_slippage_penalty_base=Decimal("25.00"),
            ),
        )
        ev = evaluate_portfolio_stress_scenario(pf_neg, market_snapshot=snap, scenario=scen)
        assert ev.summary.baseline_theoretical_total_base < Decimal("0")
        assert ev.summary.percentage_change_on_theoretical_baseline is None
        assert ev.summary.approximate_taylor_pnl_base is None
        assert any("baseline is <= 0" in lim for lim in ev.summary.limitations)

    def test_reverse_stress_failed_to_converge_and_min_scale_with_crossings(self) -> None:
        portfolio, snapshot = _make_single_asset_strategy_fixture()
        direction = (StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.30")),)

        # Force FAILED_TO_CONVERGE with max_iterations=1 and tiny tolerances
        res_fail = find_reverse_stress_scenario(
            portfolio,
            market_snapshot=snapshot,
            scenario_id="rev_fail",
            target_loss_base=Decimal("150.00"),
            direction_shocks=direction,
            max_iterations=1,
            scan_points=3,
            loss_tolerance=Decimal("1e-9"),
            scale_tolerance=Decimal("1e-9"),
        )
        assert res_fail.status == ReverseStressStatus.FAILED_TO_CONVERGE
        assert res_fail.is_globally_unique is True
        assert res_fail.winning_evaluation is not None

        # Non-positive tolerances or non-monotonic min_scale boundary already hitting target
        with pytest.raises(RiskValidationError):
            find_reverse_stress_scenario(
                portfolio,
                market_snapshot=snapshot,
                scenario_id="bad_tol",
                target_loss_base=Decimal("100.00"),
                direction_shocks=direction,
                loss_tolerance=Decimal("0"),
            )

        # Test min_scale > 0 where min_scale already achieves target_loss.
        ev_full = evaluate_portfolio_stress_scenario(
            portfolio,
            market_snapshot=snapshot,
            scenario=PortfolioStressScenario(
                scenario_id="probe",
                name="Probe",
                category=StressScenarioCategory.HYPOTHETICAL,
                factor_shocks=direction,
            ),
        )
        loss_at_1 = -ev_full.summary.total_stressed_pnl_base
        res_min = find_reverse_stress_scenario(
            portfolio,
            market_snapshot=snapshot,
            scenario_id="rev_min_hit",
            target_loss_base=loss_at_1 * Decimal("0.5"),
            direction_shocks=direction,
            min_scale=Decimal("0.8"),
            max_scale=Decimal("1.0"),
        )
        assert res_min.status == ReverseStressStatus.CONVERGED
        assert res_min.solved_scale == Decimal("0.8")
        assert res_min.iterations_used == 0

    def test_batch_with_scenario_set_and_historical_slice_validation(self) -> None:
        portfolio, snapshot = _make_single_asset_strategy_fixture()
        s1 = PortfolioStressScenario(
            scenario_id="b1",
            name="B1",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=_spot_factor("AAPL"), shock_value=Decimal("-0.10")),
            ),
        )
        sset = StressScenarioSet(set_id="batch_set", scenarios=(s1,))
        comp = evaluate_portfolio_stress_batch(portfolio, market_snapshot=snapshot, scenarios=sset)
        assert comp.entries[0].scenario_id == "b1"

        # Historical returns slicing validation
        obs = [
            RiskFactorObservationSeries(
                factor_key=_spot_factor("AAPL"),
                observations=(
                    RiskFactorObservation(
                        observed_at=_T0 - timedelta(days=2), value=Decimal("100")
                    ),
                    RiskFactorObservation(observed_at=_T0 - timedelta(days=1), value=Decimal("95")),
                ),
                source="unit",
            ),
        ]
        aligned = align_risk_factor_observations(
            obs, policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION
        )
        with pytest.raises(PortfolioConsistencyError):
            build_historical_crisis_scenario_from_returns(
                aligned,
                scenario_id="h_bad",
                name="Bad Slice",
                crisis_name="Bad",
                source="unit",
                start_period_index=1,
                end_period_index=0,
            )
