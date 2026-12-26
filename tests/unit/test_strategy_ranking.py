"""Unit, mathematical oracle, adversarial, and provenance tests for Stage 12.6 Ranking."""

from __future__ import annotations

import decimal
import itertools
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from backtesting.accounting.margin import (
    compute_margin_requirement,
)
from backtesting.accounting.models import MarginScheduleConfig, PositionSnapshot
from backtesting.execution.enums import (
    ExecutionQuoteBasis,
    FeeChargeBasis,
    LiquiditySourceKind,
    OrderSide,
)
from backtesting.execution.fees import TransactionCostBreakdown
from backtesting.execution.models import FillPricingBreakdown, LiquidityEvaluation
from backtesting.validation.enums import (
    FoldPartitionRole,
    SelectionTieBreakPolicy,
    ValidationWarningCode,
)
from backtesting.validation.models import (
    ParameterSelectionHistory,
    SelectionCriterionConfig,
    SelectionTrialRecord,
)
from core.enums import (
    AssetCategory,
    DataQualityStatus,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    PositionDirection,
    ProbabilityMeasure,
    RiskMethodology,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.risk import LegMarketContext, RiskHorizon
from core.models.scenario import ScenarioGridSpec
from core.models.strategy import Strategy, StrategyLeg
from core.risk import calculate_strategy_greeks
from core.scenario import evaluate_strategy_scenario_grid
from core.strategy_payoff import analyze_strategy_payoff
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    CalibrationAvailabilityStatus,
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    MarketContextStatus,
    ObjectiveOptimizationDirection,
    OperatingMode,
    PhysicalDistributionSource,
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    RecommendationStatus,
    RejectionReasonCode,
    StrategyFamily,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyDataProvenanceError,
    StrategyRankingError,
    StrategyResourceLimitError,
)
from strategy.models import (
    _FAMILY_STRUCTURAL_TRUTH,
    CalibrationEvidenceSpec,
    CapitalAndRiskSummary,
    CostAndFrictionSummary,
    IncrementalExposureDelta,
    MarketContextSnapshot,
    ObjectiveValueRecord,
    ParetoObjectiveVector,
    PortfolioCapitalMarginImpact,
    PortfolioExposureSummary,
    PortfolioImpactAssessment,
    PortfolioTailRiskMethodImpact,
    ProbabilityMeasureMetadata,
    ProvenanceAttestation,
    RankingWeightSpec,
    RecommendationEligibilityResult,
    RiskNeutralBenchmarkProxy,
    StrategyCandidateSpec,
    StrategyEvaluationMetrics,
    StrategyLegSpec,
    StrategyRankingAndSelectionResult,
    StrategyRankingConfig,
    compute_strategy_sha256,
)
from strategy.ranking import (
    assign_pareto_frontiers,
    compute_pareto_dominance,
    rank_and_select_strategies,
)

_SHA = "a" * 64
_T_OPEN = datetime(2026, 4, 15, 10, 0, tzinfo=UTC)
_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)
_ZERO = Decimal("0")
_ONE = Decimal("1")


def _asset(
    asset_id: str = "NIFTY",
    currency: str = "INR",
) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol=asset_id,
        display_name=f"{asset_id} Underlying",
        category=AssetCategory.INDEX,
        exchange="NSE" if currency == "INR" else "CME",
        currency=currency,
    )


def _contract(
    cid: str,
    asset_id: str = "NIFTY",
    strike: str = "24000",
    opt_type: OptionType = OptionType.CALL,
    currency: str = "INR",
) -> OptionContract:
    return OptionContract(
        contract_id=cid,
        underlying_asset_id=asset_id,
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("25"),
        currency=currency,
    )


def _context(
    *,
    mode: OperatingMode = OperatingMode.SYNTHETIC_RESEARCH,
    is_synthetic: bool = True,
    eligible: bool = True,
    live_eligible: bool = False,
    currency: str = "INR",
    asset_id: str = "NIFTY",
) -> MarketContextSnapshot:
    asset = _asset(asset_id=asset_id, currency=currency)
    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,) if is_synthetic else (EpistemicOriginTag.OBSERVED_L1,)
    )
    status = (
        MarketContextStatus.BLOCKED_STALE_DATA
        if not eligible
        else (
            MarketContextStatus.VALID_SYNTHETIC_RESEARCH
            if is_synthetic
            else MarketContextStatus.VALID_OBSERVED
        )
    )
    rejs = (RejectionReasonCode.STALE_MARKET_DATA,) if not eligible else ()
    ctx_chk = compute_strategy_sha256({"mode": mode.value, "synth": is_synthetic, "elig": eligible})
    return MarketContextSnapshot(
        context_id="ctx_rank_test",
        as_of_utc=_T0,
        observed_at_utc=_T0,
        available_at_utc=_T0,
        operating_mode=mode,
        underlying_asset=asset,
        spot_price=Decimal("24000"),
        risk_free_rate=Decimal("0.06"),
        session_status=TradingSessionStatus.REGULAR,
        underlying_quality_status=DataQualityStatus.VALID,
        option_chain_digest_sha256=_SHA,
        context_status=status,
        eligibility=RecommendationEligibilityResult(
            is_eligible_for_recommendation_generation=eligible,
            is_eligible_for_live_mode=live_eligible,
            rejection_reasons=rejs,
        ),
        provenance=ProvenanceAttestation(
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            data_origins=origins,
            is_synthetic=is_synthetic,
            empirical_validation_status=(
                EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
                if is_synthetic
                else EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING
            ),
            staleness_seconds=_ZERO,
        ),
        context_checksum_sha256=ctx_chk,
    )


def _margin_schedule(currency: str = "INR") -> MarginScheduleConfig:
    return MarginScheduleConfig(
        schedule_id=f"sched_{currency.lower()}",
        exchange="NSE" if currency == "INR" else "CME",
        segment="NSE_FO" if currency == "INR" else "CME_FO",
        currency=currency,
        effective_from_date=date(2026, 1, 1),
        authoritative_or_research_label="test_margin",
        short_option_initial_spot_notional_pct=Decimal("0.15"),
        short_option_maintenance_pct=Decimal("0.12"),
        short_otm_floor_pct=Decimal("0.05"),
        defined_risk_spread_cap_enabled=True,
    )


def _make_pair(
    *,
    context: MarketContextSnapshot,
    candidate_id: str,
    roc: Decimal = Decimal("0.15"),
    es_95: Decimal = Decimal("10000"),
    uncertainty_band: Decimal = Decimal("5000"),
    round_trip_cost: Decimal = Decimal("500"),
    capital_required: Decimal | None = None,
    pop_p: Decimal = Decimal("0.60"),
    net_ev_15x: Decimal = Decimal("10000"),
    family: StrategyFamily = StrategyFamily.BULL_CALL_SPREAD,
    liquidity_status: LiquidityAssessmentStatus = LiquidityAssessmentStatus.PASS_L1_DEPTH,
    margin_status: MarginAssessmentStatus = MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET,
    eval_status: EvaluationStatus = EvaluationStatus.EVALUATED,
    phys_status: EvaluationMetricStatus = EvaluationMetricStatus.AVAILABLE,
    phys_source: PhysicalDistributionSource = PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T,
    horizon_days: int = 27,
    is_synthetic: bool = True,
    currency: str = "INR",
    asset_id: str = "NIFTY",
) -> tuple[StrategyCandidateSpec, StrategyEvaluationMetrics]:
    c1 = _contract(f"{candidate_id}_c1", asset_id=asset_id, strike="24000", currency=currency)
    c2 = _contract(f"{candidate_id}_c2", asset_id=asset_id, strike="24300", currency=currency)
    c_put = _contract(
        f"{candidate_id}_p1",
        asset_id=asset_id,
        strike="24000",
        opt_type=OptionType.PUT,
        currency=currency,
    )
    raw_legs: tuple[tuple[str, OptionContract, PositionDirection, Decimal, Decimal, Decimal], ...]
    if family == StrategyFamily.BULL_CALL_SPREAD:
        raw_legs = (
            ("long", c1, PositionDirection.LONG, Decimal("1"), Decimal("400"), Decimal("20")),
            ("short", c2, PositionDirection.SHORT, Decimal("1"), Decimal("220"), Decimal("20")),
        )
        sp_groups: tuple[tuple[tuple[str, ...], Decimal], ...] = (
            ((c1.contract_id, c2.contract_id), _ZERO),
        )
    elif family == StrategyFamily.SHORT_STRANGLE:
        raw_legs = (
            (
                "short_put",
                c_put,
                PositionDirection.SHORT,
                Decimal("1"),
                Decimal("200"),
                Decimal("20"),
            ),
            (
                "short_call",
                c2,
                PositionDirection.SHORT,
                Decimal("1"),
                Decimal("220"),
                Decimal("20"),
            ),
        )
        sp_groups = ()
    else:
        raw_legs = (
            ("long", c1, PositionDirection.LONG, Decimal("1"), Decimal("400"), Decimal("20")),
        )
        sp_groups = ()

    origin = EpistemicOriginTag.SYNTHETIC_TEST if is_synthetic else EpistemicOriginTag.OBSERVED_L1
    q_orig = DataOrigin.SYNTHETIC if is_synthetic else DataOrigin.OBSERVED

    s_legs = tuple(
        StrategyLeg(contract=c, direction=d, quantity=q, entry_premium=p, transaction_cost=f)
        for _, c, d, q, p, f in raw_legs
    )
    leg_specs = tuple(
        StrategyLegSpec(
            role=r,
            instrument_id=c.contract_id,
            contract_id=c.contract_id,
            underlying_asset_id=c.underlying_asset_id,
            option_type=c.option_type,
            direction=d,
            strike_price=c.strike_price,
            expiration_date=c.expiration_date,
            quantity=q,
            multiplier=c.multiplier,
            lot_size=c.multiplier,
            exercise_style=c.exercise_style,
            settlement_type=SettlementType.CASH,
            currency=c.currency,
            contract=c,
            quote_source="TEST",
            epistemic_origin=origin,
            quote_origin=q_orig,
            quote_grade=HistoricalDataGrade.GOLD,
            data_quality=DataQualityStatus.VALID,
            quote_timestamp_utc=_T0,
            bid=p - Decimal("1"),
            ask=p + Decimal("1"),
            mid_price=p,
            last_price=p,
            executable_entry_price=p,
            entry_pricing=FillPricingBreakdown(
                quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1,
                anchor_price=p,
                latency_slippage_per_unit=_ZERO,
                depth_impact_per_unit=_ZERO,
                fallback_spread_per_unit=_ZERO,
                raw_execution_price=p,
                tick_size=Decimal("0.05"),
                rounded_fill_price=p,
                rounding_adjustment_per_unit=_ZERO,
                bid_at_exec=p - Decimal("1"),
                ask_at_exec=p + Decimal("1"),
                observed_l1_depth=Decimal("10"),
                liquidity_source=LiquiditySourceKind.OBSERVED_L1_SIZE,
                quote_timestamp_utc=_T0,
                quote_available_at_utc=_T0,
                quote_grade=HistoricalDataGrade.GOLD,
                quote_origin=q_orig,
            ),
            liquidity_evaluation=LiquidityEvaluation(
                source_kind=LiquiditySourceKind.OBSERVED_L1_SIZE,
                available_quantity=Decimal("10"),
                l1_depth_quantity=Decimal("10"),
                reason="test",
            ),
            entry_transaction_cost=TransactionCostBreakdown(
                schedule_id="fee_test",
                fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
                side=OrderSide.BUY if d == PositionDirection.LONG else OrderSide.SELL,
                currency=c.currency,
                premium_turnover=p * q * c.multiplier,
                brokerage=f,
                taxable_service_base=f,
                total_charges=f,
            ),
        )
        for r, c, d, q, p, f in raw_legs
    )
    strat = Strategy(
        strategy_id=f"strat_{candidate_id}",
        name=f"Cand {candidate_id}",
        legs=s_legs,
        created_at=_T0,
    )
    sched = _margin_schedule(currency)
    pos_snaps = [
        PositionSnapshot(
            canonical_instrument_id=ls.contract_id,
            underlying_id=ls.underlying_asset_id,
            currency=currency,
            option_type=ls.option_type,
            strike_price=ls.strike_price,
            expiration_date=ls.expiration_date,
            settlement_type=SettlementType.CASH,
            contract_multiplier=ls.multiplier,
            net_quantity=ls.quantity if ls.direction == PositionDirection.LONG else -ls.quantity,
            long_quantity=ls.quantity if ls.direction == PositionDirection.LONG else _ZERO,
            short_quantity=ls.quantity if ls.direction == PositionDirection.SHORT else _ZERO,
            open_lot_ids=(f"lot_{ls.contract_id}",),
            mark_price=ls.executable_entry_price,
            market_value=(ls.quantity if ls.direction == PositionDirection.LONG else -ls.quantity)
            * ls.executable_entry_price
            * ls.multiplier,
        )
        for ls in leg_specs
    ]
    m_snap = compute_margin_requirement(
        schedule=sched,
        positions=pos_snaps,
        underlying_spots={asset_id: Decimal("24000")},
        cash_balance=Decimal("2000000"),
        equity=Decimal("2000000"),
        as_of_utc=_T0,
        spread_groups=sp_groups,
    )
    cap_req = capital_required if capital_required is not None else Decimal("100000")
    sup_lvl, risk_prof, _, _, _ = _FAMILY_STRUCTURAL_TRUTH[family]
    cand = StrategyCandidateSpec(
        candidate_id=candidate_id,
        family=family,
        support_level=sup_lvl,
        risk_profile=risk_prof,
        strategy=strat,
        leg_specs=leg_specs,
        evaluation_horizon_days=horizon_days,
        liquidity_status=liquidity_status,
        margin_status=margin_status,
        net_initial_cash_flow=strat.net_initial_cash_flow,
        total_entry_transaction_cost=strat.total_transaction_cost,
        estimated_entry_slippage_cost=Decimal("50"),
        initial_margin_required=m_snap.initial_margin,
        capital_required=cap_req,
        spread_groups=sp_groups,
        margin_snapshot=m_snap,
        selection_method="TEST_ORACLE",
        data_origins=(origin,),
        is_synthetic=is_synthetic,
    )

    leg_ctxs = tuple(
        LegMarketContext(
            contract_id=ls.contract_id,
            time_to_expiration=Decimal("27") / Decimal("365"),
            risk_free_rate=Decimal("0.06"),
            volatility=Decimal("0.20"),
        )
        for ls in leg_specs
    )
    greeks = calculate_strategy_greeks(
        strategy=strat, spot_price=Decimal("24000"), leg_contexts=leg_ctxs
    )
    payoff_rep = analyze_strategy_payoff(strat)
    grid = evaluate_strategy_scenario_grid(
        strategy=strat,
        spot_price=Decimal("24000"),
        leg_contexts=leg_ctxs,
        grid_spec=ScenarioGridSpec(spot_shocks=(Decimal("-0.05"), Decimal("0"), Decimal("0.05"))),
    )
    exit_fee = max(_ZERO, round_trip_cost - strat.total_transaction_cost - Decimal("50"))
    exp_net = (
        (roc * cap_req)
        if phys_status in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY)
        else None
    )
    avail_phys = phys_status in (
        EvaluationMetricStatus.AVAILABLE,
        EvaluationMetricStatus.DEGRADED_PROXY,
    )
    is_degraded_src = phys_source == PhysicalDistributionSource.DEGRADED_UNAVAILABLE
    ev = StrategyEvaluationMetrics(
        candidate_id=candidate_id,
        family=family,
        support_level=sup_lvl,
        risk_profile=risk_prof,
        currency=currency,
        as_of_utc=_T0,
        market_context_id=context.context_id,
        market_context_checksum_sha256=context.context_checksum_sha256,
        evaluation_config_checksum_sha256=_SHA,
        metrics_checksum_sha256=compute_strategy_sha256({"cid": candidate_id, "roc": str(roc)}),
        evaluation_horizon_days=horizon_days,
        is_terminal_expiry_evaluation=True,
        evaluation_status=eval_status,
        physical_status=phys_status,
        physical_source=phys_source,
        physical_metadata=ProbabilityMeasureMetadata(
            measure=ProbabilityMeasure.PHYSICAL,
            distribution_source=phys_source,
            sample_count=0 if is_degraded_src else 500,
            student_t_df=(
                5 if phys_source == PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T else None
            ),
            horizon_days=horizon_days,
            horizon_scaled_proxy=False,
            provenance_origins=(origin,),
            note="Test evaluation.",
        ),
        physical_expected_net_pnl=exp_net if avail_phys else None,
        physical_return_on_capital=roc if avail_phys else None,
        physical_probability_of_profit=pop_p if avail_phys else None,
        physical_var_95=es_95 if avail_phys else None,
        physical_es_95=es_95 if avail_phys else None,
        physical_var_99=es_95 if avail_phys else None,
        physical_es_99=es_95 if avail_phys else None,
        forecast_uncertainty_pnl_band=uncertainty_band if avail_phys else None,
        theoretical_mid_ev=exp_net if avail_phys else None,
        net_ev_under_15x_friction=net_ev_15x if avail_phys else None,
        risk_neutral_itm_proxy=None,
        risk_neutral_metadata=RiskNeutralBenchmarkProxy(
            status=EvaluationMetricStatus.UNSUPPORTED,
            proxy_probability=None,
            note="Multi-leg.",
        ),
        costs=CostAndFrictionSummary(
            currency=currency,
            entry_gross_premium_cash_flow=strat.net_premium_cash_flow,
            net_initial_cash_flow=strat.net_initial_cash_flow,
            known_entry_transaction_cost=strat.total_transaction_cost,
            estimated_entry_slippage_cost=Decimal("50"),
            expected_exit_transaction_cost=exit_fee,
            estimated_exit_slippage_cost=_ZERO,
            expected_total_round_trip_cost=strat.total_transaction_cost + Decimal("50") + exit_fee,
            stress_15x_friction_cost=Decimal("1.5")
            * (strat.total_transaction_cost + Decimal("50") + exit_fee),
        ),
        capital_and_risk=CapitalAndRiskSummary(
            currency=currency,
            initial_margin_required=m_snap.initial_margin,
            capital_required=cap_req,
            max_profit_bound=payoff_rep.max_profit.status,
            max_profit_amount=payoff_rep.max_profit.net_pnl,
            max_loss_bound=payoff_rep.max_loss.status,
            max_loss_magnitude=(
                max(_ZERO, -payoff_rep.max_loss.net_pnl)
                if payoff_rep.max_loss.net_pnl is not None
                else None
            ),
            practical_gap_loss_magnitude=cap_req,
        ),
        theoretical_baseline_value=Decimal("4500"),
        inception_mtm_minus_entry_pnl=_ZERO,
        payoff_report=payoff_rep,
        greeks=greeks,
        scenario_grid=grid,
        data_origins=(origin,),
        is_synthetic=is_synthetic,
    )
    return cand, ev


def _portfolio_impact(
    *,
    context: MarketContextSnapshot,
    cand: StrategyCandidateSpec,
    portfolio_assessed: bool = True,
    incremental_es_base: Decimal | None = Decimal("2000"),
    fx_rate_to_base: Decimal = _ONE,
    base_currency: str = "INR",
    portfolio_equity_base: Decimal = Decimal("2000000"),
    compatibility_status: PortfolioCompatibilityStatus = (
        PortfolioCompatibilityStatus.NEUTRAL_WITHIN_LIMITS
    ),
    is_blocking: bool = False,
    rejection_reasons: tuple[RejectionReasonCode, ...] = (),
    has_preexisting_breaches: bool = False,
    is_synthetic: bool = True,
) -> PortfolioImpactAssessment:
    from strategy.enums import PortfolioBreachTransition
    from strategy.models import PortfolioLimitCheckRecord

    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,) if is_synthetic else (EpistemicOriginTag.OBSERVED_L1,)
    )
    if not portfolio_assessed:
        return PortfolioImpactAssessment(
            assessment_id=compute_strategy_sha256({"p": cand.candidate_id})[:16],
            candidate_id=cand.candidate_id,
            family=cand.family,
            portfolio_id=None,
            as_of_utc=_T0,
            portfolio_valuation_timestamp=None,
            market_context_id=context.context_id,
            market_context_checksum_sha256=context.context_checksum_sha256,
            overlay_config_checksum_sha256=_SHA,
            assessment_checksum_sha256=_SHA,
            portfolio_assessed=False,
            compatibility_status=PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO,
            overall_limit_status=PortfolioConstraintStatus.NOT_APPLICABLE,
            is_blocking=False,
            data_origins=origins,
            is_synthetic=is_synthetic,
        )

    base_exp = PortfolioExposureSummary(
        base_currency=base_currency,
        portfolio_equity_base=portfolio_equity_base,
        option_market_value_base=_ZERO,
        cash_balance_base=portfolio_equity_base,
        total_gross_notional_base=Decimal("600000"),
        dollar_delta_base=_ZERO,
        vega_base=_ZERO,
        theta_base=_ZERO,
        rho_base=_ZERO,
        active_asset_count=1,
        active_strategy_count=1,
        active_position_count=1,
        hhi_notional_concentration=_ONE,
        max_single_underlying_notional_share=_ONE,
        max_single_underlying_asset_id=cand.strategy.underlying_asset_id,
    )
    cap_impact = PortfolioCapitalMarginImpact(
        base_currency=base_currency,
        candidate_currency=cand.strategy.currency,
        fx_rate_to_base=fx_rate_to_base,
        margin_basis="PORTFOLIO_RECOMPUTED_SCHEDULE",
        baseline_cash_cand_ccy=Decimal("2000000"),
        pro_forma_cash_cand_ccy=Decimal("1995000"),
        candidate_cf0_local=cand.net_initial_cash_flow,
        baseline_locked_cash_cand_ccy=_ZERO,
        incremental_locked_cash_cand_ccy=Decimal("5000"),
        pro_forma_locked_cash_cand_ccy=Decimal("5000"),
        baseline_free_cash_cand_ccy=Decimal("2000000"),
        pro_forma_free_cash_cand_ccy=Decimal("1990000"),
        baseline_cash_base=portfolio_equity_base,
        pro_forma_cash_base=portfolio_equity_base - Decimal("5000") * fx_rate_to_base,
        baseline_locked_cash_base=_ZERO,
        incremental_locked_cash_base=Decimal("5000") * fx_rate_to_base,
        pro_forma_locked_cash_base=Decimal("5000") * fx_rate_to_base,
        baseline_free_cash_base=portfolio_equity_base,
        pro_forma_free_cash_base=portfolio_equity_base - Decimal("10000") * fx_rate_to_base,
        incremental_margin_cand_ccy=Decimal("5000"),
        portfolio_margin_offset_cand_ccy=_ZERO,
        pro_forma_equity_base=portfolio_equity_base,
        cash_sufficient=not is_blocking,
        sufficient_local_cash=not is_blocking,
        sufficient_base_cash=not is_blocking,
        margin_status=(
            PortfolioConstraintStatus.BREACH if is_blocking else PortfolioConstraintStatus.PASS
        ),
    )
    tail_map = {}
    prim_meth = None
    if incremental_es_base is not None:
        prim_meth = RiskMethodology.PARAMETRIC_DELTA_NORMAL
        base_es = max(Decimal("20000"), abs(incremental_es_base) + Decimal("20000"))
        base_var = base_es - Decimal("5000")
        pro_es = base_es + incremental_es_base
        pro_var = max(_ZERO, pro_es - Decimal("5000"))
        tail_map[prim_meth] = PortfolioTailRiskMethodImpact(
            methodology=prim_meth,
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            baseline_var_base=base_var,
            pro_forma_var_base=pro_var,
            incremental_var_base=pro_var - base_var,
            baseline_es_base=base_es,
            pro_forma_es_base=pro_es,
            incremental_es_base=incremental_es_base,
            is_risk_reducing_on_es=(incremental_es_base < _ZERO),
        )
    limit_rec: tuple[PortfolioLimitCheckRecord, ...] = ()
    if is_blocking:
        rej = (
            rejection_reasons[0]
            if rejection_reasons
            else RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH
        )
        limit_rec = (
            PortfolioLimitCheckRecord(
                limit_name="max_portfolio_es_base",
                category="TAIL_RISK",
                status=PortfolioConstraintStatus.BREACH,
                transition=PortfolioBreachTransition.NEW_BREACH,
                limit_value=Decimal("10000"),
                baseline_value=Decimal("5000"),
                pro_forma_value=Decimal("25000"),
                incremental_delta=Decimal("20000"),
                baseline_breached=False,
                pro_forma_breached=True,
                blocks_candidate=True,
                rejection_code=rej,
                detail="Test block.",
            ),
        )
    return PortfolioImpactAssessment(
        assessment_id=compute_strategy_sha256({"pa": cand.candidate_id})[:16],
        candidate_id=cand.candidate_id,
        family=cand.family,
        portfolio_id="pf_rank_test",
        as_of_utc=_T0,
        portfolio_valuation_timestamp=_T0,
        market_context_id=context.context_id,
        market_context_checksum_sha256=context.context_checksum_sha256,
        overlay_config_checksum_sha256=_SHA,
        assessment_checksum_sha256=_SHA,
        portfolio_assessed=True,
        compatibility_status=compatibility_status,
        overall_limit_status=(
            PortfolioConstraintStatus.BREACH if is_blocking else PortfolioConstraintStatus.PASS
        ),
        is_blocking=is_blocking,
        rejection_reasons=rejection_reasons,
        baseline_exposure=base_exp,
        pro_forma_exposure=base_exp,
        exposure_delta=IncrementalExposureDelta(
            delta_option_market_value_base=_ZERO,
            delta_cash_balance_base=_ZERO,
            delta_equity_base=_ZERO,
            delta_gross_notional_base=_ZERO,
            delta_dollar_delta_base=_ZERO,
            delta_vega_base=_ZERO,
            delta_theta_base=_ZERO,
            delta_rho_base=_ZERO,
            delta_hhi_notional=_ZERO,
            delta_max_single_underlying_share=_ZERO,
            candidate_inception_mtm_pnl_base=_ZERO,
            candidate_asset_before_notional_share=_ONE,
            candidate_asset_after_notional_share=_ONE,
        ),
        capital_margin_impact=cap_impact,
        primary_tail_risk_methodology=prim_meth,
        tail_risk_by_method=tail_map,
        limit_checks=limit_rec,
        has_preexisting_breaches=has_preexisting_breaches,
        data_origins=origins,
        is_synthetic=is_synthetic,
    )


def _valid_calibration_evidence(
    *,
    weights: RankingWeightSpec,
    partition: FoldPartitionRole = FoldPartitionRole.VALIDATION,
    verdict: ValidationVerdict = ValidationVerdict.PASS,
    empirical: EmpiricalValidationStatus = (
        EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
    ),
    is_synth: bool = False,
    total_tested: int = 10,
    as_of: datetime = _T0,
) -> CalibrationEvidenceSpec:
    trials = (
        SelectionTrialRecord(
            trial_index=0,
            fold_id="fold_0",
            candidate_id="wf_w_opt",
            eval_partition_role=partition,
            eval_window_key="fold_0_val",
            score=Decimal("1.45"),
            observation_count=120,
            accepted=True,
        ),
    )
    hist = ParameterSelectionHistory(
        selection_id="sel_wf_weights_1",
        total_candidates_tested=total_tested,
        validation_window_eval_counts={"fold_0_val": 10},
        trials=trials,
        winning_candidate_id="wf_w_opt",
        winning_score=Decimal("1.45"),
        criterion=SelectionCriterionConfig(
            metric_name="oos_net_sharpe",
            higher_is_better=True,
            tie_break_policy=SelectionTieBreakPolicy.FIRST_LEXICOGRAPHIC_ID,
            max_evaluations_per_validation_window=25,
        ),
        selection_sha256=_SHA,
    )
    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,) if is_synth else (EpistemicOriginTag.OBSERVED_L1,)
    )
    return CalibrationEvidenceSpec(
        evidence_id="cal_ev_1",
        as_of_utc=as_of,
        selection_history=hist,
        empirical_status=empirical,
        validation_verdict=verdict,
        eval_partition_role=partition,
        is_synthetic_data=is_synth,
        observed_data_origins=origins,
        calibrated_weights_reference={
            "w_net_roc": weights.w_net_roc,
            "w_tail_es": weights.w_tail_es,
            "w_model_uncertainty": weights.w_model_uncertainty,
            "w_liquidity_drag": weights.w_liquidity_drag,
            "w_portfolio_es": weights.w_portfolio_es,
        },
    )


class TestParetoMathematicalOracles:
    """Section 3.2 & 3.3: Exact Pareto dominance and frontier assignment oracle checks."""

    def test_dominance_mixed_equal_strict_transitivity_and_tolerance(self) -> None:
        a = [Decimal("0.40"), Decimal("-0.20"), Decimal("-0.10"), Decimal("-0.05"), Decimal("0")]
        b = [Decimal("0.30"), Decimal("-0.20"), Decimal("-0.10"), Decimal("-0.05"), Decimal("0")]
        c = [
            Decimal("0.20"),
            Decimal("-0.30"),
            Decimal("-0.15"),
            Decimal("-0.10"),
            Decimal("-0.05"),
        ]
        tradeoff = [
            Decimal("0.50"),
            Decimal("-0.50"),
            Decimal("-0.10"),
            Decimal("-0.05"),
            Decimal("0"),
        ]
        # Strict dominance A > B > C and transitivity A > C; irreflexivity & asymmetry
        assert compute_pareto_dominance(a, b) is True
        assert compute_pareto_dominance(b, a) is False
        assert compute_pareto_dominance(b, c) is True
        assert compute_pareto_dominance(a, c) is True
        assert compute_pareto_dominance(a, a) is False
        assert compute_pareto_dominance(a, list(a)) is False
        # Trade-off: neither A nor tradeoff dominates the other
        assert compute_pareto_dominance(a, tradeoff) is False
        assert compute_pareto_dominance(tradeoff, a) is False

        # ParetoObjectiveVector mixed directions: higher net_roc, lower tail_es/unc/liq/port_es
        def _obj_vec(roc: str, es: str) -> ParetoObjectiveVector:
            recs = (
                ObjectiveValueRecord(
                    objective_name="net_roc_norm",
                    direction=ObjectiveOptimizationDirection.MAXIMIZE,
                    status=EvaluationMetricStatus.AVAILABLE,
                    raw_value=Decimal(roc),
                    normalized_value=Decimal(roc),
                    pareto_coordinate=Decimal(roc),
                    weight=Decimal("0.20"),
                    unit="ratio",
                    comparable=True,
                    note="roc",
                ),
                ObjectiveValueRecord(
                    objective_name="tail_es_norm",
                    direction=ObjectiveOptimizationDirection.MINIMIZE,
                    status=EvaluationMetricStatus.AVAILABLE,
                    raw_value=Decimal(es),
                    normalized_value=Decimal(es),
                    pareto_coordinate=-Decimal(es),
                    weight=Decimal("0.20"),
                    unit="ratio",
                    comparable=True,
                    note="es",
                ),
                ObjectiveValueRecord(
                    objective_name="model_uncertainty_norm",
                    direction=ObjectiveOptimizationDirection.MINIMIZE,
                    status=EvaluationMetricStatus.AVAILABLE,
                    raw_value=Decimal("0.1"),
                    normalized_value=Decimal("0.1"),
                    pareto_coordinate=Decimal("-0.1"),
                    weight=Decimal("0.20"),
                    unit="ratio",
                    comparable=True,
                    note="unc",
                ),
                ObjectiveValueRecord(
                    objective_name="liquidity_drag_norm",
                    direction=ObjectiveOptimizationDirection.MINIMIZE,
                    status=EvaluationMetricStatus.AVAILABLE,
                    raw_value=Decimal("0.02"),
                    normalized_value=Decimal("0.02"),
                    pareto_coordinate=Decimal("-0.02"),
                    weight=Decimal("0.20"),
                    unit="ratio",
                    comparable=True,
                    note="liq",
                ),
                ObjectiveValueRecord(
                    objective_name="portfolio_es_norm",
                    direction=ObjectiveOptimizationDirection.MINIMIZE,
                    status=EvaluationMetricStatus.UNAVAILABLE,
                    raw_value=None,
                    normalized_value=None,
                    pareto_coordinate=None,
                    weight=Decimal("0.20"),
                    unit="ratio",
                    comparable=True,
                    note="unavail",
                ),
            )
            return ParetoObjectiveVector(
                net_roc_norm=Decimal(roc),
                tail_es_norm=Decimal(es),
                model_uncertainty_norm=Decimal("0.1"),
                liquidity_drag_norm=Decimal("0.02"),
                portfolio_es_norm=_ZERO,
                portfolio_es_evaluated=False,
                comparable_domain_key="oracle",
                objective_records=recs,
            )

        v_dom = _obj_vec("0.30", "0.20")
        v_sub = _obj_vec("0.30", "0.40")  # worse minimization objective (larger tail_es)
        assert compute_pareto_dominance(v_dom, v_sub) is True
        assert compute_pareto_dominance(v_sub, v_dom) is False

        # Numerical tolerance behavior (zero vs positive explicit tolerance)
        near_a = [Decimal("0.300001"), Decimal("-0.2"), Decimal("-0.1"), Decimal("-0.05"), _ZERO]
        near_b = [Decimal("0.300000"), Decimal("-0.2"), Decimal("-0.1"), Decimal("-0.05"), _ZERO]
        assert compute_pareto_dominance(near_a, near_b, tolerance=_ZERO) is True
        assert compute_pareto_dominance(near_a, near_b, tolerance=Decimal("0.0001")) is False

        with pytest.raises(StrategyRankingError):
            compute_pareto_dominance(a, b, tolerance=Decimal("-1"))

    def test_frontier_oracle_multi_front_equal_vectors_and_permutation_invariance(self) -> None:
        # Exact mathematical oracle across 3 frontiers and equal objective vectors:
        # Front 1 holds best ROC, two equal vectors, and lowest ES.
        # Front 2 holds two dominated trade-off points; Front 3 holds worst point.
        vecs = {
            "p_best_roc": [Decimal("0.8"), Decimal("-0.8"), Decimal("-0.1"), _ZERO, _ZERO],
            "p_eq1": [Decimal("0.5"), Decimal("-0.2"), Decimal("-0.1"), _ZERO, _ZERO],
            "p_eq2": [Decimal("0.5"), Decimal("-0.2"), Decimal("-0.1"), _ZERO, _ZERO],
            "p_best_es": [Decimal("0.2"), Decimal("-0.05"), Decimal("-0.1"), _ZERO, _ZERO],
            "p_f2_mid": [Decimal("0.45"), Decimal("-0.25"), Decimal("-0.1"), _ZERO, _ZERO],
            "p_f2_side": [Decimal("0.7"), Decimal("-0.85"), Decimal("-0.1"), _ZERO, _ZERO],
            "p_f3_dom": [Decimal("0.1"), Decimal("-0.9"), Decimal("-0.1"), _ZERO, _ZERO],
        }
        expected = (
            ("p_best_es", "p_best_roc", "p_eq1", "p_eq2"),
            ("p_f2_mid", "p_f2_side"),
            ("p_f3_dom",),
        )
        assert assign_pareto_frontiers(vecs) == expected
        assert assign_pareto_frontiers({}) == ()

        keys = list(vecs.keys())
        for perm in itertools.islice(itertools.permutations(keys), 25):
            permuted = {k: vecs[k] for k in perm}
            assert assign_pareto_frontiers(permuted) == expected


class TestStage126CalibrationRankingSelectionAndGates:
    """Calibration honesty, candidate-independent normalization, eligibility & selection tests."""

    def test_uncalibrated_equal_weight_provisional_and_iia_outlier_invariance(self) -> None:
        ctx = _context()
        # Construct c1 (higher ROC, higher ES), c2 (lower ES, moderate ROC), c3 (dominated),
        # plus an outlier clipped to upper bounds (ROC clipped to 2, ES clipped to 5).
        c1, e1 = _make_pair(
            context=ctx,
            candidate_id="c1_high_roc",
            roc=Decimal("0.40"),
            es_95=Decimal("30000"),  # 0.30
            uncertainty_band=Decimal("5000"),  # 0.05
            round_trip_cost=Decimal("1000"),  # 0.01
        )
        c2, e2 = _make_pair(
            context=ctx,
            candidate_id="c2_balanced",
            roc=Decimal("0.30"),
            es_95=Decimal("10000"),  # 0.10
            uncertainty_band=Decimal("5000"),  # 0.05
            round_trip_cost=Decimal("1000"),  # 0.01
        )
        c3, e3 = _make_pair(
            context=ctx,
            candidate_id="c3_dominated",
            roc=Decimal("0.15"),
            es_95=Decimal("20000"),  # 0.20 (strictly dominated by c2!)
            uncertainty_band=Decimal("6000"),
            round_trip_cost=Decimal("2000"),
        )
        base_res = rank_and_select_strategies(ctx, [c3, c1, c2], [e1, e2, e3])
        assert base_res.is_empirically_calibrated is False
        assert base_res.is_provisional is True
        assert (
            base_res.calibration_availability
            == CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
        )
        assert base_res.pareto_front_1_count == 2
        assert base_res.frontiers == (("c1_high_roc", "c2_balanced"), ("c3_dominated",))

        # Exact manual utility oracle:
        # U(c2) = 0.20*(0.30 - 0.10 - 0.05 - 0.01) = 0.20 * 0.14 = 0.028
        # U(c1) = 0.20*(0.40 - 0.30 - 0.05 - 0.01) = 0.20 * 0.04 = 0.008
        by_id = {x.candidate.candidate_id: x for x in base_res.ranked_entries}
        assert by_id["c2_balanced"].score.composite_utility == Decimal("0.028")
        assert by_id["c1_high_roc"].score.composite_utility == Decimal("0.008")
        assert by_id["c3_dominated"].score.is_pareto_efficient is False
        assert (
            by_id["c3_dominated"].recommendation_status == RecommendationStatus.ALTERNATIVE_ELIGIBLE
        )
        assert (
            by_id["c3_dominated"].exclusion_reason_code
            == RejectionReasonCode.DOMINATED_ON_RISK_RETURN
        )
        assert [x.candidate.candidate_id for x in base_res.selected] == [
            "c2_balanced",
            "c1_high_roc",
        ]

        # Independence of Irrelevant Alternatives (IIA): adding extreme outlier c_out cannot shift
        # normalized coordinates or flip relative utility ordering of c2 vs c1!
        c_out, e_out = _make_pair(
            context=ctx,
            candidate_id="c4_outlier",
            roc=Decimal("5.0"),  # clipped to 2.0
            es_95=Decimal("900000"),  # 9.0 -> clipped to 5.0
            uncertainty_band=Decimal("900000"),  # 9.0 -> clipped to 5.0
            round_trip_cost=Decimal("500000"),  # 5.0 -> clipped to 2.0
        )
        with_out = rank_and_select_strategies(ctx, [c_out, c3, c2, c1], [e_out, e3, e1, e2])
        by_id_out = {x.candidate.candidate_id: x for x in with_out.ranked_entries}
        assert by_id_out["c4_outlier"].score.objectives.net_roc_norm == Decimal("2")
        assert by_id_out["c4_outlier"].score.objectives.tail_es_norm == Decimal("5")
        assert by_id_out["c4_outlier"].score.objectives.liquidity_drag_norm == Decimal("2")
        assert (
            by_id_out["c2_balanced"].score.objectives.maximizing_tuple()
            == by_id["c2_balanced"].score.objectives.maximizing_tuple()
        )
        assert (
            by_id_out["c1_high_roc"].score.objectives.maximizing_tuple()
            == by_id["c1_high_roc"].score.objectives.maximizing_tuple()
        )

        # Permutation invariance across shuffles
        for perm in (
            ([c1, c2, c3], [e1, e2, e3]),
            ([c3, c2, c1], [e3, e2, e1]),
            ([c2, c3, c1], [e1, e3, e2]),
        ):
            r_perm = rank_and_select_strategies(ctx, perm[0], perm[1])
            assert r_perm.result_checksum_sha256 == base_res.result_checksum_sha256
            assert r_perm.ranking_id == base_res.ranking_id

    def test_calibration_availability_provisional_fallback_and_rejection_gates(self) -> None:
        ctx_hist = _context(mode=OperatingMode.HISTORICAL_BACKTEST, is_synthetic=False)
        ctx_live = _context(
            mode=OperatingMode.LIVE_ANALYTICAL, is_synthetic=False, live_eligible=True
        )
        c1, e1 = _make_pair(context=ctx_hist, candidate_id="c1", is_synthetic=False)
        c1_l, e1_l = _make_pair(context=ctx_live, candidate_id="c1_l", is_synthetic=False)

        wf_weights = RankingWeightSpec(
            weight_calibration_id="wf_w_1",
            calibration_status=WeightCalibrationStatus.WALK_FORWARD_CALIBRATED,
            w_net_roc=Decimal("0.35"),
            w_tail_es=Decimal("0.25"),
            w_model_uncertainty=Decimal("0.15"),
            w_liquidity_drag=Decimal("0.15"),
            w_portfolio_es=Decimal("0.10"),
        )

        # 1) Missing CalibrationEvidenceSpec: fallback in HISTORICAL_BACKTEST -> provisional 0.20
        res_fb = rank_and_select_strategies(
            ctx_hist,
            [c1],
            [e1],
            ranking_config=StrategyRankingConfig(
                weight_spec=wf_weights,
                calibration_evidence=None,
                allow_provisional_fallback_when_calibration_unavailable=True,
            ),
        )
        assert res_fb.is_empirically_calibrated is False
        assert res_fb.is_provisional is True
        assert (
            res_fb.effective_weight_spec.calibration_status
            == WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED
        )
        assert (
            res_fb.calibration_availability
            == CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
        )

        # Missing calibration artifact raises strictly in LIVE_ANALYTICAL or strict fallback=False
        with pytest.raises(StrategyDataProvenanceError, match=r"missing|unavailable"):
            rank_and_select_strategies(
                ctx_live,
                [c1_l],
                [e1_l],
                ranking_config=StrategyRankingConfig(weight_spec=wf_weights),
            )

        # 2) Invalid calibration evidence: synthetic rejection at model boundary + leakage/overflow
        with pytest.raises(StrategyDataProvenanceError, match="Synthetic CalibrationEvidenceSpec"):
            _valid_calibration_evidence(weights=wf_weights, is_synth=True)

        bad_synth = _valid_calibration_evidence(
            weights=wf_weights,
            is_synth=True,
            empirical=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
            verdict=ValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
        )
        bad_leak = _valid_calibration_evidence(weights=wf_weights, partition=FoldPartitionRole.TEST)
        bad_train_only = _valid_calibration_evidence(
            weights=wf_weights, partition=FoldPartitionRole.TRAIN
        )
        bad_verdict = _valid_calibration_evidence(
            weights=wf_weights, verdict=ValidationVerdict.SYNTHETIC_FIXTURE_ONLY
        )
        bad_future = _valid_calibration_evidence(
            weights=wf_weights, as_of=_T0 + timedelta(seconds=1)
        )
        bad_no_hist = bad_verdict.model_copy(
            update={"validation_verdict": ValidationVerdict.PASS, "selection_history": None}
        )
        assert bad_verdict.selection_history is not None
        bad_reuse = bad_verdict.model_copy(
            update={
                "validation_verdict": ValidationVerdict.PASS,
                "selection_history": bad_verdict.selection_history.model_copy(
                    update={"validation_window_eval_counts": {"fold_0_val": 99}}
                ),
            }
        )
        bad_reused_warn = bad_verdict.model_copy(
            update={
                "validation_verdict": ValidationVerdict.PASS,
                "selection_history": bad_verdict.selection_history.model_copy(
                    update={"warnings": (ValidationWarningCode.VALIDATION_WINDOW_REUSED,)}
                ),
            }
        )
        bad_cap_bypass = bad_verdict.model_copy(
            update={
                "validation_verdict": ValidationVerdict.PASS,
                "selection_history": bad_verdict.selection_history.model_copy(
                    update={
                        "total_candidates_tested": 1,
                        "trials": (
                            bad_verdict.selection_history.trials[0],
                            SelectionTrialRecord(
                                trial_index=1,
                                fold_id="fold_0",
                                candidate_id="extra_cand",
                                eval_partition_role=FoldPartitionRole.VALIDATION,
                                eval_window_key="fold_0_val",
                                score=Decimal("1.10"),
                                observation_count=120,
                                accepted=True,
                            ),
                        ),
                    }
                ),
            }
        )
        bad_w_mismatch = bad_verdict.model_copy(
            update={
                "validation_verdict": ValidationVerdict.PASS,
                "calibrated_weights_reference": {
                    "w_net_roc": Decimal("0.20"),
                    "w_tail_es": Decimal("0.20"),
                    "w_model_uncertainty": Decimal("0.20"),
                    "w_liquidity_drag": Decimal("0.20"),
                    "w_portfolio_es": Decimal("0.20"),
                },
            }
        )
        for bad_ev in (
            bad_synth,
            bad_leak,
            bad_train_only,
            bad_verdict,
            bad_future,
            bad_no_hist,
            bad_reuse,
            bad_reused_warn,
            bad_cap_bypass,
            bad_w_mismatch,
        ):
            with pytest.raises(StrategyDataProvenanceError, match="Invalid calibration"):
                rank_and_select_strategies(
                    ctx_hist,
                    [c1],
                    [e1],
                    ranking_config=StrategyRankingConfig(
                        weight_spec=wf_weights,
                        calibration_evidence=bad_ev,
                        fail_on_invalid_calibration_evidence=True,
                    ),
                )

        # Invalid evidence downgrades when fail_on_invalid_calibration_evidence=False in non-LIVE
        res_bad_deg = rank_and_select_strategies(
            ctx_hist,
            [c1],
            [e1],
            ranking_config=StrategyRankingConfig(
                weight_spec=wf_weights,
                calibration_evidence=bad_synth,
                fail_on_invalid_calibration_evidence=False,
                allow_provisional_fallback_when_calibration_unavailable=True,
            ),
        )
        assert (
            res_bad_deg.calibration_availability
            == CalibrationAvailabilityStatus.INVALID_OR_UNVERIFIED
        )
        assert res_bad_deg.is_empirically_calibrated is False
        assert res_bad_deg.is_provisional is True

        # 3) Genuine non-synthetic PASS VALIDATION calibration evidence -> EMPIRICALLY_CALIBRATED
        good_ev = _valid_calibration_evidence(weights=wf_weights)
        res_cal = rank_and_select_strategies(
            ctx_live,
            [c1_l],
            [e1_l],
            ranking_config=StrategyRankingConfig(
                weight_spec=wf_weights,
                calibration_evidence=good_ev,
            ),
        )
        assert res_cal.is_empirically_calibrated is True
        assert res_cal.is_provisional is False
        assert (
            res_cal.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
        )

        # 4) SINGLE_RATIO_SORT
        single_w = RankingWeightSpec(
            weight_calibration_id="roc_only",
            calibration_status=WeightCalibrationStatus.SINGLE_RATIO_SORT,
            w_net_roc=_ONE,
            w_tail_es=_ZERO,
            w_model_uncertainty=_ZERO,
            w_liquidity_drag=_ZERO,
            w_portfolio_es=_ZERO,
        )
        res_single = rank_and_select_strategies(
            ctx_hist, [c1], [e1], ranking_config=StrategyRankingConfig(weight_spec=single_w)
        )
        assert (
            res_single.calibration_availability
            == CalibrationAvailabilityStatus.UNAVAILABLE_SINGLE_RATIO_SORT
        )
        assert res_single.is_provisional is True
        assert res_single.selected[0].score.weight_sensitivity_rank_spread == 0

    def test_eligibility_portfolio_gates_tie_break_and_decimal_traps(self) -> None:
        ctx_live = _context(
            mode=OperatingMode.LIVE_ANALYTICAL, is_synthetic=False, live_eligible=True
        )
        # Candidate with huge ROC & POP=0.99 MUST NOT outrank eligible candidate when rejected by:
        # 1) portfolio blocking, 2) negative 1.5x EV, 3) synthetic in LIVE, 4) undefined risk,
        # 5) missing Stage 12.4 evaluation or missing portfolio assessment.
        c_ok_a, e_ok_a = _make_pair(
            context=ctx_live,
            candidate_id="ok_a",
            roc=Decimal("0.25"),
            es_95=Decimal("10000"),
            uncertainty_band=Decimal("5000"),
            round_trip_cost=Decimal("1000"),
            is_synthetic=False,
        )
        c_ok_b, e_ok_b = _make_pair(
            context=ctx_live,
            candidate_id="ok_b_tie",
            roc=Decimal("0.25"),
            es_95=Decimal("10000"),
            uncertainty_band=Decimal("5000"),
            round_trip_cost=Decimal("1000"),
            is_synthetic=False,
        )
        c_port_blk, e_port_blk = _make_pair(
            context=ctx_live,
            candidate_id="blk_port_high_roc",
            roc=Decimal("1.50"),
            pop_p=Decimal("0.99"),
            is_synthetic=False,
        )
        c_fric_blk, e_fric_blk = _make_pair(
            context=ctx_live,
            candidate_id="blk_friction",
            roc=Decimal("0.50"),
            net_ev_15x=Decimal("-10"),
            is_synthetic=False,
        )
        c_undef, e_undef = _make_pair(
            context=ctx_live,
            candidate_id="blk_undef_strangle",
            family=StrategyFamily.SHORT_STRANGLE,
            roc=Decimal("0.80"),
            is_synthetic=False,
        )
        c_synth, e_synth = _make_pair(
            context=ctx_live,
            candidate_id="blk_synth_live",
            roc=Decimal("0.80"),
            is_synthetic=True,
        )
        c_unavail, e_unavail = _make_pair(
            context=ctx_live,
            candidate_id="blk_unavail",
            phys_status=EvaluationMetricStatus.UNAVAILABLE,
            phys_source=PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
            is_synthetic=False,
        )

        # Portfolio ES scaling test for ok_a/ok_b_tie (INR base, 1x INR)
        p_ok_a = _portfolio_impact(
            context=ctx_live, cand=c_ok_a, incremental_es_base=Decimal("-5000"), is_synthetic=False
        )
        p_ok_b = _portfolio_impact(
            context=ctx_live, cand=c_ok_b, incremental_es_base=Decimal("-5000"), is_synthetic=False
        )
        p_blk = _portfolio_impact(
            context=ctx_live,
            cand=c_port_blk,
            compatibility_status=PortfolioCompatibilityStatus.BLOCKED_CONCENTRATION_LIMIT,
            is_blocking=True,
            rejection_reasons=(RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH,),
            is_synthetic=False,
        )
        p_fric = _portfolio_impact(context=ctx_live, cand=c_fric_blk, is_synthetic=False)
        p_undef = _portfolio_impact(context=ctx_live, cand=c_undef, is_synthetic=False)
        p_synth = _portfolio_impact(context=ctx_live, cand=c_synth, is_synthetic=False)
        p_unavail = _portfolio_impact(context=ctx_live, cand=c_unavail, is_synthetic=False)

        with decimal.localcontext() as trap_ctx:
            trap_ctx.prec = 15
            trap_ctx.traps[decimal.Inexact] = True
            trap_ctx.traps[decimal.Rounded] = True
            trap_ctx.traps[decimal.FloatOperation] = True
            res = rank_and_select_strategies(
                ctx_live,
                [c_port_blk, c_ok_b, c_undef, c_unavail, c_fric_blk, c_synth, c_ok_a],
                [e_ok_a, e_ok_b, e_port_blk, e_fric_blk, e_undef, e_synth, e_unavail],
                portfolio_assessments=[p_blk, p_ok_b, p_unavail, p_ok_a, p_undef, p_fric, p_synth],
                ranking_config=StrategyRankingConfig(
                    top_k=1,
                    require_non_synthetic_in_live=True,
                    allow_undefined_risk=False,
                ),
            )

        assert res.eligible_count == 2
        assert res.selected_count == 1
        assert res.rejected_count == 5
        # Deterministic tie-break: "ok_a" < "ok_b_tie"
        assert res.selected[0].candidate.candidate_id == "ok_a"
        assert res.selected[0].score.tie_break_applied is True
        assert res.selected[0].score.low_rank_separation is True
        # Second Front-1 candidate excluded only due to top_k=1 capacity
        assert res.alternatives[0].candidate.candidate_id == "ok_b_tie"
        assert (
            res.alternatives[0].exclusion_reason_code
            == RejectionReasonCode.SELECTION_CAPACITY_EXCEEDED
        )

        rej_map = {r.candidate_id: r for r in res.rejections}
        assert (
            rej_map["blk_port_high_roc"].reason_code
            == RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH
        )
        assert rej_map["blk_friction"].reason_code == RejectionReasonCode.FAILS_COST_FRICTION_STRESS
        assert (
            rej_map["blk_undef_strangle"].reason_code == RejectionReasonCode.UNDEFINED_RISK_BLOCKED
        )
        assert rej_map["blk_synth_live"].reason_code == RejectionReasonCode.SYNTHETIC_DATA_BLOCKED
        assert rej_map["blk_unavail"].reason_code == RejectionReasonCode.UNVALIDATED_ML_FORECAST

        # Standalone non-synthetic candidate with synthetic evaluation -> SYNTHETIC_DATA_BLOCKED
        c_nonsynth_cand, _ = _make_pair(
            context=ctx_live, candidate_id="blk_eval_synth_only", is_synthetic=False
        )
        res_ev_synth = rank_and_select_strategies(
            ctx_live,
            [c_ok_a, c_nonsynth_cand],
            [e_ok_a, e_synth.model_copy(update={"candidate_id": "blk_eval_synth_only"})],
            portfolio_assessments=[
                p_ok_a,
                p_ok_a.model_copy(update={"candidate_id": "blk_eval_synth_only"}),
            ],
        )
        assert {r.candidate_id: r for r in res_ev_synth.rejections}[
            "blk_eval_synth_only"
        ].reason_code == RejectionReasonCode.SYNTHETIC_DATA_BLOCKED

        # LIVE_ANALYTICAL forbids disabling require_non_synthetic_in_live
        with pytest.raises(StrategyDataProvenanceError, match="require_non_synthetic_in_live"):
            rank_and_select_strategies(
                ctx_live,
                [c_ok_a],
                [e_ok_a],
                ranking_config=StrategyRankingConfig(require_non_synthetic_in_live=False),
            )

        dec_map = {d.candidate_id: d for d in res.eligibility_decisions}
        assert (
            RejectionReasonCode.MISSING_REQUIRED_RISK_DATA
            in dec_map["blk_unavail"].eligibility_reasons
        )
        assert dec_map["blk_port_high_roc"].hard_eligible is True
        assert dec_map["blk_port_high_roc"].portfolio_compatible is False
        assert dec_map["blk_port_high_roc"].overall_eligible is False

        # JSON round-trip validation of full StrategyRankingAndSelectionResult
        roundtrip = StrategyRankingAndSelectionResult.model_validate(res.model_dump(mode="json"))
        assert roundtrip == res

    def test_empty_all_ineligible_incompatible_domains_and_duplicates(self) -> None:
        ctx = _context()
        # 1) Empty inputs
        res_empty = rank_and_select_strategies(ctx, [], [])
        assert res_empty.total_candidates_input == 0
        assert res_empty.eligible_count == 0
        assert res_empty.selected_count == 0
        assert res_empty.frontiers == ()

        # Candidate missing its Stage 12.4 evaluation gets MISSING_REQUIRED_RISK_DATA
        c_no_ev, _ = _make_pair(context=ctx, candidate_id="c_missing_eval")
        res_no_ev = rank_and_select_strategies(ctx, [c_no_ev], [])
        assert res_no_ev.eligible_count == 0
        assert res_no_ev.rejections[0].reason_code == RejectionReasonCode.MISSING_REQUIRED_RISK_DATA

        # 2) All-ineligible (pre-existing portfolio breach blocked by strict policy)
        c1, e1 = _make_pair(context=ctx, candidate_id="c_prebreach", roc=Decimal("0.30"))
        p_pre = _portfolio_impact(
            context=ctx,
            cand=c1,
            has_preexisting_breaches=True,
            is_blocking=False,
        )
        res_pre = rank_and_select_strategies(
            ctx,
            [c1],
            [e1],
            portfolio_assessments=[p_pre],
            ranking_config=StrategyRankingConfig(block_when_preexisting_portfolio_breach=True),
        )
        assert res_pre.eligible_count == 0
        assert res_pre.rejections[0].reason_code == RejectionReasonCode.PREEXISTING_PORTFOLIO_BREACH

        # 3) Incompatible horizons when require_uniform_evaluation_horizon=True
        c2, e2 = _make_pair(context=ctx, candidate_id="c_h55", horizon_days=55)
        with pytest.raises(StrategyRankingError, match="multiple evaluation horizons"):
            rank_and_select_strategies(ctx, [c1, c2], [e1, e2])

        # Incompatible portfolio ES state (one evaluated, one missing)
        p_es = _portfolio_impact(context=ctx, cand=c1, incremental_es_base=Decimal("1000"))
        p_no_es = _portfolio_impact(context=ctx, cand=c2, incremental_es_base=None)
        c2_same_h, e2_same_h = _make_pair(context=ctx, candidate_id="c_h27", horizon_days=27)
        p_no_es = _portfolio_impact(context=ctx, cand=c2_same_h, incremental_es_base=None)
        with pytest.raises(StrategyRankingError, match="Incompatible objective domains"):
            rank_and_select_strategies(
                ctx,
                [c1, c2_same_h],
                [e1, e2_same_h],
                portfolio_assessments=[p_es, p_no_es],
            )

        # 4) Duplicate candidate_id raises StrategyRankingError
        with pytest.raises(StrategyRankingError, match="Duplicate candidate_id"):
            rank_and_select_strategies(ctx, [c1, c1], [e1])

        # 5) Resource limit max_candidates enforced
        with pytest.raises(StrategyResourceLimitError, match="max_candidates"):
            rank_and_select_strategies(
                ctx,
                [c1, c2_same_h],
                [e1, e2_same_h],
                ranking_config=StrategyRankingConfig(max_candidates=1),
            )
        assert isinstance(p_es, PortfolioImpactAssessment)
        assert ValidationError is not None


class TestStage126Audit1RemediationsAndEdgeCases:
    """Audit 1A & 1B closures: FX scaling, equity floor, sensitivity, tie-break & forgeries."""

    def test_multicurrency_fx_scaling_equity_floor_and_non_positive_equity(self) -> None:
        ctx_usd = _context(currency="USD", asset_id="SPX")
        c_usd, e_usd = _make_pair(
            context=ctx_usd,
            candidate_id="usd_c",
            roc=Decimal("0.30"),
            capital_required=Decimal("1000"),
            currency="USD",
            asset_id="SPX",
        )
        # Case A: equity_base = 0 -> denom falls back to cap_base = 1000 * 85 = 85,000
        # incremental_es_base = -85,000 => raw portfolio_es_norm = -1.0
        p_zero_eq = _portfolio_impact(
            context=ctx_usd,
            cand=c_usd,
            incremental_es_base=Decimal("-85000"),
            fx_rate_to_base=Decimal("85"),
            base_currency="INR",
            portfolio_equity_base=_ZERO,
        )
        res_z = rank_and_select_strategies(
            ctx_usd, [c_usd], [e_usd], portfolio_assessments=[p_zero_eq]
        )
        assert res_z.selected[0].score.objectives.portfolio_es_norm == Decimal("-1")

        # Case B: equity_base = 20,000,000 -> eq_floor = 200,000 > cap_base (85,000) binds!
        # incremental_es_base = 100,000 => raw portfolio_es_norm = 100,000 / 200,000 = 0.5
        p_floor = _portfolio_impact(
            context=ctx_usd,
            cand=c_usd,
            incremental_es_base=Decimal("100000"),
            fx_rate_to_base=Decimal("85"),
            base_currency="INR",
            portfolio_equity_base=Decimal("20000000"),
        )
        res_f = rank_and_select_strategies(
            ctx_usd, [c_usd], [e_usd], portfolio_assessments=[p_floor]
        )
        assert res_f.selected[0].score.objectives.portfolio_es_norm == Decimal("0.5")

        # Case C: mismatched candidate/evaluation/portfolio currencies rejected cleanly
        ctx_inr = _context(currency="INR", asset_id="NIFTY")
        c_inr, _ = _make_pair(context=ctx_inr, candidate_id="inr_c")
        p_bad_ccy = _portfolio_impact(
            context=ctx_inr,
            cand=c_usd.model_copy(update={"candidate_id": "inr_c"}),
            fx_rate_to_base=Decimal("85"),
            base_currency="INR",
        )
        res_bad_ccy = rank_and_select_strategies(
            ctx_inr,
            [c_inr],
            [e_usd.model_copy(update={"candidate_id": "inr_c"})],
            portfolio_assessments=[p_bad_ccy],
        )
        assert res_bad_ccy.eligible_count == 0
        assert (
            res_bad_ccy.rejections[0].reason_code
            == RejectionReasonCode.INCONSISTENT_UNDERLYING_OR_EXPIRY
        )

    def test_sensitivity_flip_front2_selection_tie_tolerance_and_cycle_rejection(self) -> None:
        ctx = _context()
        # Construct 2 Front-1 candidates whose order flips under +/-20% weight perturbation
        # PLUS 1 Front-2 dominated candidate & negative ROC / negative portfolio_es clipping.
        c_roc, e_roc = _make_pair(
            context=ctx,
            candidate_id="b_roc_star",
            roc=Decimal("0.40"),
            es_95=Decimal("40000"),  # 0.40
            uncertainty_band=Decimal("0"),
            round_trip_cost=Decimal("500"),  # 0.005
        )
        c_safe, e_safe = _make_pair(
            context=ctx,
            candidate_id="a_safe_star",
            roc=Decimal("0.10"),
            es_95=Decimal("10000"),  # 0.10
            uncertainty_band=Decimal("0"),
            round_trip_cost=Decimal("500"),  # 0.005
        )
        # At equal weights 0.20 each: U(c_roc) = U(c_safe) = -0.001 (tie -> a_safe_star)
        # Under +20% weight on w_net_roc -> b_roc_star beats a_safe_star (spread == 1 > 0!).
        c_dom, e_dom = _make_pair(
            context=ctx,
            candidate_id="c_front2_dom",
            roc=Decimal("0.05"),
            es_95=Decimal("20000"),  # dominated by a_safe_star
            uncertainty_band=Decimal("5000"),
            round_trip_cost=Decimal("1000"),
        )
        res_sens = rank_and_select_strategies(
            ctx,
            [c_roc, c_safe, c_dom],
            [e_roc, e_safe, e_dom],
            ranking_config=StrategyRankingConfig(
                top_k=3,
                select_only_pareto_efficient=False,
            ),
        )
        assert res_sens.selected_count == 3
        assert res_sens.selected[2].candidate.candidate_id == "c_front2_dom"
        assert res_sens.selected[2].score.pareto_front_rank == 2
        by_id = {x.candidate.candidate_id: x for x in res_sens.ranked_entries}
        assert by_id["a_safe_star"].score.weight_sensitivity_rank_spread > 0
        assert by_id["b_roc_star"].score.weight_sensitivity_rank_spread > 0
        assert by_id["a_safe_star"].score.low_rank_separation is True

        # Checksum changes when utility / sensitivity changes even if selected IDs stay same
        c_roc_hi, e_roc_hi = _make_pair(
            context=ctx,
            candidate_id="b_roc_star",
            roc=Decimal("0.60"),
            es_95=Decimal("40000"),
            uncertainty_band=Decimal("0"),
            round_trip_cost=Decimal("500"),
        )
        res_diff_ev = rank_and_select_strategies(ctx, [c_roc_hi], [e_roc_hi])
        res_orig_single = rank_and_select_strategies(ctx, [c_roc], [e_roc])
        assert res_diff_ev.ranking_id != res_orig_single.ranking_id
        assert res_diff_ev.result_checksum_sha256 != res_orig_single.result_checksum_sha256

        # Multi-key tie tolerance clustering (near-equal U broken by higher net_roc_norm!)
        c_tie_hi_roc, e_tie_hi_roc = _make_pair(
            context=ctx,
            candidate_id="z_hi_roc",
            roc=Decimal("0.500000000000"),
            es_95=Decimal("40000.00000001"),
            uncertainty_band=Decimal("0"),
            round_trip_cost=Decimal("500"),
        )
        c_tie_lo_roc, e_tie_lo_roc = _make_pair(
            context=ctx,
            candidate_id="a_lo_roc",
            roc=Decimal("0.200000000000"),
            es_95=Decimal("10000"),
            uncertainty_band=Decimal("0"),
            round_trip_cost=Decimal("500"),
        )
        res_cluster = rank_and_select_strategies(
            ctx,
            [c_tie_lo_roc, c_tie_hi_roc],
            [e_tie_lo_roc, e_tie_hi_roc],
            ranking_config=StrategyRankingConfig(utility_tie_tolerance=Decimal("1e-9")),
        )
        assert res_cluster.selected[0].candidate.candidate_id == "z_hi_roc"
        assert res_cluster.selected[0].score.tie_break_applied is True

        # Non-acyclic tolerance 3-cycle and float/NaN errors raise StrategyRankingError
        cyc = {
            "x": [Decimal("0.002"), Decimal("0.001"), _ZERO, _ZERO, _ZERO],
            "y": [_ZERO, Decimal("0.002"), Decimal("0.001"), _ZERO, _ZERO],
            "z": [Decimal("0.001"), _ZERO, Decimal("0.002"), _ZERO, _ZERO],
        }
        with pytest.raises(StrategyRankingError, match="non-acyclic"):
            assign_pareto_frontiers(cyc, tolerance=Decimal("0.001"))
        with pytest.raises(StrategyRankingError):
            compute_pareto_dominance([Decimal("NaN"), _ZERO, _ZERO, _ZERO, _ZERO], [_ZERO] * 5)

        # Config gates: min_pop_p, max_evaluation_horizon_days, require_portfolio_assessment,
        # require_portfolio_es_when_assessed, proxy/undefined gates, and negative clipping.
        c_low_pop, e_low_pop = _make_pair(
            context=ctx, candidate_id="low_pop", roc=Decimal("0.30"), pop_p=Decimal("0.40")
        )
        res_pop = rank_and_select_strategies(
            ctx,
            [c_low_pop],
            [e_low_pop],
            ranking_config=StrategyRankingConfig(min_pop_p=Decimal("0.50")),
        )
        assert res_pop.rejections[0].reason_code == RejectionReasonCode.NEGATIVE_NET_EXPECTED_VALUE
        assert res_pop.rejections[0].observed_value == "0.40"
        assert res_pop.rejections[0].threshold_value == "0.50"

        c_proxy, e_proxy = _make_pair(
            context=ctx,
            candidate_id="proxy_c",
            roc=Decimal("-1.50"),  # negative ROC clipped to -1
            phys_status=EvaluationMetricStatus.DEGRADED_PROXY,
            phys_source=PhysicalDistributionSource.THEORETICAL_PROXY_GBM,
        )
        res_no_proxy = rank_and_select_strategies(
            ctx,
            [c_proxy],
            [e_proxy],
            ranking_config=StrategyRankingConfig(
                min_expected_roc=Decimal("-2"),
                require_positive_15x_friction_ev=False,
                allow_degraded_proxy_evaluation=False,
                max_evaluation_horizon_days=20,
            ),
        )
        assert res_no_proxy.eligible_count == 0
        assert (
            rank_and_select_strategies(
                ctx,
                [c_proxy],
                [e_proxy],
                ranking_config=StrategyRankingConfig(
                    min_expected_roc=Decimal("-2"),
                    require_positive_15x_friction_ev=False,
                    require_portfolio_assessment=True,
                ),
            ).eligible_count
            == 0
        )
        p_clip = _portfolio_impact(
            context=ctx,
            cand=c_proxy,
            incremental_es_base=Decimal("-500000"),  # -5.0 clipped to -2.0
        )
        res_clip = rank_and_select_strategies(
            ctx,
            [c_proxy],
            [e_proxy],
            portfolio_assessments=[p_clip],
            ranking_config=StrategyRankingConfig(
                min_expected_roc=Decimal("-2"),
                require_positive_15x_friction_ev=False,
            ),
        )
        assert res_clip.selected[0].score.objectives.net_roc_norm == Decimal("-1")
        assert res_clip.selected[0].score.objectives.portfolio_es_norm == Decimal("-2")

        p_no_es_req = _portfolio_impact(context=ctx, cand=c_proxy, incremental_es_base=None)
        assert (
            rank_and_select_strategies(
                ctx,
                [c_proxy],
                [e_proxy],
                portfolio_assessments=[p_no_es_req],
                ranking_config=StrategyRankingConfig(
                    min_expected_roc=Decimal("-2"),
                    require_positive_15x_friction_ev=False,
                    require_portfolio_es_when_assessed=True,
                ),
            ).eligible_count
            == 0
        )

        c_undef_ok, e_undef_ok = _make_pair(
            context=ctx,
            candidate_id="undef_ok",
            family=StrategyFamily.SHORT_STRANGLE,
            roc=Decimal("0.20"),
        )
        assert (
            rank_and_select_strategies(
                ctx,
                [c_undef_ok],
                [e_undef_ok],
                ranking_config=StrategyRankingConfig(allow_undefined_risk=True),
            ).selected_count
            == 1
        )

        # Model forgery guards on StrategyScoreBreakdown & StrategyRankingAndSelectionResult
        valid_sel = res_clip.selected[0]
        with pytest.raises(StrategyRankingError, match="EMPIRICALLY_CALIBRATED requires"):
            type(valid_sel.score).model_validate(
                {
                    **valid_sel.score.model_dump(mode="python"),
                    "calibration_availability": (
                        CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
                    ),
                    "is_empirically_calibrated": True,
                    "is_provisional": False,
                }
            )
        with pytest.raises(StrategyRankingError, match="requires direction"):
            ObjectiveValueRecord(
                objective_name="net_roc_norm",
                direction=ObjectiveOptimizationDirection.MINIMIZE,
                status=EvaluationMetricStatus.AVAILABLE,
                raw_value=_ONE,
                normalized_value=_ONE,
                pareto_coordinate=Decimal("-1"),
                weight=Decimal("0.20"),
                unit="ratio",
                comparable=True,
                note="bad dir",
            )
        with pytest.raises(StrategyDataProvenanceError, match="is_synthetic"):
            type(res_clip).model_validate(
                {
                    **res_clip.model_dump(mode="python"),
                    "is_synthetic": False,
                }
            )
        assert isinstance(ValidationWarningCode.VALIDATION_WINDOW_REUSED, ValidationWarningCode)
