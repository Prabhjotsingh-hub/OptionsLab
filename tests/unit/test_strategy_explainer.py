"""Unit, consistency, incomplete-upstream, and adversarial tests for Stage 12.7 Explainer."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from backtesting.accounting.margin import compute_margin_requirement
from backtesting.accounting.models import MarginScheduleConfig, PositionSnapshot
from backtesting.execution.enums import (
    ExecutionQuoteBasis,
    FeeChargeBasis,
    LiquiditySourceKind,
    OrderSide,
)
from backtesting.execution.fees import TransactionCostBreakdown
from backtesting.execution.models import FillPricingBreakdown, LiquidityEvaluation
from backtesting.validation.enums import FoldPartitionRole, SelectionTieBreakPolicy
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
    DecisionRootCauseCategory,
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    ExplanationCompletenessStatus,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    MarketContextStatus,
    OperatingMode,
    PhysicalDistributionSource,
    PortfolioBreachTransition,
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    RejectionReasonCode,
    StrategyFamily,
    TriggerComparisonOperator,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyDataProvenanceError,
    StrategyRankingError,
    StrategyValidationError,
)
from strategy.explainer import (
    explain_candidate_decision,
    explain_ranking_and_selection,
    explain_strategy_entry,
    explain_strategy_rejection,
)
from strategy.models import (
    _FAMILY_STRUCTURAL_TRUTH,
    CalibrationEvidenceSpec,
    CapitalAndRiskSummary,
    CostAndFrictionSummary,
    EligibilityExplanationSection,
    IncrementalExposureDelta,
    MarketContextSnapshot,
    PortfolioCapitalMarginImpact,
    PortfolioExposureSummary,
    PortfolioImpactAssessment,
    PortfolioLimitCheckRecord,
    PortfolioTailRiskMethodImpact,
    ProbabilityMeasureMetadata,
    ProvenanceAttestation,
    RankingWeightSpec,
    RecommendationEligibilityResult,
    RiskNeutralBenchmarkProxy,
    StrategyCandidateExplanation,
    StrategyCandidateSpec,
    StrategyEvaluationMetrics,
    StrategyExplanationConfig,
    StrategyExplanationReport,
    StrategyLegSpec,
    StrategyRankingConfig,
    StrategyRejectionRecord,
    compute_strategy_sha256,
)
from strategy.ranking import rank_and_select_strategies

_SHA = "a" * 64
_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)
_ZERO = Decimal("0")
_ONE = Decimal("1")


def _context(
    *,
    mode: OperatingMode = OperatingMode.SYNTHETIC_RESEARCH,
    is_synthetic: bool = True,
    eligible: bool = True,
    live_eligible: bool = False,
) -> MarketContextSnapshot:
    asset = UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )
    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,) if is_synthetic else (EpistemicOriginTag.OBSERVED_L1,)
    )
    ctx_chk = compute_strategy_sha256({"mode": mode.value, "synth": is_synthetic})
    return MarketContextSnapshot(
        context_id="ctx_expl_test",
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
        context_status=(
            MarketContextStatus.VALID_SYNTHETIC_RESEARCH
            if is_synthetic
            else MarketContextStatus.VALID_OBSERVED
        ),
        eligibility=RecommendationEligibilityResult(
            is_eligible_for_recommendation_generation=eligible,
            is_eligible_for_live_mode=live_eligible,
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


def _contract(
    cid: str, strike: str = "24000", opt_type: OptionType = OptionType.CALL
) -> OptionContract:
    return OptionContract(
        contract_id=cid,
        underlying_asset_id="NIFTY",
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("25"),
        currency="INR",
    )


def _make_pair(
    *,
    context: MarketContextSnapshot,
    candidate_id: str,
    roc: Decimal = Decimal("0.20"),
    es_95: Decimal = Decimal("10000"),
    uncertainty_band: Decimal = Decimal("3000"),
    round_trip_cost: Decimal = Decimal("400"),
    phys_status: EvaluationMetricStatus = EvaluationMetricStatus.AVAILABLE,
    phys_source: PhysicalDistributionSource = PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T,
    is_synthetic: bool = True,
) -> tuple[StrategyCandidateSpec, StrategyEvaluationMetrics]:
    c1 = _contract(f"{candidate_id}_c1", "24000")
    c2 = _contract(f"{candidate_id}_c2", "24300")
    origin = EpistemicOriginTag.SYNTHETIC_TEST if is_synthetic else EpistemicOriginTag.OBSERVED_L1
    q_orig = DataOrigin.SYNTHETIC if is_synthetic else DataOrigin.OBSERVED
    raw_legs = (
        ("long", c1, PositionDirection.LONG, Decimal("1"), Decimal("400"), Decimal("20")),
        ("short", c2, PositionDirection.SHORT, Decimal("1"), Decimal("220"), Decimal("20")),
    )
    sp_groups = (((c1.contract_id, c2.contract_id), _ZERO),)
    s_legs = tuple(
        StrategyLeg(contract=c, direction=d, quantity=q, entry_premium=p, transaction_cost=f)
        for _, c, d, q, p, f in raw_legs
    )
    leg_specs = tuple(
        StrategyLegSpec(
            role=r,
            instrument_id=c.contract_id,
            contract_id=c.contract_id,
            underlying_asset_id="NIFTY",
            option_type=c.option_type,
            direction=d,
            strike_price=c.strike_price,
            expiration_date=_EXP1,
            quantity=q,
            multiplier=c.multiplier,
            lot_size=c.multiplier,
            exercise_style=ExerciseStyle.EUROPEAN,
            settlement_type=SettlementType.CASH,
            currency="INR",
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
                currency="INR",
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
    sched = MarginScheduleConfig(
        schedule_id="sched_inr",
        exchange="NSE",
        segment="NSE_FO",
        currency="INR",
        effective_from_date=date(2026, 1, 1),
        authoritative_or_research_label="test_margin",
        short_option_initial_spot_notional_pct=Decimal("0.15"),
        short_option_maintenance_pct=Decimal("0.12"),
        short_otm_floor_pct=Decimal("0.05"),
        defined_risk_spread_cap_enabled=True,
    )
    pos_snaps = [
        PositionSnapshot(
            canonical_instrument_id=ls.contract_id,
            underlying_id="NIFTY",
            currency="INR",
            option_type=ls.option_type,
            strike_price=ls.strike_price,
            expiration_date=_EXP1,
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
        underlying_spots={"NIFTY": Decimal("24000")},
        cash_balance=Decimal("2000000"),
        equity=Decimal("2000000"),
        as_of_utc=_T0,
        spread_groups=sp_groups,
    )
    cap_req = Decimal("100000")
    sup_lvl, risk_prof, _, _, _ = _FAMILY_STRUCTURAL_TRUTH[StrategyFamily.BULL_CALL_SPREAD]
    cand = StrategyCandidateSpec(
        candidate_id=candidate_id,
        family=StrategyFamily.BULL_CALL_SPREAD,
        support_level=sup_lvl,
        risk_profile=risk_prof,
        strategy=strat,
        leg_specs=leg_specs,
        evaluation_horizon_days=27,
        liquidity_status=LiquidityAssessmentStatus.PASS_L1_DEPTH,
        margin_status=MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET,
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
    avail = phys_status in (EvaluationMetricStatus.AVAILABLE, EvaluationMetricStatus.DEGRADED_PROXY)
    exit_fee = max(_ZERO, round_trip_cost - strat.total_transaction_cost - Decimal("50"))
    ev = StrategyEvaluationMetrics(
        candidate_id=candidate_id,
        family=StrategyFamily.BULL_CALL_SPREAD,
        support_level=sup_lvl,
        risk_profile=risk_prof,
        currency="INR",
        as_of_utc=_T0,
        market_context_id=context.context_id,
        market_context_checksum_sha256=context.context_checksum_sha256,
        evaluation_config_checksum_sha256=_SHA,
        metrics_checksum_sha256=compute_strategy_sha256({"cid": candidate_id, "roc": str(roc)}),
        evaluation_horizon_days=27,
        is_terminal_expiry_evaluation=True,
        evaluation_status=(EvaluationStatus.EVALUATED if avail else EvaluationStatus.REJECTED),
        physical_status=phys_status,
        physical_source=phys_source,
        physical_metadata=ProbabilityMeasureMetadata(
            measure=ProbabilityMeasure.PHYSICAL,
            distribution_source=phys_source,
            sample_count=500 if avail else 0,
            student_t_df=(
                5 if phys_source == PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T else None
            ),
            horizon_days=27,
            horizon_scaled_proxy=False,
            provenance_origins=(origin,),
            note="Test eval.",
        ),
        physical_expected_net_pnl=(roc * cap_req) if avail else None,
        physical_return_on_capital=roc if avail else None,
        physical_probability_of_profit=Decimal("0.58") if avail else None,
        physical_var_95=es_95 if avail else None,
        physical_es_95=es_95 if avail else None,
        physical_var_99=es_95 if avail else None,
        physical_es_99=es_95 if avail else None,
        forecast_uncertainty_pnl_band=uncertainty_band if avail else None,
        theoretical_mid_ev=(roc * cap_req) if avail else None,
        net_ev_under_15x_friction=(roc * cap_req) if avail else None,
        risk_neutral_itm_proxy=Decimal("0.44"),
        risk_neutral_metadata=RiskNeutralBenchmarkProxy(
            status=EvaluationMetricStatus.AVAILABLE,
            proxy_probability=Decimal("0.44"),
            note="Q N(d2) short-strike benchmark proxy (NOT POP_P).",
        ),
        costs=CostAndFrictionSummary(
            currency="INR",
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
            currency="INR",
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
    incremental_es_base: Decimal = Decimal("-3000"),
    reduces_existing_breach: bool = True,
    is_blocking: bool = False,
    is_synthetic: bool = True,
) -> PortfolioImpactAssessment:
    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,) if is_synthetic else (EpistemicOriginTag.OBSERVED_L1,)
    )
    eq = Decimal("2000000")
    base_exp = PortfolioExposureSummary(
        base_currency="INR",
        portfolio_equity_base=eq,
        option_market_value_base=_ZERO,
        cash_balance_base=eq,
        total_gross_notional_base=Decimal("600000"),
        dollar_delta_base=Decimal("15000"),
        vega_base=Decimal("2000"),
        theta_base=Decimal("-500"),
        rho_base=_ZERO,
        active_asset_count=1,
        active_strategy_count=1,
        active_position_count=1,
        hhi_notional_concentration=_ONE,
        max_single_underlying_notional_share=_ONE,
        max_single_underlying_asset_id="NIFTY",
    )
    pro_exp = PortfolioExposureSummary(
        base_currency="INR",
        portfolio_equity_base=eq,
        option_market_value_base=_ZERO,
        cash_balance_base=eq,
        total_gross_notional_base=Decimal("620000"),
        dollar_delta_base=Decimal("12000"),
        vega_base=Decimal("1800"),
        theta_base=Decimal("-450"),
        rho_base=_ZERO,
        active_asset_count=1,
        active_strategy_count=2,
        active_position_count=3,
        hhi_notional_concentration=_ONE,
        max_single_underlying_notional_share=_ONE,
        max_single_underlying_asset_id="NIFTY",
    )
    cap_impact = PortfolioCapitalMarginImpact(
        base_currency="INR",
        candidate_currency="INR",
        fx_rate_to_base=_ONE,
        margin_basis="PORTFOLIO_RECOMPUTED_SCHEDULE",
        baseline_cash_cand_ccy=eq,
        pro_forma_cash_cand_ccy=eq - Decimal("5000"),
        candidate_cf0_local=cand.net_initial_cash_flow,
        baseline_locked_cash_cand_ccy=_ZERO,
        incremental_locked_cash_cand_ccy=Decimal("5000"),
        pro_forma_locked_cash_cand_ccy=Decimal("5000"),
        baseline_free_cash_cand_ccy=eq,
        pro_forma_free_cash_cand_ccy=eq - Decimal("10000"),
        baseline_cash_base=eq,
        pro_forma_cash_base=eq - Decimal("5000"),
        baseline_locked_cash_base=_ZERO,
        incremental_locked_cash_base=Decimal("5000"),
        pro_forma_locked_cash_base=Decimal("5000"),
        baseline_free_cash_base=eq,
        pro_forma_free_cash_base=eq - Decimal("10000"),
        incremental_margin_cand_ccy=Decimal("5000"),
        portfolio_margin_offset_cand_ccy=_ZERO,
        pro_forma_equity_base=eq,
        cash_sufficient=not is_blocking,
        sufficient_local_cash=not is_blocking,
        sufficient_base_cash=not is_blocking,
        margin_status=(
            PortfolioConstraintStatus.BREACH if is_blocking else PortfolioConstraintStatus.PASS
        ),
    )
    base_es = Decimal("30000")
    pro_es = base_es + incremental_es_base
    tail_map = {
        RiskMethodology.PARAMETRIC_DELTA_NORMAL: PortfolioTailRiskMethodImpact(
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            baseline_var_base=Decimal("20000"),
            pro_forma_var_base=Decimal("18000"),
            incremental_var_base=Decimal("-2000"),
            baseline_es_base=base_es,
            pro_forma_es_base=pro_es,
            incremental_es_base=incremental_es_base,
            is_risk_reducing_on_es=(incremental_es_base < _ZERO),
        )
    }
    checks = []
    if reduces_existing_breach:
        checks.append(
            PortfolioLimitCheckRecord(
                limit_name="max_portfolio_es_base",
                category="TAIL_RISK",
                status=PortfolioConstraintStatus.WARNING,
                transition=PortfolioBreachTransition.REDUCES_EXISTING_BREACH,
                limit_value=Decimal("25000"),
                baseline_value=Decimal("30000"),
                pro_forma_value=pro_es,
                incremental_delta=incremental_es_base,
                baseline_breached=True,
                pro_forma_breached=True,
                blocks_candidate=False,
                detail="Reduces pre-existing ES breach.",
            )
        )
    if is_blocking:
        checks.append(
            PortfolioLimitCheckRecord(
                limit_name="max_portfolio_var_base",
                category="TAIL_RISK",
                status=PortfolioConstraintStatus.BREACH,
                transition=PortfolioBreachTransition.NEW_BREACH,
                limit_value=Decimal("10000"),
                baseline_value=Decimal("8000"),
                pro_forma_value=Decimal("18000"),
                incremental_delta=Decimal("10000"),
                baseline_breached=False,
                pro_forma_breached=True,
                blocks_candidate=True,
                rejection_code=RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,
                detail="Breaches VaR limit.",
            )
        )
    return PortfolioImpactAssessment(
        assessment_id=compute_strategy_sha256({"p": cand.candidate_id})[:16],
        candidate_id=cand.candidate_id,
        family=cand.family,
        portfolio_id="pf_expl_01",
        as_of_utc=_T0,
        portfolio_valuation_timestamp=_T0,
        market_context_id=context.context_id,
        market_context_checksum_sha256=context.context_checksum_sha256,
        overlay_config_checksum_sha256=_SHA,
        assessment_checksum_sha256=_SHA,
        portfolio_assessed=True,
        compatibility_status=(
            PortfolioCompatibilityStatus.BLOCKED_VAR_ES_LIMIT
            if is_blocking
            else (
                PortfolioCompatibilityStatus.DIVERSIFYING_ACCEPTABLE
                if incremental_es_base < _ZERO
                else PortfolioCompatibilityStatus.NEUTRAL_WITHIN_LIMITS
            )
        ),
        overall_limit_status=(
            PortfolioConstraintStatus.BREACH
            if is_blocking
            else (
                PortfolioConstraintStatus.WARNING
                if reduces_existing_breach
                else PortfolioConstraintStatus.PASS
            )
        ),
        is_blocking=is_blocking,
        rejection_reasons=(RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,) if is_blocking else (),
        baseline_exposure=base_exp,
        pro_forma_exposure=pro_exp,
        exposure_delta=IncrementalExposureDelta(
            delta_option_market_value_base=_ZERO,
            delta_cash_balance_base=_ZERO,
            delta_equity_base=_ZERO,
            delta_gross_notional_base=Decimal("20000"),
            delta_dollar_delta_base=Decimal("-3000"),
            delta_vega_base=Decimal("-200"),
            delta_theta_base=Decimal("50"),
            delta_rho_base=_ZERO,
            delta_hhi_notional=_ZERO,
            delta_max_single_underlying_share=_ZERO,
            candidate_inception_mtm_pnl_base=_ZERO,
            candidate_asset_before_notional_share=_ONE,
            candidate_asset_after_notional_share=_ONE,
        ),
        capital_margin_impact=cap_impact,
        primary_tail_risk_methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
        tail_risk_by_method=tail_map,
        limit_checks=tuple(checks),
        has_preexisting_breaches=reduces_existing_breach,
        has_new_breaches=is_blocking,
        has_mitigated_breaches=reduces_existing_breach,
        data_origins=origins,
        is_synthetic=is_synthetic,
    )


class TestStage127ExplanationEngine:
    """Comprehensive tests for eligible, rejected, incomplete, calibrated, and adversarial cases."""

    def test_eligible_non_dominated_pareto_breach_reduction_and_determinism(self) -> None:
        ctx = _context()
        c_hi_roc, e_hi_roc = _make_pair(
            context=ctx,
            candidate_id="c_hi_roc",
            roc=Decimal("0.35"),
            es_95=Decimal("25000"),
            uncertainty_band=Decimal("3000"),
            round_trip_cost=Decimal("400"),
        )
        c_low_risk, e_low_risk = _make_pair(
            context=ctx,
            candidate_id="c_low_risk",
            roc=Decimal("0.18"),
            es_95=Decimal("8000"),
            uncertainty_band=Decimal("2000"),
            round_trip_cost=Decimal("300"),
        )
        c_dom, e_dom = _make_pair(
            context=ctx,
            candidate_id="c_dominated",
            roc=Decimal("0.10"),
            es_95=Decimal("30000"),
            uncertainty_band=Decimal("8000"),
            round_trip_cost=Decimal("800"),
        )
        c_blk, e_blk = _make_pair(context=ctx, candidate_id="c_port_blk", roc=Decimal("0.30"))

        p1 = _portfolio_impact(context=ctx, cand=c_hi_roc, incremental_es_base=Decimal("-3000"))
        p2 = _portfolio_impact(context=ctx, cand=c_low_risk, incremental_es_base=Decimal("-5000"))
        p3 = _portfolio_impact(context=ctx, cand=c_dom, incremental_es_base=Decimal("2000"))
        p4 = _portfolio_impact(
            context=ctx,
            cand=c_blk,
            incremental_es_base=Decimal("10000"),
            reduces_existing_breach=False,
            is_blocking=True,
        )

        rank_res = rank_and_select_strategies(
            ctx,
            [c_hi_roc, c_low_risk, c_dom, c_blk],
            [e_hi_roc, e_low_risk, e_dom, e_blk],
            portfolio_assessments=[p1, p2, p3, p4],
        )
        rep_a = explain_ranking_and_selection(rank_res, context=ctx)
        rep_b = explain_ranking_and_selection(rank_res, context=ctx)

        assert rep_a.report_checksum_sha256 == rep_b.report_checksum_sha256
        assert rep_a.overall_completeness == ExplanationCompletenessStatus.COMPLETE
        assert rep_a.is_provisional is True
        assert rep_a.is_empirically_calibrated is False
        assert rep_a.is_synthetic is True
        assert len(rep_a.selected_explanations) == 2
        assert len(rep_a.alternative_explanations) == 1
        assert len(rep_a.rejection_explanations) == 1

        top_ex = rep_a.selected_explanations[0]
        assert top_ex.completeness_status == ExplanationCompletenessStatus.COMPLETE
        assert top_ex.evaluation_section.probability_of_profit_p == Decimal("0.58")
        assert top_ex.evaluation_section.risk_neutral_itm_proxy == Decimal("0.44")
        assert "Physical measure (P)" in top_ex.evaluation_section.measure_distinction_statement
        assert "REDUCES_RISK" in top_ex.portfolio_section.risk_direction_summary
        assert top_ex.portfolio_section.mitigated_or_resolved_breaches
        assert len(top_ex.ranking_section.objective_explanations) == 5
        assert any("Incomparable" in n for n in top_ex.ranking_section.dominance_notes)
        assert any(t.trigger_id == "trig_gap_loss_threshold" for t in top_ex.invalidation_triggers)
        assert any(t.operator == TriggerComparisonOperator.LE for t in top_ex.invalidation_triggers)

        dom_ex = rep_a.alternative_explanations[0]
        assert dom_ex.candidate_id == "c_dominated"
        assert dom_ex.ranking_section.pareto_front_rank == 2
        assert any("Dominated by" in n for n in dom_ex.ranking_section.dominance_notes)

        rej_ex = rep_a.rejection_explanations[0]
        assert rej_ex.candidate_id == "c_port_blk"
        assert rej_ex.decision_root_cause == DecisionRootCauseCategory.PORTFOLIO_RISK
        assert RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH in rej_ex.triggered_codes

        # JSON round-trip determinism
        rt = StrategyExplanationReport.model_validate(rep_a.model_dump(mode="json"))
        assert rt.report_checksum_sha256 == rep_a.report_checksum_sha256

    def test_incomplete_evaluation_unassessed_portfolio_and_context_rejection(self) -> None:
        ctx = _context()
        c_unavail, e_unavail = _make_pair(
            context=ctx,
            candidate_id="c_unavail",
            phys_status=EvaluationMetricStatus.UNAVAILABLE,
            phys_source=PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
        )
        expl_missing_ev = explain_candidate_decision(
            candidate_id="c_unavail",
            family=StrategyFamily.BULL_CALL_SPREAD,
            context=ctx,
            candidate=c_unavail,
            evaluation=None,
            portfolio_impact=None,
        )
        assert (
            expl_missing_ev.completeness_status
            == ExplanationCompletenessStatus.INCOMPLETE_UNEXPLAINABLE
        )
        assert (
            expl_missing_ev.evaluation_section.status
            == ExplanationCompletenessStatus.INCOMPLETE_UNEXPLAINABLE
        )

        expl_unavail_phys = explain_candidate_decision(
            candidate_id="c_unavail",
            family=StrategyFamily.BULL_CALL_SPREAD,
            context=ctx,
            candidate=c_unavail,
            evaluation=e_unavail,
            portfolio_impact=None,
        )
        assert (
            expl_unavail_phys.completeness_status
            == ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
        )
        assert expl_unavail_phys.evaluation_section.expected_net_pnl is None
        assert expl_unavail_phys.portfolio_section.portfolio_assessed is False

        # Context-level rejection where family is None
        ctx_rej = StrategyRejectionRecord(
            candidate_id="__MARKET_CONTEXT__",
            family=None,
            reason_code=RejectionReasonCode.STALE_MARKET_DATA,
            detail="Quote age exceeded 30s.",
            observed_value="45",
            threshold_value="30",
        )
        ctx_rej_expl = explain_strategy_rejection(ctx_rej, context=ctx)
        assert ctx_rej_expl.family is None
        assert ctx_rej_expl.decision_root_cause == DecisionRootCauseCategory.MARKET_CONTEXT
        assert ctx_rej_expl.observed_value == "45"

        # Single-entry unassessed portfolio preserves PARTIAL portfolio section & valid summary
        cand_ok, ev_ok = _make_pair(context=ctx, candidate_id="c_ok_noport", roc=Decimal("0.22"))
        rr_noport = rank_and_select_strategies(ctx, [cand_ok], [ev_ok])
        ex_noport = explain_strategy_entry(rr_noport.selected[0], context=ctx)
        assert ex_noport.portfolio_section.portfolio_assessed is False
        assert (
            ex_noport.portfolio_section.status
            == ExplanationCompletenessStatus.PARTIAL_UNAVAILABLE_UPSTREAM
        )

    def test_empirically_calibrated_explanation_requires_certified_evidence(self) -> None:
        ctx = _context(
            mode=OperatingMode.LIVE_ANALYTICAL,
            is_synthetic=False,
            eligible=True,
            live_eligible=True,
        )
        cand, ev = _make_pair(context=ctx, candidate_id="c_live_obs", is_synthetic=False)
        trials = (
            SelectionTrialRecord(
                trial_index=0,
                fold_id="fold_0",
                candidate_id="w_eq",
                eval_partition_role=FoldPartitionRole.VALIDATION,
                eval_window_key="w0",
                score=Decimal("1.10"),
                observation_count=50,
                accepted=True,
            ),
        )
        hist = ParameterSelectionHistory(
            selection_id="sel_cal_1",
            total_candidates_tested=1,
            validation_window_eval_counts={"w0": 1},
            trials=trials,
            winning_candidate_id="w_eq",
            winning_score=Decimal("1.10"),
            criterion=SelectionCriterionConfig(
                metric_name="sharpe",
                higher_is_better=True,
                tie_break_policy=SelectionTieBreakPolicy.FIRST_LEXICOGRAPHIC_ID,
                max_evaluations_per_validation_window=25,
            ),
            selection_sha256=_SHA,
        )
        w_cal = RankingWeightSpec(
            weight_calibration_id="w_cal_wf",
            calibration_status=WeightCalibrationStatus.WALK_FORWARD_CALIBRATED,
            w_net_roc=Decimal("0.30"),
            w_tail_es=Decimal("0.25"),
            w_model_uncertainty=Decimal("0.15"),
            w_liquidity_drag=Decimal("0.15"),
            w_portfolio_es=Decimal("0.15"),
        )
        cal_ev = CalibrationEvidenceSpec(
            evidence_id="cal_ev_1",
            as_of_utc=_T0,
            selection_history=hist,
            eval_partition_role=FoldPartitionRole.VALIDATION,
            observed_data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic_data=False,
            empirical_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
            validation_verdict=ValidationVerdict.PASS,
            calibrated_weights_reference={
                "w_net_roc": Decimal("0.30"),
                "w_tail_es": Decimal("0.25"),
                "w_model_uncertainty": Decimal("0.15"),
                "w_liquidity_drag": Decimal("0.15"),
                "w_portfolio_es": Decimal("0.15"),
            },
        )
        rank_cal = rank_and_select_strategies(
            ctx,
            [cand],
            [ev],
            ranking_config=StrategyRankingConfig(
                weight_spec=w_cal,
                calibration_evidence=cal_ev,
            ),
        )
        rep = explain_ranking_and_selection(
            rank_cal,
            context=ctx,
            config=StrategyExplanationConfig(),
        )
        assert rep.is_empirically_calibrated is True
        assert rep.is_provisional is False
        assert rep.calibration_availability == CalibrationAvailabilityStatus.EMPIRICALLY_CALIBRATED
        assert rep.selected_explanations[0].is_empirically_calibrated is True

    def test_adversarial_forgery_rejections_on_explanation_models(self) -> None:
        ctx = _context()
        cand, ev = _make_pair(context=ctx, candidate_id="c_adv")
        rank_res = rank_and_select_strategies(ctx, [cand], [ev])
        valid_expl = explain_strategy_entry(rank_res.selected[0], context=ctx)
        dumped = valid_expl.model_dump(mode="python")

        # 1. Forging COMPLETE evaluation explanation with None expected_net_pnl
        bad_eval = dict(dumped["evaluation_section"])
        bad_eval["expected_net_pnl"] = None
        bad_eval["status"] = ExplanationCompletenessStatus.COMPLETE
        with pytest.raises(
            (StrategyValidationError, ValidationError),
            match="COMPLETE evaluation explanation",
        ):
            type(valid_expl.evaluation_section).model_validate(bad_eval)

        # 2. Forging COMPLETE portfolio explanation on unassessed portfolio
        bad_port = dict(dumped["portfolio_section"])
        bad_port["status"] = ExplanationCompletenessStatus.COMPLETE
        with pytest.raises(
            (StrategyValidationError, ValidationError),
            match="Unassessed portfolio overlay",
        ):
            type(valid_expl.portfolio_section).model_validate(bad_port)

        # 3. Forging empirical calibration inside ranking explanation without EMPIRICALLY_CALIBRATED
        bad_rank = dict(dumped["ranking_section"])
        bad_rank["is_empirically_calibrated"] = True
        bad_rank["is_provisional"] = False
        with pytest.raises(StrategyRankingError, match="Non-calibrated ranking explanation"):
            type(valid_expl.ranking_section).model_validate(bad_rank)

        # 4. Forging non-synthetic explanation when SYNTHETIC_TEST in data_origins
        with pytest.raises(StrategyDataProvenanceError, match="SYNTHETIC_TEST origin"):
            StrategyCandidateExplanation.model_validate({**dumped, "is_synthetic": False})

    def test_audit_1a_remediation_regressions(self) -> None:
        from strategy.exceptions import StrategyContextError

        ctx = _context()
        cand, ev = _make_pair(context=ctx, candidate_id="c_aud_1a")

        # Medium-1: Explicit _v_fam validator rejects invalid/None family on domain models
        with pytest.raises(
            (StrategyValidationError, ValidationError), match=r"strategy_family|family"
        ):
            StrategyCandidateSpec.model_validate({**cand.model_dump(mode="python"), "family": None})

        # Medium-2: Different as_of_utc & max_triggers produce different checksums
        expl_a = explain_candidate_decision(
            candidate_id=cand.candidate_id,
            family=cand.family,
            candidate=cand,
            evaluation=ev,
            context=ctx,
            config=StrategyExplanationConfig(max_triggers=16),
        )
        expl_b = explain_candidate_decision(
            candidate_id=cand.candidate_id,
            family=cand.family,
            candidate=cand,
            evaluation=ev,
            context=ctx.model_copy(update={"as_of_utc": datetime(2026, 5, 2, 10, 0, tzinfo=UTC)}),
            config=StrategyExplanationConfig(max_triggers=1),
        )
        assert expl_a.explanation_checksum_sha256 != expl_b.explanation_checksum_sha256

        # Medium-3: Ranking explanation with context=None preserves fallback provenance
        rej_rec = StrategyRejectionRecord(
            candidate_id="c_rej_prov",
            family=StrategyFamily.BULL_CALL_SPREAD,
            reason_code=RejectionReasonCode.SPREAD_EXCEEDS_THRESHOLD,
            detail="Wide spread in synthetic harness.",
        )
        rank_with_rej = rank_and_select_strategies(
            ctx,
            [cand],
            [ev],
            prior_rejections=[rej_rec],
        )
        rep_no_ctx = explain_ranking_and_selection(rank_with_rej, context=None)
        assert rep_no_ctx.is_synthetic is True
        assert rep_no_ctx.rejection_explanations[0].is_synthetic is True

        # Medium-4: Eligibility section rejects ELIGIBLE + rejection_reasons
        dumped_expl = expl_a.model_dump(mode="python")
        bad_elig = dict(dumped_expl["eligibility_section"])
        bad_elig["hard_eligible"] = True
        bad_elig["portfolio_compatible"] = True
        bad_elig["overall_eligible"] = True
        bad_elig["triggered_rejection_codes"] = (RejectionReasonCode.SPREAD_EXCEEDS_THRESHOLD,)
        with pytest.raises(
            (StrategyValidationError, ValidationError), match="Eligible explanation"
        ):
            EligibilityExplanationSection.model_validate(bad_elig)

        # Medium-5: Cross-artifact ID/family mismatch & LIVE_ANALYTICAL synthetic block
        other_cand, _ = _make_pair(context=ctx, candidate_id="c_other")
        with pytest.raises(StrategyValidationError, match="candidate_id"):
            explain_candidate_decision(
                candidate_id=other_cand.candidate_id,
                family=other_cand.family,
                candidate=other_cand,
                evaluation=ev,
                context=ctx,
            )
        other_fam_ev = ev.model_copy(update={"family": StrategyFamily.LONG_CALL})
        with pytest.raises(StrategyValidationError, match="family"):
            explain_candidate_decision(
                candidate_id=cand.candidate_id,
                family=cand.family,
                candidate=cand,
                evaluation=other_fam_ev,
                context=ctx,
            )

        live_ctx = _context(
            mode=OperatingMode.LIVE_ANALYTICAL,
            is_synthetic=False,
            eligible=True,
            live_eligible=True,
        )
        with pytest.raises(StrategyDataProvenanceError, match="LIVE_ANALYTICAL"):
            explain_candidate_decision(
                candidate_id=cand.candidate_id,
                family=cand.family,
                candidate=cand,
                evaluation=None,
                context=live_ctx,
            )

        # Low-1: StrategyExplanationReport rejects empty COMPLETE or mismatched child context
        with pytest.raises(
            (StrategyValidationError, ValidationError), match="COMPLETE overall_completeness"
        ):
            StrategyExplanationReport(
                report_id="rep_empty_1",
                ranking_id="rk_1",
                market_context_id=ctx.context_id,
                ranking_checksum_sha256="b" * 64,
                market_context_checksum_sha256=ctx.context_checksum_sha256,
                as_of_utc=_T0,
                operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
                is_empirically_calibrated=False,
                is_provisional=True,
                calibration_availability=(
                    CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
                ),
                calibration_disclosure="Provisional uncalibrated weights.",
                overall_completeness=ExplanationCompletenessStatus.COMPLETE,
                data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
                is_synthetic=True,
                report_checksum_sha256="c" * 64,
            )

        bad_rep_expl = StrategyCandidateExplanation.model_validate(
            {
                **dumped_expl,
                "market_context_id": "ctx_wrong",
            }
        )
        with pytest.raises(StrategyContextError, match="mismatches report"):
            StrategyExplanationReport(
                report_id="rep_bad_child",
                ranking_id="rk_1",
                market_context_id=ctx.context_id,
                ranking_checksum_sha256="b" * 64,
                market_context_checksum_sha256=ctx.context_checksum_sha256,
                as_of_utc=_T0,
                operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
                is_empirically_calibrated=False,
                is_provisional=True,
                calibration_availability=(
                    CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
                ),
                calibration_disclosure="Provisional uncalibrated weights.",
                overall_completeness=ExplanationCompletenessStatus.COMPLETE,
                selected_explanations=(bad_rep_expl,),
                data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
                is_synthetic=True,
                report_checksum_sha256="c" * 64,
            )

        # Audit 2A regressions: ranking report hashes all materialized fields & context=None checks
        rep_base = explain_ranking_and_selection(rank_with_rej, context=ctx)
        rep_diff_disclosure = explain_ranking_and_selection(
            rank_with_rej.model_copy(update={"calibration_disclosure": "Updated disclosure note."}),
            context=ctx,
        )
        assert rep_base.report_checksum_sha256 != rep_diff_disclosure.report_checksum_sha256

        bad_port = _portfolio_impact(context=ctx, cand=cand).model_copy(
            update={"market_context_id": "ctx_other_id"}
        )
        with pytest.raises(StrategyContextError, match="mismatches"):
            explain_candidate_decision(
                candidate_id=cand.candidate_id,
                family=cand.family,
                candidate=cand,
                evaluation=ev,
                portfolio_impact=bad_port,
                context=None,
            )
