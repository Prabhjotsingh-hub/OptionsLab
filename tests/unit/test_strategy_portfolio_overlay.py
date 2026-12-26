"""Unit, oracle, adversarial, and provenance tests for Stage 12.5 Portfolio Overlay."""

from __future__ import annotations

import ast
import decimal
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from backtesting.accounting.margin import (
    VersionedMarginScheduleRegistry,
    compute_margin_requirement,
)
from backtesting.accounting.models import (
    MarginScheduleConfig,
    PositionSnapshot,
)
from backtesting.execution.enums import (
    ExecutionQuoteBasis,
    FeeChargeBasis,
    LiquiditySourceKind,
    OrderSide,
)
from backtesting.execution.fees import TransactionCostBreakdown
from backtesting.execution.models import (
    FillPricingBreakdown,
    LiquidityEvaluation,
)
from core.covariance import align_risk_factor_observations
from core.enums import (
    AlignmentPolicy,
    AssetCategory,
    BoundStatus,
    DataQualityStatus,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    PortfolioComponentKind,
    PortfolioPositionStatus,
    PositionDirection,
    ProbabilityMeasure,
    RiskFactorType,
    RiskMethodology,
    SettlementType,
    StressScenarioCategory,
)
from core.greeks import calculate_bsm_contract_greeks
from core.models.asset import UnderlyingAsset
from core.models.covariance import (
    CovarianceDiagnostics,
    CovarianceMatrixSpec,
    RiskFactorKey,
    RiskFactorObservation,
    RiskFactorObservationSeries,
)
from core.models.option import OptionContract
from core.models.portfolio import (
    FxRateQuote,
    Portfolio,
    PortfolioCashBalance,
    PortfolioPosition,
    PortfolioStrategy,
)
from core.models.portfolio_risk import (
    PortfolioAttributionConfig,
    PortfolioHistoricalVarConfig,
    PortfolioMonteCarloConfig,
    PortfolioParametricVarConfig,
)
from core.models.portfolio_stress import (
    PortfolioStressScenario,
    StressFactorShock,
    StressScenarioAssumptions,
)
from core.models.portfolio_valuation import (
    PortfolioAssetMarketInput,
    PortfolioMarketSnapshot,
)
from core.models.position import OptionPosition
from core.models.result import CalculationAssumptions
from core.models.risk import LegMarketContext, RiskHorizon
from core.models.scenario import ScenarioGridSpec
from core.models.strategy import Strategy, StrategyLeg
from core.pricing import calculate_bsm_contract_price
from core.risk import calculate_strategy_greeks
from core.scenario import evaluate_strategy_scenario_grid
from core.strategy_payoff import analyze_strategy_payoff
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from strategy.enums import (
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    OperatingMode,
    PhysicalDistributionSource,
    PortfolioBreachTransition,
    PortfolioCompatibilityStatus,
    PortfolioConstraintStatus,
    RejectionReasonCode,
    StrategyFamily,
    StrategySupportLevel,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyPortfolioError,
    StrategyResourceLimitError,
)
from strategy.models import (
    _FAMILY_STRUCTURAL_TRUTH,
    CapitalAndRiskSummary,
    CashSecuredPutCollateralSpec,
    CostAndFrictionSummary,
    PortfolioCapitalMarginImpact,
    PortfolioImpactAssessment,
    PortfolioOverlayConfig,
    PortfolioTailRiskMethodImpact,
    ProbabilityMeasureMetadata,
    RiskNeutralBenchmarkProxy,
    StrategyCandidateSpec,
    StrategyEvaluationMetrics,
    StrategyLegSpec,
    compute_strategy_sha256,
)
from strategy.portfolio_overlay import (
    assess_portfolio_compatibility,
    assess_portfolio_compatibility_batch,
)

_SHA = "a" * 64
_T_OPEN = datetime(2026, 4, 15, 10, 0, tzinfo=UTC)
_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)
_EXP2 = date(2026, 6, 25)
_ZERO = Decimal("0")
_ONE = Decimal("1")


def _asset(
    asset_id: str = "NIFTY",
    symbol: str = "NIFTY",
    currency: str = "INR",
    category: AssetCategory = AssetCategory.INDEX,
) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id=asset_id,
        symbol=symbol,
        display_name=f"{symbol} Underlying",
        category=category,
        exchange="NSE" if currency == "INR" else "CME",
        currency=currency,
    )


def _contract(
    contract_id: str,
    asset_id: str = "NIFTY",
    strike: str = "24000",
    opt_type: OptionType = OptionType.CALL,
    exp: date = _EXP1,
    mult: str = "25",
    currency: str = "INR",
    settlement: SettlementType = SettlementType.CASH,
) -> OptionContract:
    return OptionContract(
        contract_id=contract_id,
        underlying_asset_id=asset_id,
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=settlement,
        multiplier=Decimal(mult),
        currency=currency,
    )


def _margin_schedule(currency: str = "INR") -> MarginScheduleConfig:
    return MarginScheduleConfig(
        schedule_id=f"margin_{currency.lower()}",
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


def _make_leg_spec(
    *,
    role: str,
    contract: OptionContract,
    direction: PositionDirection,
    quantity: Decimal,
    entry_price: Decimal,
    fee: Decimal,
    as_of: datetime = _T0,
) -> StrategyLegSpec:
    side = OrderSide.BUY if direction == PositionDirection.LONG else OrderSide.SELL
    bid = max(Decimal("0.05"), entry_price - Decimal("1"))
    ask = entry_price + Decimal("1")
    mid = (bid + ask) / Decimal("2")
    liq = LiquidityEvaluation(
        source_kind=LiquiditySourceKind.OBSERVED_L1_SIZE,
        available_quantity=quantity * Decimal("10"),
        l1_depth_quantity=quantity * Decimal("10"),
        reason="test_l1_depth",
    )
    fill = FillPricingBreakdown(
        quote_basis=ExecutionQuoteBasis.OBSERVED_TWO_SIDED_L1,
        anchor_price=entry_price,
        latency_slippage_per_unit=_ZERO,
        depth_impact_per_unit=_ZERO,
        fallback_spread_per_unit=_ZERO,
        raw_execution_price=entry_price,
        tick_size=Decimal("0.05"),
        rounded_fill_price=entry_price,
        rounding_adjustment_per_unit=_ZERO,
        bid_at_exec=bid,
        ask_at_exec=ask,
        observed_l1_depth=quantity * Decimal("10"),
        liquidity_source=LiquiditySourceKind.OBSERVED_L1_SIZE,
        quote_timestamp_utc=as_of,
        quote_available_at_utc=as_of,
        quote_grade=HistoricalDataGrade.GOLD,
        quote_origin=DataOrigin.SYNTHETIC,
    )
    tcb = TransactionCostBreakdown(
        schedule_id="fee_test",
        fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
        side=side,
        currency=contract.currency,
        premium_turnover=entry_price * quantity * contract.multiplier,
        brokerage=fee,
        taxable_service_base=fee,
        total_charges=fee,
    )
    return StrategyLegSpec(
        role=role,
        instrument_id=contract.contract_id,
        contract_id=contract.contract_id,
        underlying_asset_id=contract.underlying_asset_id,
        option_type=contract.option_type,
        direction=direction,
        strike_price=contract.strike_price,
        expiration_date=contract.expiration_date,
        quantity=quantity,
        multiplier=contract.multiplier,
        lot_size=contract.multiplier,
        exercise_style=contract.exercise_style,
        settlement_type=contract.settlement_type or SettlementType.CASH,
        currency=contract.currency,
        contract=contract,
        quote_source="SYNTHETIC_TEST",
        quote_origin=DataOrigin.SYNTHETIC,
        epistemic_origin=EpistemicOriginTag.SYNTHETIC_TEST,
        quote_grade=HistoricalDataGrade.GOLD,
        data_quality=DataQualityStatus.VALID,
        bid=bid,
        ask=ask,
        mid_price=mid,
        last_price=mid,
        quote_timestamp_utc=as_of,
        liquidity_evaluation=liq,
        entry_pricing=fill,
        entry_transaction_cost=tcb,
        executable_entry_price=entry_price,
    )


def _make_candidate_and_eval(
    *,
    candidate_id: str,
    family: StrategyFamily,
    legs: tuple[tuple[str, OptionContract, PositionDirection, Decimal, Decimal, Decimal], ...],
    spot: Decimal = Decimal("24000"),
    iv: Decimal = Decimal("0.20"),
    rate: Decimal = Decimal("0.06"),
    t_exp: Decimal = Decimal("27") / Decimal("365"),
    as_of: datetime = _T0,
    csp_available_cash: Decimal | None = None,
    schedule: MarginScheduleConfig | None = None,
    spread_groups: tuple[tuple[tuple[str, ...], Decimal], ...] = (),
) -> tuple[StrategyCandidateSpec, StrategyEvaluationMetrics]:
    s_legs = tuple(
        StrategyLeg(
            contract=c,
            direction=d,
            quantity=q,
            entry_premium=p,
            transaction_cost=f,
        )
        for _, c, d, q, p, f in legs
    )
    leg_specs = tuple(
        _make_leg_spec(
            role=r,
            contract=c,
            direction=d,
            quantity=q,
            entry_price=p,
            fee=f,
            as_of=as_of,
        )
        for r, c, d, q, p, f in legs
    )
    strat = Strategy(
        strategy_id=f"strat_{candidate_id}",
        name=f"Cand {candidate_id}",
        legs=s_legs,
        created_at=as_of,
    )
    sched = schedule or _margin_schedule(strat.currency)
    pos_snaps = [
        PositionSnapshot(
            canonical_instrument_id=ls.contract_id,
            underlying_id=ls.underlying_asset_id,
            currency=ls.currency,
            option_type=ls.option_type,
            strike_price=ls.strike_price,
            expiration_date=ls.expiration_date,
            settlement_type=ls.settlement_type,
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
        underlying_spots={strat.underlying_asset_id: spot},
        cash_balance=Decimal("2000000"),
        equity=Decimal("2000000"),
        as_of_utc=as_of,
        spread_groups=spread_groups,
    )
    net_cf0 = strat.net_initial_cash_flow
    tot_fee = strat.total_transaction_cost
    csp_spec: CashSecuredPutCollateralSpec | None = None
    if family == StrategyFamily.CASH_SECURED_PUT:
        only_leg = leg_specs[0]
        gross_col = only_leg.strike_price * only_leg.quantity * only_leg.multiplier
        cap_req = max(_ZERO, gross_col - net_cf0)
        avail = cap_req * Decimal("2") if csp_available_cash is None else csp_available_cash
        csp_spec = CashSecuredPutCollateralSpec(
            contract_id=only_leg.contract_id,
            strike_price=only_leg.strike_price,
            quantity=only_leg.quantity,
            multiplier=only_leg.multiplier,
            contract_notional=gross_col,
            gross_collateral_required=gross_col,
            existing_reserved_cash=_ZERO,
            available_eligible_cash=avail,
            net_entry_cash_flow=net_cf0,
            capital_required=cap_req,
            max_loss_at_zero=cap_req,
            collateral_sufficiency_verified=cap_req <= avail,
        )
    else:
        cap_req = max(Decimal("1"), m_snap.initial_margin + max(_ZERO, -net_cf0))

    sup_lvl, risk_prof, _, _, _ = _FAMILY_STRUCTURAL_TRUTH[family]

    cand = StrategyCandidateSpec(
        candidate_id=candidate_id,
        family=family,
        support_level=sup_lvl,
        risk_profile=risk_prof,
        strategy=strat,
        leg_specs=leg_specs,
        csp_collateral=csp_spec,
        evaluation_horizon_days=27,
        liquidity_status=LiquidityAssessmentStatus.PASS_L1_DEPTH,
        margin_status=MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET,
        net_initial_cash_flow=net_cf0,
        total_entry_transaction_cost=tot_fee,
        estimated_entry_slippage_cost=Decimal("50"),
        initial_margin_required=m_snap.initial_margin,
        capital_required=cap_req,
        spread_groups=spread_groups,
        margin_snapshot=m_snap,
        selection_method="TEST_FIXTURE",
        data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic=True,
    )

    leg_ctxs = tuple(
        LegMarketContext(
            contract_id=ls.contract_id,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=iv,
        )
        for ls in leg_specs
    )
    greeks = calculate_strategy_greeks(
        strategy=strat,
        spot_price=spot,
        leg_contexts=leg_ctxs,
    )
    payoff_rep = (
        analyze_strategy_payoff(strat)
        if sup_lvl == StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY
        else None
    )
    baseline_val = sum(
        (
            (Decimal("1") if ls.direction == PositionDirection.LONG else Decimal("-1"))
            * calculate_bsm_contract_price(
                contract=ls.contract,
                spot_price=spot,
                time_to_expiration=t_exp,
                risk_free_rate=rate,
                volatility=iv,
            ).theoretical_price
            * ls.quantity
            * ls.multiplier
            for ls in leg_specs
        ),
        _ZERO,
    )
    grid = evaluate_strategy_scenario_grid(
        strategy=strat,
        spot_price=spot,
        leg_contexts=leg_ctxs,
        grid_spec=ScenarioGridSpec(spot_shocks=(Decimal("-0.05"), Decimal("0"), Decimal("0.05"))),
    )

    ev = StrategyEvaluationMetrics(
        candidate_id=candidate_id,
        family=family,
        support_level=sup_lvl,
        risk_profile=risk_prof,
        currency=strat.currency,
        as_of_utc=as_of,
        market_context_id="ctx_test",
        market_context_checksum_sha256=_SHA,
        evaluation_config_checksum_sha256=_SHA,
        metrics_checksum_sha256=compute_strategy_sha256({"cid": candidate_id}),
        evaluation_horizon_days=27,
        is_terminal_expiry_evaluation=(payoff_rep is not None),
        evaluation_status=EvaluationStatus.EVALUATED,
        physical_status=EvaluationMetricStatus.UNAVAILABLE,
        physical_source=PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
        physical_metadata=ProbabilityMeasureMetadata(
            measure=ProbabilityMeasure.PHYSICAL,
            distribution_source=PhysicalDistributionSource.DEGRADED_UNAVAILABLE,
            sample_count=0,
            horizon_days=27,
            horizon_scaled_proxy=False,
            provenance_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
            note="Unavailable in unit fixture.",
        ),
        risk_neutral_itm_proxy=Decimal("0.45"),
        risk_neutral_metadata=RiskNeutralBenchmarkProxy(
            status=EvaluationMetricStatus.AVAILABLE,
            proxy_probability=Decimal("0.45"),
            note="test Q-proxy",
        ),
        costs=CostAndFrictionSummary(
            currency=strat.currency,
            entry_gross_premium_cash_flow=strat.net_premium_cash_flow,
            net_initial_cash_flow=net_cf0,
            known_entry_transaction_cost=tot_fee,
            estimated_entry_slippage_cost=Decimal("50"),
        ),
        capital_and_risk=CapitalAndRiskSummary(
            currency=strat.currency,
            initial_margin_required=m_snap.initial_margin,
            csp_gross_collateral=csp_spec.gross_collateral_required if csp_spec else None,
            capital_required=cap_req,
            max_profit_bound=payoff_rep.max_profit.status if payoff_rep else BoundStatus.FINITE,
            max_profit_amount=payoff_rep.max_profit.net_pnl if payoff_rep else None,
            max_loss_bound=payoff_rep.max_loss.status if payoff_rep else BoundStatus.FINITE,
            max_loss_magnitude=(
                max(_ZERO, -payoff_rep.max_loss.net_pnl)
                if (payoff_rep and payoff_rep.max_loss.net_pnl is not None)
                else None
            ),
            practical_gap_loss_magnitude=Decimal("5000"),
        ),
        theoretical_baseline_value=baseline_val,
        inception_mtm_minus_entry_pnl=baseline_val + net_cf0,
        payoff_report=payoff_rep,
        greeks=greeks,
        scenario_grid=grid,
        data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic=True,
    )
    return cand, ev


def _snapshot(
    *,
    assets: tuple[tuple[str, Decimal], ...],
    leg_contexts: tuple[LegMarketContext, ...],
    fx_quotes: tuple[FxRateQuote, ...] = (),
    as_of: datetime = _T0,
    allow_stale: bool = False,
) -> PortfolioMarketSnapshot:
    asset_inputs = tuple(
        PortfolioAssetMarketInput(
            asset_id=aid,
            spot_price=sp,
        )
        for aid, sp in assets
    )
    return PortfolioMarketSnapshot(
        valuation_timestamp=as_of,
        asset_inputs=asset_inputs,
        leg_contexts=leg_contexts,
        fx_quotes=fx_quotes,
        use_observed_option_quotes=False,
        allow_stale_inputs=allow_stale,
    )


def _cash_only_portfolio(
    *,
    cash_inr: Decimal = Decimal("1000000"),
    extra_cash: tuple[PortfolioCashBalance, ...] = (),
    assets: tuple[UnderlyingAsset, ...] | None = None,
) -> Portfolio:
    as_of_pf = _T0
    reg_assets = (_asset("NIFTY", "NIFTY", "INR"),) if assets is None else assets
    return Portfolio(
        portfolio_id="pf_test",
        name="Test Portfolio",
        base_currency="INR",
        as_of=as_of_pf,
        assets=reg_assets,
        cash_balances=(
            PortfolioCashBalance(
                currency="INR",
                amount=cash_inr,
                as_of=as_of_pf,
                account_bucket="main_inr",
                source="TEST",
                is_margin_collateral=True,
            ),
            *extra_cash,
        ),
    )


class TestStage125ContractsAndBoundaries:
    """Section 11A: unassessed mode, provenance firewalls, causality & AST boundaries."""

    def test_no_portfolio_returns_explicit_not_assessed(self) -> None:
        c1 = _contract("c_nifty_24000c", "NIFTY", "24000", OptionType.CALL)
        c2 = _contract("c_nifty_24300c", "NIFTY", "24300", OptionType.CALL)
        cand, ev = _make_candidate_and_eval(
            candidate_id="bcs_1",
            family=StrategyFamily.BULL_CALL_SPREAD,
            legs=(
                ("long", c1, PositionDirection.LONG, Decimal("2"), Decimal("300"), Decimal("40")),
                ("short", c2, PositionDirection.SHORT, Decimal("2"), Decimal("160"), Decimal("40")),
            ),
            spread_groups=((("c_nifty_24000c", "c_nifty_24300c"), Decimal("300")),),
        )
        res = assess_portfolio_compatibility(cand, ev, portfolio=None)
        assert isinstance(res, PortfolioImpactAssessment)
        assert res.portfolio_assessed is False
        assert res.compatibility_status == PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO
        assert res.overall_limit_status == PortfolioConstraintStatus.NOT_APPLICABLE
        assert res.is_blocking is False
        assert res.research_only is True
        assert res.live_trading_authorized is False

        strict_cfg = PortfolioOverlayConfig(require_portfolio_assessment=True)
        with pytest.raises(StrategyPortfolioError, match="require_portfolio_assessment=True"):
            assess_portfolio_compatibility(cand, ev, portfolio=None, overlay_config=strict_cfg)

    def test_ast_dependency_boundaries_and_no_ml_or_float_libs(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src_path = repo_root / "strategy" / "portfolio_overlay.py"
        src = src_path.read_text(encoding="utf-8")
        assert "datetime.now" not in src
        assert "date.today" not in src
        assert "time.time(" not in src
        tree = ast.parse(src, filename=str(src_path))
        forbidden = {"numpy", "scipy", "pandas", "sklearn", "ml", "app", "requests", "httpx"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert al.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden
                assert not node.module.startswith("strategy.ranking")
                assert not node.module.startswith("strategy.explainer")

    def test_live_analytical_rejects_synthetic_and_causality_enforced(self) -> None:
        c1 = _contract("c_nifty_24000c", "NIFTY", "24000", OptionType.CALL)
        cand, ev = _make_candidate_and_eval(
            candidate_id="lc_1",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c1, PositionDirection.LONG, Decimal("1"), Decimal("300"), Decimal("20")),
            ),
        )
        pf = _cash_only_portfolio()
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_nifty_24000c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        with pytest.raises(StrategyDataProvenanceError, match="LIVE_ANALYTICAL"):
            assess_portfolio_compatibility(
                cand,
                ev,
                portfolio=pf,
                portfolio_market_snapshot=snap,
                operating_mode=OperatingMode.LIVE_ANALYTICAL,
            )

        early_snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=snap.leg_contexts,
            as_of=_T0 - timedelta(minutes=5),
        )
        with pytest.raises(StrategyContextError, match="precedes"):
            assess_portfolio_compatibility(
                cand, ev, portfolio=pf, portfolio_market_snapshot=early_snap
            )

        stale_snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=snap.leg_contexts,
            allow_stale=True,
        )
        with pytest.raises(StrategyPortfolioError, match="stale inputs"):
            assess_portfolio_compatibility(
                cand, ev, portfolio=pf, portfolio_market_snapshot=stale_snap
            )

    def test_config_validation_and_unregistered_asset_rejected(self) -> None:
        with pytest.raises(ValidationError):
            PortfolioOverlayConfig(
                max_portfolio_es_base=Decimal("100"), max_portfolio_var_base=Decimal("200")
            )
        with pytest.raises(ValidationError):
            PortfolioOverlayConfig(warning_utilization_ratio=Decimal("1.0"))
        with pytest.raises(StrategyResourceLimitError):
            PortfolioOverlayConfig(asset_sectors={f"A{i}": "SEC" for i in range(300)})

        bn_c = _contract("c_bn_50000c", "BANKNIFTY", "50000", OptionType.CALL, mult="15")
        cand, ev = _make_candidate_and_eval(
            candidate_id="bn_lc",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", bn_c, PositionDirection.LONG, Decimal("1"), Decimal("400"), Decimal("20")),
            ),
            spot=Decimal("50000"),
        )
        pf = _cash_only_portfolio(assets=(_asset("NIFTY", "NIFTY", "INR"),))
        snap = _snapshot(
            assets=(("BANKNIFTY", Decimal("50000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_bn_50000c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        with pytest.raises(StrategyPortfolioError, match="not registered"):
            assess_portfolio_compatibility(cand, ev, portfolio=pf, portfolio_market_snapshot=snap)


class TestStage125QuantitativeMathAndNoDoubleCounting:
    """Section 11B: Independent oracle exposure/Greeks, CSP cash lock & margin netting."""

    def test_independent_reference_oracle_exposure_and_greeks(self) -> None:
        c_exist = _contract("c_n_24500c", "NIFTY", "24500", OptionType.CALL)
        c1 = _contract("c_n_24000c", "NIFTY", "24000", OptionType.CALL)
        c2 = _contract("c_n_24300c", "NIFTY", "24300", OptionType.CALL)
        spot = Decimal("24000")
        t_exp = Decimal("27") / Decimal("365")
        rate = Decimal("0.06")
        iv = Decimal("0.20")

        existing_op = OptionPosition(
            position_id="op_exist",
            contract=c_exist,
            direction=PositionDirection.SHORT,
            quantity=Decimal("2"),
            entry_premium=Decimal("120"),
            transaction_cost=Decimal("30"),
            currency="INR",
            created_at=_T_OPEN,
        )
        pf = Portfolio(
            portfolio_id="pf_oracle",
            name="Oracle PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_exist",
                    portfolio_id="pf_oracle",
                    position=existing_op,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(
                    currency="INR", amount=Decimal("1500000"), as_of=_T0, account_bucket="cash_main"
                ),
            ),
        )
        cand, ev = _make_candidate_and_eval(
            candidate_id="bcs_oracle",
            family=StrategyFamily.BULL_CALL_SPREAD,
            legs=(
                ("long", c1, PositionDirection.LONG, Decimal("2"), Decimal("500"), Decimal("40")),
                ("short", c2, PositionDirection.SHORT, Decimal("2"), Decimal("330"), Decimal("40")),
            ),
            spot=spot,
            iv=iv,
            rate=rate,
            t_exp=t_exp,
            spread_groups=((("c_n_24000c", "c_n_24300c"), Decimal("300")),),
        )
        snap = _snapshot(
            assets=(("NIFTY", spot),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_n_24500c",
                    time_to_expiration=t_exp,
                    risk_free_rate=rate,
                    volatility=iv,
                ),
                LegMarketContext(
                    contract_id="c_n_24000c",
                    time_to_expiration=t_exp,
                    risk_free_rate=rate,
                    volatility=iv,
                ),
                LegMarketContext(
                    contract_id="c_n_24300c",
                    time_to_expiration=t_exp,
                    risk_free_rate=rate,
                    volatility=iv,
                ),
            ),
        )
        res = assess_portfolio_compatibility(cand, ev, pf, snap)
        assert res.portfolio_assessed is True
        assert res.baseline_exposure is not None
        assert res.pro_forma_exposure is not None
        assert res.exposure_delta is not None

        # Hand-computed independent candidate theo value & Greeks via core.pricing / core.greeks
        p1 = calculate_bsm_contract_price(
            contract=c1,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=iv,
        ).theoretical_price
        p2 = calculate_bsm_contract_price(
            contract=c2,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=iv,
        ).theoretical_price
        expected_cand_mv = (p1 - p2) * Decimal("2") * Decimal("25")
        g1 = calculate_bsm_contract_greeks(
            contract=c1,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=iv,
        )
        g2 = calculate_bsm_contract_greeks(
            contract=c2,
            spot_price=spot,
            time_to_expiration=t_exp,
            risk_free_rate=rate,
            volatility=iv,
        )
        expected_dd = (g1.delta - g2.delta) * Decimal("2") * Decimal("25") * spot
        expected_vega = (g1.vega - g2.vega) * Decimal("2") * Decimal("25")

        assert abs(res.exposure_delta.delta_option_market_value_base - expected_cand_mv) < Decimal(
            "1e-12"
        )
        assert abs(
            res.exposure_delta.delta_cash_balance_base - cand.net_initial_cash_flow
        ) < Decimal("1e-18")
        assert abs(
            res.exposure_delta.candidate_inception_mtm_pnl_base
            - (expected_cand_mv + cand.net_initial_cash_flow)
        ) < Decimal("1e-12")
        assert abs(res.exposure_delta.delta_dollar_delta_base - expected_dd) < Decimal("1e-10")
        assert abs(res.exposure_delta.delta_vega_base - expected_vega) < Decimal("1e-12")
        assert res.pro_forma_exposure.active_strategy_count == 1
        assert res.pro_forma_exposure.active_position_count == 3

    def test_csp_collateral_lock_no_double_counting_boundary(self) -> None:
        c_put = _contract("c_n_24000p", "NIFTY", "24000", OptionType.PUT)
        # 24000 * 1 * 25 = 600,000 gross collateral. Credit = 5,000, fee = 50 => CF0 = +4,950.
        cand, ev = _make_candidate_and_eval(
            candidate_id="csp_1",
            family=StrategyFamily.CASH_SECURED_PUT,
            legs=(
                (
                    "short_put",
                    c_put,
                    PositionDirection.SHORT,
                    Decimal("1"),
                    Decimal("200"),
                    Decimal("50"),
                ),
            ),
        )
        assert cand.csp_collateral is not None
        assert cand.csp_collateral.gross_collateral_required == Decimal("600000")
        assert cand.net_initial_cash_flow == Decimal("4950")

        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_n_24000p",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        # Case A: 1M cash -> pro_forma_cash=1,004,950; locked=600,000; free=404,950.
        pf_ok = _cash_only_portfolio(cash_inr=Decimal("1000000"))
        res_ok = assess_portfolio_compatibility(
            cand, ev, pf_ok, snap, margin_schedule=_margin_schedule("INR")
        )
        cap = res_ok.capital_margin_impact
        assert cap is not None
        assert cap.pro_forma_cash_cand_ccy == Decimal("1004950")
        assert cap.incremental_locked_cash_cand_ccy == Decimal("600000")
        assert cap.pro_forma_locked_cash_cand_ccy == Decimal("600000")
        assert cap.pro_forma_free_cash_cand_ccy == Decimal("404950")
        assert cap.cash_sufficient is True
        assert res_ok.is_blocking is False

        # Case B: Exact boundary 596,000 + 4,950 = 600,950 >= 600,000 (passes!).
        pf_edge_pass = _cash_only_portfolio(cash_inr=Decimal("596000"))
        res_edge_pass = assess_portfolio_compatibility(cand, ev, pf_edge_pass, snap)
        assert res_edge_pass.capital_margin_impact is not None
        assert res_edge_pass.capital_margin_impact.pro_forma_free_cash_cand_ccy == Decimal("950")
        assert res_edge_pass.is_blocking is False

        # Case C: Insufficient 594,000 + 4,950 = 598,950 < 600,000 -> BLOCKED_CASH_SHORTFALL
        pf_fail = _cash_only_portfolio(cash_inr=Decimal("594000"))
        res_fail = assess_portfolio_compatibility(cand, ev, pf_fail, snap)
        assert res_fail.compatibility_status == PortfolioCompatibilityStatus.BLOCKED_CASH_SHORTFALL
        assert RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL in res_fail.rejection_reasons
        assert res_fail.is_blocking is True

    def test_portfolio_recomputed_margin_offset_and_id_collision_handling(self) -> None:
        c_24300c = _contract("c_n_24300c", "NIFTY", "24300", OptionType.CALL)
        c_24000c = _contract("c_n_24000c", "NIFTY", "24000", OptionType.CALL)
        sched = _margin_schedule("INR")
        # Baseline already holds +2 contracts of c_n_24300c!
        op_exist = OptionPosition(
            position_id="op_exist_call",
            contract=c_24300c,
            direction=PositionDirection.LONG,
            quantity=Decimal("2"),
            entry_premium=Decimal("160"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        pf = Portfolio(
            portfolio_id="pf_offset",
            name="Margin Offset PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_long_24300",
                    portfolio_id="pf_offset",
                    position=op_exist,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1000000"), as_of=_T0),
            ),
        )
        # Candidate is a SHORT_STRANGLE selling -2 24300C and -2 24000P; baseline +2 24300C
        # nets the 24300C leg cleanly to 0, leaving only 24000P margin (positive offset!).
        c_24000p = _contract("c_n_24000p_off", "NIFTY", "24000", OptionType.PUT)
        _ = c_24000c
        cand, ev = _make_candidate_and_eval(
            candidate_id="strangle_24300",
            family=StrategyFamily.SHORT_STRANGLE,
            legs=(
                (
                    "short_call",
                    c_24300c,
                    PositionDirection.SHORT,
                    Decimal("2"),
                    Decimal("160"),
                    Decimal("20"),
                ),
                (
                    "short_put",
                    c_24000p,
                    PositionDirection.SHORT,
                    Decimal("2"),
                    Decimal("250"),
                    Decimal("20"),
                ),
            ),
            schedule=sched,
        )
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_n_24300c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_n_24000p_off",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        reg = VersionedMarginScheduleRegistry([sched])
        res = assess_portfolio_compatibility(cand, ev, pf, snap, margin_schedule=reg)
        cap = res.capital_margin_impact
        assert cap is not None
        assert cap.margin_basis == "PORTFOLIO_RECOMPUTED_SCHEDULE"
        assert cap.baseline_margin_cand_ccy == _ZERO
        assert cap.pro_forma_margin_cand_ccy is not None
        assert cap.pro_forma_margin_cand_ccy < cand.initial_margin_required
        assert cap.portfolio_margin_offset_cand_ccy > _ZERO

    def test_multi_currency_fx_and_local_cash_pooling_toggle(self) -> None:
        usd_asset = _asset("SPX", "SPX", "USD")
        c_spx = _contract("c_spx_5000c", "SPX", "5000", OptionType.CALL, mult="10", currency="USD")
        cand, ev = _make_candidate_and_eval(
            candidate_id="spx_lc",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c_spx, PositionDirection.LONG, Decimal("1"), Decimal("100"), Decimal("5")),
            ),
            spot=Decimal("5000"),
            schedule=_margin_schedule("USD"),
        )
        # Candidate CF0 = -(100*1*10 + 5) = -1,005 USD.
        # Portfolio has 1,000,000 INR + 200 USD (local USD short by 805 USD, base INR surplus).
        pf = _cash_only_portfolio(
            cash_inr=Decimal("1000000"),
            extra_cash=(
                PortfolioCashBalance(
                    currency="USD", amount=Decimal("200"), as_of=_T0, account_bucket="main_usd"
                ),
            ),
            assets=(_asset("NIFTY", "NIFTY", "INR"), usd_asset),
        )
        snap = _snapshot(
            assets=(("SPX", Decimal("5000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_spx_5000c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
            fx_quotes=(
                FxRateQuote(
                    base_currency="USD",
                    quote_currency="INR",
                    rate=Decimal("85"),
                    as_of=_T0,
                    quality_status=DataQualityStatus.VALID,
                    source="TEST_FX",
                ),
            ),
        )
        strict_pool = assess_portfolio_compatibility(
            cand, ev, pf, snap, PortfolioOverlayConfig(allow_cross_currency_cash_pooling=False)
        )
        assert (
            strict_pool.compatibility_status == PortfolioCompatibilityStatus.BLOCKED_CASH_SHORTFALL
        )
        assert strict_pool.capital_margin_impact is not None
        assert strict_pool.capital_margin_impact.sufficient_local_cash is False
        assert strict_pool.capital_margin_impact.sufficient_base_cash is True

        pooled = assess_portfolio_compatibility(
            cand, ev, pf, snap, PortfolioOverlayConfig(allow_cross_currency_cash_pooling=True)
        )
        assert pooled.is_blocking is False
        assert pooled.capital_margin_impact is not None
        assert pooled.capital_margin_impact.cash_sufficient is True
        assert pooled.pro_forma_exposure is not None
        assert "USD" in pooled.pro_forma_exposure.foreign_currency_exposure_shares


class TestStage125ConcentrationTailRiskStressAndTransitions:
    """Section 11C & 11D: Concentration, N=1 exemption, VaR/ES, Stress & Breach transitions."""

    def _two_asset_setup(
        self,
    ) -> tuple[Portfolio, PortfolioMarketSnapshot, OptionContract, OptionContract, OptionContract]:
        nifty = _asset("NIFTY", "NIFTY", "INR")
        bn = _asset("BANKNIFTY", "BANKNIFTY", "INR")
        c_n = _contract("c_n_24000c", "NIFTY", "24000", OptionType.CALL, mult="25", exp=_EXP1)
        c_n_p = _contract("c_n_24000p", "NIFTY", "24000", OptionType.PUT, mult="25", exp=_EXP1)
        c_bn = _contract("c_bn_50000c", "BANKNIFTY", "50000", OptionType.CALL, mult="15", exp=_EXP2)

        op_n = OptionPosition(
            position_id="op_n",
            contract=c_n,
            direction=PositionDirection.LONG,
            quantity=Decimal("2"),
            entry_premium=Decimal("300"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        pf = Portfolio(
            portfolio_id="pf_2asset",
            name="2-Asset PF",
            base_currency="INR",
            as_of=_T0,
            assets=(nifty, bn),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_n",
                    portfolio_id="pf_2asset",
                    position=op_n,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("2000000"), as_of=_T0),
            ),
        )
        t1 = Decimal("27") / Decimal("365")
        t2 = Decimal("55") / Decimal("365")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")), ("BANKNIFTY", Decimal("50000"))),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_n_24000c",
                    time_to_expiration=t1,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_n_24000p",
                    time_to_expiration=t1,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_bn_50000c",
                    time_to_expiration=t2,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.22"),
                ),
            ),
        )
        return pf, snap, c_n, c_n_p, c_bn

    def test_diversification_concentration_and_n1_hedging_exemption(self) -> None:
        pf, snap, c_n, c_n_p, c_bn = self._two_asset_setup()
        # Diversifying BANKNIFTY candidate reduces HHI from 1.0 down below 0.60!
        cand_bn, ev_bn = _make_candidate_and_eval(
            candidate_id="div_bn",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c_bn, PositionDirection.LONG, Decimal("2"), Decimal("500"), Decimal("30")),
            ),
            spot=Decimal("50000"),
            t_exp=Decimal("55") / Decimal("365"),
            iv=Decimal("0.22"),
        )
        cfg_conc = PortfolioOverlayConfig(
            max_single_underlying_notional_share=Decimal("0.70"),
            max_portfolio_hhi_concentration=Decimal("0.65"),
            asset_sectors={"NIFTY": "BROAD_INDEX", "BANKNIFTY": "BANKING"},
            max_sector_notional_share=Decimal("0.70"),
        )
        res_div = assess_portfolio_compatibility(cand_bn, ev_bn, pf, snap, cfg_conc)
        assert res_div.pro_forma_exposure is not None
        assert res_div.exposure_delta is not None
        assert res_div.exposure_delta.delta_hhi_notional < _ZERO
        assert res_div.compatibility_status == PortfolioCompatibilityStatus.DIVERSIFYING_ACCEPTABLE
        assert res_div.is_blocking is False
        assert res_div.pro_forma_exposure.sector_notional_shares is not None
        assert res_div.has_mitigated_breaches is True

        # Tighter 0.60 limit hits warning_utilization_ratio (0.85 * 0.60 = 0.51 <= 0.5556):
        cfg_warn = PortfolioOverlayConfig(max_single_underlying_notional_share=Decimal("0.60"))
        res_warn = assess_portfolio_compatibility(cand_bn, ev_bn, pf, snap, cfg_warn)
        assert res_warn.compatibility_status == PortfolioCompatibilityStatus.CONCENTRATION_WARNING
        assert res_warn.overall_limit_status == PortfolioConstraintStatus.WARNING
        assert res_warn.is_blocking is False

        # Missing sector taxonomy reported UNAVAILABLE cleanly (never fabricated)
        cfg_missing_sec = PortfolioOverlayConfig(max_sector_notional_share=Decimal("0.50"))
        res_unavail = assess_portfolio_compatibility(cand_bn, ev_bn, pf, snap, cfg_missing_sec)
        assert "max_sector_notional_share" in res_unavail.unavailable_checks

        # N=1 Hedging Exemption: buying a protective NIFTY Put reduces crash stress loss on N=1 PF
        cand_hedge, ev_hedge = _make_candidate_and_eval(
            candidate_id="hedge_put",
            family=StrategyFamily.LONG_PUT,
            legs=(
                (
                    "long_put",
                    c_n_p,
                    PositionDirection.LONG,
                    Decimal("2"),
                    Decimal("250"),
                    Decimal("20"),
                ),
            ),
        )
        cfg_n1 = PortfolioOverlayConfig(
            max_portfolio_hhi_concentration=Decimal("0.60"),
            max_single_underlying_notional_share=Decimal("0.60"),
            exempt_single_asset_hhi_when_hedging=True,
        )
        crash_n = PortfolioStressScenario(
            scenario_id="crash_n1",
            name="NIFTY Crash",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY"
                    ),
                    shock_value=Decimal("-0.10"),
                ),
            ),
        )
        res_ex = assess_portfolio_compatibility(
            cand_hedge, ev_hedge, pf, snap, cfg_n1, stress_scenarios=(crash_n,)
        )
        assert res_ex.pro_forma_exposure is not None
        assert res_ex.pro_forma_exposure.hhi_notional_concentration == Decimal("1")
        assert res_ex.is_blocking is False
        assert res_ex.compatibility_status == PortfolioCompatibilityStatus.CONCENTRATION_WARNING
        assert any(c.hedging_exemption_applied for c in res_ex.limit_checks)

        # Adding a long put WITHOUT stress/VaR evidence while expanding |vega| does NOT bypass HHI
        res_no_evid = assess_portfolio_compatibility(
            cand_hedge,
            ev_hedge,
            pf,
            snap,
            PortfolioOverlayConfig(
                max_portfolio_hhi_concentration=Decimal("0.60"),
                block_on_unchanged_existing_breach=True,
            ),
        )
        assert res_no_evid.is_blocking is True
        assert (
            res_no_evid.compatibility_status
            == PortfolioCompatibilityStatus.BLOCKED_CONCENTRATION_LIMIT
        )

        # Adding more NIFTY Call (risk-increasing) on N=1 enforces BLOCKED_CONCENTRATION_LIMIT:
        cand_more, ev_more = _make_candidate_and_eval(
            candidate_id="more_nifty",
            family=StrategyFamily.LONG_CALL,
            legs=(
                (
                    "long_call",
                    c_n,
                    PositionDirection.LONG,
                    Decimal("1"),
                    Decimal("300"),
                    Decimal("20"),
                ),
            ),
        )
        cfg_strict = PortfolioOverlayConfig(
            max_portfolio_hhi_concentration=Decimal("0.60"),
            block_on_unchanged_existing_breach=True,
        )
        res_more = assess_portfolio_compatibility(cand_more, ev_more, pf, snap, cfg_strict)
        assert res_more.is_blocking is True
        assert (
            res_more.compatibility_status
            == PortfolioCompatibilityStatus.BLOCKED_CONCENTRATION_LIMIT
        )
        assert RejectionReasonCode.PORTFOLIO_CONCENTRATION_BREACH in res_more.rejection_reasons

    def test_tail_risk_var_es_and_stress_and_greek_transitions(self) -> None:
        pf, snap, c_n, c_n_p, _ = self._two_asset_setup()
        fk_n = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY")
        fk_bn = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="BANKNIFTY")
        # Level observations (> 0) producing positive & negative daily log returns
        obs_dates = [_T0 - timedelta(days=20 - i) for i in range(21)]
        lvl_n = [
            Decimal("24000"),
            Decimal("23050"),
            Decimal("22400"),
            Decimal("21900"),
            Decimal("22100"),
            Decimal("22500"),
            Decimal("22300"),
            Decimal("22800"),
            Decimal("23100"),
            Decimal("22700"),
            Decimal("23400"),
            Decimal("23900"),
            Decimal("23600"),
            Decimal("24100"),
            Decimal("24500"),
            Decimal("24050"),
            Decimal("24400"),
            Decimal("24200"),
            Decimal("24600"),
            Decimal("24300"),
            Decimal("24000"),
        ]
        lvl_bn = [
            Decimal("50000"),
            Decimal("47900"),
            Decimal("46400"),
            Decimal("45200"),
            Decimal("45700"),
            Decimal("46600"),
            Decimal("46150"),
            Decimal("47300"),
            Decimal("48000"),
            Decimal("47100"),
            Decimal("48600"),
            Decimal("49700"),
            Decimal("49050"),
            Decimal("50150"),
            Decimal("51050"),
            Decimal("50000"),
            Decimal("50800"),
            Decimal("50350"),
            Decimal("51250"),
            Decimal("50600"),
            Decimal("50000"),
        ]
        aligned = align_risk_factor_observations(
            (
                RiskFactorObservationSeries(
                    factor_key=fk_n,
                    source="test-series",
                    observations=tuple(
                        RiskFactorObservation(
                            observed_at=ts,
                            value=val,
                            quality_status=DataQualityStatus.VALID,
                        )
                        for ts, val in zip(obs_dates, lvl_n, strict=True)
                    ),
                ),
                RiskFactorObservationSeries(
                    factor_key=fk_bn,
                    source="test-series",
                    observations=tuple(
                        RiskFactorObservation(
                            observed_at=ts,
                            value=val,
                            quality_status=DataQualityStatus.VALID,
                        )
                        for ts, val in zip(obs_dates, lvl_bn, strict=True)
                    ),
                ),
            ),
            policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
        )
        cov_spec = CovarianceMatrixSpec(
            factors=(fk_bn, fk_n),
            mean_vector=(_ZERO, _ZERO),
            covariance_matrix=(
                (Decimal("0.0484"), Decimal("0.0308")),
                (Decimal("0.0308"), Decimal("0.04")),
            ),
            correlation_matrix=(
                (_ONE, Decimal("0.7")),
                (Decimal("0.7"), _ONE),
            ),
            diagnostics=CovarianceDiagnostics(
                factor_count=2,
                min_variance=Decimal("0.04"),
                max_variance=Decimal("0.0484"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=_ZERO,
            ),
            assumptions=CalculationAssumptions(
                model_name="TEST_COV",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365)
        hist_cfg = PortfolioHistoricalVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=horizon,
            attribution=PortfolioAttributionConfig(granularities=(PortfolioComponentKind.ASSET,)),
        )
        param_cfg = PortfolioParametricVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=horizon,
            covariance_is_annualized=True,
        )
        mc_cfg = PortfolioMonteCarloConfig(
            num_paths=100,
            seed=42,
            confidence_level=Decimal("0.95"),
            horizon=horizon,
        )
        crash_scen = PortfolioStressScenario(
            scenario_id="crash_10",
            name="10% Crash",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=fk_n, shock_value=Decimal("-0.10")),
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.IMPLIED_VOL_CHANGE, target_id="NIFTY"
                    ),
                    shock_value=Decimal("0.10"),
                ),
            ),
            assumptions=StressScenarioAssumptions(allow_unused_factors=True),
        )

        # Protective Long Put reduces VaR, ES, and crash stress loss!
        cand_put, ev_put = _make_candidate_and_eval(
            candidate_id="prot_put",
            family=StrategyFamily.LONG_PUT,
            legs=(
                (
                    "long_put",
                    c_n_p,
                    PositionDirection.LONG,
                    Decimal("2"),
                    Decimal("250"),
                    Decimal("20"),
                ),
            ),
        )
        res_multi = assess_portfolio_compatibility(
            cand_put,
            ev_put,
            pf,
            snap,
            PortfolioOverlayConfig(preferred_risk_methodology=RiskMethodology.MONTE_CARLO),
            aligned_returns=aligned,
            covariance_spec=cov_spec,
            historical_var_config=hist_cfg,
            parametric_var_config=param_cfg,
            monte_carlo_config=mc_cfg,
            stress_scenarios=(crash_scen,),
        )
        assert res_multi.primary_tail_risk_methodology == RiskMethodology.MONTE_CARLO
        assert RiskMethodology.HISTORICAL_SIMULATION in res_multi.tail_risk_by_method
        assert RiskMethodology.PARAMETRIC_DELTA_NORMAL in res_multi.tail_risk_by_method
        assert (
            res_multi.tail_risk_by_method[RiskMethodology.HISTORICAL_SIMULATION].incremental_es_base
            < _ZERO
        )
        assert res_multi.stress_impact is not None
        assert res_multi.stress_impact.incremental_worst_stress_loss_base < _ZERO
        assert (
            res_multi.compatibility_status == PortfolioCompatibilityStatus.DIVERSIFYING_ACCEPTABLE
        )

        # Tight stress loss limit blocks risk-increasing long call!
        cand_call, ev_call = _make_candidate_and_eval(
            candidate_id="add_call",
            family=StrategyFamily.LONG_CALL,
            legs=(
                (
                    "long_call",
                    c_n,
                    PositionDirection.LONG,
                    Decimal("3"),
                    Decimal("300"),
                    Decimal("20"),
                ),
            ),
        )
        cfg_block_stress = PortfolioOverlayConfig(
            max_portfolio_stress_loss_base=Decimal("10000"),
            max_portfolio_es_base=Decimal("9999999"),
            preferred_risk_methodology=RiskMethodology.HISTORICAL_SIMULATION,
        )
        res_st_block = assess_portfolio_compatibility(
            cand_call,
            ev_call,
            pf,
            snap,
            cfg_block_stress,
            aligned_returns=aligned,
            historical_var_config=hist_cfg,
            stress_scenarios=(crash_scen,),
        )
        assert res_st_block.compatibility_status == PortfolioCompatibilityStatus.BLOCKED_STRESS_LOSS
        assert RejectionReasonCode.PORTFOLIO_STRESS_BREACH in res_st_block.rejection_reasons
        assert res_st_block.is_blocking is True

        # Tight ES limit blocks long call with BLOCKED_VAR_ES_LIMIT!
        cfg_block_es = PortfolioOverlayConfig(max_portfolio_es_base=Decimal("1000"))
        res_es_block = assess_portfolio_compatibility(
            cand_call,
            ev_call,
            pf,
            snap,
            cfg_block_es,
            aligned_returns=aligned,
            historical_var_config=hist_cfg,
        )
        assert (
            res_es_block.compatibility_status == PortfolioCompatibilityStatus.BLOCKED_VAR_ES_LIMIT
        )
        assert RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH in res_es_block.rejection_reasons

        # Pre-existing Greek breach: baseline |dollar_delta| > 100k; call WORSENS vs put REDUCES.
        cfg_greek = PortfolioOverlayConfig(max_abs_dollar_delta_base=Decimal("100000"))
        res_worsen = assess_portfolio_compatibility(cand_call, ev_call, pf, snap, cfg_greek)
        assert res_worsen.compatibility_status == PortfolioCompatibilityStatus.BLOCKED_GREEK_LIMIT
        assert res_worsen.has_preexisting_breaches is True
        assert res_worsen.has_worsened_breaches is True
        assert res_worsen.is_blocking is True

        res_reduce = assess_portfolio_compatibility(cand_put, ev_put, pf, snap, cfg_greek)
        assert res_reduce.has_preexisting_breaches is True
        assert res_reduce.has_mitigated_breaches is True
        assert res_reduce.is_blocking is False

    def test_cash_only_baseline_with_strict_stress_and_decimal_trap_isolation(self) -> None:
        c_n = _contract("c_n_24000c", "NIFTY", "24000", OptionType.CALL, mult="25", exp=_EXP1)
        cand, ev = _make_candidate_and_eval(
            candidate_id="lc_cash",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c_n, PositionDirection.LONG, Decimal("1"), Decimal("300"), Decimal("20")),
            ),
        )
        pf = _cash_only_portfolio(cash_inr=Decimal("1000000"))
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_n_24000c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        fk_n = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY")
        strict_scen = PortfolioStressScenario(
            scenario_id="crash_strict",
            name="Strict Crash",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(StressFactorShock(factor=fk_n, shock_value=Decimal("-0.10")),),
            assumptions=StressScenarioAssumptions(allow_unused_factors=False),
        )

        # Enable strict Decimal traps globally outside call to prove complete context isolation
        with decimal.localcontext() as trap_ctx:
            trap_ctx.prec = 18
            trap_ctx.traps[decimal.FloatOperation] = True
            trap_ctx.traps[decimal.Inexact] = True
            trap_ctx.traps[decimal.Rounded] = True
            res = assess_portfolio_compatibility(
                cand, ev, pf, snap, stress_scenarios=(strict_scen,)
            )
            assert res.stress_impact is not None
            assert res.stress_impact.baseline_worst_stress_loss_base == _ZERO
            assert res.stress_impact.pro_forma_worst_stress_loss_base > _ZERO

    def test_batch_determinism_order_invariance_and_resource_limits(self) -> None:
        c1 = _contract("c_n_24000c", "NIFTY", "24000", OptionType.CALL)
        c2 = _contract("c_n_24300c", "NIFTY", "24300", OptionType.CALL)
        cand1, ev1 = _make_candidate_and_eval(
            candidate_id="cand_b",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c1, PositionDirection.LONG, Decimal("1"), Decimal("300"), Decimal("20")),
            ),
        )
        cand2, ev2 = _make_candidate_and_eval(
            candidate_id="cand_a",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c2, PositionDirection.LONG, Decimal("1"), Decimal("160"), Decimal("20")),
            ),
        )
        pf = _cash_only_portfolio(cash_inr=Decimal("1000000"))
        t1 = Decimal("27") / Decimal("365")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_n_24000c",
                    time_to_expiration=t1,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_n_24300c",
                    time_to_expiration=t1,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        b_fwd = assess_portfolio_compatibility_batch([cand1, cand2], [ev1, ev2], pf, snap)
        b_rev = assess_portfolio_compatibility_batch([cand2, cand1], [ev2, ev1], pf, snap)
        assert [a.candidate_id for a in b_fwd.assessments] == ["cand_a", "cand_b"]
        assert b_fwd.batch_checksum_sha256 == b_rev.batch_checksum_sha256
        assert b_fwd.research_only is True
        assert b_fwd.live_trading_authorized is False

        with pytest.raises(StrategyResourceLimitError, match="max_batch_candidates"):
            assess_portfolio_compatibility_batch(
                [cand1, cand2],
                [ev1, ev2],
                pf,
                snap,
                PortfolioOverlayConfig(max_batch_candidates=1),
            )


class TestStage125Audit1RemediationsAndEdgeCases:
    """Round 1 audit regressions & coverage completeness tests."""

    def test_cash_lower_bound_transitions_and_decimal_trap_isolation(self) -> None:
        c_put = _contract("c_n_24000p_lb", "NIFTY", "24000", OptionType.PUT)
        # Credit call/put? Use BULL_PUT_SPREAD or LONG_PUT? Use credit SHORT_STRANGLE or LONG_PUT!
        # Credit spread vs reserved cash: baseline free = -20k, net credit > spread margin
        c_sp_240 = _contract("c_bps_24000p", "NIFTY", "24000", OptionType.PUT)
        c_sp_239 = _contract("c_bps_23900p", "NIFTY", "23900", OptionType.PUT)
        # Max loss = 100*25 = 2,500; net credit = 250*25 = 6,250 - 50 fee = +6,200 CF0.
        # Margin = 2,500 < CF0 (6,200) -> net free cash INCREASES by +3,700!
        cand_cred, ev_cred = _make_candidate_and_eval(
            candidate_id="bps_cred",
            family=StrategyFamily.BULL_PUT_SPREAD,
            legs=(
                (
                    "short_p",
                    c_sp_240,
                    PositionDirection.SHORT,
                    Decimal("1"),
                    Decimal("400"),
                    Decimal("25"),
                ),
                (
                    "long_p",
                    c_sp_239,
                    PositionDirection.LONG,
                    Decimal("1"),
                    Decimal("150"),
                    Decimal("25"),
                ),
            ),
            spread_groups=((("c_bps_24000p", "c_bps_23900p"), Decimal("2500")),),
        )
        t_exp = Decimal("27") / Decimal("365")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_bps_24000p",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_bps_23900p",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        # 1) Baseline free = -20,000; pro_forma free = -16,300 (REDUCES_EXISTING_BREACH)
        pf_shortfall = _cash_only_portfolio(cash_inr=Decimal("50000"))
        cfg_red = PortfolioOverlayConfig(
            existing_reserved_cash_by_currency={"INR": Decimal("70000")},
            min_free_cash_ratio_to_equity=Decimal("0.10"),
            block_on_unchanged_existing_breach=True,
        )
        with decimal.localcontext() as trap_ctx:
            trap_ctx.prec = 18
            trap_ctx.traps[decimal.Inexact] = True
            trap_ctx.traps[decimal.Rounded] = True
            res_red = assess_portfolio_compatibility(
                cand_cred,
                ev_cred,
                pf_shortfall,
                snap,
                cfg_red,
                margin_schedule=_margin_schedule("INR"),
            )
        checks_by_name = {c.limit_name: c for c in res_red.limit_checks}
        assert (
            checks_by_name["local_currency_free_cash_non_negative"].transition
            == PortfolioBreachTransition.REDUCES_EXISTING_BREACH
        )
        assert checks_by_name["local_currency_free_cash_non_negative"].blocks_candidate is False
        assert (
            checks_by_name["min_free_cash_base"].transition
            == PortfolioBreachTransition.REDUCES_EXISTING_BREACH
        )
        assert checks_by_name["min_free_cash_base"].blocks_candidate is False
        assert (
            checks_by_name["min_free_cash_ratio_to_equity"].transition
            == PortfolioBreachTransition.REDUCES_EXISTING_BREACH
        )
        assert checks_by_name["min_free_cash_ratio_to_equity"].blocks_candidate is False
        assert res_red.has_mitigated_breaches is True

        # 2) Baseline free = -1,000; pro_forma free = +2,700 -> RESOLVED_EXISTING_BREACH!
        pf_res = _cash_only_portfolio(cash_inr=Decimal("69000"))
        res_resolved = assess_portfolio_compatibility(
            cand_cred,
            ev_cred,
            pf_res,
            snap,
            PortfolioOverlayConfig(existing_reserved_cash_by_currency={"INR": Decimal("70000")}),
            margin_schedule=_margin_schedule("INR"),
        )
        c_res = {c.limit_name: c for c in res_resolved.limit_checks}
        assert (
            c_res["local_currency_free_cash_non_negative"].transition
            == PortfolioBreachTransition.RESOLVED_EXISTING_BREACH
        )
        assert res_resolved.is_blocking is False

        # 3) Baseline free = -20,000; zero-change debit? Use unchanged test via zero delta on Greek:
        _ = c_put

    def test_shared_contract_spread_cap_isolation_preserves_naked_short_margin(self) -> None:
        c1 = _contract("c_sc_24000c", "NIFTY", "24000", OptionType.CALL)
        c2 = _contract("c_sc_24300c", "NIFTY", "24300", OptionType.CALL)
        sched = _margin_schedule("INR")
        op_short = OptionPosition(
            position_id="op_exist_naked",
            contract=c2,
            direction=PositionDirection.SHORT,
            quantity=Decimal("2"),
            entry_premium=Decimal("160"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        pf = Portfolio(
            portfolio_id="pf_shared_short",
            name="Shared Short PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_exist_naked",
                    portfolio_id="pf_shared_short",
                    position=op_short,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("2000000"), as_of=_T0),
            ),
        )
        cand, ev = _make_candidate_and_eval(
            candidate_id="bcs_shared",
            family=StrategyFamily.BULL_CALL_SPREAD,
            legs=(
                ("long", c1, PositionDirection.LONG, Decimal("2"), Decimal("300"), Decimal("20")),
                ("short", c2, PositionDirection.SHORT, Decimal("2"), Decimal("160"), Decimal("20")),
            ),
            spread_groups=((("c_sc_24000c", "c_sc_24300c"), Decimal("0")),),
            schedule=sched,
        )
        t_exp = Decimal("27") / Decimal("365")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_sc_24000c",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_sc_24300c",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        res = assess_portfolio_compatibility(cand, ev, pf, snap, margin_schedule=sched)
        cap = res.capital_margin_impact
        assert cap is not None
        assert cap.baseline_margin_cand_ccy is not None and cap.baseline_margin_cand_ccy > _ZERO
        assert cap.pro_forma_margin_cand_ccy is not None
        assert cap.pro_forma_margin_cand_ccy >= cap.baseline_margin_cand_ccy
        assert any("SHARED_CONTRACT_SPREAD_CAP_ISOLATED" in w for w in res.warnings)

    def test_existing_csp_no_double_count_and_csp_closing_long_put(self) -> None:
        c_p_exist = _contract("c_csp_23500p", "NIFTY", "23500", OptionType.PUT)
        c_p_new = _contract("c_csp_24000p", "NIFTY", "24000", OptionType.PUT)
        sched = _margin_schedule("INR")
        op_csp = OptionPosition(
            position_id="op_csp_exist",
            contract=c_p_exist,
            direction=PositionDirection.SHORT,
            quantity=Decimal("1"),
            entry_premium=Decimal("100"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        # Baseline holds 1 existing CSP (23500*25 = 587,500 reserved) + 2,000,000 total cash
        pf = Portfolio(
            portfolio_id="pf_csp_exist",
            name="Existing CSP PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_csp_exist",
                    portfolio_id="pf_csp_exist",
                    position=op_csp,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("2000000"), as_of=_T0),
            ),
        )
        cand, ev = _make_candidate_and_eval(
            candidate_id="csp_second",
            family=StrategyFamily.CASH_SECURED_PUT,
            legs=(
                (
                    "short_put",
                    c_p_new,
                    PositionDirection.SHORT,
                    Decimal("1"),
                    Decimal("200"),
                    Decimal("50"),
                ),
            ),
            schedule=sched,
        )
        t_exp = Decimal("27") / Decimal("365")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_csp_23500p",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_csp_24000p",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        cfg = PortfolioOverlayConfig(
            existing_reserved_cash_by_currency={"INR": Decimal("587500")},
            existing_csp_contract_ids=("c_csp_23500p",),
        )
        res = assess_portfolio_compatibility(cand, ev, pf, snap, cfg, margin_schedule=sched)
        cap = res.capital_margin_impact
        assert cap is not None
        # Baseline margin excludes existing CSP short-put margin -> no double count with 587,500
        assert cap.baseline_margin_cand_ccy == _ZERO
        assert cap.baseline_locked_cash_cand_ccy == Decimal("587500")
        assert cap.incremental_locked_cash_cand_ccy == Decimal("600000")
        assert cap.pro_forma_locked_cash_cand_ccy == Decimal("1187500")

        # CSP candidate closing an existing +1 LONG_PUT of same contract -> 0 new lock
        op_lp = OptionPosition(
            position_id="op_lp_exist",
            contract=c_p_new,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("200"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        pf_lp = Portfolio(
            portfolio_id="pf_lp_close",
            name="Long Put PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_lp_exist",
                    portfolio_id="pf_lp_close",
                    position=op_lp,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("100000"), as_of=_T0),
            ),
        )
        res_close = assess_portfolio_compatibility(cand, ev, pf_lp, snap, margin_schedule=sched)
        assert res_close.capital_margin_impact is not None
        assert res_close.capital_margin_impact.csp_gross_collateral_cand_ccy == _ZERO
        assert res_close.capital_margin_impact.incremental_locked_cash_cand_ccy == _ZERO
        assert res_close.is_blocking is False

    def test_zero_negative_equity_and_zero_limit_no_999_sentinel(self) -> None:
        c_n = _contract("c_z_24000c", "NIFTY", "24000", OptionType.CALL)
        # Portfolio has negative equity: cash = -500,000, long call worth < 500,000!
        op_lc = OptionPosition(
            position_id="op_neg_eq",
            contract=c_n,
            direction=PositionDirection.LONG,
            quantity=Decimal("1"),
            entry_premium=Decimal("300"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        pf_insolv = Portfolio(
            portfolio_id="pf_insolv",
            name="Insolvent PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_neg_eq",
                    portfolio_id="pf_insolv",
                    position=op_lc,
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("-500000"), as_of=_T0),
            ),
        )
        cand, ev = _make_candidate_and_eval(
            candidate_id="add_lc_insolv",
            family=StrategyFamily.LONG_CALL,
            legs=(
                ("long", c_n, PositionDirection.LONG, Decimal("1"), Decimal("300"), Decimal("20")),
            ),
        )
        t_exp = Decimal("27") / Decimal("365")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_z_24000c",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        # Even with cap > 999 (e.g. 1500), non-positive equity must BREACH with None ratio value!
        cfg_insolv = PortfolioOverlayConfig(
            max_abs_dollar_delta_to_equity_ratio=Decimal("1500"),
            max_gross_notional_to_equity_ratio=Decimal("1500"),
            block_on_unchanged_existing_breach=True,
        )
        res_insolv = assess_portfolio_compatibility(cand, ev, pf_insolv, snap, cfg_insolv)
        chk_map = {c.limit_name: c for c in res_insolv.limit_checks}
        assert (
            chk_map["max_gross_notional_to_equity_ratio"].status == PortfolioConstraintStatus.BREACH
        )
        assert chk_map["max_gross_notional_to_equity_ratio"].pro_forma_value is None
        assert chk_map["max_gross_notional_to_equity_ratio"].blocks_candidate is True

        # Limit = 0 with pro_forma == 0 -> PASS (NOT WARNING!)
        c_atm = _contract("c_atm_z", "NIFTY", "24000", OptionType.CALL)
        cand_z, ev_z = _make_candidate_and_eval(
            candidate_id="cand_z",
            family=StrategyFamily.LONG_CALL,
            legs=(
                (
                    "long",
                    c_atm,
                    PositionDirection.LONG,
                    Decimal("1"),
                    Decimal("300"),
                    Decimal("20"),
                ),
            ),
        )
        pf_cash = _cash_only_portfolio(cash_inr=Decimal("1000000"))
        snap_z = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_atm_z",
                    time_to_expiration=t_exp,
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        res_z = assess_portfolio_compatibility(
            cand_z,
            ev_z,
            pf_cash,
            snap_z,
            PortfolioOverlayConfig(max_positive_net_delta_base=Decimal("0")),
        )
        # Long call has positive delta -> NEW_BREACH; test max_negative_net_delta_base=0 (PASS)
        res_z2 = assess_portfolio_compatibility(
            cand_z,
            ev_z,
            pf_cash,
            snap_z,
            PortfolioOverlayConfig(max_negative_net_delta_base=Decimal("0")),
        )
        c_neg = {c.limit_name: c for c in res_z2.limit_checks}["max_negative_net_delta_base"]
        assert c_neg.status == PortfolioConstraintStatus.PASS
        assert c_neg.pro_forma_value == _ZERO
        assert res_z.is_blocking is True

    def test_inactive_holdings_calendar_expiries_fallback_warning_and_json_roundtrip(self) -> None:
        nifty = _asset("NIFTY", "NIFTY", "INR")
        bn = _asset("BANKNIFTY", "BANKNIFTY", "INR")
        c_closed = _contract("c_closed_24000c", "NIFTY", "24000", OptionType.CALL)
        c_cal_1 = _contract(
            "c_cal_near", "BANKNIFTY", "50000", OptionType.CALL, mult="15", exp=_EXP1
        )
        c_cal_2 = _contract(
            "c_cal_far", "BANKNIFTY", "50000", OptionType.CALL, mult="15", exp=_EXP2
        )

        pf = Portfolio(
            portfolio_id="pf_cal_inact",
            name="Inactive + Calendar PF",
            base_currency="INR",
            as_of=_T0,
            assets=(nifty,),  # BANKNIFTY intentionally NOT pre-registered; auto-registered!
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_closed_n",
                    portfolio_id="pf_cal_inact",
                    position=OptionPosition(
                        position_id="op_closed_n",
                        contract=c_closed,
                        direction=PositionDirection.LONG,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("200"),
                        transaction_cost=_ZERO,
                        currency="INR",
                        created_at=_T_OPEN,
                    ),
                    lifecycle_status=PortfolioPositionStatus.CLOSED,
                    opened_at=_T_OPEN,
                    closed_at=_T0 - timedelta(days=1),
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1500000"), as_of=_T0),
            ),
        )
        cand_cal, ev_cal = _make_candidate_and_eval(
            candidate_id="cal_bn",
            family=StrategyFamily.CALENDAR_SPREAD,
            legs=(
                (
                    "near_short",
                    c_cal_1,
                    PositionDirection.SHORT,
                    Decimal("1"),
                    Decimal("400"),
                    Decimal("20"),
                ),
                (
                    "far_long",
                    c_cal_2,
                    PositionDirection.LONG,
                    Decimal("1"),
                    Decimal("650"),
                    Decimal("20"),
                ),
            ),
            spot=Decimal("50000"),
            t_exp=Decimal("27") / Decimal("365"),
            schedule=_margin_schedule("INR"),
        )
        snap = _snapshot(
            assets=(("BANKNIFTY", Decimal("50000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_cal_near",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_cal_far",
                    time_to_expiration=Decimal("55") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        fk_bn = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="BANKNIFTY")
        cov_bn = CovarianceMatrixSpec(
            factors=(fk_bn,),
            mean_vector=(_ZERO,),
            covariance_matrix=((Decimal("0.04"),),),
            correlation_matrix=((_ONE,),),
            diagnostics=CovarianceDiagnostics(
                factor_count=1,
                min_variance=Decimal("0.04"),
                max_variance=Decimal("0.04"),
                zero_variance_factor_count=0,
                symmetry_max_abs_diff=_ZERO,
            ),
            assumptions=CalculationAssumptions(
                model_name="BN_COV",
                day_count_convention="ACT_365",
                compounding_convention="CONTINUOUS",
                volatility_convention="ANNUALIZED",
            ),
        )
        horizon = RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365)
        cfg = PortfolioOverlayConfig(
            preferred_risk_methodology=RiskMethodology.HISTORICAL_SIMULATION,  # uncomputed!
            use_conservative_max_tail_risk=True,
            max_expiry_bucket_notional_share=Decimal("0.60"),
            max_single_underlying_es_share=Decimal("0.80"),
            require_tail_risk_when_limits_configured=True,
        )
        res = assess_portfolio_compatibility(
            cand_cal,
            ev_cal,
            pf,
            snap,
            cfg,
            covariance_spec=cov_bn,
            parametric_var_config=PortfolioParametricVarConfig(
                confidence_level=Decimal("0.95"),
                horizon=horizon,
                covariance_is_annualized=True,
            ),
            monte_carlo_config=PortfolioMonteCarloConfig(
                num_paths=100,
                seed=9,
                confidence_level=Decimal("0.95"),
                horizon=horizon,
            ),
            candidate_asset=bn,
        )
        assert res.pro_forma_exposure is not None
        assert len(res.pro_forma_exposure.expiry_bucket_shares) == 2
        assert res.pro_forma_exposure.expiry_bucket_shares[_EXP1.isoformat()] == Decimal("0.5")
        assert any("preferred_risk_methodology" in w for w in res.warnings)
        es_share_chk = {c.limit_name: c for c in res.limit_checks}["max_single_underlying_es_share"]
        assert es_share_chk.status == PortfolioConstraintStatus.BREACH
        assert es_share_chk.pro_forma_value == Decimal("1")
        assert res.is_blocking is True

        res_unavail = assess_portfolio_compatibility(
            cand_cal,
            ev_cal,
            pf,
            snap,
            cfg,
            candidate_asset=bn,
        )
        assert "max_single_underlying_es_share" in res_unavail.unavailable_checks
        assert res_unavail.is_blocking is True

        # JSON round-trip test for PortfolioImpactAssessment & PortfolioImpactBatchResult & Config
        dumped = res.model_dump(mode="json")
        reloaded = PortfolioImpactAssessment.model_validate(dumped)
        assert reloaded == res
        cfg_reloaded = PortfolioOverlayConfig.model_validate(cfg.model_dump(mode="json"))
        assert cfg_reloaded == cfg

        # Missing reserved currency FX error check
        with pytest.raises(StrategyPortfolioError, match="without an FX rate"):
            assess_portfolio_compatibility(
                cand_cal,
                ev_cal,
                pf,
                snap,
                PortfolioOverlayConfig(existing_reserved_cash_by_currency={"EUR": Decimal("100")}),
                candidate_asset=bn,
            )

        # Unchanged pre-existing breach blocking toggle + non-empty baseline strict stress
        pf_two = Portfolio(
            portfolio_id="pf_two_strict",
            name="NIFTY Existing PF",
            base_currency="INR",
            as_of=_T0,
            assets=(nifty, bn),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_n_act",
                    portfolio_id="pf_two_strict",
                    position=OptionPosition(
                        position_id="op_n_act",
                        contract=c_closed,
                        direction=PositionDirection.LONG,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("300"),
                        transaction_cost=_ZERO,
                        currency="INR",
                        created_at=_T_OPEN,
                    ),
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1000000"), as_of=_T0),
            ),
        )
        snap_two = _snapshot(
            assets=(("NIFTY", Decimal("24000")), ("BANKNIFTY", Decimal("50000"))),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_closed_24000c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_cal_near",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_cal_far",
                    time_to_expiration=Decimal("55") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )
        strict_multi = PortfolioStressScenario(
            scenario_id="strict_2asset",
            name="Strict Multi Crash",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(
                    factor=RiskFactorKey(
                        factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY"
                    ),
                    shock_value=Decimal("-0.10"),
                ),
                StressFactorShock(factor=fk_bn, shock_value=Decimal("-0.10")),
            ),
            assumptions=StressScenarioAssumptions(allow_unused_factors=False),
        )
        res_multi_strict = assess_portfolio_compatibility(
            cand_cal, ev_cal, pf_two, snap_two, stress_scenarios=(strict_multi,)
        )
        assert res_multi_strict.stress_impact is not None
        assert res_multi_strict.stress_impact.scenario_count == 1

        # Exact UNCHANGED_EXISTING_BREACH blocking toggle verification
        from strategy.portfolio_overlay import (
            _evaluate_lower_bound_limit,
            _evaluate_upper_bound_limit,
        )

        ub_allow = _evaluate_upper_bound_limit(
            limit_name="max_abs_dollar_delta_base",
            category="GREEK",
            limit_value=Decimal("100"),
            baseline_value=Decimal("150"),
            pro_forma_value=Decimal("150"),
            warning_ratio=Decimal("0.85"),
            rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
            block_on_unchanged_existing_breach=False,
        )
        ub_block = _evaluate_upper_bound_limit(
            limit_name="max_abs_dollar_delta_base",
            category="GREEK",
            limit_value=Decimal("100"),
            baseline_value=Decimal("150"),
            pro_forma_value=Decimal("150"),
            warning_ratio=Decimal("0.85"),
            rejection_code=RejectionReasonCode.PORTFOLIO_GREEK_BREACH,
            block_on_unchanged_existing_breach=True,
        )
        lb_allow = _evaluate_lower_bound_limit(
            limit_name="min_free_cash_base",
            category="CASH_MARGIN",
            limit_value=Decimal("1000"),
            baseline_value=Decimal("500"),
            pro_forma_value=Decimal("500"),
            rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
            block_on_unchanged_existing_breach=False,
            detail_label="Free base cash",
        )
        lb_block = _evaluate_lower_bound_limit(
            limit_name="min_free_cash_base",
            category="CASH_MARGIN",
            limit_value=Decimal("1000"),
            baseline_value=Decimal("500"),
            pro_forma_value=Decimal("500"),
            rejection_code=RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL,
            block_on_unchanged_existing_breach=True,
            detail_label="Free base cash",
        )
        assert ub_allow.transition == PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
        assert ub_allow.blocks_candidate is False
        assert ub_block.transition == PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
        assert ub_block.blocks_candidate is True
        assert lb_allow.transition == PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
        assert lb_allow.blocks_candidate is False
        assert lb_block.transition == PortfolioBreachTransition.UNCHANGED_EXISTING_BREACH
        assert lb_block.blocks_candidate is True


class TestStage125Audit2RemediationsAndMarginOverlap:
    """Audit Round 2 regressions: overlapping spreads/CSPs, foreign spreads, scale & lows."""

    def test_overlapping_existing_spread_groups_and_naked_or_spread_candidates(self) -> None:
        c_24000p = _contract("c_ov_24000p", "NIFTY", "24000", OptionType.PUT)
        c_23500p = _contract("c_ov_23500p", "NIFTY", "23500", OptionType.PUT)
        c_23000p = _contract("c_ov_23000p", "NIFTY", "23000", OptionType.PUT)
        c_24500c = _contract("c_ov_24500c", "NIFTY", "24500", OptionType.CALL)
        sched = _margin_schedule("INR")

        pf_spread = Portfolio(
            portfolio_id="pf_ov_sp",
            name="Existing Spread PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_sp_s",
                    portfolio_id="pf_ov_sp",
                    position=OptionPosition(
                        position_id="op_sp_s",
                        contract=c_24000p,
                        direction=PositionDirection.SHORT,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("250"),
                        transaction_cost=_ZERO,
                        currency="INR",
                        created_at=_T_OPEN,
                    ),
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp_sp_l",
                    portfolio_id="pf_ov_sp",
                    position=OptionPosition(
                        position_id="op_sp_l",
                        contract=c_23500p,
                        direction=PositionDirection.LONG,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("100"),
                        transaction_cost=_ZERO,
                        currency="INR",
                        created_at=_T_OPEN,
                    ),
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1000000"), as_of=_T0),
            ),
        )
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=tuple(
                LegMarketContext(
                    contract_id=cid,
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                )
                for cid in ("c_ov_24000p", "c_ov_23500p", "c_ov_23000p", "c_ov_24500c")
            ),
        )
        cfg = PortfolioOverlayConfig(
            existing_spread_groups=((("c_ov_24000p", "c_ov_23500p"), Decimal("12500")),)
        )

        # 1) Candidate adds SHORT_STRANGLE sharing c_ov_24000p: must NOT absorb under spread cap!
        cand_strangle, ev_strangle = _make_candidate_and_eval(
            candidate_id="str_ov",
            family=StrategyFamily.SHORT_STRANGLE,
            legs=(
                ("sp", c_24000p, PositionDirection.SHORT, Decimal("1"), Decimal("250"), _ZERO),
                ("sc", c_24500c, PositionDirection.SHORT, Decimal("1"), Decimal("120"), _ZERO),
            ),
            schedule=sched,
        )
        res_str = assess_portfolio_compatibility(
            cand_strangle, ev_strangle, pf_spread, snap, cfg, margin_schedule=sched
        )
        assert res_str.capital_margin_impact is not None
        assert res_str.capital_margin_impact.baseline_margin_cand_ccy == Decimal("12500")
        assert (
            res_str.capital_margin_impact.incremental_margin_cand_ccy
            == cand_strangle.initial_margin_required
        )
        assert any("SHARED_CONTRACT_SPREAD_CAP_ISOLATED" in w for w in res_str.warnings)

        # 2) Candidate adds BULL_PUT_SPREAD sharing c_ov_24000p: must NOT crash with duplicate cid!
        cand_bps, ev_bps = _make_candidate_and_eval(
            candidate_id="bps_ov",
            family=StrategyFamily.BULL_PUT_SPREAD,
            legs=(
                ("sp", c_24000p, PositionDirection.SHORT, Decimal("1"), Decimal("250"), _ZERO),
                ("lp", c_23000p, PositionDirection.LONG, Decimal("1"), Decimal("70"), _ZERO),
            ),
            schedule=sched,
            spread_groups=((("c_ov_24000p", "c_ov_23000p"), Decimal("25000")),),
        )
        res_bps = assess_portfolio_compatibility(
            cand_bps, ev_bps, pf_spread, snap, cfg, margin_schedule=sched
        )
        assert res_bps.capital_margin_impact is not None
        assert res_bps.capital_margin_impact.baseline_margin_cand_ccy == Decimal("12500")
        assert res_bps.capital_margin_impact.pro_forma_margin_cand_ccy == Decimal("37500")
        assert res_bps.capital_margin_impact.incremental_margin_cand_ccy == Decimal("25000")

    def test_csp_and_existing_short_or_csp_same_contract_no_wipe_or_double_count(self) -> None:
        c_put = _contract("c_csp_ov_p", "NIFTY", "24000", OptionType.PUT)
        c_call = _contract("c_csp_ov_c", "NIFTY", "24500", OptionType.CALL)
        sched = _margin_schedule("INR")
        snap = _snapshot(
            assets=(("NIFTY", Decimal("24000")),),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_csp_ov_p",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_csp_ov_c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
        )

        # Case 1: Baseline has NAKED -1 c_csp_ov_p (90,000 margin); new CSP -1 adds 600,000 lock.
        pf_naked = Portfolio(
            portfolio_id="pf_naked",
            name="Naked Short Put PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_nak",
                    portfolio_id="pf_naked",
                    position=OptionPosition(
                        position_id="op_nak",
                        contract=c_put,
                        direction=PositionDirection.SHORT,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("200"),
                        transaction_cost=_ZERO,
                        currency="INR",
                        created_at=_T_OPEN,
                    ),
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1500000"), as_of=_T0),
            ),
        )
        cand_csp, ev_csp = _make_candidate_and_eval(
            candidate_id="csp_same",
            family=StrategyFamily.CASH_SECURED_PUT,
            legs=(("sp", c_put, PositionDirection.SHORT, Decimal("1"), Decimal("200"), _ZERO),),
            schedule=sched,
        )
        res_1 = assess_portfolio_compatibility(
            cand_csp, ev_csp, pf_naked, snap, margin_schedule=sched
        )
        cap_1 = res_1.capital_margin_impact
        assert cap_1 is not None
        assert cap_1.baseline_margin_cand_ccy == Decimal("90000")
        assert cap_1.pro_forma_margin_cand_ccy == Decimal("90000")
        assert cap_1.csp_gross_collateral_cand_ccy == Decimal("600000")
        assert cap_1.pro_forma_locked_cash_cand_ccy == Decimal("690000")

        # Case 2: Baseline has existing CSP (reserved=600,000); new SHORT_STRANGLE on same c_put
        # must still pay full short-put margin on its new strangle put leg!
        res_2 = assess_portfolio_compatibility(
            *_make_candidate_and_eval(
                candidate_id="str_same_csp",
                family=StrategyFamily.SHORT_STRANGLE,
                legs=(
                    ("sp", c_put, PositionDirection.SHORT, Decimal("1"), Decimal("200"), _ZERO),
                    ("sc", c_call, PositionDirection.SHORT, Decimal("1"), Decimal("120"), _ZERO),
                ),
                schedule=sched,
            ),
            pf_naked,
            snap,
            PortfolioOverlayConfig(
                existing_csp_contract_ids=("c_csp_ov_p",),
                existing_reserved_cash_by_currency={"INR": Decimal("600000")},
            ),
            margin_schedule=sched,
        )
        cap_2 = res_2.capital_margin_impact
        assert cap_2 is not None
        assert cap_2.baseline_margin_cand_ccy == _ZERO
        assert cap_2.incremental_margin_cand_ccy > Decimal("90000")
        assert cap_2.pro_forma_margin_cand_ccy is not None
        assert (
            cap_2.pro_forma_locked_cash_cand_ccy
            == Decimal("600000") + cap_2.pro_forma_margin_cand_ccy
        )

        # Case 3: Baseline strategy metadata=CASH_SECURED_PUT with reserved=0; new CSP on same cid
        # must NOT double-charge short-put margin on top of csp_gross.
        op_ex_csp = OptionPosition(
            position_id="op_ex_csp",
            contract=c_put,
            direction=PositionDirection.SHORT,
            quantity=Decimal("1"),
            entry_premium=Decimal("200"),
            transaction_cost=_ZERO,
            currency="INR",
            created_at=_T_OPEN,
        )
        st_csp = Strategy(
            strategy_id="st_ex_csp",
            name="Existing CSP",
            legs=(
                StrategyLeg(
                    contract=c_put,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("1"),
                    entry_premium=Decimal("200"),
                    transaction_cost=_ZERO,
                ),
            ),
            created_at=_T_OPEN,
            metadata={"family": StrategyFamily.CASH_SECURED_PUT.value},
        )
        pf_meta_csp = Portfolio(
            portfolio_id="pf_meta_csp",
            name="Meta CSP PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"),),
            strategies=(
                PortfolioStrategy(
                    portfolio_strategy_id="ps_ex_csp",
                    portfolio_id="pf_meta_csp",
                    strategy=st_csp,
                    member_positions=(
                        PortfolioPosition(
                            portfolio_position_id="pp_ex_csp",
                            portfolio_id="pf_meta_csp",
                            position=op_ex_csp,
                            parent_strategy_id="ps_ex_csp",
                            opened_at=_T_OPEN,
                        ),
                    ),
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1500000"), as_of=_T0),
            ),
        )
        res_3 = assess_portfolio_compatibility(
            cand_csp, ev_csp, pf_meta_csp, snap, margin_schedule=sched
        )
        assert res_3.capital_margin_impact is not None
        assert res_3.capital_margin_impact.incremental_margin_cand_ccy == _ZERO
        assert res_3.capital_margin_impact.incremental_locked_cash_cand_ccy == Decimal("600000")
        assert res_3.capital_margin_impact.pro_forma_locked_cash_cand_ccy == Decimal("690000")

    def test_foreign_currency_spread_groups_large_portfolio_tolerance_and_audit2b_lows(
        self,
    ) -> None:
        usd_asset = _asset("SPX", "SPX", "USD")
        c_u1 = _contract("c_u_5000p", "SPX", "5000", OptionType.PUT, mult="10", currency="USD")
        c_u2 = _contract("c_u_4900p", "SPX", "4900", OptionType.PUT, mult="10", currency="USD")
        c_inr = _contract("c_n_f_24000c", "NIFTY", "24000", OptionType.CALL)

        pf_fx = Portfolio(
            portfolio_id="pf_fx_sp",
            name="Foreign Spread PF",
            base_currency="INR",
            as_of=_T0,
            assets=(_asset("NIFTY", "NIFTY", "INR"), usd_asset),
            standalone_positions=(
                PortfolioPosition(
                    portfolio_position_id="pp_u1",
                    portfolio_id="pf_fx_sp",
                    position=OptionPosition(
                        position_id="op_u1",
                        contract=c_u1,
                        direction=PositionDirection.SHORT,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("150"),
                        transaction_cost=_ZERO,
                        currency="USD",
                        created_at=_T_OPEN,
                    ),
                    opened_at=_T_OPEN,
                ),
                PortfolioPosition(
                    portfolio_position_id="pp_u2",
                    portfolio_id="pf_fx_sp",
                    position=OptionPosition(
                        position_id="op_u2",
                        contract=c_u2,
                        direction=PositionDirection.LONG,
                        quantity=Decimal("1"),
                        entry_premium=Decimal("50"),
                        transaction_cost=_ZERO,
                        currency="USD",
                        created_at=_T_OPEN,
                    ),
                    opened_at=_T_OPEN,
                ),
            ),
            cash_balances=(
                PortfolioCashBalance(currency="INR", amount=Decimal("1000000000000"), as_of=_T0),
                PortfolioCashBalance(currency="USD", amount=Decimal("1000000000"), as_of=_T0),
            ),
        )
        snap_fx = _snapshot(
            assets=(("NIFTY", Decimal("24000")), ("SPX", Decimal("5000"))),
            leg_contexts=(
                LegMarketContext(
                    contract_id="c_u_5000p",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_u_4900p",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.05"),
                    volatility=Decimal("0.20"),
                ),
                LegMarketContext(
                    contract_id="c_n_f_24000c",
                    time_to_expiration=Decimal("27") / Decimal("365"),
                    risk_free_rate=Decimal("0.06"),
                    volatility=Decimal("0.20"),
                ),
            ),
            fx_quotes=(
                FxRateQuote(
                    base_currency="USD",
                    quote_currency="INR",
                    rate=Decimal("85.123456789123456789"),
                    as_of=_T0,
                    quality_status=DataQualityStatus.VALID,
                    source="TEST_FX",
                ),
            ),
        )
        cand_i, ev_i = _make_candidate_and_eval(
            candidate_id="inr_lc_fx",
            family=StrategyFamily.LONG_CALL,
            legs=(("lc", c_inr, PositionDirection.LONG, Decimal("1"), Decimal("300"), _ZERO),),
            schedule=_margin_schedule("INR"),
        )
        cfg_fx = PortfolioOverlayConfig(
            existing_spread_groups=((("c_u_5000p", "c_u_4900p"), Decimal("1000")),),
            margin_schedules_by_currency={
                "INR": _margin_schedule("INR"),
                "USD": _margin_schedule("USD"),
            },
            max_single_underlying_notional_share=Decimal("0.90"),
            max_currency_exposure_share=Decimal("0.50"),
            max_incremental_margin_to_equity_ratio=Decimal("0.10"),
            block_on_concentration_breach=False,
        )
        res_fx = assess_portfolio_compatibility(cand_i, ev_i, pf_fx, snap_fx, cfg_fx)
        cap_fx = res_fx.capital_margin_impact
        assert cap_fx is not None
        # Foreign spread cap (1000 USD * 85.1234...) applied + 1e12 scale tolerance passes cleanly!
        assert abs(
            cap_fx.baseline_locked_cash_base - Decimal("1000") * Decimal("85.123456789123456789")
        ) < Decimal("1e-12")
        # Non-blocking concentration breach emits CONCENTRATION_WARNING, is_blocking=False
        assert res_fx.is_blocking is False
        assert res_fx.compatibility_status == PortfolioCompatibilityStatus.CONCENTRATION_WARNING
        chks = {c.limit_name: c for c in res_fx.limit_checks}
        assert "max_currency_exposure_share" in chks
        assert "max_incremental_margin_to_equity_ratio" in chks
        assert chks["max_single_underlying_notional_share"].hedging_exemption_applied is False

        # Large-scale PortfolioTailRiskMethodImpact tolerance check
        tail_big = PortfolioTailRiskMethodImpact(
            methodology=RiskMethodology.PARAMETRIC_DELTA_NORMAL,
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            baseline_var_base=Decimal("1000000000000.000000000000000000000000"),
            pro_forma_var_base=Decimal("1000000000000.000000000000000000000000"),
            incremental_var_base=_ZERO,
            baseline_es_base=Decimal("999999999999.9999999999999999"),
            pro_forma_es_base=Decimal("999999999999.9999999999999999"),
            incremental_es_base=_ZERO,
            is_risk_reducing_on_es=False,
        )
        assert tail_big.baseline_es_base > _ZERO

        # Batch without baseline portfolio emits NOT_ASSESSED_NO_PORTFOLIO deterministically
        batch_none = assess_portfolio_compatibility_batch([cand_i], [ev_i], None)
        assert batch_none.assessed_count == 1
        assert batch_none.blocked_count == 0
        assert batch_none.assessments[0].portfolio_assessed is False
        assert (
            batch_none.assessments[0].compatibility_status
            == PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO
        )

        assert isinstance(cap_fx, PortfolioCapitalMarginImpact)
