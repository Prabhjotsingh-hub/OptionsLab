"""Unit tests for Stage 12.3 Strategy Universe & Stage 12.3 domain contracts."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from backtesting.accounting.margin import compute_margin_requirement
from backtesting.accounting.models import MarginScheduleConfig, PositionSnapshot
from backtesting.execution.enums import BrokeragePricingKind, FeeChargeBasis, OrderSide, OrderType
from backtesting.execution.fees import VersionedFeeSchedule, calculate_transaction_costs
from backtesting.execution.liquidity import evaluate_quote_liquidity
from backtesting.execution.models import ExecutionPolicyConfig
from backtesting.execution.pricing import price_order_against_quote
from core.enums import (
    AssetCategory,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    PortfolioPositionStatus,
    PositionDirection,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.models.strategy import Strategy, StrategyLeg
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalOptionQuote
from ml.validation.enums import EmpiricalValidationStatus
from strategy.enums import (
    EpistemicOriginTag,
    ExpirySelectionMode,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    MarketContextStatus,
    OperatingMode,
    PayoffRiskProfile,
    RejectionReasonCode,
    StrategyFamily,
    StrategySupportLevel,
    StrikeSelectionMode,
)
from strategy.exceptions import (
    StrategyConstructionError,
    StrategyDataProvenanceError,
    StrategyValidationError,
)
from strategy.models import (
    CandidateGenerationResult,
    CashSecuredPutCollateralSpec,
    ExpirySelectionConfig,
    MarketContextSnapshot,
    ProvenanceAttestation,
    RecommendationEligibilityResult,
    StrategyArchetypeSpec,
    StrategyCandidateSpec,
    StrategyGenerationConfig,
    StrategyLegSpec,
    StrategyLegTemplate,
    StrikeSelectionConfig,
)
from strategy.universe import (
    STRATEGY_CAPABILITY_REGISTRY,
    STRATEGY_UNIVERSE_VERSION,
    check_strategy_family_eligibility,
    get_strategy_archetype,
    list_strategy_archetypes,
    list_supported_strategy_families,
)

_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP = date(2026, 5, 28)
_SHA = "c" * 64


def _asset(category: AssetCategory = AssetCategory.INDEX) -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=category,
        exchange="NSE",
        currency="INR",
    )


def _context(category: AssetCategory = AssetCategory.INDEX) -> MarketContextSnapshot:
    return MarketContextSnapshot(
        context_id="ctx_u_1",
        as_of_utc=_T0,
        observed_at_utc=_T0,
        available_at_utc=_T0,
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        underlying_asset=_asset(category),
        spot_price=Decimal("24000"),
        risk_free_rate=Decimal("0.065"),
        session_status=TradingSessionStatus.REGULAR,
        underlying_quality_status=DataQualityStatus.VALID,
        option_chain_digest_sha256=_SHA,
        context_status=MarketContextStatus.VALID_OBSERVED,
        eligibility=RecommendationEligibilityResult(
            is_eligible_for_recommendation_generation=True,
            is_eligible_for_live_mode=True,
        ),
        provenance=ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        ),
        context_checksum_sha256=_SHA,
    )


def _leg_spec(
    *,
    role: str = "short_put",
    opt_type: OptionType = OptionType.PUT,
    direction: PositionDirection = PositionDirection.SHORT,
    strike: str = "23500",
    cid: str = "NIFTY28MAY2623500PE",
    multiplier: str = "75",
    quantity: str = "1",
) -> tuple[StrategyLegSpec, StrategyLeg, MarginScheduleConfig]:
    contract = OptionContract(
        contract_id=cid,
        underlying_asset_id="NIFTY",
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=_EXP,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal(multiplier),
        currency="INR",
    )
    hq = HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal("120.00"),
        ask=Decimal("122.00"),
        bid_size=Decimal("50"),
        ask_size=Decimal("50"),
        last_price=Decimal("121.00"),
        volume=Decimal("1000"),
        open_interest=Decimal("5000"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(source="nse_l1", data_origin=DataOrigin.OBSERVED),
    )
    policy = ExecutionPolicyConfig()
    side = OrderSide.BUY if direction == PositionDirection.LONG else OrderSide.SELL
    qty = Decimal(quantity)
    liq = evaluate_quote_liquidity(
        quote=hq,
        quote_grade=HistoricalDataGrade.GOLD,
        side=side,
        requested_quantity=qty,
        policy=policy,
    )
    pricing = price_order_against_quote(
        quote=hq,
        quote_grade=HistoricalDataGrade.GOLD,
        side=side,
        order_type=OrderType.MARKET,
        limit_price=None,
        fill_quantity=qty,
        liquidity=liq,
        tick_size=Decimal("0.05"),
        policy=policy,
    )
    assert pricing.accepted and pricing.pricing is not None
    f_sched = VersionedFeeSchedule(
        schedule_id="fee_nse_fo_2026",
        jurisdiction="INDIA",
        exchange="NSE",
        segment="NSE_FO",
        currency="INR",
        effective_from_date=date(2026, 1, 1),
        authoritative_source_references=("test_nse_fo_2026",),
        brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
        brokerage_value=Decimal("20"),
        exchange_txn_rate_on_premium=Decimal("0.0005"),
        clearing_charge_rate_on_premium=Decimal("0"),
        stt_sell_rate_on_premium=Decimal("0.001"),
        stt_exercise_rate_on_settlement=Decimal("0.00125"),
        sebi_turnover_rate=Decimal("0.000001"),
        ipft_rate_on_premium=Decimal("0"),
        stamp_duty_buy_rate_on_premium=Decimal("0.00003"),
        gst_rate=Decimal("0.18"),
        other_statutory_rate_on_premium=Decimal("0"),
        strict_require_all_components=True,
    )
    m_sched = MarginScheduleConfig(
        schedule_id="margin_nse_fo_2026",
        exchange="NSE",
        segment="NSE_FO",
        currency="INR",
        effective_from_date=date(2026, 1, 1),
        authoritative_or_research_label="test_margin_model",
        short_option_initial_spot_notional_pct=Decimal("0.15"),
        short_option_maintenance_pct=Decimal("0.12"),
        short_otm_floor_pct=Decimal("0.05"),
    )
    px_fill = pricing.pricing.rounded_fill_price
    fees = calculate_transaction_costs(
        schedule=f_sched,
        trade_date=_T0.date(),
        side=side,
        currency="INR",
        premium_turnover=px_fill * Decimal(multiplier) * qty,
        filled_quantity=qty,
        fee_basis=FeeChargeBasis.OPTION_TURNOVER_TRADE,
    )
    leg_spec = StrategyLegSpec(
        role=role,
        instrument_id=cid,
        contract_id=cid,
        underlying_asset_id="NIFTY",
        option_type=opt_type,
        direction=direction,
        strike_price=Decimal(strike),
        expiration_date=_EXP,
        quantity=qty,
        multiplier=Decimal(multiplier),
        lot_size=Decimal(multiplier),
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        currency="INR",
        contract=contract,
        quote_source="nse_l1",
        quote_origin=DataOrigin.OBSERVED,
        epistemic_origin=EpistemicOriginTag.OBSERVED_L1,
        quote_grade=HistoricalDataGrade.GOLD,
        data_quality=DataQualityStatus.VALID,
        bid=hq.bid,
        ask=hq.ask,
        mid_price=hq.mid_price,
        last_price=hq.last_price,
        quote_timestamp_utc=_T0,
        liquidity_evaluation=liq,
        entry_pricing=pricing.pricing,
        entry_transaction_cost=fees,
        executable_entry_price=px_fill,
    )
    sleg = StrategyLeg(
        contract=contract,
        direction=direction,
        quantity=qty,
        entry_premium=px_fill,
        transaction_cost=fees.total_charges,
    )
    return leg_spec, sleg, m_sched


def test_capability_registry_completeness_and_limitations() -> None:
    assert STRATEGY_UNIVERSE_VERSION == "1.0.0"
    assert set(STRATEGY_CAPABILITY_REGISTRY) == set(StrategyFamily)

    full = [
        s
        for s in STRATEGY_CAPABILITY_REGISTRY.values()
        if s.support_level == StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY
    ]
    cond = [
        s
        for s in STRATEGY_CAPABILITY_REGISTRY.values()
        if s.support_level == StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY
    ]
    unsup = [
        s
        for s in STRATEGY_CAPABILITY_REGISTRY.values()
        if s.support_level == StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG
    ]
    assert len(full) == 13
    assert {s.family for s in cond} == {
        StrategyFamily.CALENDAR_SPREAD,
        StrategyFamily.DIAGONAL_SPREAD,
    }
    assert {s.family for s in unsup} == {
        StrategyFamily.COVERED_CALL,
        StrategyFamily.PROTECTIVE_PUT,
    }
    for cal_fam in (StrategyFamily.CALENDAR_SPREAD, StrategyFamily.DIAGONAL_SPREAD):
        spec = get_strategy_archetype(cal_fam)
        assert spec.requires_same_expiry is False
        assert any("T_front" in lim for lim in spec.limitations)

    assert StrategyFamily.COVERED_CALL not in list_supported_strategy_families()
    assert StrategyFamily.CALENDAR_SPREAD in list_supported_strategy_families(
        include_conditional=True
    )
    assert StrategyFamily.CALENDAR_SPREAD not in list_supported_strategy_families(
        include_conditional=False
    )
    assert len(list_strategy_archetypes(include_unsupported=True)) == 17

    with pytest.raises(StrategyValidationError):
        get_strategy_archetype("COVERED_CALL")  # type: ignore[arg-type]


def test_strategy_family_eligibility_and_unsupported_blocking() -> None:
    ctx = _context()
    cfg = StrategyGenerationConfig(
        allowed_families=tuple(StrategyFamily),
        available_capital_budget=Decimal("5000000"),
        max_risk_per_trade=Decimal("2000000"),
        default_segment="NSE_FO",
        default_tick_size=Decimal("0.05"),
    )

    for unsup in (StrategyFamily.COVERED_CALL, StrategyFamily.PROTECTIVE_PUT):
        ok, rej = check_strategy_family_eligibility(unsup, context=ctx, generation_config=cfg)
        assert ok is False and rej is not None
        assert rej.reason_code == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY

    for undef in (StrategyFamily.SHORT_STRADDLE, StrategyFamily.SHORT_STRANGLE):
        ok, rej = check_strategy_family_eligibility(undef, context=ctx, generation_config=cfg)
        assert ok is False and rej is not None
        assert rej.reason_code == RejectionReasonCode.UNDEFINED_RISK_BLOCKED

    cfg_undef = cfg.model_copy(
        update={"allow_undefined_risk": True, "allow_conditional_horizon_strategies": False}
    )
    ok_short, _ = check_strategy_family_eligibility(
        StrategyFamily.SHORT_STRADDLE, context=ctx, generation_config=cfg_undef
    )
    assert ok_short is True
    ok_cal, rej_cal = check_strategy_family_eligibility(
        StrategyFamily.CALENDAR_SPREAD, context=ctx, generation_config=cfg_undef
    )
    assert ok_cal is False and rej_cal is not None
    assert rej_cal.reason_code == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY

    # FX asset rejected cleanly for equity/index/ETF option archetypes
    ok_fx, rej_fx = check_strategy_family_eligibility(
        StrategyFamily.LONG_CALL, context=_context(AssetCategory.FX), generation_config=cfg
    )
    assert ok_fx is False and rej_fx is not None
    assert rej_fx.reason_code == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY


def test_leg_spec_csp_collateral_config_and_candidate_invariants() -> None:
    leg_spec, sleg, m_sched = _leg_spec()
    assert leg_spec.settlement_type == SettlementType.CASH
    assert leg_spec.multiplier == Decimal("75")
    with pytest.raises(ValidationError):
        leg_spec.strike_price = Decimal("24000")  # type: ignore[misc]

    # Contract vs leg field mismatch rejected
    with pytest.raises(StrategyConstructionError):
        StrategyLegSpec(
            **{
                **leg_spec.__dict__,
                "strike_price": Decimal("23600"),
            }
        )

    # Exact strike config requires exact_strikes; float rejected
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrikeSelectionConfig(mode=StrikeSelectionMode.EXACT_STRIKE)
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrikeSelectionConfig(
            mode=StrikeSelectionMode.EXACT_STRIKE,
            exact_strikes=(24000.0,),  # type: ignore[arg-type]
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        ExpirySelectionConfig(mode=ExpirySelectionMode.EXACT_EXPIRY)
    with pytest.raises((StrategyValidationError, ValidationError)):
        ExpirySelectionConfig(min_dte_days=30, max_dte_days=10)
    with pytest.raises(StrategyConstructionError):
        StrategyGenerationConfig(
            allowed_families=(StrategyFamily.CASH_SECURED_PUT,),
            available_capital_budget=Decimal("100000"),
            existing_reserved_cash=Decimal("150000"),
            max_risk_per_trade=Decimal("100000"),
        )

    # CashSecuredPutCollateralSpec algebraic parity
    notional = Decimal("23500") * Decimal("1") * Decimal("75")
    net_cf = sleg.net_initial_cash_flow
    zero_loss = notional - net_cf
    csp = CashSecuredPutCollateralSpec(
        contract_id=leg_spec.contract_id,
        strike_price=leg_spec.strike_price,
        quantity=leg_spec.quantity,
        multiplier=leg_spec.multiplier,
        contract_notional=notional,
        gross_collateral_required=notional,
        existing_reserved_cash=Decimal("200000"),
        available_eligible_cash=Decimal("2000000"),
        net_entry_cash_flow=net_cf,
        capital_required=zero_loss,
        max_loss_at_zero=zero_loss,
        collateral_sufficiency_verified=True,
    )
    assert csp.gross_collateral_required == Decimal("1762500")
    assert csp.capital_required == zero_loss

    # Rejects naked margin attempt < K*q*m - net_entry_cash_flow
    with pytest.raises(StrategyConstructionError):
        CashSecuredPutCollateralSpec(
            contract_id=leg_spec.contract_id,
            strike_price=leg_spec.strike_price,
            quantity=leg_spec.quantity,
            multiplier=leg_spec.multiplier,
            contract_notional=notional,
            gross_collateral_required=notional,
            existing_reserved_cash=Decimal("0"),
            available_eligible_cash=Decimal("2000000"),
            net_entry_cash_flow=net_cf,
            capital_required=Decimal("300000"),
            max_loss_at_zero=zero_loss,
            collateral_sufficiency_verified=True,
        )

    # StrategyCandidateSpec rejects missing csp_collateral on CSP or live_trading_authorized=True
    strat = Strategy(
        strategy_id="s_csp_1",
        name="CSP Test",
        legs=(sleg,),
        created_at=_T0,
    )
    pos = PositionSnapshot(
        canonical_instrument_id=leg_spec.contract_id,
        underlying_id="NIFTY",
        currency="INR",
        option_type=OptionType.PUT,
        strike_price=leg_spec.strike_price,
        expiration_date=_EXP,
        settlement_type=SettlementType.CASH,
        contract_multiplier=leg_spec.multiplier,
        net_quantity=Decimal("-1"),
        long_quantity=Decimal("0"),
        short_quantity=Decimal("1"),
        status=PortfolioPositionStatus.OPEN,
    )
    msnap = compute_margin_requirement(
        schedule=m_sched,
        positions=[pos],
        underlying_spots={"NIFTY": Decimal("24000")},
        cash_balance=Decimal("2000000"),
        equity=Decimal("2000000"),
        as_of_utc=_T0,
    )
    cand = StrategyCandidateSpec(
        candidate_id="cand_csp_1",
        family=StrategyFamily.CASH_SECURED_PUT,
        support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
        risk_profile=PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
        strategy=strat,
        leg_specs=(leg_spec,),
        csp_collateral=csp,
        evaluation_horizon_days=27,
        liquidity_status=LiquidityAssessmentStatus.PASS_L1_DEPTH,
        margin_status=MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET,
        net_initial_cash_flow=strat.net_initial_cash_flow,
        total_entry_transaction_cost=strat.total_transaction_cost,
        estimated_entry_slippage_cost=Decimal("75"),
        initial_margin_required=msnap.initial_margin,
        capital_required=zero_loss,
        margin_snapshot=msnap,
        selection_method="NEAREST_ELIGIBLE",
        data_origins=(EpistemicOriginTag.OBSERVED_L1,),
        is_synthetic=False,
    )
    assert cand.research_only is True and cand.live_trading_authorized is False

    with pytest.raises(StrategyDataProvenanceError):
        StrategyCandidateSpec(**{**cand.__dict__, "live_trading_authorized": True})

    # Unused imports exercised cleanly via dummy archetype invariant check
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyArchetypeSpec(
            family=StrategyFamily.COVERED_CALL,
            support_level=StrategySupportLevel.UNSUPPORTED_REQUIRES_UNDERLYING_LEG,
            risk_profile=PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
            min_legs=2,
            max_legs=2,
            requires_same_expiry=True,
            requires_underlying_leg=False,
            strike_relationship="bad",
            expiry_relationship="bad",
            supported_asset_categories=(AssetCategory.INDEX,),
            compatible_regimes=(),
            rejection_conditions=(),
            limitations=("missing requires_underlying_leg",),
        )
    # Check CandidateGenerationResult invariant mismatches rejected
    with pytest.raises((StrategyValidationError, ValidationError)):
        CandidateGenerationResult(
            generation_id="gen_bad",
            universe_version="1.0.0",
            as_of_utc=_T0,
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            market_context_id="ctx_u_1",
            market_context_checksum_sha256=_SHA,
            option_chain_checksum_sha256=_SHA,
            generation_config_checksum_sha256=_SHA,
            result_checksum_sha256=_SHA,
            selection_method="NEAREST_ELIGIBLE",
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            candidates=(cand,),
            generated_candidate_count=0,
            rejection_count=0,
            is_complete=True,
            was_truncated_by_resource_limit=False,
        )


def test_audit_1a_registry_models_and_eligibility_regressions() -> None:
    # 1. Assert all 17 STRATEGY_CAPABILITY_REGISTRY specs & templates
    expected_margin_required = {
        StrategyFamily.CASH_SECURED_PUT,
        StrategyFamily.BULL_PUT_SPREAD,
        StrategyFamily.BEAR_CALL_SPREAD,
        StrategyFamily.SHORT_STRADDLE,
        StrategyFamily.SHORT_STRANGLE,
        StrategyFamily.IRON_CONDOR,
        StrategyFamily.IRON_BUTTERFLY,
        StrategyFamily.CALENDAR_SPREAD,
        StrategyFamily.DIAGONAL_SPREAD,
        StrategyFamily.COVERED_CALL,
    }
    for fam in StrategyFamily:
        spec = get_strategy_archetype(fam)
        assert spec.family == fam
        assert spec.requires_margin_model is (fam in expected_margin_required)
        assert spec.requires_same_underlying is True
        assert set(spec.supported_settlement_types) == {
            SettlementType.CASH,
            SettlementType.PHYSICAL,
        }
        assert len({t.role for t in spec.leg_templates}) == len(spec.leg_templates)
    ib_spec = get_strategy_archetype(StrategyFamily.IRON_BUTTERFLY)
    assert [t.strike_slot for t in ib_spec.leg_templates] == [0, 1, 1, 2]
    assert [t.direction for t in ib_spec.leg_templates] == [
        PositionDirection.LONG,
        PositionDirection.SHORT,
        PositionDirection.SHORT,
        PositionDirection.LONG,
    ]
    assert get_strategy_archetype(StrategyFamily.BULL_CALL_SPREAD).max_legs == 2
    assert get_strategy_archetype(StrategyFamily.IRON_CONDOR).max_legs == 4
    assert get_strategy_archetype(StrategyFamily.CASH_SECURED_PUT).risk_profile == (
        PayoffRiskProfile.CASH_SECURED_DOWNSIDE
    )

    # 2. M2: Non-bool rejected on list_strategy_archetypes & list_supported_strategy_families
    with pytest.raises(StrategyValidationError):
        list_strategy_archetypes(include_unsupported="false")  # type: ignore[arg-type]
    with pytest.raises(StrategyValidationError):
        list_strategy_archetypes(include_conditional=1)  # type: ignore[arg-type]
    with pytest.raises(StrategyValidationError):
        list_supported_strategy_families(include_conditional="yes")  # type: ignore[arg-type]

    # 3. M1: check_strategy_family_eligibility checks runtime types, allowed_families & blocked ctx
    ctx = _context()
    cfg_only_call = StrategyGenerationConfig(
        allowed_families=(StrategyFamily.LONG_CALL,),
        available_capital_budget=Decimal("5000000"),
        max_risk_per_trade=Decimal("2000000"),
    )
    with pytest.raises(StrategyValidationError):
        check_strategy_family_eligibility(
            StrategyFamily.LONG_CALL,
            context="not_ctx",  # type: ignore[arg-type]
            generation_config=cfg_only_call,
        )
    with pytest.raises(StrategyValidationError):
        check_strategy_family_eligibility(
            StrategyFamily.LONG_CALL,
            context=ctx,
            generation_config="not_cfg",  # type: ignore[arg-type]
        )
    ok_excluded, rej_excluded = check_strategy_family_eligibility(
        StrategyFamily.LONG_PUT, context=ctx, generation_config=cfg_only_call
    )
    assert not ok_excluded and rej_excluded is not None
    assert rej_excluded.reason_code == RejectionReasonCode.UNSUPPORTED_STRATEGY_FAMILY

    blocked_ctx = MarketContextSnapshot(
        **{
            **ctx.__dict__,
            "context_status": MarketContextStatus.BLOCKED_STALE_DATA,
            "eligibility": RecommendationEligibilityResult(
                is_eligible_for_recommendation_generation=False,
                is_eligible_for_live_mode=False,
            ),
        }
    )
    ok_blk, rej_blk = check_strategy_family_eligibility(
        StrategyFamily.LONG_CALL, context=blocked_ctx, generation_config=cfg_only_call
    )
    assert not ok_blk and rej_blk is not None
    assert rej_blk.reason_code == RejectionReasonCode.INVALID_MARKET_CONTEXT

    # 4. M4: StrategyArchetypeSpec validation guards
    base_spec = get_strategy_archetype(StrategyFamily.BULL_CALL_SPREAD)
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyArchetypeSpec(**{**base_spec.__dict__, "supported_asset_categories": ()})
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyArchetypeSpec(
            **{
                **base_spec.__dict__,
                "leg_templates": (
                    StrategyLegTemplate(
                        role="dup",
                        option_type=OptionType.CALL,
                        direction=PositionDirection.LONG,
                        strike_slot=0,
                        expiry_slot=0,
                    ),
                    StrategyLegTemplate(
                        role="dup",
                        option_type=OptionType.CALL,
                        direction=PositionDirection.SHORT,
                        strike_slot=1,
                        expiry_slot=0,
                    ),
                ),
            }
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyArchetypeSpec(
            **{
                **base_spec.__dict__,
                "support_level": StrategySupportLevel.CONDITIONALLY_SUPPORTED_HORIZON_ONLY,
            }
        )

    # 5. Scalar / date / datetime / extra="forbid" / config edge checks
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrikeSelectionConfig(max_strike_distance_pct=Decimal("NaN"))
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrikeSelectionConfig(
            mode=StrikeSelectionMode.RELATIVE_TO_SPOT_PCT, target_spot_offsets_pct=()
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrikeSelectionConfig(mode=StrikeSelectionMode.MONEYNESS_BAND)
    with pytest.raises((StrategyValidationError, ValidationError)):
        ExpirySelectionConfig(mode=ExpirySelectionMode.HORIZON_BOUNDED)
    with pytest.raises((StrategyValidationError, ValidationError)):
        ExpirySelectionConfig(
            mode=ExpirySelectionMode.EXACT_EXPIRY,
            exact_expiries=(datetime(2026, 5, 28, 0, 0, tzinfo=UTC),),
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            contract_quantity=Decimal("1.5"),
            available_capital_budget=Decimal("500000"),
            max_risk_per_trade=Decimal("500000"),
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            max_candidates_per_family=25,
            max_generated_candidates=10,
            available_capital_budget=Decimal("500000"),
            max_risk_per_trade=Decimal("500000"),
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            available_capital_budget=True,  # type: ignore[arg-type]
            max_risk_per_trade=Decimal("500000"),
        )
    with pytest.raises(ValidationError):
        StrategyGenerationConfig(
            allowed_families=(StrategyFamily.LONG_CALL,),
            available_capital_budget=Decimal("500000"),
            max_risk_per_trade=Decimal("500000"),
            unexpected_field=1,  # type: ignore[call-arg]
        )

    # 6. H3: StrategyLegSpec cross-field checks (currency, side, mid_price bounds, entry_pricing)
    leg_spec, sleg, m_sched = _leg_spec()
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyLegSpec(**{**leg_spec.__dict__, "quote_timestamp_utc": _T0.replace(tzinfo=None)})
    with pytest.raises(StrategyConstructionError):
        StrategyLegSpec(**{**leg_spec.__dict__, "mid_price": Decimal("999.00")})
    with pytest.raises(StrategyConstructionError):
        StrategyLegSpec(
            **{
                **leg_spec.__dict__,
                "entry_transaction_cost": leg_spec.entry_transaction_cost.model_copy(
                    update={"side": OrderSide.BUY}
                ),
            }
        )
    with pytest.raises(StrategyConstructionError):
        StrategyLegSpec(
            **{
                **leg_spec.__dict__,
                "entry_pricing": leg_spec.entry_pricing.model_copy(
                    update={"quote_grade": HistoricalDataGrade.SILVER}
                ),
            }
        )

    # 7. H1 & H2: StrategyCandidateSpec spread_groups & cross-field consistency
    strat = Strategy(strategy_id="s_csp_aud", name="CSP Aud", legs=(sleg,), created_at=_T0)
    pos = PositionSnapshot(
        canonical_instrument_id=leg_spec.contract_id,
        underlying_id="NIFTY",
        currency="INR",
        option_type=OptionType.PUT,
        strike_price=leg_spec.strike_price,
        expiration_date=_EXP,
        settlement_type=SettlementType.CASH,
        contract_multiplier=leg_spec.multiplier,
        net_quantity=Decimal("-1"),
        long_quantity=Decimal("0"),
        short_quantity=Decimal("1"),
        status=PortfolioPositionStatus.OPEN,
    )
    msnap = compute_margin_requirement(
        schedule=m_sched,
        positions=[pos],
        underlying_spots={"NIFTY": Decimal("24000")},
        cash_balance=Decimal("2000000"),
        equity=Decimal("2000000"),
        as_of_utc=_T0,
    )
    notional = Decimal("23500") * Decimal("75")
    zero_loss = notional - sleg.net_initial_cash_flow
    csp = CashSecuredPutCollateralSpec(
        contract_id=leg_spec.contract_id,
        strike_price=leg_spec.strike_price,
        quantity=leg_spec.quantity,
        multiplier=leg_spec.multiplier,
        contract_notional=notional,
        gross_collateral_required=notional,
        existing_reserved_cash=Decimal("0"),
        available_eligible_cash=Decimal("2000000"),
        net_entry_cash_flow=sleg.net_initial_cash_flow,
        capital_required=zero_loss,
        max_loss_at_zero=zero_loss,
        collateral_sufficiency_verified=True,
    )
    good_cand = StrategyCandidateSpec(
        candidate_id="cand_csp_aud",
        family=StrategyFamily.CASH_SECURED_PUT,
        support_level=StrategySupportLevel.FULLY_SUPPORTED_SAME_EXPIRY,
        risk_profile=PayoffRiskProfile.CASH_SECURED_DOWNSIDE,
        strategy=strat,
        leg_specs=(leg_spec,),
        csp_collateral=csp,
        evaluation_horizon_days=27,
        liquidity_status=LiquidityAssessmentStatus.PASS_L1_DEPTH,
        margin_status=MarginAssessmentStatus.WITHIN_CAPITAL_BUDGET,
        net_initial_cash_flow=strat.net_initial_cash_flow,
        total_entry_transaction_cost=strat.total_transaction_cost,
        estimated_entry_slippage_cost=Decimal("75"),
        initial_margin_required=msnap.initial_margin,
        capital_required=zero_loss,
        margin_snapshot=msnap,
        selection_method="NEAREST_ELIGIBLE",
        data_origins=(EpistemicOriginTag.OBSERVED_L1,),
        is_synthetic=False,
    )
    with pytest.raises((StrategyValidationError, StrategyConstructionError, ValidationError)):
        StrategyCandidateSpec(
            **{
                **good_cand.__dict__,
                "spread_groups": ((("UNKNOWN", "UNKNOWN", ""), -12.34),),
            }
        )
    with pytest.raises(StrategyConstructionError):
        StrategyCandidateSpec(**{**good_cand.__dict__, "net_initial_cash_flow": Decimal("999999")})
    with pytest.raises(StrategyConstructionError):
        StrategyCandidateSpec(
            **{**good_cand.__dict__, "initial_margin_required": Decimal("999999")}
        )
    with pytest.raises(StrategyConstructionError):
        StrategyCandidateSpec(
            **{
                **good_cand.__dict__,
                "risk_profile": PayoffRiskProfile.DEFINED_RISK_CREDIT,
            }
        )

    # 8. M3: CandidateGenerationResult synthetic propagation, LIVE rejection & duplicate IDs
    with pytest.raises((StrategyValidationError, ValidationError)):
        CandidateGenerationResult(
            generation_id="gen_dup",
            universe_version="1.0.0",
            as_of_utc=_T0,
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            market_context_id="ctx_u_1",
            market_context_checksum_sha256=_SHA,
            option_chain_checksum_sha256=_SHA,
            generation_config_checksum_sha256=_SHA,
            result_checksum_sha256=_SHA,
            selection_method="NEAREST_ELIGIBLE",
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            candidates=(good_cand, good_cand),
            combinations_examined=2,
            generated_candidate_count=2,
            rejection_count=0,
            is_complete=True,
            was_truncated_by_resource_limit=False,
        )
    with pytest.raises(StrategyDataProvenanceError):
        CandidateGenerationResult(
            generation_id="gen_live_syn",
            universe_version="1.0.0",
            as_of_utc=_T0,
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            market_context_id="ctx_u_1",
            market_context_checksum_sha256=_SHA,
            option_chain_checksum_sha256=_SHA,
            generation_config_checksum_sha256=_SHA,
            result_checksum_sha256=_SHA,
            selection_method="NEAREST_ELIGIBLE",
            data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
            is_synthetic=True,
            candidates=(),
            combinations_examined=0,
            generated_candidate_count=0,
            rejection_count=0,
            is_complete=True,
            was_truncated_by_resource_limit=False,
        )
