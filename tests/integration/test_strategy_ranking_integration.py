"""End-to-end integration test: Stages 12.2 -> 12.3 -> 12.4 -> 12.5 -> 12.6."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from core.covariance import align_risk_factor_observations
from core.enums import (
    AlignmentPolicy,
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    HorizonDayCount,
    OptionType,
    PortfolioComponentKind,
    PositionDirection,
    RiskFactorType,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.covariance import RiskFactorKey, RiskFactorObservation, RiskFactorObservationSeries
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    UnderlyingQuote,
)
from core.models.option import OptionContract
from core.models.portfolio import Portfolio, PortfolioCashBalance, PortfolioPosition
from core.models.portfolio_risk import (
    PortfolioAttributionConfig,
    PortfolioHistoricalVarConfig,
)
from core.models.portfolio_valuation import PortfolioAssetMarketInput, PortfolioMarketSnapshot
from core.models.position import OptionPosition
from core.models.risk import LegMarketContext, RiskHorizon
from core.pricing import calculate_bsm_price
from market_data.historical.calendars import build_nse_default_session_calendar
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from strategy.context import build_market_context
from strategy.enums import (
    CalibrationAvailabilityStatus,
    ExpirySelectionMode,
    OperatingMode,
    PortfolioCompatibilityStatus,
    RecommendationStatus,
    RejectionReasonCode,
    StrategyFamily,
    StrikeSelectionMode,
    WeightCalibrationStatus,
)
from strategy.evaluator import evaluate_strategy_candidates
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    ExpirySelectionConfig,
    PortfolioOverlayConfig,
    StrategyEvaluationConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrategyRankingAndSelectionResult,
    StrategyRankingConfig,
    StrikeSelectionConfig,
)
from strategy.portfolio_overlay import assess_portfolio_compatibility_batch
from strategy.ranking import rank_and_select_strategies


def test_end_to_end_pipeline_stages_12_2_through_12_6_synthetic_fixtures() -> None:
    """Verify full Stage 12.2->12.3->12.4->12.5->12.6 integration on synthetic NSE fixtures."""
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    spot = Decimal("24000")
    rate = Decimal("0.065")
    nifty = UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )
    banknifty = UnderlyingAsset(
        asset_id="BANKNIFTY",
        symbol="BANKNIFTY",
        display_name="NIFTY Bank Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )

    contracts: list[OptionContract] = []
    entries: list[OptionChainEntry] = []
    recs: list[CanonicalInstrumentRecord] = []
    tok = 90000
    tag = exp1.strftime("%d%b%y").upper()
    for opt_t in (OptionType.CALL, OptionType.PUT):
        sfx = "CE" if opt_t == OptionType.CALL else "PE"
        for k_str in ("23700", "24000", "24300"):
            tok += 1
            k = Decimal(k_str)
            cid = f"NIFTY{tag}{int(k)}{sfx}"
            con = OptionContract(
                contract_id=cid,
                underlying_asset_id="NIFTY",
                option_type=opt_t,
                strike_price=k,
                expiration_date=exp1,
                exercise_style=ExerciseStyle.EUROPEAN,
                settlement_type=SettlementType.CASH,
                multiplier=Decimal("25"),
                currency="INR",
            )
            theo = calculate_bsm_price(
                spot_price=spot,
                strike_price=k,
                time_to_expiration=Decimal("27") / Decimal("365"),
                risk_free_rate=rate,
                volatility=Decimal("0.18"),
                option_type=opt_t,
            ).theoretical_price
            mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
            contracts.append(con)
            entries.append(
                OptionChainEntry(
                    contract=con,
                    quote=MarketQuote(
                        instrument_id=cid,
                        bid=(mid - Decimal("2")).quantize(Decimal("0.05")),
                        ask=(mid + Decimal("2")).quantize(Decimal("0.05")),
                        last_price=mid,
                        currency="INR",
                        quote_timestamp=as_of,
                        quality_status=DataQualityStatus.VALID,
                        source="synthetic_chain_126",
                        bid_size=Decimal("200"),
                        ask_size=Decimal("200"),
                    ),
                    volume=Decimal("5000"),
                    open_interest=Decimal("50000"),
                )
            )
            recs.append(
                CanonicalInstrumentRecord(
                    exchange="NSE",
                    segment="NSE_FO",
                    instrument_key=cid,
                    exchange_token=str(tok),
                    trading_symbol=cid,
                    instrument_kind=InstrumentKind.OPTION,
                    underlying_symbol="NIFTY",
                    option_type=opt_t,
                    strike_price=k,
                    expiration_date=exp1,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    multiplier=Decimal("25"),
                    tick_size=Decimal("0.05"),
                    freeze_quantity=Decimal("50"),
                    currency="INR",
                    source_provider="synthetic_master_126",
                )
            )

    uq = UnderlyingQuote(
        asset=nifty,
        quote=MarketQuote(
            instrument_id="NIFTY",
            bid=spot - Decimal("1"),
            ask=spot + Decimal("1"),
            last_price=spot,
            currency="INR",
            quote_timestamp=as_of,
            quality_status=DataQualityStatus.VALID,
            source="synthetic_spot_126",
            bid_size=Decimal("1000"),
            ask_size=Decimal("1000"),
        ),
        volume=Decimal("500000"),
        retrieved_at=as_of,
        session_status=TradingSessionStatus.REGULAR,
        latency_class=DataLatencyClass.REAL_TIME,
    )
    chain = OptionChainSnapshot(
        underlying=nifty,
        underlying_quote=uq,
        valuation_timestamp=as_of,
        retrieved_at=as_of,
        entries=tuple(entries),
        source="synthetic_chain_126",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    bars: list[OHLCVBar] = []
    px = Decimal("22000")
    for idx in range(25):
        bts = as_of - timedelta(days=25 - idx)
        step = Decimal("120") if idx % 3 != 0 else Decimal("-60")
        close_px = px + step
        bars.append(
            OHLCVBar(
                instrument_id="NIFTY",
                interval=BarInterval.ONE_DAY,
                bar_timestamp=bts,
                open=px,
                high=max(px, close_px) + Decimal("30"),
                low=min(px, close_px) - Decimal("30"),
                close=close_px,
                volume=Decimal("100000"),
                currency="INR",
                source="synthetic_bars_126",
            )
        )
        px = close_px

    hist_series = HistoricalOHLCVSeries(
        asset=nifty,
        interval=BarInterval.ONE_DAY,
        bars=tuple(bars),
        source="synthetic_bars_126",
        retrieved_at=as_of,
    )
    inst_reg = InstrumentRegistry()
    inst_reg.ingest(recs)

    ctx, univ = build_market_context(
        uq,
        chain,
        as_of_utc=as_of,
        risk_free_rate=rate,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        historical_bars=hist_series,
        instrument_registry=inst_reg,
        calendar=build_nse_default_session_calendar(),
    )
    assert univ is not None

    fee_reg = VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_126",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("synthetic_fee_schedule",),
                brokerage_kind=BrokeragePricingKind.FLAT_PER_ORDER,
                brokerage_value=Decimal("20"),
                exchange_txn_rate_on_premium=Decimal("0.0003503"),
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
        ]
    )
    margin_reg = VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_126",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="synthetic_margin",
                short_option_initial_spot_notional_pct=Decimal("0.15"),
                short_option_maintenance_pct=Decimal("0.12"),
                short_otm_floor_pct=Decimal("0.05"),
                defined_risk_spread_cap_enabled=True,
            )
        ]
    )

    gen_res = generate_strategy_candidates(
        ctx,
        univ,
        generation_config=StrategyGenerationConfig(
            allowed_families=(
                StrategyFamily.BULL_CALL_SPREAD,
                StrategyFamily.BEAR_PUT_SPREAD,
                StrategyFamily.CASH_SECURED_PUT,
            ),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.EXACT_EXPIRY,
                exact_expiries=(exp1,),
            ),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("23700"), Decimal("24000"), Decimal("24300")),
            ),
            execution_policy=ExecutionPolicyConfig(),
            available_capital_budget=Decimal("1500000"),
            max_risk_per_trade=Decimal("800000"),
        ),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )
    assert gen_res.generated_candidate_count >= 3

    eval_batch = evaluate_strategy_candidates(
        gen_res,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=20,
            mc_paths=100,
            allow_theoretical_gbm_fallback=True,
        ),
        fee_registry=fee_reg,
        historical_bars=hist_series,
    )
    assert eval_batch.evaluated_count >= 3

    bn_put = OptionContract(
        contract_id="BANKNIFTY_2026-05-28_50000_P",
        underlying_asset_id="BANKNIFTY",
        option_type=OptionType.PUT,
        strike_price=Decimal("50000"),
        expiration_date=exp1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("15"),
        currency="INR",
    )
    pf = Portfolio(
        portfolio_id="pf_e2e_126",
        name="Synthetic E2E Book",
        base_currency="INR",
        as_of=as_of,
        assets=(nifty, banknifty),
        standalone_positions=(
            PortfolioPosition(
                portfolio_position_id="pp_bn_126",
                portfolio_id="pf_e2e_126",
                position=OptionPosition(
                    position_id="op_bn_126",
                    contract=bn_put,
                    direction=PositionDirection.SHORT,
                    quantity=Decimal("2"),
                    entry_premium=Decimal("500"),
                    transaction_cost=Decimal("50"),
                    currency="INR",
                    created_at=as_of - timedelta(days=5),
                ),
                opened_at=as_of - timedelta(days=5),
            ),
        ),
        cash_balances=(
            PortfolioCashBalance(currency="INR", amount=Decimal("1200000"), as_of=as_of),
        ),
    )
    pf_leg_ctxs = [
        LegMarketContext(
            contract_id="BANKNIFTY_2026-05-28_50000_P",
            time_to_expiration=Decimal("27") / Decimal("365"),
            risk_free_rate=rate,
            volatility=Decimal("0.20"),
        ),
        *(
            LegMarketContext(
                contract_id=con.contract_id,
                time_to_expiration=Decimal("27") / Decimal("365"),
                risk_free_rate=rate,
                volatility=Decimal("0.18"),
            )
            for con in contracts
        ),
    ]
    pf_snap = PortfolioMarketSnapshot(
        valuation_timestamp=as_of,
        asset_inputs=(
            PortfolioAssetMarketInput(asset_id="NIFTY", spot_price=spot),
            PortfolioAssetMarketInput(asset_id="BANKNIFTY", spot_price=Decimal("50000")),
        ),
        leg_contexts=tuple(pf_leg_ctxs),
        use_observed_option_quotes=False,
        allow_stale_inputs=False,
    )

    fk_n = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="NIFTY")
    fk_bn = RiskFactorKey(factor_type=RiskFactorType.SPOT_LOG_RETURN, target_id="BANKNIFTY")
    obs_ts = [as_of - timedelta(days=20 - i) for i in range(21)]
    aligned = align_risk_factor_observations(
        (
            RiskFactorObservationSeries(
                factor_key=fk_n,
                source="synthetic",
                observations=tuple(
                    RiskFactorObservation(
                        observed_at=t,
                        value=Decimal("23000") + Decimal(str((i % 5) * 150)),
                        quality_status=DataQualityStatus.VALID,
                    )
                    for i, t in enumerate(obs_ts)
                ),
            ),
            RiskFactorObservationSeries(
                factor_key=fk_bn,
                source="synthetic",
                observations=tuple(
                    RiskFactorObservation(
                        observed_at=t,
                        value=Decimal("49000") + Decimal(str((i % 5) * 300)),
                        quality_status=DataQualityStatus.VALID,
                    )
                    for i, t in enumerate(obs_ts)
                ),
            ),
        ),
        policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
    )
    overlay_cfg = PortfolioOverlayConfig(
        max_single_underlying_notional_share=Decimal("0.75"),
        max_portfolio_es_base=Decimal("250000"),
        min_free_cash_base=Decimal("700000"),  # blocks CASH_SECURED_PUT while allowing spreads!
    )
    cand_map = {c.candidate_id: c for c in gen_res.candidates}
    eval_cands = [cand_map[ev.candidate_id] for ev in eval_batch.evaluated]
    overlay_batch = assess_portfolio_compatibility_batch(
        eval_cands,
        eval_batch.evaluated,
        portfolio=pf,
        portfolio_market_snapshot=pf_snap,
        overlay_config=overlay_cfg,
        aligned_returns=aligned,
        historical_var_config=PortfolioHistoricalVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            attribution=PortfolioAttributionConfig(granularities=(PortfolioComponentKind.ASSET,)),
        ),
        margin_schedule=margin_reg,
        market_context=ctx,
    )

    rank_res = rank_and_select_strategies(
        ctx,
        gen_res,
        eval_batch,
        portfolio_assessments=overlay_batch,
        ranking_config=StrategyRankingConfig(
            min_expected_roc=Decimal("-0.50"),  # accept physical proxy EV to test Pareto ranking
            require_positive_15x_friction_ev=False,
            top_k=3,
        ),
    )

    assert rank_res.is_synthetic is True
    assert rank_res.portfolio_assessed is True
    assert rank_res.is_empirically_calibrated is False
    assert rank_res.is_provisional is True
    assert (
        rank_res.effective_weight_spec.calibration_status
        == WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED
    )
    assert (
        rank_res.calibration_availability
        == CalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
    )
    assert rank_res.total_candidates_input == len(gen_res.candidates)
    # CSP candidates blocked by min_free_cash_base=700,000 must stay rejected!
    assert any(
        r.family == StrategyFamily.CASH_SECURED_PUT
        and r.reason_code == RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL
        for r in rank_res.rejections
    )
    assert rank_res.selected_count >= 1
    assert all(
        e.recommendation_status == RecommendationStatus.RECOMMENDED_ANALYTICAL
        and e.score.is_pareto_efficient is True
        and (e.portfolio_impact is None or not e.portfolio_impact.is_blocking)
        for e in rank_res.selected
    )
    assert all(
        e.portfolio_impact is not None and not e.portfolio_impact.is_blocking
        for e in rank_res.ranked_entries
    )
    assert isinstance(rank_res, StrategyRankingAndSelectionResult)

    # JSON round-trip and permutation determinism check on reversed sequence inputs
    roundtrip = StrategyRankingAndSelectionResult.model_validate(rank_res.model_dump(mode="json"))
    assert roundtrip == rank_res

    rev_res = rank_and_select_strategies(
        ctx,
        list(reversed(gen_res.candidates)),
        list(reversed(eval_batch.evaluated)),
        portfolio_assessments=list(reversed(overlay_batch.assessments)),
        prior_rejections=gen_res.rejections + eval_batch.rejections,
        ranking_config=StrategyRankingConfig(
            min_expected_roc=Decimal("-0.50"),
            require_positive_15x_friction_ev=False,
            top_k=3,
        ),
    )
    assert rev_res.result_checksum_sha256 == rank_res.result_checksum_sha256
    assert rev_res.frontiers == rank_res.frontiers
    assert PortfolioCompatibilityStatus.NOT_ASSESSED_NO_PORTFOLIO is not None
