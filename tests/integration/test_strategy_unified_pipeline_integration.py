"""End-to-end integration tests for Phase 12.8 unified strategy pipeline."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from backtesting.risk_validation.alignment import align_forecasts_and_realized_losses
from backtesting.risk_validation.enums import RealizedLossBasis
from backtesting.risk_validation.models import RealizedLossRecord, RiskForecastRecord
from backtesting.validation.enums import (
    EmbargoMode,
    OverlapBoundaryMode,
    WalkForwardMode,
)
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.holdout import HoldoutRegistry, create_holdout_specification
from backtesting.validation.models import (
    EmbargoConfig,
    InformationInterval,
    TemporalObservation,
    WalkForwardConfig,
)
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
    RiskMethodology,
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
from market_data.historical.enums import DataOrigin
from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind, InstrumentRegistry
from market_data.policies import StalenessPolicy
from ml.calibration.enums import CalibrationAvailabilityStatus, RegressionUncertaintyMethod
from ml.calibration.models import (
    CalibratedForecastOutput,
    CalibrationProvenance,
    PredictionIntervalOutput,
)
from ml.forecasting.enums import ForecastModelFamily, ForecastStatus
from ml.forecasting.models import ForecastModelConfig, ForecastOutput, ForecastProvenance
from ml.monitoring.enums import MonitoringAlertSeverity
from ml.monitoring.models import (
    CalibrationMonitoringReport,
    DataQualityReport,
    FeatureDriftReport,
    MonitoringReport,
    MonitoringThresholdConfig,
    PerformanceMonitoringReport,
    PredictionDriftReport,
    UncertaintyMonitoringReport,
)
from ml.regimes.enums import CanonicalRegimeLabel
from ml.registry.enums import ArtifactKind, ModelLifecycleState
from ml.registry.models import (
    ArtifactManifest,
    EnvironmentFingerprint,
    LifecycleTransitionRecord,
    ModelVersionRecord,
    ReproducibilityMetadata,
)
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from ml.validation.models import (
    ComprehensiveWalkForwardReport,
    DataEligibilitySummary,
    WalkForwardEvaluationSettings,
)
from strategy import (
    CalibrationAvailabilityStatus as StrategyCalibrationAvailabilityStatus,
)
from strategy import (
    EpistemicOriginTag,
    ExpirySelectionConfig,
    ExpirySelectionMode,
    ExplanationCompletenessStatus,
    OperatingMode,
    PipelineOutcomeStatus,
    PipelineStageName,
    PipelineStageStatus,
    PortfolioOverlayConfig,
    RecommendationStatus,
    RejectionReasonCode,
    StrategyBenchmarkRole,
    StrategyEngineConfig,
    StrategyEvaluationConfig,
    StrategyFamily,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrategyPipelineRequest,
    StrategyPipelineResult,
    StrategyRankingConfig,
    StrategyValidationConfig,
    StrategyValidationRequest,
    StrategyValidationVerdict,
    StrikeSelectionConfig,
    StrikeSelectionMode,
    ValidationDimension,
    ValidationEvidenceStatus,
    assess_empirical_data_availability,
    generate_strategy_recommendations,
    run_strategy_pipeline,
)

_SHA = "a" * 64


def _make_shared_fixtures(
    *,
    as_of: datetime,
    exp1: date,
    source: str,
    is_synth: bool,
) -> tuple[
    UnderlyingAsset,
    UnderlyingAsset,
    UnderlyingQuote,
    OptionChainSnapshot,
    InstrumentRegistry,
    HistoricalOHLCVSeries,
    Portfolio,
    PortfolioMarketSnapshot,
    object,
    VersionedFeeScheduleRegistry,
    VersionedMarginScheduleRegistry,
]:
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
    tok = 91000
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
                        bid=(mid - Decimal("1.0")).quantize(Decimal("0.05")),
                        ask=(mid + Decimal("1.0")).quantize(Decimal("0.05")),
                        last_price=mid,
                        currency="INR",
                        quote_timestamp=as_of - timedelta(seconds=5),
                        quality_status=DataQualityStatus.VALID,
                        source=source,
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
                    source_provider=source,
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
            quote_timestamp=as_of - timedelta(seconds=5),
            quality_status=DataQualityStatus.VALID,
            source=source,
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
        source=source,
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
                source=source,
            )
        )
        px = close_px
    hist_series = HistoricalOHLCVSeries(
        asset=nifty,
        interval=BarInterval.ONE_DAY,
        bars=tuple(bars),
        source=source,
        retrieved_at=as_of,
    )
    inst_reg = InstrumentRegistry()
    inst_reg.ingest(recs)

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
        portfolio_id="pf_e2e_128",
        name="Phase 12.8 E2E Book",
        base_currency="INR",
        as_of=as_of,
        assets=(nifty, banknifty),
        standalone_positions=(
            PortfolioPosition(
                portfolio_position_id="pp_bn_128",
                portfolio_id="pf_e2e_128",
                position=OptionPosition(
                    position_id="op_bn_128",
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
                source="synthetic" if is_synth else "nse_eod",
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
                source="synthetic" if is_synth else "nse_eod",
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
    fee_reg = VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_128",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("test_fee_schedule",),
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
                schedule_id="margin_128",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="test_margin_schedule",
                short_option_initial_spot_notional_pct=Decimal("0.15"),
                short_option_maintenance_pct=Decimal("0.12"),
                short_otm_floor_pct=Decimal("0.05"),
                defined_risk_spread_cap_enabled=True,
            )
        ]
    )
    return (
        nifty,
        banknifty,
        uq,
        chain,
        inst_reg,
        hist_series,
        pf,
        pf_snap,
        aligned,
        fee_reg,
        margin_reg,
    )


def test_end_to_end_unified_pipeline_synthetic_with_portfolio_and_validation() -> None:
    """Verify full Stage 12.2->12.7 workflow via StrategyPipelineRequest/Result."""
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    (
        _nifty,
        _bn,
        uq,
        chain,
        inst_reg,
        hist_series,
        pf,
        pf_snap,
        aligned,
        fee_reg,
        margin_reg,
    ) = _make_shared_fixtures(as_of=as_of, exp1=exp1, source="synthetic_feed_128", is_synth=True)

    # Construct synthetic Stage 12.7 validation request to test Stage 8 integration honestly
    start_d = date(2026, 1, 1)
    obs_list = []
    d_c = []
    d_b1 = []
    d_b2 = []
    for i in range(90):
        d = start_d + timedelta(days=i)
        wiggle = Decimal(str((i * 5) % 9 - 4)) * Decimal("0.0001")
        d_c.append((d, Decimal("0.0045") + wiggle))
        d_b1.append((d, Decimal("0.0004") + wiggle * Decimal("0.2")))
        d_b2.append((d, Decimal("0.0005") + wiggle * Decimal("0.2")))
        t_obs = datetime(d.year, d.month, d.day, 10, 0, tzinfo=UTC)
        obs_list.append(
            TemporalObservation(
                sample_id=f"p128_obs_{i:04d}",
                observation_timestamp_utc=t_obs,
                signal_timestamp_utc=t_obs,
                decision_timestamp_utc=t_obs,
                entry_timestamp_utc=t_obs + timedelta(minutes=5),
                exit_timestamp_utc=t_obs + timedelta(hours=3),
                label_available_at_utc=t_obs + timedelta(hours=4),
                information_interval=InformationInterval(
                    start_utc=t_obs,
                    end_utc=t_obs + timedelta(hours=4),
                    interval_label="intraday",
                ),
            )
        )
    h_start = obs_list[-15].observation_timestamp_utc
    h_end = obs_list[-1].label_available_at_utc + timedelta(days=1)
    sched = generate_walk_forward_folds(
        observations=obs_list,
        config=WalkForwardConfig(
            validation_id="wf_int_128",
            mode=WalkForwardMode.ROLLING,
            overlap_boundary_mode=OverlapBoundaryMode.INCLUSIVE_ENDPOINTS,
            train_window_seconds=15 * 86_400,
            validation_window_seconds=7 * 86_400,
            test_window_seconds=7 * 86_400,
            step_seconds=7 * 86_400,
            pre_eval_purge_gap_seconds=86_400,
            embargo=EmbargoConfig(mode=EmbargoMode.FIXED_DURATION, embargo_duration_seconds=86_400),
            holdout_start_utc=h_start,
            max_folds=8,
            min_train_observations=5,
            min_validation_observations=2,
            min_test_observations=2,
        ),
    )
    dev_obs = [o for o in obs_list if o.observation_timestamp_utc < h_start]
    hold_obs = [o for o in obs_list if o.observation_timestamp_utc >= h_start]
    holdout_spec = create_holdout_specification(
        holdout_id="hold_128",
        dataset_version="ds_synth_128",
        dev_observations=dev_obs,
        holdout_observations=hold_obs,
        dev_cutoff_utc=dev_obs[-1].label_available_at_utc,
        holdout_start_utc=h_start,
        holdout_end_utc=h_end,
        selected_candidate_id="bull_call",
        selected_parameters={"width": "300"},
        protocol_payload={"mode": "synthetic"},
    )
    reg = HoldoutRegistry(holdout_spec, created_clock_utc=h_end)
    _, receipt = reg.evaluate_once(
        candidate_id="bull_call",
        parameters={"width": "300"},
        protocol_payload={"mode": "synthetic"},
        holdout_observations=hold_obs,
        evaluator=lambda _o: {"ret": "0.04"},
        clock_utc=h_end,
    )

    forecasts = []
    realized = []
    risk_base = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    for idx_r in range(60):
        t0_r = risk_base + timedelta(days=idx_r)
        t1_r = t0_r + timedelta(days=1)
        forecasts.append(
            RiskForecastRecord(
                forecast_id=f"rf_128_{idx_r}",
                model_id="int_risk_128",
                methodology=RiskMethodology.HISTORICAL_SIMULATION,
                currency="INR",
                confidence_level=Decimal("0.95"),
                horizon=RiskHorizon(value=Decimal("1"), day_count=HorizonDayCount.TRADING_252),
                forecast_timestamp_utc=t0_r,
                target_start_utc=t0_r,
                target_end_utc=t1_r,
                available_at_utc=t0_r,
                var_loss=Decimal("1000"),
                expected_shortfall_loss=Decimal("1500"),
                baseline_portfolio_value=Decimal("100000"),
                predictive_std_dev=Decimal("500"),
                horizon_pnl_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
            )
        )
        loss_v = Decimal("1500") if idx_r in (10, 30, 50) else Decimal("200")
        realized.append(
            RealizedLossRecord(
                observation_id=f"rl_128_{idx_r}",
                currency="INR",
                target_start_utc=t0_r,
                target_end_utc=t1_r,
                outcome_available_at_utc=t1_r,
                realized_pnl=-loss_v,
                realized_loss=loss_v,
                loss_basis=RealizedLossBasis.HYPOTHETICAL_CLEAN,
            )
        )
    pairs = align_forecasts_and_realized_losses(forecasts=forecasts, outcomes=realized)
    data_avail = assess_empirical_data_availability(
        as_of_utc=h_end,
        fee_schedule_count=1,
        margin_schedule_count=1,
        data_origins=(DataOrigin.SYNTHETIC,),
    )
    val_req = StrategyValidationRequest(
        validation_id="val_e2e_128",
        strategy_family=StrategyFamily.BULL_CALL_SPREAD,
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        as_of_utc=h_end,
        validation_config=StrategyValidationConfig(),
        data_availability=data_avail,
        walk_forward_schedule=sched,
        observations=tuple(obs_list),
        oos_daily_returns=tuple(d_c),
        benchmark_daily_returns={
            StrategyBenchmarkRole.B1_UNCONDITIONAL_RULE: tuple(d_b1),
            StrategyBenchmarkRole.B2_REGIME_HYSTERESIS_RULE: tuple(d_b2),
        },
        fold_oos_returns={f.boundary.fold_id: Decimal("0.04") for f in sched.folds},
        regime_oos_returns={CanonicalRegimeLabel.NORMAL_VOLATILITY: (Decimal("0.04"),)},
        holdout_receipt=receipt,
        holdout_net_return=Decimal("0.02"),
        data_origins=(DataOrigin.SYNTHETIC,),
        epistemic_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
        is_synthetic_data=True,
    )

    engine_cfg = StrategyEngineConfig(
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        generation_config=StrategyGenerationConfig(
            allowed_families=(
                StrategyFamily.BULL_CALL_SPREAD,
                StrategyFamily.CASH_SECURED_PUT,
                StrategyFamily.LONG_CALL,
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
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=20,
            mc_paths=100,
            allow_theoretical_gbm_fallback=True,
        ),
        portfolio_config=PortfolioOverlayConfig(
            max_single_underlying_notional_share=Decimal("0.75"),
            max_portfolio_es_base=Decimal("250000"),
            min_free_cash_base=Decimal("700000"),  # blocks CASH_SECURED_PUT even if high ROC!
        ),
        ranking_config=StrategyRankingConfig(
            min_expected_roc=Decimal("-1.0"),
            require_positive_15x_friction_ev=False,
            top_k=3,
        ),
        validation_config=StrategyValidationConfig(),
    )

    req = StrategyPipelineRequest(
        request_id="req_e2e_128",
        as_of_utc=as_of,
        risk_free_rate=Decimal("0.065"),
        engine_config=engine_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        underlying_quote=uq,
        option_chain=chain,
        historical_bars=hist_series,
        instrument_registry=inst_reg,
        calendar=build_nse_default_session_calendar(),
        portfolio=pf,
        portfolio_market_snapshot=pf_snap,
        aligned_returns=aligned,  # type: ignore[arg-type]
        historical_var_config=PortfolioHistoricalVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            attribution=PortfolioAttributionConfig(granularities=(PortfolioComponentKind.ASSET,)),
        ),
        validation_request=val_req,
        raw_risk_series=pairs,
    )

    res = run_strategy_pipeline(req)
    assert res.outcome_status == PipelineOutcomeStatus.RECOMMENDATIONS_PRODUCED
    assert res.is_partial is False
    assert res.research_only is True
    assert res.live_trading_authorized is False
    assert res.is_synthetic is True
    assert res.is_empirically_validated is False
    assert res.empirical_validation_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    assert res.is_provisional_ranking is True
    assert res.calibration_availability == (
        StrategyCalibrationAvailabilityStatus.UNAVAILABLE_PROVISIONAL_EQUAL_WEIGHT
    )
    assert res.portfolio_assessed is True
    assert len(res.recommendations) >= 1
    assert all(
        r.recommendation_status == RecommendationStatus.RECOMMENDED_ANALYTICAL
        for r in res.recommendations
    )
    # Portfolio cash shortfall on CASH_SECURED_PUT cannot be overridden by ranking
    assert all(r.candidate.family != StrategyFamily.CASH_SECURED_PUT for r in res.recommendations)
    assert any(
        r.reason_code == RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL for r in res.rejections
    )

    # All 8 stages tracked with expected statuses and checksums
    assert set(res.stage_records.keys()) == set(PipelineStageName)
    assert res.stage_records[PipelineStageName.PORTFOLIO_OVERLAY].status == (
        PipelineStageStatus.COMPLETED_WITH_WARNINGS
    )
    assert res.stage_records[PipelineStageName.EXPLANATION].status == PipelineStageStatus.COMPLETED
    assert res.explanation_report is not None
    assert res.explanation_report.overall_completeness == ExplanationCompletenessStatus.COMPLETE
    assert res.validation_report is not None
    assert res.validation_report.verdict in (
        StrategyValidationVerdict.SYNTHETIC_FIXTURE_ONLY,
        StrategyValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA,
    )
    assert (
        res.validation_report.dimension_assessments[
            ValidationDimension.REAL_WORLD_PROFITABILITY
        ].status
        == ValidationEvidenceStatus.UNAVAILABLE_EVIDENCE
    )

    # JSON round-trip re-validates checksum cleanly
    dumped = res.model_dump(mode="json")
    rehydrated = StrategyPipelineResult.model_validate(dumped)
    assert rehydrated.pipeline_checksum_sha256 == res.pipeline_checksum_sha256


def test_end_to_end_live_analytical_pipeline_with_ml_and_portfolio() -> None:
    """Verify full LIVE_ANALYTICAL workflow with observed data, promoted ML, and portfolio."""
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    (
        _nifty,
        _bn,
        uq,
        chain,
        inst_reg,
        hist_series,
        pf,
        pf_snap,
        aligned,
        fee_reg,
        margin_reg,
    ) = _make_shared_fixtures(as_of=as_of, exp1=exp1, source="nse_feed_l1", is_synth=False)

    tgt_spec = TargetSpecification.from_definition(
        DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_20p")
    )
    ret_fc = CalibratedForecastOutput(
        raw_forecast=ForecastOutput(
            canonical_instrument_id="NIFTY",
            target_id="fwd_log_ret_20p",
            target_version="1.0.0",
            horizon_bars=20,
            issue_timestamp_utc=as_of,
            feature_availability_cutoff_utc=as_of,
            model_id="ret_m",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            model_version="1.0.0",
            artifact_id="art_r",
            status=ForecastStatus.VALID,
            point_prediction=0.04,
            prediction_unit=DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_20p").unit,
            provenance=ForecastProvenance(
                input_feature_versions={"ret_log_1p": "1.0.0"},
                source_data_origins=(DataOrigin.OBSERVED,),
                is_synthetic_source=False,
                training_start_utc=as_of - timedelta(days=90),
                training_cutoff_utc=as_of - timedelta(days=1),
                model_artifact_id="art_r",
            ),
        ),
        calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
        prediction_interval=PredictionIntervalOutput(
            nominal_coverage=0.90,
            point_prediction=0.04,
            lower_bound=-0.01,
            upper_bound=0.09,
            interval_width=0.10,
            requires_central_containment=True,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            calibration_artifact_id="cal_r",
            model_id="ret_m",
            model_version="1.0.0",
            target_id="fwd_log_ret_20p",
            target_version="1.0.0",
            horizon_bars=20,
            prediction_unit=DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_20p").unit,
            calibration_start_utc=as_of - timedelta(days=60),
            calibration_end_utc=as_of - timedelta(days=1),
            calibration_sample_count=100,
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            status=CalibrationAvailabilityStatus.AVAILABLE,
            assumptions_disclosure="Split conformal return interval.",
        ),
        provenance=CalibrationProvenance(base_model_artifact_id="art_r", is_synthetic_source=False),
    )
    env = EnvironmentFingerprint(
        python_version="3.12.10",
        platform_system="Windows",
        platform_machine="AMD64",
        package_versions={"pydantic": "2.11.0"},
        fingerprint_sha256=_SHA,
    )
    model_ver = ModelVersionRecord(
        model_id="ret_m",
        version_id="1.0.0",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        model_config_snapshot=ForecastModelConfig(
            model_id="ret_m",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=tgt_spec,
            feature_ids=("ret_log_1p",),
            min_training_samples=20,
        ),
        hyperparameters={"alpha": 1.0},
        training_run_id="run_ret_1",
        training_data_provenance_sha256=_SHA,
        source_data_origins=(DataOrigin.OBSERVED,),
        is_synthetic_data=False,
        feature_ids=("ret_log_1p",),
        feature_versions={"ret_log_1p": "1.0.0"},
        target_version="1.0.0",
        training_cutoff_utc=as_of - timedelta(days=1),
        label_availability_cutoff_utc=as_of - timedelta(days=1),
        random_seed=42,
        environment=env,
        artifact_manifests=(
            ArtifactManifest(
                artifact_id="art_r",
                artifact_kind=ArtifactKind.FORECAST_MODEL,
                artifact_schema_version="1.0.0",
                content_sha256=_SHA,
                byte_length=512,
                storage_key="art_r.json",
                model_id="ret_m",
                model_version_id="1.0.0",
                is_synthetic_source=False,
            ),
        ),
        primary_artifact_id="art_r",
        validation_report_id="eval_ret_1",
        validation_verdict=ValidationVerdict.PASS,
        empirical_validation_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
        lifecycle_state=ModelLifecycleState.PROMOTED,
        is_live_trading_authorized=False,
        transition_history=(
            LifecycleTransitionRecord(
                sequence_index=0,
                from_state=None,
                to_state=ModelLifecycleState.PROMOTED,
                reason="Integration setup",
                actor="tester",
                transition_checksum_sha256=_SHA,
            ),
        ),
        reproducibility=ReproducibilityMetadata(
            model_id="ret_m",
            model_version_id="1.0.0",
            training_run_id="run_ret_1",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            config_sha256=_SHA,
            hyperparameters_sha256=_SHA,
            training_data_checksum_sha256=_SHA,
            feature_versions={"ret_log_1p": "1.0.0"},
            target_version="1.0.0",
            training_cutoff_utc=as_of - timedelta(days=1),
            random_seed=42,
            environment=env,
        ),
        immutable_core_checksum_sha256=_SHA,
        version_checksum_sha256=_SHA,
    )
    wf_report = ComprehensiveWalkForwardReport(
        evaluation_id="eval_ret_1",
        canonical_instrument_id="NIFTY",
        target_spec=tgt_spec,
        feature_ids=("ret_log_1p",),
        feature_versions={"ret_log_1p": "1.0.0"},
        walk_forward_mode=WalkForwardMode.EXPANDING,
        benchmark_model_id="dummy_bench",
        settings=WalkForwardEvaluationSettings(
            evaluation_id="eval_ret_1",
            benchmark_model_id="dummy_bench",
        ),
        eligibility_summary=DataEligibilitySummary(
            total_input_samples=100,
            eligible_sample_count=100,
            excluded_count=0,
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            eligibility_checksum_sha256=_SHA,
        ),
        fold_records_by_model={"ret_m": ()},
        aggregations_by_model={},
        benchmark_comparisons=(),
        diebold_mariano_results=(),
        leakage_clean=True,
        verdict=ValidationVerdict.PASS,
        verdict_rationale="Clean observed validation pass.",
        empirical_validation_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
        is_synthetic_data=False,
        report_checksum_sha256=_SHA,
    )
    mon_report = MonitoringReport(
        report_id="mon_ret_1",
        model_id="ret_m",
        model_version_id="1.0.0",
        baseline_id="base_ret_1",
        baseline_checksum_sha256=_SHA,
        threshold_config=MonitoringThresholdConfig(),
        evaluation_as_of_utc=as_of,
        current_window_start_utc=as_of - timedelta(days=5),
        current_window_end_utc=as_of,
        source_data_origins=(DataOrigin.OBSERVED,),
        is_synthetic_data=False,
        observation_count=50,
        excluded_count=0,
        data_quality=DataQualityReport(
            total_observations=50,
            valid_feature_observations=50,
            valid_prediction_observations=50,
            released_label_observations=40,
            duplicate_count=0,
            status=MonitoringAlertSeverity.NORMAL,
        ),
        feature_drift=FeatureDriftReport(
            overall_status=MonitoringAlertSeverity.NORMAL,
            per_feature=(),
        ),
        prediction_drift=PredictionDriftReport(
            current_count=50,
            valid_prediction_count=50,
            abstention_rate=0.0,
            status=MonitoringAlertSeverity.NORMAL,
            note="OK",
        ),
        performance=PerformanceMonitoringReport(
            labeled_sample_count=40,
            premature_labels_excluded_count=0,
            status=MonitoringAlertSeverity.NORMAL,
            note="OK",
        ),
        calibration=CalibrationMonitoringReport(
            labeled_sample_count=40,
            status=MonitoringAlertSeverity.NORMAL,
            note="OK",
        ),
        uncertainty=UncertaintyMonitoringReport(
            labeled_sample_count=40,
            status=MonitoringAlertSeverity.NORMAL,
            note="OK",
        ),
        alerts=(),
        overall_status=MonitoringAlertSeverity.NORMAL,
        summary_note="Clean monitoring.",
        report_checksum_sha256=_SHA,
    )

    engine_cfg = StrategyEngineConfig(
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.LONG_CALL),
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
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=20,
            mc_paths=100,
            allow_theoretical_gbm_fallback=False,
        ),
        portfolio_config=PortfolioOverlayConfig(
            max_single_underlying_notional_share=Decimal("0.75"),
            max_portfolio_es_base=Decimal("250000"),
        ),
        ranking_config=StrategyRankingConfig(
            min_expected_roc=Decimal("-1.0"),
            require_positive_15x_friction_ev=False,
            top_k=3,
        ),
    )

    res = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=as_of,
        risk_free_rate=Decimal("0.065"),
        engine_config=engine_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        historical_bars=hist_series,
        regime_result=None,
        forecast_outputs=(ret_fc,),
        model_versions={"ret_m": model_ver},
        validation_reports={"eval_ret_1": wf_report},
        monitoring_reports={"mon_ret_1": mon_report},
        instrument_registry=inst_reg,
        portfolio=pf,
        portfolio_market_snapshot=pf_snap,
        aligned_returns=aligned,  # type: ignore[arg-type]
        historical_var_config=PortfolioHistoricalVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            attribution=PortfolioAttributionConfig(granularities=(PortfolioComponentKind.ASSET,)),
        ),
        calendar=build_nse_default_session_calendar(),
    )

    assert res.operating_mode == OperatingMode.LIVE_ANALYTICAL
    assert res.outcome_status == PipelineOutcomeStatus.RECOMMENDATIONS_PRODUCED
    assert res.is_synthetic is False
    assert res.portfolio_assessed is True
    assert len(res.recommendations) >= 1
    assert res.explanation_report is not None
    assert res.explanation_report.overall_completeness == ExplanationCompletenessStatus.COMPLETE
    # Critical rule: even though Stages 1-7 succeeded in LIVE_ANALYTICAL,
    # without an empirical StrategyValidationRequest, is_empirically_validated stays False!
    assert res.validation_report is None
    assert res.is_empirically_validated is False
    assert res.empirical_validation_status == EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING
    assert res.stage_records[PipelineStageName.EMPIRICAL_VALIDATION].status == (
        PipelineStageStatus.UNAVAILABLE
    )
    assert res.data_availability is not None
    assert res.data_availability.is_empirical_ready is False


def test_unified_pipeline_all_candidates_blocked_by_portfolio_cannot_be_overridden() -> None:
    """Verify ranking never overrides portfolio blocks when all candidates breach portfolio."""
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    (
        _nifty,
        _bn,
        uq,
        chain,
        inst_reg,
        hist_series,
        pf,
        pf_snap,
        aligned,
        fee_reg,
        margin_reg,
    ) = _make_shared_fixtures(as_of=as_of, exp1=exp1, source="synthetic_feed_128", is_synth=True)

    engine_cfg = StrategyEngineConfig(
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        generation_config=StrategyGenerationConfig(
            allowed_families=(StrategyFamily.BULL_CALL_SPREAD, StrategyFamily.LONG_CALL),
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
        evaluation_config=StrategyEvaluationConfig(
            evaluation_horizon_days=20,
            mc_paths=100,
            allow_theoretical_gbm_fallback=True,
        ),
        portfolio_config=PortfolioOverlayConfig(
            min_free_cash_base=Decimal("5000000"),  # impossibly high cash floor blocks all!
        ),
        ranking_config=StrategyRankingConfig(
            min_expected_roc=Decimal("-1.0"),
            require_positive_15x_friction_ev=False,
            top_k=3,
        ),
    )

    res = generate_strategy_recommendations(
        uq,
        chain,
        as_of_utc=as_of,
        risk_free_rate=Decimal("0.065"),
        engine_config=engine_cfg,
        fee_registry=fee_reg,
        margin_registry=margin_reg,
        historical_bars=hist_series,
        instrument_registry=inst_reg,
        portfolio=pf,
        portfolio_market_snapshot=pf_snap,
        aligned_returns=aligned,  # type: ignore[arg-type]
        historical_var_config=PortfolioHistoricalVarConfig(
            confidence_level=Decimal("0.95"),
            horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
            attribution=PortfolioAttributionConfig(granularities=(PortfolioComponentKind.ASSET,)),
        ),
        calendar=build_nse_default_session_calendar(),
    )

    assert res.outcome_status == PipelineOutcomeStatus.NO_ELIGIBLE_CANDIDATES
    assert res.recommendations == ()
    assert res.alternatives == ()
    assert res.portfolio_assessed is True
    assert any(
        r.reason_code == RejectionReasonCode.PORTFOLIO_CASH_SHORTFALL for r in res.rejections
    )
    assert res.stage_records[PipelineStageName.PORTFOLIO_OVERLAY].status == (
        PipelineStageStatus.COMPLETED_WITH_WARNINGS
    )
    assert res.stage_records[PipelineStageName.EXPLANATION].status == PipelineStageStatus.COMPLETED
    assert res.explanation_report is not None
    assert len(res.explanation_report.rejection_explanations) > 0
