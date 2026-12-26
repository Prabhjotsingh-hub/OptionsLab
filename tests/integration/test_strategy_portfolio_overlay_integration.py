"""End-to-end integration tests for Stage 12.2 -> 12.3 -> 12.4 -> 12.5 pipeline."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from backtesting.validation.enums import WalkForwardMode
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
    StressScenarioCategory,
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
from ml.registry.enums import ArtifactKind, ModelLifecycleState
from ml.registry.models import (
    ArtifactManifest,
    EnvironmentFingerprint,
    LifecycleTransitionRecord,
    ModelVersionRecord,
    ReproducibilityMetadata,
)
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from ml.validation.models import (
    ComprehensiveWalkForwardReport,
    DataEligibilitySummary,
    WalkForwardEvaluationSettings,
)
from strategy.context import build_market_context
from strategy.enums import (
    ExpirySelectionMode,
    MarketContextStatus,
    OperatingMode,
    PortfolioCompatibilityStatus,
    RejectionReasonCode,
    StrategyFamily,
    StrikeSelectionMode,
)
from strategy.evaluator import evaluate_strategy_candidates
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    ExpirySelectionConfig,
    PortfolioOverlayConfig,
    StrategyEvaluationConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrikeSelectionConfig,
)
from strategy.portfolio_overlay import assess_portfolio_compatibility_batch

_SHA = "a" * 64
_ZERO = Decimal("0")


def test_end_to_end_pipeline_with_portfolio_risk_overlay_and_diversification() -> None:
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    exp2 = date(2026, 6, 25)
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
    tok = 80000
    for exp in (exp1, exp2):
        tte = Decimal((exp - as_of.date()).days) / Decimal("365")
        tag = exp.strftime("%d%b%y").upper()
        for opt_type in (OptionType.CALL, OptionType.PUT):
            sfx = "CE" if opt_type == OptionType.CALL else "PE"
            for strike in (Decimal("23700"), Decimal("24000"), Decimal("24300")):
                tok += 1
                cid = f"NIFTY{tag}{int(strike)}{sfx}"
                con = OptionContract(
                    contract_id=cid,
                    underlying_asset_id="NIFTY",
                    option_type=opt_type,
                    strike_price=strike,
                    expiration_date=exp,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    settlement_type=SettlementType.CASH,
                    multiplier=Decimal("25"),
                    currency="INR",
                )
                contracts.append(con)
                theo = calculate_bsm_price(
                    option_type=opt_type,
                    spot_price=spot,
                    strike_price=strike,
                    time_to_expiration=tte,
                    risk_free_rate=rate,
                    volatility=Decimal("0.18"),
                ).theoretical_price
                mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
                entries.append(
                    OptionChainEntry(
                        contract=con,
                        quote=MarketQuote(
                            instrument_id=cid,
                            currency="INR",
                            bid=(mid - Decimal("1.0")).quantize(Decimal("0.05")),
                            ask=(mid + Decimal("1.0")).quantize(Decimal("0.05")),
                            bid_size=Decimal("100"),
                            ask_size=Decimal("100"),
                            last_price=mid,
                            quote_timestamp=as_of - timedelta(seconds=10),
                            source="nse_feed_l1",
                            quality_status=DataQualityStatus.VALID,
                        ),
                        volume=Decimal("8000"),
                        open_interest=Decimal("40000"),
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
                        option_type=opt_type,
                        strike_price=strike,
                        expiration_date=exp,
                        exercise_style=ExerciseStyle.EUROPEAN,
                        multiplier=Decimal("25"),
                        tick_size=Decimal("0.05"),
                        freeze_quantity=Decimal("50"),
                        currency="INR",
                        source_provider="nse_master",
                    )
                )

    uq = UnderlyingQuote(
        asset=nifty,
        quote=MarketQuote(
            instrument_id="NIFTY",
            currency="INR",
            bid=Decimal("23999"),
            ask=Decimal("24001"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            last_price=spot,
            quote_timestamp=as_of - timedelta(seconds=10),
            source="nse_feed_l1",
            quality_status=DataQualityStatus.VALID,
        ),
        volume=Decimal("500000"),
        retrieved_at=as_of,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    snap = OptionChainSnapshot(
        underlying=nifty,
        underlying_quote=uq,
        valuation_timestamp=as_of,
        retrieved_at=as_of,
        entries=tuple(entries),
        source="nse_feed_l1",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    reg = InstrumentRegistry()
    reg.ingest(recs)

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
            point_prediction=0.02,
            prediction_unit=TargetUnit.LOG_RETURN,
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
            point_prediction=0.02,
            lower_bound=-0.03,
            upper_bound=0.07,
            interval_width=0.10,
            requires_central_containment=True,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            calibration_artifact_id="cal_r",
            model_id="ret_m",
            model_version="1.0.0",
            target_id="fwd_log_ret_20p",
            target_version="1.0.0",
            horizon_bars=20,
            prediction_unit=TargetUnit.LOG_RETURN,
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
    bars = tuple(
        OHLCVBar(
            instrument_id="NIFTY",
            bar_timestamp=as_of - timedelta(days=30 - i),
            interval=BarInterval.ONE_DAY,
            open=Decimal("23800") + Decimal(i * 10),
            high=Decimal("23820") + Decimal(i * 10),
            low=Decimal("23780") + Decimal(i * 10),
            close=Decimal("23805") + Decimal(i * 10),
            volume=Decimal("100000"),
            currency="INR",
            source="nse_daily_obs",
        )
        for i in range(30)
    )
    hist_series = HistoricalOHLCVSeries(
        asset=nifty,
        interval=BarInterval.ONE_DAY,
        bars=bars,
        source="nse_daily_obs",
        retrieved_at=as_of,
    )

    ctx, univ = build_market_context(
        uq,
        snap,
        as_of_utc=as_of,
        risk_free_rate=rate,
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        ),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        market_data_origin=DataOrigin.OBSERVED,
        historical_bars=hist_series,
        forecast_outputs=(ret_fc,),
        model_versions={"ret_m": model_ver},
        validation_reports={"eval_ret_1": wf_report},
        instrument_registry=reg,
        calendar=build_nse_default_session_calendar(),
    )
    assert univ is not None
    assert ctx.context_status == MarketContextStatus.VALID_OBSERVED

    fee_reg = VersionedFeeScheduleRegistry(
        [
            VersionedFeeSchedule(
                schedule_id="fee_e2e_nse",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("nse_e2e",),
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
        ]
    )
    margin_reg = VersionedMarginScheduleRegistry(
        [
            MarginScheduleConfig(
                schedule_id="margin_e2e_nse",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="nse_margin_e2e",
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
        evaluation_config=StrategyEvaluationConfig(evaluation_horizon_days=20, mc_paths=100),
        fee_registry=fee_reg,
    )
    assert eval_batch.evaluated_count >= 3

    # Existing portfolio holds short BANKNIFTY Put + INR cash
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
        portfolio_id="pf_e2e_125",
        name="NSE Multi-Asset Book",
        base_currency="INR",
        as_of=as_of,
        assets=(nifty, banknifty),
        standalone_positions=(
            PortfolioPosition(
                portfolio_position_id="pp_bn_exist",
                portfolio_id="pf_e2e_125",
                position=OptionPosition(
                    position_id="op_bn_exist",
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
        )
    ]
    for con in contracts:
        pf_leg_ctxs.append(
            LegMarketContext(
                contract_id=con.contract_id,
                time_to_expiration=Decimal((con.expiration_date - as_of.date()).days)
                / Decimal("365"),
                risk_free_rate=rate,
                volatility=Decimal("0.18"),
            )
        )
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
    obs_ts = [as_of - timedelta(days=21 - i) for i in range(22)]
    lvl_n = [
        Decimal("24000"),
        Decimal("23150"),
        Decimal("22550"),
        Decimal("22200"),
        Decimal("22000"),
        Decimal("22100"),
        Decimal("22250"),
        Decimal("22500"),
        Decimal("22850"),
        Decimal("23350"),
        Decimal("22880"),
        Decimal("23000"),
        Decimal("23220"),
        Decimal("23030"),
        Decimal("23150"),
        Decimal("23450"),
        Decimal("23300"),
        Decimal("23600"),
        Decimal("23500"),
        Decimal("23800"),
        Decimal("23900"),
        Decimal("24000"),
    ]
    lvl_bn = [
        Decimal("50000"),
        Decimal("48000"),
        Decimal("46600"),
        Decimal("45800"),
        Decimal("45300"),
        Decimal("45550"),
        Decimal("45900"),
        Decimal("46500"),
        Decimal("47300"),
        Decimal("48500"),
        Decimal("47400"),
        Decimal("47700"),
        Decimal("48200"),
        Decimal("47750"),
        Decimal("48050"),
        Decimal("48700"),
        Decimal("48350"),
        Decimal("49050"),
        Decimal("48850"),
        Decimal("49550"),
        Decimal("49750"),
        Decimal("50000"),
    ]
    aligned = align_risk_factor_observations(
        (
            RiskFactorObservationSeries(
                factor_key=fk_n,
                source="test-series",
                observations=tuple(
                    RiskFactorObservation(
                        observed_at=t,
                        value=v,
                        quality_status=DataQualityStatus.VALID,
                    )
                    for t, v in zip(obs_ts, lvl_n, strict=True)
                ),
            ),
            RiskFactorObservationSeries(
                factor_key=fk_bn,
                source="test-series",
                observations=tuple(
                    RiskFactorObservation(
                        observed_at=t,
                        value=v,
                        quality_status=DataQualityStatus.VALID,
                    )
                    for t, v in zip(obs_ts, lvl_bn, strict=True)
                ),
            ),
        ),
        policy=AlignmentPolicy.EXACT_UTC_TIMESTAMP_INTERSECTION,
    )
    hist_cfg = PortfolioHistoricalVarConfig(
        confidence_level=Decimal("0.95"),
        horizon=RiskHorizon(value=Decimal("5"), day_count=HorizonDayCount.ACT_365),
        attribution=PortfolioAttributionConfig(granularities=(PortfolioComponentKind.ASSET,)),
    )
    stress_scens = (
        PortfolioStressScenario(
            scenario_id="nse_crash",
            name="Market Crash",
            category=StressScenarioCategory.HYPOTHETICAL,
            factor_shocks=(
                StressFactorShock(factor=fk_n, shock_value=Decimal("-0.12")),
                StressFactorShock(factor=fk_bn, shock_value=Decimal("-0.12")),
            ),
            assumptions=StressScenarioAssumptions(allow_unused_factors=True),
        ),
    )

    overlay_cfg = PortfolioOverlayConfig(
        max_single_underlying_notional_share=Decimal("0.75"),
        max_portfolio_es_base=Decimal("160000"),
        max_portfolio_stress_loss_base=Decimal("160000"),
        asset_sectors={"NIFTY": "BROAD_INDEX", "BANKNIFTY": "BANKING"},
        max_sector_notional_share=Decimal("0.75"),
    )

    cand_map = {c.candidate_id: c for c in gen_res.candidates}
    selected_cands = [cand_map[ev.candidate_id] for ev in eval_batch.evaluated]
    batch_res = assess_portfolio_compatibility_batch(
        selected_cands,
        eval_batch.evaluated,
        portfolio=pf,
        portfolio_market_snapshot=pf_snap,
        overlay_config=overlay_cfg,
        aligned_returns=aligned,
        historical_var_config=hist_cfg,
        stress_scenarios=stress_scens,
        margin_schedule=margin_reg,
        market_context=ctx,
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
    )

    assert batch_res.assessed_count == len(selected_cands)
    assert batch_res.is_synthetic is False
    assert batch_res.research_only is True
    assert batch_res.live_trading_authorized is False

    # Bear Put Spread on NIFTY hedges negative BANKNIFTY short put delta -> lowers ES & stress!
    bps_assessments = [
        a for a in batch_res.assessments if a.family == StrategyFamily.BEAR_PUT_SPREAD
    ]
    csp_assessments = [
        a for a in batch_res.assessments if a.family == StrategyFamily.CASH_SECURED_PUT
    ]
    assert bps_assessments
    assert csp_assessments
    for bps in bps_assessments:
        assert bps.compatibility_status == PortfolioCompatibilityStatus.DIVERSIFYING_ACCEPTABLE
        assert bps.is_blocking is False
        assert (
            bps.tail_risk_by_method[RiskMethodology.HISTORICAL_SIMULATION].incremental_es_base
            < _ZERO
        )
        assert bps.stress_impact is not None
        assert bps.stress_impact.incremental_worst_stress_loss_base < _ZERO

    # Adding short put CSP alongside existing short BANKNIFTY put breaches portfolio ES/stress caps!
    for csp in csp_assessments:
        assert csp.is_blocking is True
        assert any(
            rc in csp.rejection_reasons
            for rc in (
                RejectionReasonCode.PORTFOLIO_VAR_ES_BREACH,
                RejectionReasonCode.PORTFOLIO_STRESS_BREACH,
            )
        )
