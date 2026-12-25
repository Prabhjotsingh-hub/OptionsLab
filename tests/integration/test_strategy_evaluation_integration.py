"""End-to-end integration tests for Stage 12.4 Strategy Evaluation Engine pipeline."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from backtesting.accounting.margin import VersionedMarginScheduleRegistry
from backtesting.accounting.models import MarginScheduleConfig
from backtesting.execution.enums import BrokeragePricingKind
from backtesting.execution.fees import VersionedFeeSchedule, VersionedFeeScheduleRegistry
from backtesting.execution.models import ExecutionPolicyConfig
from backtesting.validation.enums import WalkForwardMode
from core.enums import (
    AssetCategory,
    BarInterval,
    DataLatencyClass,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.market import MarketQuote
from core.models.market_data import (
    HistoricalOHLCVSeries,
    OHLCVBar,
    OptionChainEntry,
    OptionChainSnapshot,
    UnderlyingQuote,
)
from core.models.option import OptionContract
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
    EvaluationMetricStatus,
    ExpirySelectionMode,
    MarketContextStatus,
    OperatingMode,
    PhysicalDistributionSource,
    StrategyFamily,
    StrikeSelectionMode,
)
from strategy.evaluator import evaluate_strategy_candidates
from strategy.generator import generate_strategy_candidates
from strategy.models import (
    ExpirySelectionConfig,
    StrategyEvaluationConfig,
    StrategyFreshnessConfig,
    StrategyGenerationConfig,
    StrikeSelectionConfig,
)

_SHA = "a" * 64


def test_end_to_end_context_to_candidate_generation_to_evaluation_pipeline() -> None:
    as_of = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    exp1 = date(2026, 5, 28)
    exp2 = date(2026, 6, 25)
    spot = Decimal("24000")
    rate = Decimal("0.065")
    asset = UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )

    entries: list[OptionChainEntry] = []
    recs: list[CanonicalInstrumentRecord] = []
    tok = 80000
    for exp in (exp1, exp2):
        tte = Decimal((exp - as_of.date()).days) / Decimal("365")
        tag = exp.strftime("%d%b%y").upper()
        for opt_type in (OptionType.CALL, OptionType.PUT):
            sfx = "CE" if opt_type == OptionType.CALL else "PE"
            for strike in (Decimal("23500"), Decimal("24000"), Decimal("24500")):
                tok += 1
                cid = f"NIFTY{tag}{int(strike)}{sfx}"
                c = OptionContract(
                    contract_id=cid,
                    underlying_asset_id="NIFTY",
                    option_type=opt_type,
                    strike_price=strike,
                    expiration_date=exp,
                    exercise_style=ExerciseStyle.EUROPEAN,
                    settlement_type=SettlementType.CASH,
                    multiplier=Decimal("75"),
                    currency="INR",
                )
                theo = calculate_bsm_price(
                    option_type=opt_type,
                    spot_price=spot,
                    strike_price=strike,
                    time_to_expiration=tte,
                    risk_free_rate=rate,
                    volatility=Decimal("0.16"),
                ).theoretical_price
                mid = max(Decimal("5.0"), theo.quantize(Decimal("0.05")))
                entries.append(
                    OptionChainEntry(
                        contract=c,
                        quote=MarketQuote(
                            instrument_id=cid,
                            currency="INR",
                            bid=(mid - Decimal("1.0")).quantize(Decimal("0.05")),
                            ask=(mid + Decimal("1.0")).quantize(Decimal("0.05")),
                            bid_size=Decimal("100"),
                            ask_size=Decimal("100"),
                            last_price=mid,
                            quote_timestamp=as_of,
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
                        multiplier=Decimal("75"),
                        tick_size=Decimal("0.05"),
                        freeze_quantity=Decimal("20"),
                        currency="INR",
                        source_provider="nse_master",
                    )
                )

    uq = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id="NIFTY",
            currency="INR",
            bid=Decimal("23999"),
            ask=Decimal("24001"),
            bid_size=Decimal("100"),
            ask_size=Decimal("100"),
            last_price=spot,
            quote_timestamp=as_of,
            source="nse_feed_l1",
            quality_status=DataQualityStatus.VALID,
        ),
        volume=Decimal("500000"),
        retrieved_at=as_of,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    snap = OptionChainSnapshot(
        underlying=asset,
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
            point_prediction=0.03,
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
            point_prediction=0.03,
            lower_bound=-0.02,
            upper_bound=0.08,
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
            open=Decimal("23500") + Decimal(i * 15),
            high=Decimal("23520") + Decimal(i * 15),
            low=Decimal("23480") + Decimal(i * 15),
            close=Decimal("23505") + Decimal(i * 15),
            volume=Decimal("100000"),
            currency="INR",
            source="nse_daily_obs",
        )
        for i in range(30)
    )
    hist_series = HistoricalOHLCVSeries(
        asset=asset,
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
                schedule_id="fee_nse_fo_2026",
                jurisdiction="INDIA",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_source_references=("test_nse_fo",),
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
                schedule_id="margin_nse_fo_2026",
                exchange="NSE",
                segment="NSE_FO",
                currency="INR",
                effective_from_date=date(2026, 1, 1),
                authoritative_or_research_label="test_nse_margin",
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
                StrategyFamily.LONG_CALL,
                StrategyFamily.BULL_CALL_SPREAD,
                StrategyFamily.IRON_CONDOR,
                StrategyFamily.CALENDAR_SPREAD,
                StrategyFamily.COVERED_CALL,
            ),
            expiry_selection=ExpirySelectionConfig(
                mode=ExpirySelectionMode.DTE_RANGE,
                min_dte_days=5,
                max_dte_days=90,
                max_horizon_days=20,
            ),
            strike_selection=StrikeSelectionConfig(
                mode=StrikeSelectionMode.EXACT_STRIKE,
                exact_strikes=(Decimal("23500"), Decimal("24000"), Decimal("24500")),
            ),
            execution_policy=ExecutionPolicyConfig(),
            available_capital_budget=Decimal("4000000"),
            existing_reserved_cash=Decimal("250000"),
            max_risk_per_trade=Decimal("2500000"),
        ),
        fee_registry=fee_reg,
        margin_registry=margin_reg,
    )

    batch = evaluate_strategy_candidates(
        gen_res,
        ctx,
        univ,
        evaluation_config=StrategyEvaluationConfig(evaluation_horizon_days=20, mc_paths=200),
        fee_registry=fee_reg,
    )
    assert batch.operating_mode == OperatingMode.LIVE_ANALYTICAL
    assert batch.is_synthetic is False
    assert batch.evaluated_count >= 4
    assert batch.rejection_count >= 1
    for item in batch.evaluated:
        assert item.evaluation_horizon_days == 20
        assert item.physical_status == EvaluationMetricStatus.AVAILABLE
        assert item.physical_source == PhysicalDistributionSource.ML_CALIBRATED_STUDENT_T
        assert item.research_only is True
        assert item.live_trading_authorized is False
        assert item.physical_var_95 is not None and item.physical_es_95 is not None
        assert item.physical_es_95 >= item.physical_var_95
