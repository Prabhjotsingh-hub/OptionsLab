"""Unit & architecture-boundary tests for Phase 12.2 Market Context Engine."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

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
from market_data.historical.contracts import HistoricalOptionContract
from market_data.historical.enums import DataOrigin, ExpiryCadence, HistoricalDataGrade
from market_data.historical.instruments import HistoricalInstrumentVersion
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalPriceBar,
    HistoricalUnderlyingObservation,
)
from market_data.instruments import (
    CanonicalInstrumentRecord,
    InstrumentKind,
    InstrumentRegistry,
    InstrumentStatus,
)
from market_data.policies import StalenessPolicy
from ml.calibration.enums import CalibrationAvailabilityStatus, ClassificationCalibrationMethod
from ml.calibration.models import CalibratedForecastOutput, CalibrationProvenance
from ml.forecasting.enums import ForecastModelFamily, ForecastStatus
from ml.forecasting.models import (
    ForecastModelConfig,
    ForecastOutput,
    ForecastProvenance,
)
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
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus, RegimeModelFamily
from ml.regimes.models import RegimeInferenceResult, RegimeProbabilityVector, RegimeProvenance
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
    EpistemicOriginTag,
    MarketContextStatus,
    OperatingMode,
    RejectionReasonCode,
)
from strategy.exceptions import (
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyStaleDataError,
    StrategyValidationError,
)
from strategy.models import StrategyFreshnessConfig

_SHA = "b" * 64
_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP1 = date(2026, 5, 28)
_EXP2 = date(2026, 6, 25)


def _freshness() -> StrategyFreshnessConfig:
    return StrategyFreshnessConfig(
        underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
    )


def _nifty_asset() -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )


def _make_contract(
    strike: Decimal,
    opt_type: OptionType,
    exp: date = _EXP1,
) -> OptionContract:
    suffix = "CE" if opt_type == OptionType.CALL else "PE"
    tag = exp.strftime("%d%b%y").upper()
    return OptionContract(
        contract_id=f"NIFTY{tag}{int(strike)}{suffix}",
        underlying_asset_id="NIFTY",
        option_type=opt_type,
        strike_price=strike,
        expiration_date=exp,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )


def _make_option_chain_snapshot(
    asset: UnderlyingAsset,
    *,
    ts: datetime = _T0,
    spot: Decimal = Decimal("24000"),
    rate: Decimal = Decimal("0.065"),
    source: str = "nse_feed_l1",
    quality: DataQualityStatus = DataQualityStatus.VALID,
    bid_ask: bool = True,
) -> OptionChainSnapshot:
    entries: list[OptionChainEntry] = []
    strikes = [Decimal("23400"), Decimal("24000"), Decimal("24600")]
    for exp in (_EXP1, _EXP2):
        tte = Decimal((exp - ts.date()).days) / Decimal("365")
        for opt_type in (OptionType.CALL, OptionType.PUT):
            for k in strikes:
                vol = (
                    Decimal("0.18") if opt_type == OptionType.PUT and k < spot else Decimal("0.15")
                )
                theo = calculate_bsm_price(
                    option_type=opt_type,
                    spot_price=spot,
                    strike_price=k,
                    time_to_expiration=tte,
                    risk_free_rate=rate,
                    volatility=vol,
                ).theoretical_price
                mid = max(Decimal("1.0"), theo.quantize(Decimal("0.05")))
                bid = (mid - Decimal("0.50")).quantize(Decimal("0.05")) if bid_ask else None
                ask = (mid + Decimal("0.50")).quantize(Decimal("0.05")) if bid_ask else None
                c = _make_contract(k, opt_type, exp)
                q = MarketQuote(
                    instrument_id=c.contract_id,
                    currency="INR",
                    bid=bid,
                    ask=ask,
                    last_price=mid,
                    quote_timestamp=ts,
                    source=source,
                    quality_status=quality,
                )
                entries.append(
                    OptionChainEntry(
                        contract=c,
                        quote=q,
                        volume=Decimal("1200"),
                        open_interest=Decimal("25000"),
                    )
                )
    u_quote = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id=asset.asset_id,
            currency="INR",
            bid=spot - Decimal("1"),
            ask=spot + Decimal("1"),
            last_price=spot,
            quote_timestamp=ts,
            source=source,
            quality_status=quality,
        ),
        volume=Decimal("100000"),
        retrieved_at=ts,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    return OptionChainSnapshot(
        underlying=asset,
        underlying_quote=u_quote,
        valuation_timestamp=ts,
        retrieved_at=ts,
        source=source,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
        entries=tuple(entries),
    )


def _make_ohlcv_series(
    asset: UnderlyingAsset, *, ts: datetime = _T0, source: str = "nse_eod"
) -> HistoricalOHLCVSeries:
    bars = []
    px = Decimal("23600")
    for i in range(25):
        bt = ts - timedelta(days=25 - i)
        close = px + Decimal(i * 15)
        bars.append(
            OHLCVBar(
                instrument_id=asset.asset_id,
                bar_timestamp=bt,
                interval=BarInterval.ONE_DAY,
                open=close - Decimal("10"),
                high=close + Decimal("20"),
                low=close - Decimal("20"),
                close=close,
                volume=Decimal("10000"),
                currency=asset.currency,
                source=source,
                quality_status=DataQualityStatus.VALID,
            )
        )
    return HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_DAY,
        retrieved_at=ts,
        source=source,
        bars=tuple(bars),
    )


def _make_calibrated_dir(
    *,
    ts: datetime = _T0,
    is_synth: bool = False,
    status: ForecastStatus = ForecastStatus.VALID,
    cal_status: CalibrationAvailabilityStatus = CalibrationAvailabilityStatus.AVAILABLE,
    instrument_id: str = "NIFTY",
) -> CalibratedForecastOutput:
    raw = ForecastOutput(
        canonical_instrument_id=instrument_id,
        target_id="fwd_dir_up_5p",
        target_version="1.0.0",
        horizon_bars=5,
        issue_timestamp_utc=ts,
        feature_availability_cutoff_utc=ts,
        model_id="dir_model",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        model_version="1.0.0",
        artifact_id="art_dir_1",
        status=status,
        point_prediction=0.61 if status == ForecastStatus.VALID else None,
        prediction_unit=TargetUnit.BINARY_CLASS,
        provenance=ForecastProvenance(
            input_feature_versions={"ret_log_1p": "1.0.0"},
            source_data_origins=(DataOrigin.SYNTHETIC if is_synth else DataOrigin.OBSERVED,),
            is_synthetic_source=is_synth,
            training_start_utc=ts - timedelta(days=120),
            training_cutoff_utc=ts - timedelta(days=10),
            model_artifact_id="art_dir_1",
        ),
    )
    return CalibratedForecastOutput(
        raw_forecast=raw,
        calibration_status=cal_status,
        calibrated_probability=(
            0.59 if cal_status == CalibrationAvailabilityStatus.AVAILABLE else None
        ),
        calibration_method=(
            ClassificationCalibrationMethod.SIGMOID_PLATT
            if cal_status == CalibrationAvailabilityStatus.AVAILABLE
            else None
        ),
        provenance=CalibrationProvenance(
            base_model_artifact_id="art_dir_1",
            is_synthetic_source=is_synth,
        ),
    )


def _make_model_version(
    *,
    ts: datetime = _T0,
    lifecycle: ModelLifecycleState = ModelLifecycleState.PROMOTED,
    is_synth: bool = False,
    report_id: str | None = "eval_dir_1",
    verdict: ValidationVerdict | None = ValidationVerdict.PASS,
    emp_status: EmpiricalValidationStatus = (
        EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
    ),
) -> ModelVersionRecord:
    tgt = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_5p"))
    env = EnvironmentFingerprint(
        python_version="3.12.10",
        platform_system="Windows",
        platform_machine="AMD64",
        package_versions={"pydantic": "2.11.0"},
        fingerprint_sha256=_SHA,
    )
    cfg = ForecastModelConfig(
        model_id="dir_model",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        target_spec=tgt,
        feature_ids=("ret_log_1p",),
        min_training_samples=20,
    )
    origins = (DataOrigin.SYNTHETIC,) if is_synth else (DataOrigin.OBSERVED,)
    return ModelVersionRecord(
        model_id="dir_model",
        version_id="1.0.0",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        model_config_snapshot=cfg,
        hyperparameters={"C": 1.0},
        training_run_id="run_1",
        training_data_provenance_sha256=_SHA,
        source_data_origins=origins,
        is_synthetic_data=is_synth,
        feature_ids=("ret_log_1p",),
        feature_versions={"ret_log_1p": "1.0.0"},
        target_version="1.0.0",
        training_cutoff_utc=ts - timedelta(days=10),
        label_availability_cutoff_utc=ts - timedelta(days=10),
        random_seed=42,
        environment=env,
        artifact_manifests=(
            ArtifactManifest(
                artifact_id="art_dir_1",
                artifact_kind=ArtifactKind.FORECAST_MODEL,
                artifact_schema_version="1.0.0",
                content_sha256=_SHA,
                byte_length=512,
                storage_key="art_dir_1.json",
                model_id="dir_model",
                model_version_id="1.0.0",
                is_synthetic_source=is_synth,
            ),
        ),
        primary_artifact_id="art_dir_1",
        validation_report_id=report_id,
        validation_verdict=verdict,
        empirical_validation_status=emp_status,
        lifecycle_state=lifecycle,
        is_live_trading_authorized=False,
        transition_history=(
            LifecycleTransitionRecord(
                sequence_index=0,
                from_state=None,
                to_state=lifecycle,
                reason="Test setup",
                actor="tester",
                transition_checksum_sha256=_SHA,
            ),
        ),
        reproducibility=ReproducibilityMetadata(
            model_id="dir_model",
            model_version_id="1.0.0",
            training_run_id="run_1",
            model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
            config_sha256=_SHA,
            hyperparameters_sha256=_SHA,
            training_data_checksum_sha256=_SHA,
            feature_versions={"ret_log_1p": "1.0.0"},
            target_version="1.0.0",
            training_cutoff_utc=ts - timedelta(days=10),
            random_seed=42,
            environment=env,
        ),
        immutable_core_checksum_sha256=_SHA,
        version_checksum_sha256=_SHA,
    )


def _make_validation_report(
    *,
    eval_id: str = "eval_dir_1",
    instrument_id: str = "NIFTY",
    verdict: ValidationVerdict = ValidationVerdict.PASS,
    is_synth: bool = False,
    emp_status: EmpiricalValidationStatus = (
        EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
    ),
) -> ComprehensiveWalkForwardReport:
    tgt = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_5p"))
    return ComprehensiveWalkForwardReport(
        evaluation_id=eval_id,
        canonical_instrument_id=instrument_id,
        target_spec=tgt,
        feature_ids=("ret_log_1p",),
        feature_versions={"ret_log_1p": "1.0.0"},
        walk_forward_mode=WalkForwardMode.EXPANDING,
        benchmark_model_id="dummy_bench",
        settings=WalkForwardEvaluationSettings(
            evaluation_id=eval_id,
            benchmark_model_id="dummy_bench",
        ),
        eligibility_summary=DataEligibilitySummary(
            total_input_samples=100,
            eligible_sample_count=100,
            excluded_count=0,
            source_data_origins=(DataOrigin.SYNTHETIC if is_synth else DataOrigin.OBSERVED,),
            is_synthetic_source=is_synth,
            eligibility_checksum_sha256=_SHA,
        ),
        fold_records_by_model={"dir_model": ()},
        aggregations_by_model={},
        benchmark_comparisons=(),
        diebold_mariano_results=(),
        leakage_clean=True,
        verdict=verdict,
        verdict_rationale="Test WF verdict.",
        empirical_validation_status=emp_status,
        is_synthetic_data=is_synth,
        report_checksum_sha256=_SHA,
    )


def _make_monitoring_report(
    *,
    ts: datetime = _T0,
    severity: MonitoringAlertSeverity = MonitoringAlertSeverity.NORMAL,
    is_synth: bool = False,
) -> MonitoringReport:
    return MonitoringReport(
        report_id="mon_1",
        model_id="dir_model",
        model_version_id="1.0.0",
        baseline_id="base_1",
        baseline_checksum_sha256=_SHA,
        threshold_config=MonitoringThresholdConfig(),
        evaluation_as_of_utc=ts,
        current_window_start_utc=ts - timedelta(days=5),
        current_window_end_utc=ts,
        source_data_origins=(DataOrigin.SYNTHETIC if is_synth else DataOrigin.OBSERVED,),
        is_synthetic_data=is_synth,
        observation_count=50,
        excluded_count=0,
        data_quality=DataQualityReport(
            total_observations=50,
            valid_feature_observations=50,
            valid_prediction_observations=50,
            released_label_observations=40,
            duplicate_count=0,
            status=severity,
        ),
        feature_drift=FeatureDriftReport(
            overall_status=severity,
            per_feature=(),
        ),
        prediction_drift=PredictionDriftReport(
            current_count=50,
            valid_prediction_count=50,
            abstention_rate=0.0,
            status=severity,
            note="OK",
        ),
        performance=PerformanceMonitoringReport(
            labeled_sample_count=40,
            premature_labels_excluded_count=0,
            status=severity,
            note="OK",
        ),
        calibration=CalibrationMonitoringReport(
            labeled_sample_count=40,
            status=severity,
            note="OK",
        ),
        uncertainty=UncertaintyMonitoringReport(
            labeled_sample_count=40,
            status=severity,
            note="OK",
        ),
        alerts=(),
        overall_status=severity,
        summary_note="Test monitoring report",
        report_checksum_sha256=_SHA,
    )


def test_build_market_context_live_happy_path_surface_skew_greeks_hv() -> None:
    asset = _nifty_asset()
    chain = _make_option_chain_snapshot(asset, ts=_T0, source="nse_live")
    bars = _make_ohlcv_series(asset, ts=_T0, source="nse_historical")
    fc = _make_calibrated_dir(ts=_T0, is_synth=False)
    mv = _make_model_version(ts=_T0, is_synth=False)
    vr = _make_validation_report(is_synth=False)
    mr = _make_monitoring_report(ts=_T0, severity=MonitoringAlertSeverity.NORMAL, is_synth=False)

    snap, universe = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        historical_bars=bars,
        forecast_outputs=[fc],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr},
        monitoring_reports={"mon_1": mr},
        calendar=build_nse_default_session_calendar(),
    )
    assert snap.context_status == MarketContextStatus.VALID_OBSERVED
    assert snap.eligibility.is_eligible_for_recommendation_generation is True
    assert snap.eligibility.is_eligible_for_live_mode is True
    assert snap.eligibility.live_trading_authorized is False
    assert snap.eligibility.research_only is True
    assert snap.provenance.is_synthetic is False
    assert snap.volatility_summary is not None
    assert snap.volatility_summary.call_surface is not None
    assert snap.volatility_summary.put_surface is not None
    assert snap.volatility_summary.trailing_hv_20d is not None
    assert snap.volatility_summary.atm_iv_call is not None
    assert snap.volatility_summary.atm_iv_put is not None
    assert snap.volatility_summary.matched_delta_risk_reversal_25d is not None
    assert universe is not None
    assert all(q.bsm_implied_vol is not None and q.bsm_delta is not None for q in universe.entries)

    # Deterministic repeatability + IST timezone equivalence
    ist_as_of = _T0.astimezone(timezone(timedelta(hours=5, minutes=30)))
    snap2, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=ist_as_of,
        risk_free_rate="0.065",
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        historical_bars=bars,
        forecast_outputs=[fc],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr},
        monitoring_reports={"mon_1": mr},
    )
    assert snap2.context_id == snap.context_id
    assert snap2.context_checksum_sha256 == snap.context_checksum_sha256


def test_build_market_context_historical_and_registry_enrichment() -> None:
    asset = _nifty_asset()
    c_call = _make_contract(Decimal("24000"), OptionType.CALL, _EXP1)
    c_put = _make_contract(Decimal("24000"), OptionType.PUT, _EXP1)

    rec_call = CanonicalInstrumentRecord(
        exchange="NSE",
        segment="NSE_FO",
        instrument_key=c_call.contract_id,
        exchange_token="50001",
        trading_symbol=c_call.contract_id,
        instrument_kind=InstrumentKind.OPTION,
        underlying_symbol="NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal("24000"),
        expiration_date=_EXP1,
        multiplier=Decimal("75"),
        exercise_style=ExerciseStyle.EUROPEAN,
        currency="INR",
        source_provider="mock_nse",
    )
    rec_put = CanonicalInstrumentRecord(
        exchange="NSE",
        segment="NSE_FO",
        instrument_key=c_put.contract_id,
        exchange_token="50002",
        trading_symbol=c_put.contract_id,
        instrument_kind=InstrumentKind.OPTION,
        underlying_symbol="NIFTY",
        option_type=OptionType.PUT,
        strike_price=Decimal("24000"),
        expiration_date=_EXP1,
        multiplier=Decimal("75"),
        exercise_style=ExerciseStyle.EUROPEAN,
        currency="INR",
        source_provider="mock_nse",
    )
    registry = InstrumentRegistry()
    registry.ingest([rec_call, rec_put])

    u_obs = HistoricalUnderlyingObservation(
        underlying_id="NIFTY",
        price=Decimal("24000"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        currency="INR",
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
        ),
    )
    hq_call = HistoricalOptionQuote(
        canonical_instrument_id=c_call.contract_id,
        currency="INR",
        last_price=Decimal("310.0"),
        closing_settlement_price=Decimal("310.0"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
        ),
    )
    hq_put = HistoricalOptionQuote(
        canonical_instrument_id=c_put.contract_id,
        currency="INR",
        last_price=Decimal("215.0"),
        closing_settlement_price=Decimal("215.0"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
        ),
    )
    h_chain = HistoricalOptionChainSnapshot(
        snapshot_id="hsnap_1",
        underlying=u_obs,
        quotes=(hq_call, hq_put),
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        source="nse_eod",
    )
    ver_put = HistoricalInstrumentVersion(
        canonical_instrument_id=c_put.contract_id,
        underlying_id="NIFTY",
        exchange="NSE",
        segment="NSE_FO",
        instrument_kind=InstrumentKind.OPTION,
        trading_symbol=c_put.contract_id,
        currency="INR",
        status=InstrumentStatus.ACTIVE,
        effective_from_utc=datetime(2026, 4, 1, 3, 45, tzinfo=UTC),
        available_at_utc=datetime(2026, 4, 1, 3, 45, tzinfo=UTC),
        multiplier=Decimal("75"),
        source_provider="nse_master",
    )
    hc_put = HistoricalOptionContract(
        instrument=ver_put,
        underlying_instrument_id="NIFTY",
        option_type=OptionType.PUT,
        strike_price=Decimal("24000"),
        expiration_date=_EXP1,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        lot_size=Decimal("75"),
        contract_multiplier=Decimal("75"),
        currency="INR",
        expiry_cadence=ExpiryCadence.MONTHLY,
        listed_at_utc=datetime(2026, 4, 1, 3, 45, tzinfo=UTC),
    )
    hist_bars = [
        HistoricalPriceBar(
            canonical_instrument_id="NIFTY",
            interval=BarInterval.ONE_DAY,
            observation_timestamp_utc=_T0 - timedelta(days=25 - i),
            available_at_utc=_T0 - timedelta(days=25 - i),
            currency="INR",
            open=Decimal("23700"),
            high=Decimal("24100"),
            low=Decimal("23650"),
            close=Decimal("23700") + Decimal(i * 10),
            volume=Decimal("1000"),
            quality_status=DataQualityStatus.VALID,
            provenance=HistoricalDataProvenance(
                source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
            ),
        )
        for i in range(25)
    ]

    # Registry resolves c_call via settlement_types_by_contract; hc_put supplies c_put
    snap, universe = build_market_context(
        u_obs,
        h_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        underlying_asset=asset,
        historical_bars=hist_bars,
        historical_contracts={c_put.contract_id: hc_put},
        settlement_types_by_contract={c_call.contract_id: SettlementType.CASH},
        instrument_registry=registry,
    )
    assert snap.context_status == MarketContextStatus.VALID_OBSERVED
    assert snap.eligibility.is_eligible_for_recommendation_generation is True
    assert EpistemicOriginTag.OBSERVED_EOD_SETTLEMENT in snap.provenance.data_origins
    assert universe is not None
    assert universe.entries[0].canonical_record == rec_call
    assert universe.entries[1].canonical_record == rec_put

    # EOD-only quotes blocked in LIVE_ANALYTICAL when require_two_sided_l1_for_live=True
    live_eod_snap, _ = build_market_context(
        u_obs,
        h_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        underlying_asset=asset,
        historical_contracts={c_put.contract_id: hc_put},
        settlement_types_by_contract={c_call.contract_id: SettlementType.CASH},
        instrument_registry=registry,
    )
    assert live_eod_snap.context_status == MarketContextStatus.DEGRADED_FALLBACK_ONLY
    assert (
        RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY
        in live_eod_snap.eligibility.rejection_reasons
    )


def test_stale_missing_session_and_causality_rejections() -> None:
    asset = _nifty_asset()
    chain = _make_option_chain_snapshot(asset, ts=_T0 - timedelta(minutes=15), source="nse_live")

    # Stale under 60s policy
    stale_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("60")),
            chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("60")),
        ),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
    )
    assert stale_snap.context_status == MarketContextStatus.BLOCKED_STALE_DATA
    assert stale_snap.eligibility.is_eligible_for_recommendation_generation is False
    assert RejectionReasonCode.STALE_MARKET_DATA in stale_snap.eligibility.rejection_reasons

    # fail_on_ineligible raises typed StrategyStaleDataError
    with pytest.raises(StrategyStaleDataError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=StrategyFreshnessConfig(
                underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("60")),
                chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("60")),
            ),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            fail_on_ineligible=True,
        )

    # Missing chain
    no_chain, univ = build_market_context(
        chain.underlying_quote,
        None,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert no_chain.context_status == MarketContextStatus.BLOCKED_MISSING_CHAIN
    assert univ is None

    # Halted session -> BLOCKED_SESSION_HALTED
    halted_u = UnderlyingQuote(
        asset=asset,
        quote=chain.underlying_quote.quote,
        retrieved_at=_T0,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.HALTED,
    )
    halted_snap, _ = build_market_context(
        halted_u,
        _make_option_chain_snapshot(asset, ts=_T0, source="nse_live"),
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert halted_snap.context_status == MarketContextStatus.BLOCKED_SESSION_HALTED

    # Future underlying timestamp -> StrategyContextError
    with pytest.raises(StrategyContextError):
        build_market_context(
            _make_option_chain_snapshot(asset, ts=_T0 + timedelta(minutes=1)).underlying_quote,
            None,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        )


def test_ml_governance_regime_calibration_and_synthetic_gates() -> None:
    asset = _nifty_asset()
    chain = _make_option_chain_snapshot(asset, ts=_T0, source="nse_live")

    # 1. Synthetic forecast rejected in LIVE_ANALYTICAL
    fc_synth = _make_calibrated_dir(ts=_T0, is_synth=True)
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_synth],
        )

    # 2. Research mode accepts synthetic forecast cleanly with VALID_SYNTHETIC_RESEARCH
    syn_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        forecast_outputs=[fc_synth],
    )
    assert syn_snap.context_status == MarketContextStatus.VALID_SYNTHETIC_RESEARCH
    assert syn_snap.provenance.is_synthetic is True

    # 3. LIVE_ANALYTICAL with PROMOTED model BUT FAIL validation report -> blocked!
    fc_obs = _make_calibrated_dir(ts=_T0, is_synth=False)
    mv = _make_model_version(ts=_T0, is_synth=False)
    vr_fail = _make_validation_report(
        verdict=ValidationVerdict.FAIL_BENCHMARK_NOT_BEATEN, is_synth=False
    )
    bad_val_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        forecast_outputs=[fc_obs],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr_fail},
    )
    assert bad_val_snap.context_status == MarketContextStatus.DEGRADED_FALLBACK_ONLY
    assert bad_val_snap.eligibility.is_eligible_for_live_mode is False
    assert RejectionReasonCode.UNVALIDATED_ML_FORECAST in bad_val_snap.eligibility.rejection_reasons

    # 4. Cross-instrument ValidationReport raises StrategyDataProvenanceError
    vr_other_inst = _make_validation_report(instrument_id="BANKNIFTY", is_synth=False)
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_obs],
            model_versions={"dir_model": mv},
            validation_reports={"eval_dir_1": vr_other_inst},
        )

    # 5. CRITICAL monitoring blocks LIVE_ANALYTICAL even with PASS WF report
    vr_pass = _make_validation_report(verdict=ValidationVerdict.PASS, is_synth=False)
    mr_crit = _make_monitoring_report(
        ts=_T0, severity=MonitoringAlertSeverity.CRITICAL, is_synth=False
    )
    crit_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        forecast_outputs=[fc_obs],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr_pass},
        monitoring_reports={"mon_1": mr_crit},
    )
    assert crit_snap.eligibility.is_eligible_for_live_mode is False
    assert RejectionReasonCode.UNVALIDATED_ML_FORECAST in crit_snap.eligibility.rejection_reasons

    # 6. Forward-filtered check on regime_result
    smoothed_reg = RegimeInferenceResult(
        canonical_instrument_id="NIFTY",
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        inference_timestamp_utc=_T0,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version="1.0.0",
        artifact_id="reg_1",
        status=RegimeInferenceStatus.VALID,
        raw_state_id="S0",
        canonical_state_id=0,
        canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
        probability_vector=RegimeProbabilityVector(
            canonical_labels=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            ),
            probabilities=(0.70, 0.25, 0.05),
        ),
        most_likely_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
        is_forward_filtered=True,
        provenance=RegimeProvenance(
            feature_versions={"v": "1.0.0"},
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            model_artifact_id="reg_1",
        ),
    ).model_copy()
    object.__setattr__(smoothed_reg, "is_forward_filtered", False)
    with pytest.raises(StrategyContextError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            regime_result=smoothed_reg,
        )

    # 7. Uncalibrated output blocked
    uncal = _make_calibrated_dir(
        ts=_T0,
        is_synth=False,
        cal_status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
    )
    uncal_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        forecast_outputs=[uncal],
    )
    assert RejectionReasonCode.UNVALIDATED_ML_FORECAST in uncal_snap.eligibility.rejection_reasons

    # 8. Invalid runtime operating_mode rejected cleanly
    with pytest.raises((StrategyValidationError, ValueError)):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode="INVALID_MODE",  # type: ignore[arg-type]
        )


def test_context_additional_edge_cases_and_error_paths() -> None:
    asset = _nifty_asset()
    chain = _make_option_chain_snapshot(asset, ts=_T0, source="nse_live")

    # Duplicate BINARY_CLASS forecast raises StrategyContextError
    fc1 = _make_calibrated_dir(ts=_T0, is_synth=False)
    fc2 = _make_calibrated_dir(ts=_T0, is_synth=False)
    with pytest.raises(StrategyContextError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            forecast_outputs=[fc1, fc2],
        )

    # Uncertain & ABSTAINED regimes emit expected notes / rejection codes
    uncertain_reg = RegimeInferenceResult(
        canonical_instrument_id="NIFTY",
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        inference_timestamp_utc=_T0,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version="1.0.0",
        artifact_id="reg_1",
        status=RegimeInferenceStatus.VALID,
        raw_state_id="S0",
        canonical_state_id=0,
        canonical_label=CanonicalRegimeLabel.LOW_VOLATILITY,
        probability_vector=RegimeProbabilityVector(
            canonical_labels=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.ELEVATED_VOLATILITY,
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            ),
            probabilities=(0.45, 0.35, 0.20),
        ),
        most_likely_regime=CanonicalRegimeLabel.LOW_VOLATILITY,
        is_uncertain=True,
        uncertainty_reason="entropy near boundary",
        is_forward_filtered=True,
        provenance=RegimeProvenance(
            feature_versions={"v": "1.0.0"},
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            model_artifact_id="reg_1",
        ),
    )
    unc_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        regime_result=uncertain_reg,
    )
    assert any("entropy near boundary" in n for n in unc_snap.eligibility.model_evidence_notes)

    abstained_reg = RegimeInferenceResult(
        canonical_instrument_id="NIFTY",
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        inference_timestamp_utc=_T0,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version="1.0.0",
        artifact_id="reg_1",
        status=RegimeInferenceStatus.ABSTAINED_WARMUP,
        is_uncertain=True,
        reason="warm-up",
        is_forward_filtered=True,
        provenance=RegimeProvenance(
            feature_versions={"v": "1.0.0"},
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            model_artifact_id="reg_1",
        ),
    )
    abs_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        regime_result=abstained_reg,
    )
    assert (
        RejectionReasonCode.REGIME_ABSTAINED_OR_UNCERTAIN in abs_snap.eligibility.rejection_reasons
    )

    # Stale forecast beyond max_forecast_age_seconds flags STALE_MARKET_DATA
    stale_fc = _make_calibrated_dir(ts=_T0 - timedelta(days=5), is_synth=False)
    stale_fc_snap, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        forecast_outputs=[stale_fc],
    )
    assert RejectionReasonCode.STALE_MARKET_DATA in stale_fc_snap.eligibility.rejection_reasons

    # fail_on_ineligible raises StrategyContextError on missing option chain (non-stale block)
    with pytest.raises(StrategyContextError):
        build_market_context(
            chain.underlying_quote,
            None,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            fail_on_ineligible=True,
        )


def test_stage_12_2_ast_architecture_and_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    strategy_dir = repo_root / "strategy"
    py_files = sorted(strategy_dir.glob("*.py"))
    allowed_names = {
        "__init__.py",
        "enums.py",
        "exceptions.py",
        "models.py",
        "context.py",
        "universe.py",
        "generator.py",
        "evaluator.py",
        "portfolio_overlay.py",
        "ranking.py",
        "explainer.py",
        "pipeline.py",
        "validation.py",
    }
    assert {p.name for p in py_files} == allowed_names

    forbidden_modules = {
        "app",
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "yfinance",
        "requests",
        "httpx",
        "aiohttp",
    }
    forbidden_prefixes = ("app.",)

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        assert "datetime.now" not in src
        assert "date.today" not in src
        assert "time.time(" not in src
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden_modules
                    assert not alias.name.startswith(forbidden_prefixes)
                    if py_path.name not in ("__init__.py", "pipeline.py"):
                        assert not alias.name.startswith("strategy.pipeline")
                    if py_path.name == "explainer.py":
                        assert not alias.name.startswith("strategy.validation")
                    if py_path.name == "validation.py":
                        assert not alias.name.startswith("strategy.explainer")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                root_pkg = node.module.split(".", 1)[0]
                assert root_pkg not in forbidden_modules
                assert not node.module.startswith(forbidden_prefixes)
                if py_path.name not in ("__init__.py", "pipeline.py"):
                    assert not node.module.startswith("strategy.pipeline")
                if py_path.name == "explainer.py":
                    assert not node.module.startswith("strategy.validation")
                if py_path.name == "validation.py":
                    assert not node.module.startswith("strategy.explainer")


def test_audit_1b_model_version_strict_resolution_and_ml_causality_and_monitoring() -> None:
    from ml.calibration.enums import RegressionUncertaintyMethod
    from ml.calibration.models import PredictionIntervalOutput

    asset = _nifty_asset()
    chain = _make_option_chain_snapshot(asset, ts=_T0, source="nse_live")
    fc_obs = _make_calibrated_dir(ts=_T0, is_synth=False)
    mv = _make_model_version(ts=_T0, is_synth=False)
    vr = _make_validation_report(verdict=ValidationVerdict.PASS, is_synth=False)

    # C1: Never endswith-match "21.0.0" to "1.0.0"
    mv_21 = mv.model_copy(
        update={
            "version_id": "21.0.0",
            "model_config_snapshot": mv.model_config_snapshot.model_copy(
                update={"model_version": "21.0.0"}
            ),
        }
    )
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_obs],
            model_versions={"dir_model": mv_21},
            validation_reports={"eval_dir_1": vr},
        )

    # C1: Mismatched model_family / primary_artifact_id / target_spec rejected
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_obs],
            model_versions={"dir_model": mv.model_copy(update={"primary_artifact_id": "wrong"})},
            validation_reports={"eval_dir_1": vr},
        )
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_obs],
            model_versions={
                "dir_model": mv.model_copy(
                    update={"model_family": ForecastModelFamily.RIDGE_REGRESSION}
                )
            },
            validation_reports={"eval_dir_1": vr},
        )

    # H1: Select latest non-future monitoring report, reject stale & UNAVAILABLE in LIVE
    mr_old = _make_monitoring_report(
        ts=_T0 - timedelta(days=5), severity=MonitoringAlertSeverity.CRITICAL, is_synth=False
    ).model_copy(update={"report_id": "mon_old"})
    mr_new = _make_monitoring_report(
        ts=_T0 - timedelta(hours=1), severity=MonitoringAlertSeverity.NORMAL, is_synth=False
    ).model_copy(update={"report_id": "mon_new"})
    snap_latest, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        forecast_outputs=[fc_obs],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr},
        monitoring_reports={"mon_old": mr_old, "mon_new": mr_new},
    )
    assert snap_latest.provenance.model_provenance_by_target[
        "fwd_dir_up_5p"
    ].monitoring_report_id == ("mon_new")
    assert snap_latest.eligibility.is_eligible_for_live_mode is True

    mr_stale = _make_monitoring_report(
        ts=_T0 - timedelta(days=10), severity=MonitoringAlertSeverity.NORMAL, is_synth=False
    )
    snap_stale_mon, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=StrategyFreshnessConfig(
            underlying_staleness=_freshness().underlying_staleness,
            chain_staleness=_freshness().chain_staleness,
            max_monitoring_age_seconds=3600,
        ),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        forecast_outputs=[fc_obs],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr},
        monitoring_reports={"mon_1": mr_stale},
    )
    assert snap_stale_mon.eligibility.is_eligible_for_live_mode is False
    assert (
        RejectionReasonCode.UNVALIDATED_ML_FORECAST in snap_stale_mon.eligibility.rejection_reasons
    )

    mr_unavail = _make_monitoring_report(
        ts=_T0, severity=MonitoringAlertSeverity.UNAVAILABLE, is_synth=False
    )
    snap_unavail, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        forecast_outputs=[fc_obs],
        model_versions={"dir_model": mv},
        validation_reports={"eval_dir_1": vr},
        monitoring_reports={"mon_1": mr_unavail},
    )
    assert snap_unavail.eligibility.is_eligible_for_live_mode is False
    assert RejectionReasonCode.UNVALIDATED_ML_FORECAST in snap_unavail.eligibility.rejection_reasons

    # H1: BINARY_CLASS calibrated_probability=None -> rejected
    fc_no_prob = fc_obs.model_copy(update={"calibrated_probability": None})
    snap_no_prob, _ = build_market_context(
        chain.underlying_quote,
        chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        forecast_outputs=[fc_no_prob],
    )
    assert RejectionReasonCode.UNVALIDATED_ML_FORECAST in snap_no_prob.eligibility.rejection_reasons

    # H1: Synthetic leakage via nested prediction_interval triggers LIVE rejection
    raw_ret = ForecastOutput(
        canonical_instrument_id="NIFTY",
        target_id="fwd_ret_5p",
        target_version="1.0.0",
        horizon_bars=5,
        issue_timestamp_utc=_T0,
        feature_availability_cutoff_utc=_T0,
        model_id="ret_model",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        model_version="1.0.0",
        artifact_id="art_ret_1",
        status=ForecastStatus.VALID,
        point_prediction=0.01,
        prediction_unit=TargetUnit.LOG_RETURN,
        provenance=ForecastProvenance(
            input_feature_versions={"ret_log_1p": "1.0.0"},
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            training_start_utc=_T0 - timedelta(days=90),
            training_cutoff_utc=_T0 - timedelta(days=10),
            model_artifact_id="art_ret_1",
        ),
    )
    fc_synth_pi = CalibratedForecastOutput(
        raw_forecast=raw_ret,
        calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
        prediction_interval=PredictionIntervalOutput(
            nominal_coverage=0.90,
            point_prediction=0.01,
            lower_bound=-0.02,
            upper_bound=0.04,
            interval_width=0.06,
            requires_central_containment=True,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            calibration_artifact_id="cal_ret_1",
            model_id="ret_model",
            model_version="1.0.0",
            target_id="fwd_ret_5p",
            target_version="1.0.0",
            horizon_bars=5,
            prediction_unit=TargetUnit.LOG_RETURN,
            calibration_start_utc=_T0 - timedelta(days=40),
            calibration_end_utc=_T0 - timedelta(days=1),
            calibration_sample_count=50,
            source_data_origins=(DataOrigin.SYNTHETIC,),
            is_synthetic_source=True,
            status=CalibrationAvailabilityStatus.AVAILABLE,
            assumptions_disclosure="Synthetic test interval",
        ),
        provenance=CalibrationProvenance(
            base_model_artifact_id="art_ret_1",
            is_synthetic_source=False,
        ),
    )
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_synth_pi],
        )

    # H2: Future ML training/label/calibration cutoffs raise StrategyContextError
    fc_fut_train = fc_obs.model_copy(
        update={
            "raw_forecast": fc_obs.raw_forecast.model_copy(
                update={
                    "provenance": fc_obs.raw_forecast.provenance.model_copy(
                        update={"training_cutoff_utc": _T0 + timedelta(seconds=1)}
                    )
                }
            )
        }
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            forecast_outputs=[fc_fut_train],
        )
    with pytest.raises(StrategyContextError):
        build_market_context(
            chain.underlying_quote,
            chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            forecast_outputs=[fc_obs],
            model_versions={
                "dir_model": mv.model_copy(
                    update={"label_availability_cutoff_utc": _T0 + timedelta(seconds=1)}
                )
            },
        )


def test_audit_1b_digests_smile_isolation_hv_common_expiry_calendar_and_m1_to_m4() -> None:
    asset = _nifty_asset()
    base_chain = _make_option_chain_snapshot(asset, ts=_T0, source="nse_live")

    # C2: Mutating a single option quote bid/ask flips BOTH chain digest & context checksum
    mod_entries = list(base_chain.entries)
    e0 = mod_entries[0]
    mod_entries[0] = OptionChainEntry(
        contract=e0.contract,
        quote=e0.quote.model_copy(
            update={
                "bid": (e0.quote.bid or Decimal("1")) + Decimal("1"),
                "ask": (e0.quote.ask or Decimal("2")) + Decimal("1"),
            }
        ),
        volume=e0.volume,
        open_interest=e0.open_interest,
    )
    alt_chain = base_chain.model_copy(update={"entries": tuple(mod_entries)})
    s1, u1 = build_market_context(
        base_chain.underlying_quote,
        base_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    s2, u2 = build_market_context(
        alt_chain.underlying_quote,
        alt_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert u1 is not None and u2 is not None
    assert u1.universe_checksum_sha256 != u2.universe_checksum_sha256
    assert s1.option_chain_digest_sha256 != s2.option_chain_digest_sha256
    assert s1.context_checksum_sha256 != s2.context_checksum_sha256

    # H3: Isolate single arbitrage-violating quote without dropping valid expiry smile
    bad_entries = list(base_chain.entries)
    idx_call_23400 = next(
        i
        for i, ent in enumerate(bad_entries)
        if ent.contract.expiration_date == _EXP1
        and ent.contract.option_type == OptionType.CALL
        and ent.contract.strike_price == Decimal("23400")
    )
    bad_e = bad_entries[idx_call_23400]
    bad_entries[idx_call_23400] = OptionChainEntry(
        contract=bad_e.contract,
        quote=bad_e.quote.model_copy(
            update={"bid": Decimal("1.0"), "ask": Decimal("2.0"), "last_price": Decimal("1.5")}
        ),
    )
    iso_chain = base_chain.model_copy(update={"entries": tuple(bad_entries)})
    iso_snap, iso_u = build_market_context(
        iso_chain.underlying_quote,
        iso_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert iso_snap.volatility_summary is not None
    assert iso_snap.volatility_summary.call_surface is not None
    assert iso_u is not None
    solved_exp1_calls = [
        q
        for q in iso_u.entries
        if q.contract.expiration_date == _EXP1
        and q.contract.option_type == OptionType.CALL
        and q.bsm_implied_vol is not None
    ]
    assert len(solved_exp1_calls) == 2  # 24000 & 24600 survived while 23400 was isolated

    # H4: Non-daily bar interval & mixed adjusted/unadjusted close rejected
    hourly_bars = HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_HOUR,
        retrieved_at=_T0,
        source="nse_hist",
        bars=tuple(
            b.model_copy(update={"interval": BarInterval.ONE_HOUR})
            for b in _make_ohlcv_series(asset, ts=_T0).bars
        ),
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            base_chain.underlying_quote,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            historical_bars=hourly_bars,
        )

    raw_series = _make_ohlcv_series(asset, ts=_T0)
    mixed_bars = tuple(
        b.model_copy(update={"adjusted_close": b.close if i % 2 == 0 else None})
        for i, b in enumerate(raw_series.bars)
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            base_chain.underlying_quote,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            historical_bars=raw_series.model_copy(update={"bars": mixed_bars}),
        )

    # H4: Truncated window note when > 21 valid closes
    s_hv, _ = build_market_context(
        base_chain.underlying_quote,
        base_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        historical_bars=raw_series,
    )
    assert any("truncated from 25" in n for n in s_hv.eligibility.model_evidence_notes)

    # H2: Option chain valuation_timestamp stale triggers STALE_MARKET_DATA + BLOCKED_STALE_DATA
    old_val_chain = base_chain.model_copy(
        update={
            "valuation_timestamp": _T0 - timedelta(minutes=10),
            "entries": tuple(
                OptionChainEntry(
                    contract=e.contract,
                    quote=e.quote.model_copy(
                        update={"quote_timestamp": _T0 - timedelta(minutes=10)}
                    ),
                )
                for e in base_chain.entries
            ),
        }
    )
    stale_val_snap, _ = build_market_context(
        base_chain.underlying_quote,
        old_val_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert stale_val_snap.context_status == MarketContextStatus.BLOCKED_STALE_DATA
    assert RejectionReasonCode.STALE_MARKET_DATA in stale_val_snap.eligibility.rejection_reasons

    # H3: Exact zero-volatility intrinsic boundary preserves bsm_implied_vol=0 (delta=None)
    itm_call = _make_contract(Decimal("23000"), OptionType.CALL, _EXP1)
    tte_zero = Decimal((_EXP1 - _T0.date()).days) / Decimal("365")
    intrinsic_px = calculate_bsm_price(
        option_type=OptionType.CALL,
        spot_price=Decimal("24000"),
        strike_price=Decimal("23000"),
        time_to_expiration=tte_zero,
        risk_free_rate=Decimal("0.065"),
        volatility=Decimal("0"),
    ).theoretical_price
    zero_vol_chain = base_chain.model_copy(
        update={
            "entries": (
                OptionChainEntry(
                    contract=itm_call,
                    quote=MarketQuote(
                        instrument_id=itm_call.contract_id,
                        currency="INR",
                        last_price=intrinsic_px,
                        quote_timestamp=_T0,
                        source="nse_live",
                        quality_status=DataQualityStatus.VALID,
                    ),
                ),
            )
        }
    )
    _, zero_u = build_market_context(
        zero_vol_chain.underlying_quote,
        zero_vol_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert zero_u is not None
    assert zero_u.entries[0].bsm_implied_vol == Decimal("0")
    assert zero_u.entries[0].bsm_delta is None

    # H5: Disjoint expiries -> matched_delta_risk_reversal_25d=None; far strikes -> atm_iv=None
    disjoint_entries = [
        e
        for e in base_chain.entries
        if (e.contract.option_type == OptionType.CALL and e.contract.expiration_date == _EXP1)
        or (e.contract.option_type == OptionType.PUT and e.contract.expiration_date == _EXP2)
    ]
    disjoint_chain = base_chain.model_copy(update={"entries": tuple(disjoint_entries)})
    dis_snap, _ = build_market_context(
        disjoint_chain.underlying_quote,
        disjoint_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert dis_snap.volatility_summary is not None
    assert dis_snap.volatility_summary.matched_delta_risk_reversal_25d is None

    # H5: Far strike (>20% away) yields atm_iv=None rather than mislabeling ATM
    far_c = _make_contract(Decimal("32000"), OptionType.CALL, _EXP1)
    far_q = MarketQuote(
        instrument_id=far_c.contract_id,
        currency="INR",
        bid=Decimal("5.0"),
        ask=Decimal("6.0"),
        last_price=Decimal("5.5"),
        quote_timestamp=_T0,
        source="nse_live",
        quality_status=DataQualityStatus.VALID,
    )
    far_chain = base_chain.model_copy(
        update={"entries": (OptionChainEntry(contract=far_c, quote=far_q, volume=Decimal("100")),)}
    )
    far_snap, _ = build_market_context(
        far_chain.underlying_quote,
        far_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert far_snap.volatility_summary is not None
    assert far_snap.volatility_summary.atm_iv_call is None
    assert far_snap.volatility_summary.matched_delta_risk_reversal_25d is None

    # H6: Exchange calendar marks Sunday CLOSED -> LIVE_ANALYTICAL blocked
    sunday = datetime(2026, 5, 3, 10, 0, tzinfo=UTC)
    sun_chain = _make_option_chain_snapshot(asset, ts=sunday, source="nse_live")
    sun_snap, _ = build_market_context(
        sun_chain.underlying_quote,
        sun_chain,
        as_of_utc=sunday,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.LIVE_ANALYTICAL,
        calendar=build_nse_default_session_calendar(),
    )
    assert sun_snap.context_status == MarketContextStatus.BLOCKED_SESSION_HALTED
    assert RejectionReasonCode.STALE_MARKET_DATA in sun_snap.eligibility.rejection_reasons

    # M1: Mock source name overrides explicit_origin=OBSERVED -> rejected in LIVE_ANALYTICAL
    mock_chain = _make_option_chain_snapshot(asset, ts=_T0, source="MockFeedL1")
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            mock_chain.underlying_quote,
            mock_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            market_data_origin=DataOrigin.OBSERVED,
        )

    # M2: CanonicalInstrumentRecord missing exercise_style raises instead of silent default
    no_style_rec = CanonicalInstrumentRecord(
        exchange="NSE",
        segment="NSE_FO",
        instrument_key="NIFTY28MAY2624000CE",
        exchange_token="50099",
        trading_symbol="NIFTY28MAY2624000CE",
        instrument_kind=InstrumentKind.OPTION,
        underlying_symbol="NIFTY",
        option_type=OptionType.CALL,
        strike_price=Decimal("24000"),
        expiration_date=_EXP1,
        multiplier=Decimal("75"),
        currency="INR",
        source_provider="nse_master",
    )
    reg2 = InstrumentRegistry()
    reg2.ingest([no_style_rec])
    u_obs = HistoricalUnderlyingObservation(
        underlying_id="NIFTY",
        price=Decimal("24000"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        currency="INR",
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
        ),
    )
    hq_eod = HistoricalOptionQuote(
        canonical_instrument_id="NIFTY28MAY2624000CE",
        currency="INR",
        closing_settlement_price=Decimal("310.0"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
        ),
    )
    hc_eod = HistoricalOptionChainSnapshot(
        snapshot_id="hsnap_nostyle",
        underlying=u_obs,
        quotes=(hq_eod,),
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        source="nse_eod",
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            u_obs,
            hc_eod,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            instrument_registry=reg2,
        )

    # M3: closing_settlement_price fallback solves IV when last_price is None,
    # and bid=0 quote is NOT promoted to GOLD
    c_eod = _make_contract(Decimal("24000"), OptionType.CALL, _EXP1)
    hq_zero_bid = HistoricalOptionQuote(
        canonical_instrument_id=c_eod.contract_id,
        currency="INR",
        bid=Decimal("0"),
        ask=Decimal("312.0"),
        closing_settlement_price=Decimal("310.0"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="nse_eod", data_origin=DataOrigin.EXCHANGE_SETTLEMENT
        ),
    )
    hc_settle = HistoricalOptionChainSnapshot(
        snapshot_id="hsnap_settle",
        underlying=u_obs,
        quotes=(hq_zero_bid,),
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        source="nse_eod",
    )
    settle_snap, settle_u = build_market_context(
        u_obs,
        hc_settle,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        underlying_asset=asset,
        option_contracts={c_eod.contract_id: c_eod},
    )
    assert settle_u is not None
    assert settle_u.entries[0].quote_grade == HistoricalDataGrade.SILVER
    assert settle_u.entries[0].bsm_implied_vol is not None
    assert settle_snap.volatility_summary is not None

    # M3: OptionChainSnapshot.underlying_quote diverging from underlying_quote raises
    div_u = UnderlyingQuote(
        asset=asset,
        quote=base_chain.underlying_quote.quote.model_copy(
            update={
                "bid": Decimal("24499"),
                "ask": Decimal("24501"),
                "last_price": Decimal("24500"),
            }
        ),
        retrieved_at=_T0,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.REGULAR,
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            div_u,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        )

    # L2: Warning suppression disclosure when > 8 stale quotes exist
    stale_10 = []
    for k_i in range(10):
        ck = _make_contract(Decimal(23000 + k_i * 100), OptionType.CALL, _EXP1)
        stale_10.append(
            OptionChainEntry(
                contract=ck,
                quote=MarketQuote(
                    instrument_id=ck.contract_id,
                    currency="INR",
                    bid=Decimal("10"),
                    ask=Decimal("11"),
                    last_price=Decimal("10.5"),
                    quote_timestamp=_T0 - timedelta(hours=2),
                    source="nse_live",
                    quality_status=DataQualityStatus.VALID,
                ),
            )
        )
    stale_chain_10 = base_chain.model_copy(update={"entries": tuple(stale_10)})
    supp_snap, _ = build_market_context(
        stale_chain_10.underlying_quote,
        stale_chain_10,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert any("suppressed" in n for n in supp_snap.eligibility.model_evidence_notes)


def test_audit_2b_context_regressions() -> None:
    asset = _nifty_asset()
    base_chain = _make_option_chain_snapshot(asset, ts=_T0, source="nse_live")

    # Audit 2B High #1: Disjoint chain with 1-strike front expiry and 3-strike back expiry
    one_front_many_back = [
        e
        for e in base_chain.entries
        if e.contract.option_type == OptionType.CALL
        and (
            e.contract.expiration_date == _EXP2
            or (e.contract.expiration_date == _EXP1 and e.contract.strike_price == Decimal("24000"))
        )
    ]
    disjoint_single_front = base_chain.model_copy(update={"entries": tuple(one_front_many_back)})
    snap_single, _ = build_market_context(
        disjoint_single_front.underlying_quote,
        disjoint_single_front,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
    )
    assert snap_single.volatility_summary is not None
    assert snap_single.volatility_summary.call_surface is not None
    assert snap_single.volatility_summary.call_skew is None

    # Audit 2B Medium #2: Monitoring & validation checks still apply when model_versions is None
    fc_obs = _make_calibrated_dir(ts=_T0, is_synth=False)
    mr_crit = _make_monitoring_report(
        ts=_T0, severity=MonitoringAlertSeverity.CRITICAL, is_synth=False
    )
    snap_nomv_crit, _ = build_market_context(
        base_chain.underlying_quote,
        base_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        forecast_outputs=[fc_obs],
        monitoring_reports={"mon_1": mr_crit},
    )
    assert snap_nomv_crit.context_status == MarketContextStatus.DEGRADED_FALLBACK_ONLY
    assert (
        RejectionReasonCode.UNVALIDATED_ML_FORECAST in snap_nomv_crit.eligibility.rejection_reasons
    )

    mr_future = _make_monitoring_report(
        ts=_T0 + timedelta(minutes=1), severity=MonitoringAlertSeverity.NORMAL, is_synth=False
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            base_chain.underlying_quote,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            forecast_outputs=[fc_obs],
            monitoring_reports={"mon_1": mr_future},
        )

    # Audit 2B Medium #3: provenance.calibration_end_utc > as_of raises StrategyContextError
    fc_fut_prov = fc_obs.model_copy(
        update={
            "provenance": fc_obs.provenance.model_copy(
                update={"calibration_end_utc": _T0 + timedelta(minutes=5)}
            )
        }
    )
    with pytest.raises(StrategyContextError):
        build_market_context(
            base_chain.underlying_quote,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            forecast_outputs=[fc_fut_prov],
        )

    # Audit 2B Medium #4: Post-close on expiry day (10:30 > 10:00 UTC) yields expired chain
    exp_day_post_close = datetime(2026, 5, 28, 10, 30, tzinfo=UTC)
    c_exp = _make_contract(Decimal("24000"), OptionType.CALL, _EXP1)
    q_exp = MarketQuote(
        instrument_id=c_exp.contract_id,
        currency="INR",
        bid=Decimal("5.0"),
        ask=Decimal("6.0"),
        last_price=Decimal("5.5"),
        quote_timestamp=exp_day_post_close,
        source="nse_live",
        quality_status=DataQualityStatus.VALID,
    )
    uq_post = UnderlyingQuote(
        asset=asset,
        quote=MarketQuote(
            instrument_id=asset.asset_id,
            currency="INR",
            bid=Decimal("24000"),
            ask=Decimal("24001"),
            last_price=Decimal("24000.5"),
            quote_timestamp=exp_day_post_close,
            source="nse_live",
            quality_status=DataQualityStatus.VALID,
        ),
        retrieved_at=exp_day_post_close,
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.POST_MARKET,
    )
    post_close_chain = OptionChainSnapshot(
        underlying=asset,
        underlying_quote=uq_post,
        valuation_timestamp=exp_day_post_close,
        retrieved_at=exp_day_post_close,
        source="nse_live",
        latency_class=DataLatencyClass.REAL_TIME,
        session_status=TradingSessionStatus.POST_MARKET,
        entries=(OptionChainEntry(contract=c_exp, quote=q_exp),),
    )
    post_snap, _ = build_market_context(
        uq_post,
        post_close_chain,
        as_of_utc=exp_day_post_close,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        calendar=build_nse_default_session_calendar(),
    )
    assert post_snap.volatility_summary is None

    # Audit 2B Low #5: >64 non-VALID historical bars do not overflow model_evidence_notes
    bad_hist_bars = [
        OHLCVBar(
            instrument_id=asset.asset_id,
            bar_timestamp=_T0 - timedelta(days=80 - i),
            interval=BarInterval.ONE_DAY,
            open=Decimal("23900"),
            high=Decimal("24100"),
            low=Decimal("23800"),
            close=Decimal("24000"),
            volume=Decimal("100"),
            currency="INR",
            source="nse_eod",
            quality_status=DataQualityStatus.SUSPECT,
        )
        for i in range(75)
    ]
    bad_series = HistoricalOHLCVSeries(
        asset=asset,
        interval=BarInterval.ONE_DAY,
        retrieved_at=_T0,
        source="nse_eod",
        bars=tuple(bad_hist_bars),
    )
    snap_75_bad, _ = build_market_context(
        base_chain.underlying_quote,
        base_chain,
        as_of_utc=_T0,
        risk_free_rate=Decimal("0.065"),
        freshness_config=_freshness(),
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        historical_bars=bad_series,
    )
    assert len(snap_75_bad.eligibility.model_evidence_notes) <= 64
    assert any(
        "historical-bar diagnostic note(s) suppressed" in n
        for n in snap_75_bad.eligibility.model_evidence_notes
    )

    # Audit 2B Low #6 & #7: target_spec mismatch & synthetic artifact reject LIVE_ANALYTICAL
    mv = _make_model_version(ts=_T0, is_synth=False)
    vr = _make_validation_report(verdict=ValidationVerdict.PASS, is_synth=False)
    bad_tgt_spec = TargetSpecification.from_definition(
        DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p")
    )
    mv_bad_tgt = mv.model_copy(
        update={
            "model_config_snapshot": mv.model_config_snapshot.model_copy(
                update={"target_spec": bad_tgt_spec}
            )
        }
    )
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            base_chain.underlying_quote,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_obs],
            model_versions={"dir_model": mv_bad_tgt},
            validation_reports={"eval_dir_1": vr},
        )
    mv_synth_manifest = mv.model_copy(
        update={
            "artifact_manifests": (
                mv.artifact_manifests[0].model_copy(update={"is_synthetic_source": True}),
            )
        }
    )
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            base_chain.underlying_quote,
            base_chain,
            as_of_utc=_T0,
            risk_free_rate=Decimal("0.065"),
            freshness_config=_freshness(),
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            forecast_outputs=[fc_obs],
            model_versions={"dir_model": mv_synth_manifest},
            validation_reports={"eval_dir_1": vr},
        )
