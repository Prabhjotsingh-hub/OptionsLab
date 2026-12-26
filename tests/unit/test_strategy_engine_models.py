"""Unit tests for Stage 12.2 strategy enums, exceptions, and domain models."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

import strategy
from core.enums import (
    AssetCategory,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.exceptions import OptionsLabError
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from market_data.historical.enums import DataOrigin, HistoricalDataGrade
from market_data.historical.quotes import HistoricalDataProvenance, HistoricalOptionQuote
from market_data.policies import StalenessPolicy
from ml.calibration.enums import CalibrationAvailabilityStatus, ClassificationCalibrationMethod
from ml.calibration.models import CalibratedForecastOutput, CalibrationProvenance
from ml.forecasting.enums import ForecastModelFamily, ForecastStatus
from ml.forecasting.models import ForecastOutput, ForecastProvenance
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus, RegimeModelFamily
from ml.regimes.exceptions import RegimeCausalityError
from ml.regimes.models import RegimeInferenceResult, RegimeProbabilityVector, RegimeProvenance
from ml.registry.enums import ModelLifecycleState
from ml.targets.enums import TargetUnit
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict
from strategy.enums import (
    CalibrationAvailabilityStatus as StrategyCalibrationAvailabilityStatus,
)
from strategy.enums import (
    DecisionRootCauseCategory,
    EpistemicOriginTag,
    EvaluationMetricStatus,
    EvaluationStatus,
    ExplanationCompletenessStatus,
    LiquidityAssessmentStatus,
    MarginAssessmentStatus,
    MarketContextStatus,
    ObjectiveOptimizationDirection,
    OperatingMode,
    PayoffRiskProfile,
    PhysicalDistributionSource,
    PipelineOutcomeStatus,
    PipelineStageName,
    PipelineStageStatus,
    PortfolioCompatibilityStatus,
    RecommendationStatus,
    RejectionReasonCode,
    StrategyBenchmarkRole,
    StrategyFamily,
    StrategySupportLevel,
    StrategyValidationVerdict,
    TriggerComparisonOperator,
    ValidationDimension,
    ValidationEvidenceStatus,
    WeightCalibrationStatus,
)
from strategy.exceptions import (
    StrategyConstructionError,
    StrategyContextError,
    StrategyDataProvenanceError,
    StrategyEligibilityError,
    StrategyEngineError,
    StrategyEvaluationError,
    StrategyPortfolioError,
    StrategyRankingError,
    StrategyResourceLimitError,
    StrategyStaleDataError,
    StrategyValidationError,
)
from strategy.models import (
    STRATEGY_SCHEMA_VERSION,
    ChainContractQuote,
    ChainQuoteUniverse,
    ForecastDistributionInput,
    InvalidationTrigger,
    MarketContextSnapshot,
    ModelProvenanceSummary,
    ProvenanceAttestation,
    RankingWeightSpec,
    RecommendationEligibilityResult,
    StrategyFreshnessConfig,
    StrategyRejectionRecord,
    VolatilitySurfaceSummary,
    canonical_strategy_json_dumps,
    compute_strategy_sha256,
)

_SHA = "a" * 64
_T0 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
_EXP = date(2026, 5, 28)


def _asset() -> UnderlyingAsset:
    return UnderlyingAsset(
        asset_id="NIFTY",
        symbol="NIFTY",
        display_name="NIFTY 50 Index",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )


def _contract(strike: str = "24000", opt_type: OptionType = OptionType.CALL) -> OptionContract:
    suffix = "CE" if opt_type == OptionType.CALL else "PE"
    return OptionContract(
        contract_id=f"NIFTY26MAY{strike}{suffix}",
        underlying_asset_id="NIFTY",
        option_type=opt_type,
        strike_price=Decimal(strike),
        expiration_date=_EXP,
        exercise_style=ExerciseStyle.EUROPEAN,
        settlement_type=SettlementType.CASH,
        multiplier=Decimal("75"),
        currency="INR",
    )


def _hist_quote(cid: str = "NIFTY26MAY24000CE") -> HistoricalOptionQuote:
    return HistoricalOptionQuote(
        canonical_instrument_id=cid,
        currency="INR",
        bid=Decimal("210.0"),
        ask=Decimal("212.0"),
        last_price=Decimal("211.0"),
        volume=Decimal("1500"),
        open_interest=Decimal("50000"),
        quote_timestamp_utc=_T0,
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(source="nse_l1", data_origin=DataOrigin.OBSERVED),
    )


def _chain_quote(cid: str = "NIFTY26MAY24000CE", strike: str = "24000") -> ChainContractQuote:
    return ChainContractQuote(
        contract=_contract(strike=strike),
        historical_quote=_hist_quote(cid),
        quote_grade=HistoricalDataGrade.GOLD,
        data_quality=DataQualityStatus.VALID,
        bsm_implied_vol=Decimal("0.165"),
        bsm_delta=Decimal("0.52"),
    )


def _prov_summary(
    *,
    is_synth: bool = False,
    emp: EmpiricalValidationStatus = EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
) -> ModelProvenanceSummary:
    origins = (DataOrigin.SYNTHETIC,) if is_synth else (DataOrigin.OBSERVED,)
    return ModelProvenanceSummary(
        target_key="fwd_dir_5p",
        model_id="dir_model",
        version_id="v1.0.0",
        lifecycle_state=ModelLifecycleState.TRAINED,
        is_synthetic_data=is_synth,
        source_data_origins=origins,
        empirical_status=emp,
    )


def _attestation(*, is_synth: bool = False) -> ProvenanceAttestation:
    origins = (
        (EpistemicOriginTag.SYNTHETIC_TEST,) if is_synth else (EpistemicOriginTag.OBSERVED_L1,)
    )
    emp = (
        EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        if is_synth
        else EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING
    )
    return ProvenanceAttestation(
        data_origins=origins,
        is_synthetic=is_synth,
        empirical_validation_status=emp,
        observed_at_utc=_T0,
        available_at_utc=_T0,
        as_of_utc=_T0,
        staleness_seconds=Decimal("0"),
    )


def _calibrated_dir(
    *,
    target_id: str = "fwd_dir_5p",
    unit: TargetUnit = TargetUnit.BINARY_CLASS,
    is_synth: bool = True,
) -> CalibratedForecastOutput:
    raw = ForecastOutput(
        canonical_instrument_id="NIFTY",
        target_id=target_id,
        target_version="1.0.0",
        horizon_bars=5,
        issue_timestamp_utc=_T0,
        feature_availability_cutoff_utc=_T0,
        model_id="dir_model",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        model_version="1.0.0",
        artifact_id="art_dir_1",
        status=ForecastStatus.VALID,
        point_prediction=0.58 if unit == TargetUnit.BINARY_CLASS else 0.16,
        prediction_unit=unit,
        provenance=ForecastProvenance(
            input_feature_versions={"ret_log_1p": "1.0.0"},
            source_data_origins=(DataOrigin.SYNTHETIC if is_synth else DataOrigin.OBSERVED,),
            is_synthetic_source=is_synth,
            training_start_utc=_T0 - timedelta(days=90),
            training_cutoff_utc=_T0 - timedelta(days=5),
            model_artifact_id="art_dir_1",
        ),
    )
    return CalibratedForecastOutput(
        raw_forecast=raw,
        calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
        calibrated_probability=0.57 if unit == TargetUnit.BINARY_CLASS else None,
        calibration_method=(
            ClassificationCalibrationMethod.SIGMOID_PLATT
            if unit == TargetUnit.BINARY_CLASS
            else None
        ),
        provenance=CalibrationProvenance(
            base_model_artifact_id="art_dir_1",
            is_synthetic_source=is_synth,
        ),
    )


def _regime_result(*, forward_filtered: bool = True) -> RegimeInferenceResult:
    return RegimeInferenceResult(
        canonical_instrument_id="NIFTY",
        observation_timestamp_utc=_T0,
        available_at_utc=_T0,
        inference_timestamp_utc=_T0,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version="1.0.0",
        artifact_id="reg_art_1",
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
        is_forward_filtered=forward_filtered,
        provenance=RegimeProvenance(
            feature_versions={"vol_realized_ann_20p": "1.0.0"},
            source_data_origins=(DataOrigin.OBSERVED,),
            is_synthetic_source=False,
            model_artifact_id="reg_art_1",
        ),
    )


def test_package_root_exports_populated_in_stage_12_8() -> None:
    assert len(strategy.__all__) > 0
    assert "run_strategy_pipeline" in strategy.__all__
    assert "generate_strategy_recommendations" in strategy.__all__
    assert "StrategyPipelineRequest" in strategy.__all__
    assert "StrategyPipelineResult" in strategy.__all__
    assert "StrategyEngineConfig" in strategy.__all__
    assert all(not name.startswith("_") for name in strategy.__all__)
    assert STRATEGY_SCHEMA_VERSION == "1.0.0"


def test_enums_serialization_and_completeness() -> None:
    enum_classes = [
        StrategyCalibrationAvailabilityStatus,
        DecisionRootCauseCategory,
        ExplanationCompletenessStatus,
        OperatingMode,
        PipelineOutcomeStatus,
        PipelineStageName,
        PipelineStageStatus,
        StrategyBenchmarkRole,
        StrategyFamily,
        StrategySupportLevel,
        PayoffRiskProfile,
        MarketContextStatus,
        EpistemicOriginTag,
        PhysicalDistributionSource,
        EvaluationMetricStatus,
        EvaluationStatus,
        LiquidityAssessmentStatus,
        MarginAssessmentStatus,
        PortfolioCompatibilityStatus,
        RecommendationStatus,
        RejectionReasonCode,
        TriggerComparisonOperator,
        ValidationDimension,
        ValidationEvidenceStatus,
        WeightCalibrationStatus,
        StrategyValidationVerdict,
    ]
    for enum_cls in enum_classes:
        members = list(enum_cls)
        assert len(members) >= 3
        for m in members:
            assert m.value == str(m)
            assert m.value == m.value.upper()
    assert [m.value for m in ObjectiveOptimizationDirection] == ["MAXIMIZE", "MINIMIZE"]
    assert StrategyFamily.LONG_STRADDLE.value == "LONG_STRADDLE"
    assert OperatingMode.LIVE_ANALYTICAL.value == "LIVE_ANALYTICAL"


def test_exception_hierarchy_contracts() -> None:
    assert issubclass(StrategyEngineError, OptionsLabError)
    assert issubclass(StrategyValidationError, StrategyEngineError)
    assert issubclass(StrategyValidationError, ValueError)
    for exc_cls in (
        StrategyContextError,
        StrategyStaleDataError,
        StrategyDataProvenanceError,
        StrategyEligibilityError,
        StrategyConstructionError,
        StrategyEvaluationError,
        StrategyPortfolioError,
        StrategyRankingError,
        StrategyResourceLimitError,
    ):
        assert issubclass(exc_cls, StrategyEngineError)
        err = exc_cls("boom")
        assert isinstance(err, OptionsLabError)


def test_canonical_json_and_sha256_determinism() -> None:
    p1 = {"b": Decimal("1.50"), "a": [1, {"d": _T0, "c": OperatingMode.HISTORICAL_BACKTEST}]}
    p2 = {"a": [1, {"c": OperatingMode.HISTORICAL_BACKTEST, "d": _T0}], "b": Decimal("1.50")}
    s1 = canonical_strategy_json_dumps(p1)
    s2 = canonical_strategy_json_dumps(p2)
    assert s1 == s2
    h1 = compute_strategy_sha256(p1)
    assert h1 == compute_strategy_sha256(p2)
    assert h1 == hashlib.sha256(s1.encode("utf-8")).hexdigest()


def test_freshness_config_defaults_and_validation() -> None:
    cfg = StrategyFreshnessConfig(
        underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
    )
    assert cfg.require_regular_session_for_live is True
    assert cfg.require_two_sided_l1_for_live is True
    assert cfg.max_forecast_age_seconds > 0
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyFreshnessConfig(
            underlying_staleness=cfg.underlying_staleness,
            chain_staleness=cfg.chain_staleness,
            max_forecast_age_seconds=0,
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        StrategyFreshnessConfig(
            underlying_staleness="bad",  # type: ignore[arg-type]
            chain_staleness=cfg.chain_staleness,
        )


def test_model_provenance_summary_and_provenance_attestation_invariants() -> None:
    ok = _prov_summary(is_synth=False)
    assert ok.is_live_trading_authorized is False

    # Synthetic origin disagrees with is_synthetic_data=False
    with pytest.raises(StrategyDataProvenanceError):
        ModelProvenanceSummary(
            target_key="fwd_dir_5p",
            model_id="m",
            version_id="v1",
            lifecycle_state=ModelLifecycleState.TRAINED,
            is_synthetic_data=False,
            source_data_origins=(DataOrigin.SYNTHETIC,),
            empirical_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
        )

    # Non-synthetic requires OBSERVED in source_data_origins
    with pytest.raises(StrategyDataProvenanceError):
        ModelProvenanceSummary(
            target_key="fwd_dir_5p",
            model_id="m",
            version_id="v1",
            lifecycle_state=ModelLifecycleState.TRAINED,
            is_synthetic_data=False,
            source_data_origins=(DataOrigin.ESTIMATED,),
            empirical_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
        )

    # Non-synthetic cannot claim SYNTHETIC_FIXTURE_ONLY
    with pytest.raises(StrategyDataProvenanceError):
        _prov_summary(is_synth=False, emp=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY)

    # ProvenanceAttestation weakest-link inheritance
    with pytest.raises(StrategyDataProvenanceError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1, EpistemicOriginTag.SYNTHETIC_TEST),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )

    with pytest.raises(StrategyDataProvenanceError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            model_provenance_by_target={"fwd_dir_5p": _prov_summary(is_synth=True)},
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )

    # Audit 1A #4: mismatched key in model_provenance_by_target rejected
    with pytest.raises((StrategyValidationError, ValidationError)):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            model_provenance_by_target={"wrong_key": _prov_summary(is_synth=False)},
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )

    with pytest.raises(StrategyDataProvenanceError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
            is_synthetic=True,
            empirical_validation_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )

    with pytest.raises(StrategyContextError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            observed_at_utc=_T0 + timedelta(minutes=1),
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )


def test_chain_quote_universe_and_vol_summary_validation() -> None:
    asset = _asset()
    q1 = _chain_quote("NIFTY26MAY24000CE", "24000")
    q2 = _chain_quote("NIFTY26MAY24100CE", "24100")
    u = ChainQuoteUniverse(
        underlying_asset=asset,
        valuation_timestamp=_T0,
        retrieved_at=_T0,
        risk_free_rate=Decimal("0.065"),
        entries=(q1, q2),
        universe_checksum_sha256=_SHA,
    )
    assert len(u.entries) == 2
    with pytest.raises(ValidationError):
        u.entries = ()  # type: ignore[misc]

    # Duplicate contract_id rejected
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=Decimal("0.065"),
            entries=(q1, q1),
            universe_checksum_sha256=_SHA,
        )

    # Empty universe rejected
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=Decimal("0.065"),
            entries=(),
            universe_checksum_sha256=_SHA,
        )

    # Negative rate accepted; non-finite rate rejected
    neg_u = ChainQuoteUniverse(
        underlying_asset=asset,
        valuation_timestamp=_T0,
        retrieved_at=_T0,
        risk_free_rate=Decimal("-0.01"),
        entries=(q1,),
        universe_checksum_sha256=_SHA,
    )
    assert neg_u.risk_free_rate == Decimal("-0.01")
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=Decimal("NaN"),
            entries=(q1,),
            universe_checksum_sha256=_SHA,
        )

    vs = VolatilitySurfaceSummary(
        underlying_asset_id="NIFTY",
        spot_price=Decimal("24000"),
        currency="INR",
        atm_iv_call=Decimal("0.16"),
        trailing_hv_20d=Decimal("0.15"),
        iv_minus_hv_spread=Decimal("0.01"),
    )
    assert vs.iv_minus_hv_spread == Decimal("0.01")


def test_forecast_distribution_input_target_routing_validation() -> None:
    d = _calibrated_dir(unit=TargetUnit.BINARY_CLASS, is_synth=True)
    v = _calibrated_dir(target_id="fwd_rv_5p", unit=TargetUnit.ANNUALIZED_VOLATILITY, is_synth=True)
    box = ForecastDistributionInput(direction_forecast=d, volatility_forecast=v)
    assert box.direction_forecast is not None

    with pytest.raises((StrategyValidationError, ValidationError)):
        ForecastDistributionInput(direction_forecast=v)
    with pytest.raises((StrategyValidationError, ValidationError)):
        ForecastDistributionInput(volatility_forecast=d)


def test_eligibility_rejection_invalidation_and_ranking_weights() -> None:
    elig_ok = RecommendationEligibilityResult(
        is_eligible_for_recommendation_generation=True,
        is_eligible_for_live_mode=False,
    )
    assert elig_ok.research_only is True
    assert elig_ok.live_trading_authorized is False

    # Rejected if rejection_reasons present alongside is_eligible_for_recommendation_generation=True
    with pytest.raises((StrategyValidationError, ValidationError)):
        RecommendationEligibilityResult(
            is_eligible_for_recommendation_generation=True,
            is_eligible_for_live_mode=False,
            rejection_reasons=(RejectionReasonCode.STALE_MARKET_DATA,),
        )

    # research_only / live_trading_authorized cannot be flipped via construction
    with pytest.raises(StrategyDataProvenanceError):
        RecommendationEligibilityResult(
            is_eligible_for_recommendation_generation=True,
            is_eligible_for_live_mode=False,
            research_only=False,
        )

    rej = StrategyRejectionRecord(
        candidate_id="cand_ic_1",
        family=StrategyFamily.IRON_CONDOR,
        reason_code=RejectionReasonCode.ZERO_LIQUIDITY_OR_EOD_ONLY,
        detail="Missing L1 bid/ask quotes.",
    )
    assert rej.family == StrategyFamily.IRON_CONDOR

    trig = InvalidationTrigger(
        trigger_id="trig_spot_up",
        metric_name="spot_price",
        operator=TriggerComparisonOperator.GT,
        threshold_upper=Decimal("24500"),
        expected_direction_description="Exit analytical thesis if NIFTY breaks 24500.",
    )
    assert trig.threshold_upper == Decimal("24500")

    rw = RankingWeightSpec(
        weight_calibration_id="wcal_baseline_v1",
        calibration_status=WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED,
        w_net_roc=Decimal("0.20"),
        w_tail_es=Decimal("0.20"),
        w_model_uncertainty=Decimal("0.20"),
        w_liquidity_drag=Decimal("0.20"),
        w_portfolio_es=Decimal("0.20"),
    )
    assert rw.calibration_status == WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED
    assert (
        rw.w_net_roc
        + rw.w_tail_es
        + rw.w_model_uncertainty
        + rw.w_liquidity_drag
        + rw.w_portfolio_es
        == Decimal("1.00")
    )

    with pytest.raises(StrategyRankingError):
        RankingWeightSpec(
            weight_calibration_id="wcal_bad_sum",
            calibration_status=WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED,
            w_net_roc=Decimal("0.80"),
            w_tail_es=Decimal("0.20"),
            w_model_uncertainty=Decimal("0.20"),
            w_liquidity_drag=Decimal("0.20"),
            w_portfolio_es=Decimal("0.20"),
        )

    with pytest.raises(StrategyRankingError):
        RankingWeightSpec(
            weight_calibration_id="wcal_neg",
            calibration_status=WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED,
            w_net_roc=Decimal("-0.10"),
            w_tail_es=Decimal("0.30"),
            w_model_uncertainty=Decimal("0.30"),
            w_liquidity_drag=Decimal("0.25"),
            w_portfolio_es=Decimal("0.25"),
        )


def test_market_context_snapshot_utc_normalization_and_safety_guards() -> None:
    ist_str = "2026-05-01T15:30:00+05:30"
    asset = _asset()
    elig = RecommendationEligibilityResult(
        is_eligible_for_recommendation_generation=True,
        is_eligible_for_live_mode=False,
    )
    snap = MarketContextSnapshot(
        context_id="ctx_001",
        as_of_utc=ist_str,  # type: ignore[arg-type]
        observed_at_utc=_T0,
        available_at_utc=_T0,
        operating_mode=OperatingMode.HISTORICAL_BACKTEST,
        underlying_asset=asset,
        spot_price=Decimal("24000"),
        risk_free_rate=Decimal("0.065"),
        session_status=TradingSessionStatus.REGULAR,
        underlying_quality_status=DataQualityStatus.VALID,
        option_chain_digest_sha256=_SHA,
        regime_result=_regime_result(forward_filtered=True),
        context_status=MarketContextStatus.VALID_OBSERVED,
        eligibility=elig,
        provenance=_attestation(is_synth=False),
        context_checksum_sha256=_SHA,
    )
    assert snap.as_of_utc == _T0

    # Future observed_at_utc rejected
    with pytest.raises(StrategyContextError):
        MarketContextSnapshot(
            context_id="ctx_002",
            as_of_utc=_T0,
            observed_at_utc=_T0 + timedelta(seconds=1),
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=elig,
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )

    # Synthetic rejected in LIVE_ANALYTICAL
    with pytest.raises(StrategyDataProvenanceError):
        MarketContextSnapshot(
            context_id="ctx_003",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            context_status=MarketContextStatus.VALID_SYNTHETIC_RESEARCH,
            eligibility=elig,
            provenance=_attestation(is_synth=True),
            context_checksum_sha256=_SHA,
        )

    # Backward-smoothed regime rejected both at RegimeInferenceResult & MarketContextSnapshot
    with pytest.raises(RegimeCausalityError):
        _regime_result(forward_filtered=False)

    tampered_reg = _regime_result(forward_filtered=True).model_copy()
    object.__setattr__(tampered_reg, "is_forward_filtered", False)
    with pytest.raises((StrategyContextError, RegimeCausalityError)):
        MarketContextSnapshot(
            context_id="ctx_004",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            regime_result=tampered_reg,
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=elig,
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )


def test_resource_limits_enforced() -> None:
    asset = _asset()
    # Oversized context text triggers StrategyValidationError; too many provenance keys hits limit
    too_many: dict[str, Any] = {f"k_{i}": _prov_summary(is_synth=False) for i in range(33)}
    with pytest.raises(StrategyResourceLimitError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            model_provenance_by_target=too_many,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )
    assert asset.asset_id == "NIFTY"


def test_audit_1a_models_json_sha_float_and_cross_field_hardening() -> None:
    from datetime import date as _date
    from datetime import timezone as _tz
    from enum import Enum as _Enum

    from strategy.models import MAX_STRATEGY_TEXT_LENGTH

    assert MAX_STRATEGY_TEXT_LENGTH == 512

    # Naive datetime & non-finite Decimal rejected in canonical JSON serializer
    with pytest.raises(StrategyValidationError):
        canonical_strategy_json_dumps({"ts": datetime(2026, 5, 1, 10, 0)})  # noqa: DTZ001
    with pytest.raises(StrategyValidationError):
        canonical_strategy_json_dumps({"x": Decimal("NaN")})

    # UTC vs offset datetime & -0.0 normalize identically
    ist_dt = _T0.astimezone(_tz(timedelta(hours=5, minutes=30)))
    d1 = compute_strategy_sha256({"ts": _T0, "z": Decimal("-0.00"), "d": _date(2026, 5, 1)})
    d2 = compute_strategy_sha256({"ts": ist_dt, "z": Decimal("0"), "d": _date(2026, 5, 1)})
    assert d1 == d2

    # Uppercase hex SHA-256 rejected
    asset = _asset()
    q1 = _chain_quote("NIFTY26MAY24000CE", "24000")
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=Decimal("0.065"),
            entries=(q1,),
            universe_checksum_sha256="A" * 64,
        )

    # Foreign Enum & float coercion rejected
    class _OtherEnum(_Enum):
        X = "VALID_OBSERVED"

    with pytest.raises((StrategyValidationError, ValidationError)):
        MarketContextSnapshot(
            context_id="ctx_bad_enum",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            context_status=_OtherEnum.X,  # type: ignore[arg-type]
            eligibility=RecommendationEligibilityResult(
                is_eligible_for_recommendation_generation=True,
                is_eligible_for_live_mode=False,
            ),
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )

    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainQuoteUniverse(
            underlying_asset=asset,
            valuation_timestamp=_T0,
            retrieved_at=_T0,
            risk_free_rate=0.065,  # type: ignore[arg-type]
            entries=(q1,),
            universe_checksum_sha256=_SHA,
        )

    # ChainContractQuote delta sign & canonical_record consistency
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainContractQuote(
            contract=_contract("24000", OptionType.CALL),
            historical_quote=_hist_quote("NIFTY26MAY24000CE"),
            quote_grade=HistoricalDataGrade.GOLD,
            data_quality=DataQualityStatus.VALID,
            bsm_delta=Decimal("-0.25"),
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainContractQuote(
            contract=_contract("24000", OptionType.CALL),
            historical_quote=_hist_quote("NIFTY26MAY24000CE"),
            quote_grade=HistoricalDataGrade.GOLD,
            data_quality=DataQualityStatus.SUSPECT,
        )

    # VolatilitySurfaceSummary currency & skew consistency
    with pytest.raises((StrategyValidationError, ValidationError)):
        VolatilitySurfaceSummary(
            underlying_asset_id="NIFTY",
            spot_price=Decimal("24000"),
            currency="US",
        )

    # ModelProvenanceSummary synthetic + PASS/HISTORICAL_MARKET_DATA_EVALUATED & paired mon check
    with pytest.raises(StrategyDataProvenanceError):
        ModelProvenanceSummary(
            target_key="fwd_dir_5p",
            model_id="m",
            version_id="v1",
            lifecycle_state=ModelLifecycleState.PROMOTED,
            is_synthetic_data=True,
            source_data_origins=(DataOrigin.SYNTHETIC,),
            validation_report_id="rep_1",
            validation_verdict=ValidationVerdict.PASS,
            empirical_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        ModelProvenanceSummary(
            target_key="fwd_dir_5p",
            model_id="m",
            version_id="v1",
            lifecycle_state=ModelLifecycleState.TRAINED,
            is_synthetic_data=False,
            source_data_origins=(DataOrigin.OBSERVED,),
            monitoring_report_id="mon_1",
        )

    # ProvenanceAttestation reverse synthetic & HISTORICAL_MARKET_DATA_EVALUATED checks
    with pytest.raises(StrategyDataProvenanceError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.SYNTHETIC_TEST,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )
    with pytest.raises(StrategyDataProvenanceError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=True,
            empirical_validation_status=EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )
    with pytest.raises(StrategyDataProvenanceError):
        ProvenanceAttestation(
            data_origins=(EpistemicOriginTag.OBSERVED_L1,),
            is_synthetic=False,
            empirical_validation_status=EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            as_of_utc=_T0,
            staleness_seconds=Decimal("0"),
        )

    # InvalidationTrigger range vs single-threshold xor invariants
    with pytest.raises((StrategyValidationError, ValidationError)):
        InvalidationTrigger(
            trigger_id="bad_rng",
            metric_name="iv",
            operator=TriggerComparisonOperator.INSIDE_RANGE,
            threshold_lower=Decimal("0.30"),
            threshold_upper=Decimal("0.20"),
            expected_direction_description="Invalid bounds order.",
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        InvalidationTrigger(
            trigger_id="bad_xor",
            metric_name="iv",
            operator=TriggerComparisonOperator.GT,
            threshold_lower=Decimal("0.10"),
            threshold_upper=Decimal("0.20"),
            expected_direction_description="Single-threshold op rejects two bounds.",
        )

    # RankingWeightSpec calibration mode invariants
    with pytest.raises(StrategyRankingError):
        RankingWeightSpec(
            weight_calibration_id="w_eq_bad",
            calibration_status=WeightCalibrationStatus.EQUAL_WEIGHT_UNOPTIMIZED,
            w_net_roc=Decimal("0.40"),
            w_tail_es=Decimal("0.15"),
            w_model_uncertainty=Decimal("0.15"),
            w_liquidity_drag=Decimal("0.15"),
            w_portfolio_es=Decimal("0.15"),
        )
    with pytest.raises(StrategyRankingError):
        RankingWeightSpec(
            weight_calibration_id="w_single_bad",
            calibration_status=WeightCalibrationStatus.SINGLE_RATIO_SORT,
            w_net_roc=Decimal("0.50"),
            w_tail_es=Decimal("0.50"),
            w_model_uncertainty=Decimal("0"),
            w_liquidity_drag=Decimal("0"),
            w_portfolio_es=Decimal("0"),
        )
    rw_single = RankingWeightSpec(
        weight_calibration_id="w_single_ok",
        calibration_status=WeightCalibrationStatus.SINGLE_RATIO_SORT,
        w_net_roc=Decimal("1"),
        w_tail_es=Decimal("0"),
        w_model_uncertainty=Decimal("0"),
        w_liquidity_drag=Decimal("0"),
        w_portfolio_es=Decimal("0"),
    )
    assert rw_single.w_net_roc == Decimal("1")

    # MarketContextSnapshot blocked/live/timestamp parity checks
    elig_ok = RecommendationEligibilityResult(
        is_eligible_for_recommendation_generation=True,
        is_eligible_for_live_mode=False,
    )
    with pytest.raises(StrategyContextError):
        MarketContextSnapshot(
            context_id="ctx_mismatch_ts",
            as_of_utc=_T0,
            observed_at_utc=_T0 - timedelta(seconds=1),
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=elig_ok,
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )
    with pytest.raises((StrategyValidationError, ValidationError)):
        MarketContextSnapshot(
            context_id="ctx_missing_chain_flag",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=None,
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=elig_ok,
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )
    with pytest.raises(StrategyDataProvenanceError):
        MarketContextSnapshot(
            context_id="ctx_live_bad",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            context_status=MarketContextStatus.DEGRADED_FALLBACK_ONLY,
            eligibility=RecommendationEligibilityResult(
                is_eligible_for_recommendation_generation=True,
                is_eligible_for_live_mode=True,
            ),
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )


def test_audit_2a_models_hardening_regressions() -> None:
    from core.enums import QuotePriceSource
    from core.models.volatility import VolatilitySmile, VolatilitySmilePoint, VolatilitySurface
    from market_data.instruments import CanonicalInstrumentRecord, InstrumentKind

    asset = _asset()
    elig_ok = RecommendationEligibilityResult(
        is_eligible_for_recommendation_generation=True,
        is_eligible_for_live_mode=False,
    )

    # Audit 2A Low #1: allow_nan=False rejects float('nan') cleanly
    with pytest.raises(StrategyValidationError):
        canonical_strategy_json_dumps({"bad": float("nan")})

    # Audit 2A Medium #3: non-option canonical_record rejected on ChainContractQuote
    eq_rec = CanonicalInstrumentRecord(
        exchange="NSE",
        segment="NSE_EQ",
        instrument_key="NIFTY26MAY24000CE",
        exchange_token="1001",
        trading_symbol="NIFTY26MAY24000CE",
        instrument_kind=InstrumentKind.EQUITY,
        currency="INR",
        source_provider="nse_master",
    )
    with pytest.raises((StrategyValidationError, ValidationError)):
        ChainContractQuote(
            contract=_contract("24000", OptionType.CALL),
            canonical_record=eq_rec,
            historical_quote=_hist_quote("NIFTY26MAY24000CE"),
            quote_grade=HistoricalDataGrade.GOLD,
            data_quality=DataQualityStatus.VALID,
        )

    # Audit 2A Medium #1: future volatility_summary surface valuation_timestamp rejected
    fut_ts = _T0 + timedelta(hours=1)
    smile = VolatilitySmile(
        underlying_asset_id="NIFTY",
        option_type=OptionType.CALL,
        spot_price=Decimal("24000"),
        valuation_timestamp=fut_ts,
        expiration_date=_EXP,
        time_to_expiration=Decimal("0.074"),
        risk_free_rate=Decimal("0.065"),
        currency="INR",
        points=(
            VolatilitySmilePoint(
                strike_price=Decimal("24000"),
                option_type=OptionType.CALL,
                market_price=Decimal("250"),
                price_source=QuotePriceSource.MID,
                quote_timestamp=fut_ts,
                implied_volatility=Decimal("0.16"),
                moneyness=Decimal("1"),
                log_moneyness=Decimal("0"),
            ),
        ),
    )
    vs_fut = VolatilitySurfaceSummary(
        underlying_asset_id="NIFTY",
        spot_price=Decimal("24000"),
        currency="INR",
        call_surface=VolatilitySurface(
            underlying_asset_id="NIFTY",
            option_type=OptionType.CALL,
            spot_price=Decimal("24000"),
            valuation_timestamp=fut_ts,
            currency="INR",
            smiles=(smile,),
        ),
    )
    with pytest.raises(StrategyContextError):
        MarketContextSnapshot(
            context_id="ctx_fut_surf",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            volatility_summary=vs_fut,
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=elig_ok,
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )

    # Audit 2A Medium #2: future provenance.calibration_end_utc rejected when interval is None
    cal_dir = _calibrated_dir(unit=TargetUnit.BINARY_CLASS, is_synth=False)
    fut_cal = cal_dir.model_copy(
        update={
            "provenance": cal_dir.provenance.model_copy(
                update={"calibration_end_utc": _T0 + timedelta(minutes=5)}
            )
        }
    )
    with pytest.raises(StrategyContextError):
        MarketContextSnapshot(
            context_id="ctx_fut_calprov",
            as_of_utc=_T0,
            observed_at_utc=_T0,
            available_at_utc=_T0,
            operating_mode=OperatingMode.HISTORICAL_BACKTEST,
            underlying_asset=asset,
            spot_price=Decimal("24000"),
            risk_free_rate=Decimal("0.065"),
            session_status=TradingSessionStatus.REGULAR,
            underlying_quality_status=DataQualityStatus.VALID,
            option_chain_digest_sha256=_SHA,
            forecasts=ForecastDistributionInput(direction_forecast=fut_cal),
            context_status=MarketContextStatus.VALID_OBSERVED,
            eligibility=elig_ok,
            provenance=_attestation(is_synth=False),
            context_checksum_sha256=_SHA,
        )
