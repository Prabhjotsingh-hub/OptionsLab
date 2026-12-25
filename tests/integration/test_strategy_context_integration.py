"""End-to-end Phase 12.2 integration test: Phases 6, 10 & 11 -> MarketContextSnapshot."""

from __future__ import annotations

from datetime import UTC, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from core.enums import (
    AssetCategory,
    DataQualityStatus,
    ExerciseStyle,
    OptionType,
    SettlementType,
    TradingSessionStatus,
)
from core.models.asset import UnderlyingAsset
from core.models.option import OptionContract
from core.pricing import calculate_bsm_price
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import (
    HistoricalDataProvenance,
    HistoricalOptionChainSnapshot,
    HistoricalOptionQuote,
    HistoricalUnderlyingObservation,
)
from market_data.historical.storage import HistoricalQueryFilter
from market_data.policies import StalenessPolicy
from ml.calibration.enums import CalibrationAvailabilityStatus
from ml.calibration.models import CalibratedForecastOutput, CalibrationProvenance
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastModelConfig,
    ForecastModelFamily,
    assemble_aligned_forecast_dataset,
    fit_forecast_model,
    predict_forecast_series,
)
from ml.monitoring import (
    MonitoringAlertSeverity,
    MonitoringObservationInput,
    create_monitoring_baseline,
    run_offline_monitoring,
)
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
    fit_hmm_regime_model,
    infer_hmm_series,
)
from ml.registry import (
    ModelLifecycleState,
    TrainingRunOutcome,
    open_local_model_registry,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservationStatus,
    TargetSpecification,
    build_target_series_from_repository,
)
from ml.validation import (
    EmpiricalValidationStatus,
    WalkForwardEvaluationSettings,
    run_comprehensive_walk_forward_validation,
)
from strategy.context import build_market_context
from strategy.enums import MarketContextStatus, OperatingMode, RejectionReasonCode
from strategy.exceptions import StrategyDataProvenanceError
from strategy.models import StrategyFreshnessConfig
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store


def test_end_to_end_phase_6_10_11_into_strategy_market_context(tmp_path: Path) -> None:
    # 1. Seed causal historical bars & run Phase 11 feature, regime, forecasting & validation
    store, decision_times = _seed_regime_store(260)
    feat_ids = (*DEFAULT_REGIME_FEATURE_IDS, "ret_log_1p")
    pipeline = CausalFeaturePipeline(
        build_default_regime_feature_pipeline_config(feature_ids=feat_ids)
    )
    clock = SimulationClock(decision_times[0])
    view = CausalDataView(store, clock)
    vectors = []
    for ts in decision_times:
        clock.advance_to(ts)
        vectors.append(
            pipeline.compute(
                view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=ts
            ).feature_vector
        )

    spec_rv5 = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    tgts = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_rv5,
    )
    ds = assemble_aligned_forecast_dataset(
        dataset_id="ds_p122_rv5",
        feature_vectors=vectors,
        target_series=tgts,
        target_spec=spec_rv5,
        feature_ids=feat_ids,
    )
    valid_samples = [
        s
        for s in ds.samples
        if s.target_observation.status == TargetObservationStatus.VALID
        and s.feature_vector.is_complete_valid
    ]
    valid_ts = [s.target_observation.issue_timestamp_utc for s in valid_samples]
    holdout_ts = valid_ts[-12]

    wf_cfg = WalkForwardConfig(
        validation_id="wf_p122",
        mode=WalkForwardMode.EXPANDING,
        train_window_seconds=int((valid_ts[85] - valid_ts[0]).total_seconds()),
        test_window_seconds=int(timedelta(days=34).total_seconds()),
        step_seconds=int(timedelta(days=34).total_seconds()),
        pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
        embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
        holdout_start_utc=holdout_ts,
        max_folds=2,
    )
    bench_cfg = ForecastModelConfig(
        model_id="ewma_p122",
        model_family=ForecastModelFamily.EWMA_VOLATILITY,
        target_spec=spec_rv5,
        feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
        min_training_samples=15,
    )
    cand_cfg = ForecastModelConfig(
        model_id="ridge_p122",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        target_spec=spec_rv5,
        feature_ids=feat_ids,
        ridge_alpha=1.0,
        min_training_samples=15,
    )
    val_settings = WalkForwardEvaluationSettings(
        evaluation_id="eval_p122",
        benchmark_model_id="ewma_p122",
        bootstrap_resamples=25,
        min_marginal_coverage_samples=8,
        min_regime_subgroup_samples=6,
    )
    wf_report = run_comprehensive_walk_forward_validation(
        ds,
        walk_forward_config=wf_cfg,
        model_configs=[bench_cfg, cand_cfg],
        settings=val_settings,
        in_fold_hmm_config=HMMRegimeConfig(n_states=2, min_samples_required=30),
    )

    cutoff = valid_samples[80].target_observation.issue_timestamp_utc
    train_slice = [
        s
        for s in valid_samples[:80]
        if s.target_observation.label_available_at_utc is not None
        and s.target_observation.label_available_at_utc <= cutoff
    ]
    art = fit_forecast_model(train_slice, config=cand_cfg, training_cutoff_utc=cutoff)
    reg = open_local_model_registry(tmp_path / "p122_registry")
    reg.register_model(
        model_id="ridge_p122",
        model_config=cand_cfg,
        prediction_task="realized_volatility_regression",
        description="Synthetic E2E ridge vol estimator",
        creation_provenance="integration_test",
    )
    run = reg.register_training_run(
        run_id="run_p122_v1",
        model_id="ridge_p122",
        model_config=cand_cfg,
        training_start_utc=art.metadata.training_start_utc,
        training_cutoff_utc=cutoff,
        label_availability_cutoff_utc=art.metadata.training_max_label_available_at_utc,
        training_observation_count=art.metadata.training_sample_count,
        training_data_provenance_sha256="f" * 64,
        feature_versions=dict.fromkeys(feat_ids, "1.0.0"),
        outcome=TrainingRunOutcome.SUCCEEDED,
        source_data_origins=(DataOrigin.SYNTHETIC,),
        is_synthetic_data=True,
        output_artifact_hashes={art.metadata.artifact_id: art.metadata.artifact_checksum_sha256},
    )
    reg.register_model_version(
        model_id="ridge_p122",
        version_id="v1.0.0",
        training_run_id=run.run_id,
        forecast_artifact=art,
    )
    ver_val = reg.associate_validation_report(
        model_id="ridge_p122", version_id="v1.0.0", report=wf_report
    )
    reg.transition_lifecycle(
        model_id="ridge_p122",
        version_id="v1.0.0",
        to_state=ModelLifecycleState.VALIDATION_PENDING,
        reason="WF queued",
        actor="integ_runner",
    )
    ver_ready = reg.transition_lifecycle(
        model_id="ridge_p122",
        version_id="v1.0.0",
        to_state=ModelLifecycleState.VALIDATED,
        reason="WF attached",
        actor="integ_runner",
    )
    assert ver_val.validation_report_id == f"valrep_{wf_report.evaluation_id}_v1.0.0"

    ref_samples = valid_samples[85:115]
    cur_samples = valid_samples[115:145]
    ref_ser = predict_forecast_series(
        art, [s.feature_vector for s in ref_samples], enforce_causal_training_boundary=True
    )
    cur_ser = predict_forecast_series(
        art, [s.feature_vector for s in cur_samples], enforce_causal_training_boundary=True
    )
    baseline = create_monitoring_baseline(
        baseline_id="base_p122_v1",
        baseline_version="1.0.0",
        model_id="ridge_p122",
        model_version_id="v1.0.0",
        target_spec=spec_rv5,
        feature_ids=feat_ids,
        reference_observations=[
            MonitoringObservationInput(
                observation_id=f"ref_{i:03d}",
                model_id="ridge_p122",
                model_version_id="v1.0.0",
                target_id=spec_rv5.target_id,
                target_version=spec_rv5.version,
                horizon_bars=spec_rv5.horizon_bars,
                feature_vector=s.feature_vector,
                forecast_output=o,
                target_observation=s.target_observation,
            )
            for i, (s, o) in enumerate(zip(ref_samples, ref_ser.outputs, strict=True))
        ],
    )
    mon_as_of = cur_samples[-1].target_observation.issue_timestamp_utc
    mon_rep = run_offline_monitoring(
        report_id="mon_p122_b1",
        baseline=baseline,
        observations=[
            MonitoringObservationInput(
                observation_id=f"cur_{i:03d}",
                model_id="ridge_p122",
                model_version_id="v1.0.0",
                target_id=spec_rv5.target_id,
                target_version=spec_rv5.version,
                horizon_bars=spec_rv5.horizon_bars,
                feature_vector=s.feature_vector,
                forecast_output=o,
                target_observation=s.target_observation,
            )
            for i, (s, o) in enumerate(zip(cur_samples, cur_ser.outputs, strict=True))
        ],
        evaluation_as_of_utc=mon_as_of,
    )
    assert mon_rep.overall_status != MonitoringAlertSeverity.UNAVAILABLE

    hmm_art = fit_hmm_regime_model(
        [s.feature_vector for s in valid_samples[:80]],
        config=HMMRegimeConfig(n_states=2, min_samples_required=30),
    )
    regime_series = infer_hmm_series(
        hmm_art,
        [s.feature_vector for s in valid_samples[85:145]],
    )
    regime_out = regime_series.results[-1]

    last_raw = cur_ser.outputs[-1]
    cal_vol = CalibratedForecastOutput(
        raw_forecast=last_raw,
        calibration_status=CalibrationAvailabilityStatus.AVAILABLE,
        provenance=CalibrationProvenance(
            base_model_artifact_id=art.metadata.artifact_id,
            is_synthetic_source=True,
        ),
    )

    # 2. Construct historical option chain on same synthetic NIFTY asset at mon_as_of
    as_of = mon_as_of.astimezone(UTC)
    spot = Decimal("22500")
    exp1 = (as_of + timedelta(days=20)).date()
    tte1 = Decimal("20") / Decimal("365")
    asset = UnderlyingAsset(
        asset_id=_NIFTY_ID,
        symbol="NIFTY",
        display_name="NIFTY 50 Synthetic",
        category=AssetCategory.INDEX,
        exchange="NSE",
        currency="INR",
    )
    u_obs = HistoricalUnderlyingObservation(
        underlying_id=_NIFTY_ID,
        price=spot,
        quote_timestamp_utc=as_of,
        observation_timestamp_utc=as_of,
        available_at_utc=as_of,
        currency="INR",
        session_status=TradingSessionStatus.REGULAR,
        quality_status=DataQualityStatus.VALID,
        provenance=HistoricalDataProvenance(
            source="synthetic_fixture", data_origin=DataOrigin.SYNTHETIC
        ),
    )
    contracts: dict[str, OptionContract] = {}
    quotes: list[HistoricalOptionQuote] = []
    for opt_type in (OptionType.CALL, OptionType.PUT):
        for strike in (Decimal("22000"), Decimal("22500"), Decimal("23000")):
            sfx = "CE" if opt_type == OptionType.CALL else "PE"
            cid = f"{_NIFTY_ID}_{int(strike)}_{sfx}"
            contracts[cid] = OptionContract(
                contract_id=cid,
                underlying_asset_id=_NIFTY_ID,
                option_type=opt_type,
                strike_price=strike,
                expiration_date=exp1,
                exercise_style=ExerciseStyle.EUROPEAN,
                settlement_type=SettlementType.CASH,
                multiplier=Decimal("75"),
                currency="INR",
            )
            px = calculate_bsm_price(
                option_type=opt_type,
                spot_price=spot,
                strike_price=strike,
                time_to_expiration=tte1,
                risk_free_rate=Decimal("0.065"),
                volatility=Decimal("0.16"),
            ).theoretical_price.quantize(Decimal("0.05"))
            quotes.append(
                HistoricalOptionQuote(
                    canonical_instrument_id=cid,
                    currency="INR",
                    bid=max(Decimal("0.50"), px - Decimal("1")),
                    ask=px + Decimal("1"),
                    last_price=px,
                    volume=Decimal("500"),
                    open_interest=Decimal("5000"),
                    quote_timestamp_utc=as_of,
                    observation_timestamp_utc=as_of,
                    available_at_utc=as_of,
                    quality_status=DataQualityStatus.VALID,
                    provenance=HistoricalDataProvenance(
                        source="synthetic_fixture", data_origin=DataOrigin.SYNTHETIC
                    ),
                )
            )
    h_chain = HistoricalOptionChainSnapshot(
        snapshot_id="hchain_p122",
        underlying=u_obs,
        quotes=tuple(quotes),
        observation_timestamp_utc=as_of,
        available_at_utc=as_of,
        source="synthetic_fixture",
    )

    bars = store.query_price_bars(
        HistoricalQueryFilter(
            canonical_instrument_id=_NIFTY_ID,
            start_utc=as_of - timedelta(days=90),
            end_utc=as_of,
            clock_utc=as_of,
        )
    )

    freshness = StrategyFreshnessConfig(
        underlying_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
        chain_staleness=StalenessPolicy(max_quote_age_seconds=Decimal("300")),
    )
    snap, universe = build_market_context(
        u_obs,
        h_chain,
        as_of_utc=as_of,
        risk_free_rate=Decimal("0.065"),
        freshness_config=freshness,
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        underlying_asset=asset,
        historical_bars=bars,
        option_contracts=contracts,
        regime_result=regime_out,
        forecast_outputs=[cal_vol],
        model_versions={"ridge_p122": ver_ready},
        validation_reports={wf_report.evaluation_id: wf_report},
        monitoring_reports={mon_rep.report_id: mon_rep},
    )
    assert snap.provenance.is_synthetic is True
    assert snap.provenance.empirical_validation_status == (
        EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    )
    assert snap.eligibility.live_trading_authorized is False
    assert snap.eligibility.research_only is True
    # Synthetic dataset injects regime shifts cleanly; verify DEGRADED_FALLBACK_ONLY on CRITICAL
    if mon_rep.overall_status == MonitoringAlertSeverity.CRITICAL:
        assert snap.context_status == MarketContextStatus.DEGRADED_FALLBACK_ONLY
        assert snap.eligibility.is_eligible_for_recommendation_generation is False
        assert RejectionReasonCode.UNVALIDATED_ML_FORECAST in snap.eligibility.rejection_reasons
    else:
        assert snap.context_status == MarketContextStatus.VALID_SYNTHETIC_RESEARCH
        assert snap.eligibility.is_eligible_for_recommendation_generation is True
    assert snap.eligibility.is_eligible_for_live_mode is False
    assert snap.volatility_summary is not None
    assert snap.volatility_summary.trailing_hv_20d is not None
    assert snap.volatility_summary.atm_iv_call is not None
    assert snap.volatility_summary.atm_iv_put is not None
    assert snap.forecasts is not None and snap.forecasts.volatility_forecast == cal_vol
    assert universe is not None and len(universe.entries) == 6

    # Verify VALID_SYNTHETIC_RESEARCH when baseline-consistent monitoring is NORMAL/WARNING
    mon_ok = run_offline_monitoring(
        report_id="mon_p122_ok",
        baseline=baseline,
        observations=[
            MonitoringObservationInput(
                observation_id=f"ok_{i:03d}",
                model_id="ridge_p122",
                model_version_id="v1.0.0",
                target_id=spec_rv5.target_id,
                target_version=spec_rv5.version,
                horizon_bars=spec_rv5.horizon_bars,
                feature_vector=s.feature_vector,
                forecast_output=o,
                target_observation=s.target_observation,
            )
            for i, (s, o) in enumerate(zip(ref_samples, ref_ser.outputs, strict=True))
        ],
        evaluation_as_of_utc=as_of - timedelta(days=1),
    )
    snap_ok, _ = build_market_context(
        u_obs,
        h_chain,
        as_of_utc=as_of,
        risk_free_rate=Decimal("0.065"),
        freshness_config=freshness,
        operating_mode=OperatingMode.SYNTHETIC_RESEARCH,
        underlying_asset=asset,
        historical_bars=bars,
        option_contracts=contracts,
        regime_result=regime_out,
        forecast_outputs=[cal_vol],
        model_versions={"ridge_p122": ver_ready},
        validation_reports={wf_report.evaluation_id: wf_report},
        monitoring_reports={mon_ok.report_id: mon_ok},
    )
    assert snap_ok.context_status == MarketContextStatus.VALID_SYNTHETIC_RESEARCH
    assert snap_ok.eligibility.is_eligible_for_recommendation_generation is True

    # Verify LIVE_ANALYTICAL strictly rejects this synthetic integration bundle
    with pytest.raises(StrategyDataProvenanceError):
        build_market_context(
            u_obs,
            h_chain,
            as_of_utc=as_of,
            risk_free_rate=Decimal("0.065"),
            freshness_config=freshness,
            operating_mode=OperatingMode.LIVE_ANALYTICAL,
            underlying_asset=asset,
            historical_bars=bars,
            option_contracts=contracts,
            regime_result=regime_out,
            forecast_outputs=[cal_vol],
            model_versions={"ridge_p122": ver_ready},
            validation_reports={wf_report.evaluation_id: wf_report},
            monitoring_reports={mon_rep.report_id: mon_rep},
        )
