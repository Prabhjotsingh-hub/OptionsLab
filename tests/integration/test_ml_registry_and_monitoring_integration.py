"""End-to-end Phase 11.8 integration test connecting Phases 11.2-11.7 with registry & monitoring."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from market_data.historical.enums import DataOrigin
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
    load_monitoring_report_json,
    run_offline_monitoring,
    serialize_monitoring_report_json,
)
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
)
from ml.registry import (
    ArtifactKind,
    ModelLifecycleState,
    ReproducibilityCheckLevel,
    TrainingRunOutcome,
    open_local_model_registry,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservationStatus,
    TargetSpecification,
    build_target_series_from_repository,
)
from ml.validation import WalkForwardEvaluationSettings, run_comprehensive_walk_forward_validation
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store


def test_end_to_end_training_validation_registry_and_offline_monitoring(tmp_path: Path) -> None:
    # 1. Generate synthetic storage fixture & causal features/targets (Phases 11.2-11.4)
    store, decision_times = _seed_regime_store(260)
    feat_ids = (*DEFAULT_REGIME_FEATURE_IDS, "ret_log_1p")
    feat_cfg = build_default_regime_feature_pipeline_config(feature_ids=feat_ids)
    pipeline = CausalFeaturePipeline(feat_cfg)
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
        dataset_id="ds_p118_rv5",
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
    assert len(valid_samples) >= 160
    valid_ts = [s.target_observation.issue_timestamp_utc for s in valid_samples]
    holdout_ts = valid_ts[-12]

    # 2. Run Phase 11.7 unified walk-forward validation cleanly on dev slice
    wf_cfg = WalkForwardConfig(
        validation_id="wf_p118",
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
        model_id="ewma_p118",
        model_family=ForecastModelFamily.EWMA_VOLATILITY,
        target_spec=spec_rv5,
        feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
        min_training_samples=15,
    )
    cand_cfg = ForecastModelConfig(
        model_id="ridge_p118",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        target_spec=spec_rv5,
        feature_ids=feat_ids,
        ridge_alpha=1.0,
        min_training_samples=15,
    )
    val_settings = WalkForwardEvaluationSettings(
        evaluation_id="eval_p118",
        benchmark_model_id="ewma_p118",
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

    # 3. Fit, register identity, training run, version & associate Phase 11.7 validation report
    cutoff = valid_samples[80].target_observation.issue_timestamp_utc
    train_slice = [
        s
        for s in valid_samples[:80]
        if s.target_observation.label_available_at_utc is not None
        and s.target_observation.label_available_at_utc <= cutoff
    ]
    art = fit_forecast_model(train_slice, config=cand_cfg, training_cutoff_utc=cutoff)

    reg = open_local_model_registry(tmp_path / "p118_registry")
    reg.register_model(
        model_id="ridge_p118",
        model_config=cand_cfg,
        prediction_task="realized_volatility_regression",
        description="Synthetic E2E ridge vol estimator",
        creation_provenance="integration_test",
    )
    run = reg.register_training_run(
        run_id="run_p118_v1",
        model_id="ridge_p118",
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
    ver = reg.register_model_version(
        model_id="ridge_p118",
        version_id="v1.0.0",
        training_run_id=run.run_id,
        forecast_artifact=art,
    )
    ver_val = reg.associate_validation_report(
        model_id="ridge_p118", version_id="v1.0.0", report=wf_report
    )
    assert ver_val.validation_report_id is not None
    ver_staged = reg.transition_lifecycle(
        model_id="ridge_p118",
        version_id="v1.0.0",
        to_state=ModelLifecycleState.VALIDATION_PENDING,
        reason="WF validation queued",
        actor="integ_runner",
    )
    ver_staged = reg.transition_lifecycle(
        model_id="ridge_p118",
        version_id="v1.0.0",
        to_state=ModelLifecycleState.VALIDATED,
        reason="Synthetic pipeline verified cleanly",
        actor="integ_runner",
    )
    assert ver_staged.lifecycle_state == ModelLifecycleState.VALIDATED
    assert ver.is_live_trading_authorized is False

    repro = reg.verify_version_reproducibility(
        reference_model_id="ridge_p118",
        reference_version_id="v1.0.0",
        check_level=ReproducibilityCheckLevel.PREDICTION_EQUIVALENCE,
        training_samples=train_slice,
        evaluation_feature_vectors=[s.feature_vector for s in valid_samples[85:115]],
        prediction_tolerance=1e-12,
    )
    assert repro.passed is True

    # 4. Build MonitoringBaseline from reference batch and run offline monitoring on forward batch
    ref_samples = valid_samples[85:120]
    cur_samples = valid_samples[120:155]
    ref_ser = predict_forecast_series(
        art, [s.feature_vector for s in ref_samples], enforce_causal_training_boundary=True
    )
    cur_ser = predict_forecast_series(
        art, [s.feature_vector for s in cur_samples], enforce_causal_training_boundary=True
    )
    ref_obs = [
        MonitoringObservationInput(
            observation_id=f"ref_{i:03d}",
            model_id="ridge_p118",
            model_version_id="v1.0.0",
            target_id=spec_rv5.target_id,
            target_version=spec_rv5.version,
            horizon_bars=spec_rv5.horizon_bars,
            feature_vector=s.feature_vector,
            forecast_output=o,
            target_observation=s.target_observation,
        )
        for i, (s, o) in enumerate(zip(ref_samples, ref_ser.outputs, strict=True))
    ]
    cur_obs = [
        MonitoringObservationInput(
            observation_id=f"cur_{i:03d}",
            model_id="ridge_p118",
            model_version_id="v1.0.0",
            target_id=spec_rv5.target_id,
            target_version=spec_rv5.version,
            horizon_bars=spec_rv5.horizon_bars,
            feature_vector=s.feature_vector,
            forecast_output=o,
            target_observation=s.target_observation,
        )
        for i, (s, o) in enumerate(zip(cur_samples, cur_ser.outputs, strict=True))
    ]
    baseline = create_monitoring_baseline(
        baseline_id="base_p118_v1",
        baseline_version="1.0.0",
        model_id="ridge_p118",
        model_version_id="v1.0.0",
        target_spec=spec_rv5,
        feature_ids=feat_ids,
        reference_observations=ref_obs,
    )
    reg.register_artifact(
        artifact_id="base_p118_v1",
        artifact_kind=ArtifactKind.MONITORING_BASELINE,
        artifact=baseline,
        model_id="ridge_p118",
        model_version_id="v1.0.0",
        is_synthetic_source=True,
    )
    last_lbl = cur_samples[-1].target_observation.label_available_at_utc
    assert last_lbl is not None
    mon_rep = run_offline_monitoring(
        report_id="mon_p118_batch1",
        baseline=baseline,
        observations=cur_obs,
        evaluation_as_of_utc=last_lbl + timedelta(hours=1),
    )
    assert mon_rep.is_offline_batch_only is True
    assert mon_rep.is_synthetic_data is True
    assert mon_rep.overall_status != MonitoringAlertSeverity.UNAVAILABLE
    # Registry state remains strictly untouched after monitoring alerts
    assert (
        reg.get_model_version("ridge_p118", "v1.0.0").lifecycle_state
        == ModelLifecycleState.VALIDATED
    )

    raw_json = serialize_monitoring_report_json(mon_rep)
    assert (
        load_monitoring_report_json(raw_json).report_checksum_sha256
        == mon_rep.report_checksum_sha256
    )
