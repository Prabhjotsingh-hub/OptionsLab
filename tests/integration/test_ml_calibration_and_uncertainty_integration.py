"""End-to-end integration tests connecting Phase 11.6 calibration with Phases 11.4 & 11.5."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pytest

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from ml.calibration import (
    CalibrationAvailabilityStatus,
    CalibrationCausalityError,
    CalibrationPartitionRole,
    CalibrationSchemaMismatchError,
    ClassificationCalibrationMethod,
    RegressionUncertaintyMethod,
    build_calibration_partition_metadata,
    fit_classification_calibrator,
    fit_interval_calibrator,
    fit_regime_conditioned_classification_calibrator,
    fit_regime_conditioned_interval_calibrator,
    predict_calibrated_forecast_series,
    run_calibrated_walk_forward_evaluation,
    split_chronological_calibration_windows,
)
from ml.features.models import FeatureVector
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastStatus,
    assemble_aligned_forecast_dataset,
    fit_forecast_model,
    predict_forecast_series,
)
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
    fit_hmm_regime_model,
    infer_hmm_series,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservationStatus,
    TargetSpecification,
    build_target_series_from_repository,
)
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store


def _build_vectors(
    n_days: int = 230,
) -> tuple[SQLiteHistoricalStore, list[datetime], list[FeatureVector], tuple[str, ...]]:
    store, decision_times = _seed_regime_store(n_days)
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
                view,
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=ts,
            ).feature_vector
        )
    return store, decision_times, vectors, feat_ids


def test_integration_phase114_115_backward_compatibility_and_regime_calibration() -> None:
    store, decision_times, vectors, feat_ids = _build_vectors(260)

    # 1. Binary Classification: Phase 11.4 Logistic & Phase 11.5 Random Forest
    spec_dir = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
    tgt_dir = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_dir,
    )
    ds_dir = assemble_aligned_forecast_dataset(
        dataset_id="ds_p116_dir",
        feature_vectors=vectors,
        target_series=tgt_dir,
        target_spec=spec_dir,
        feature_ids=feat_ids,
    )
    split_dir = split_chronological_calibration_windows(
        ds_dir, train_fraction=0.50, cal_fit_fraction=0.25, cal_select_fraction=0.10
    )
    t_cut = split_dir.train_samples[-1].target_observation.label_available_at_utc
    assert t_cut is not None

    cfg_log = ForecastModelConfig(
        model_id="p114_logistic",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        target_spec=spec_dir,
        feature_ids=feat_ids,
        min_training_samples=20,
    )
    cfg_rf = ForecastModelConfig(
        model_id="p115_rf_clf",
        model_family=ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        target_spec=spec_dir,
        feature_ids=feat_ids,
        n_estimators=20,
        max_depth=3,
        min_training_samples=20,
        random_seed=7,
    )
    art_log = fit_forecast_model(split_dir.train_samples, config=cfg_log, training_cutoff_utc=t_cut)
    art_rf = fit_forecast_model(split_dir.train_samples, config=cfg_rf, training_cutoff_utc=t_cut)

    cf_fvs = [s.feature_vector for s in split_dir.calibration_fit_samples]
    ev_fvs = [s.feature_vector for s in split_dir.final_eval_samples]

    cf_ser_rf = predict_forecast_series(art_rf, cf_fvs, enforce_causal_training_boundary=True)
    cf_probs = [float(o.point_prediction or 0.5) for o in cf_ser_rf.outputs]
    cf_ys = [float(s.target_observation.value or 0.0) for s in split_dir.calibration_fit_samples]
    cf_meta = build_calibration_partition_metadata(
        partition_id="cf_rf",
        role=CalibrationPartitionRole.CALIBRATION_FIT,
        samples=split_dir.calibration_fit_samples,
        model_metadata=art_rf.metadata,
        dataset_target_spec=spec_dir,
    )
    platt_rf = fit_classification_calibrator(
        raw_probabilities=cf_probs,
        true_labels=cf_ys,
        model_metadata=art_rf.metadata,
        partition_metadata=cf_meta,
        method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        min_minority_class=2,
    )

    # Fit causal forward-filtered HMM strictly on T_fit for regime stratification
    tr_fvs = [s.feature_vector for s in split_dir.train_samples]
    hmm = fit_hmm_regime_model(
        tr_fvs,
        feature_ids=DEFAULT_REGIME_FEATURE_IDS,
        config=HMMRegimeConfig(n_states=2, min_samples_required=20, n_init=2, random_seed=11),
        training_start_utc=tr_fvs[0].prediction_timestamp_utc,
        training_end_utc=t_cut,
    )
    cf_regs = infer_hmm_series(hmm, cf_fvs, enforce_causal_training_boundary=True).results
    ev_regs = infer_hmm_series(hmm, ev_fvs, enforce_causal_training_boundary=True).results

    reg_cal_rf = fit_regime_conditioned_classification_calibrator(
        samples=split_dir.calibration_fit_samples,
        raw_probabilities=cf_probs,
        regime_results=cf_regs,
        model_metadata=art_rf.metadata,
        partition_metadata=cf_meta,
        method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        min_regime_samples=35,
        min_regime_minority_class=3,
    )

    raw_ev_direct = predict_forecast_series(
        art_rf, ev_fvs, regime_results=ev_regs, enforce_causal_training_boundary=True
    )
    cal_ev_1 = predict_calibrated_forecast_series(
        art_rf,
        ev_fvs,
        regime_classifier_calibrator=reg_cal_rf,
        regime_results=ev_regs,
        ensemble_peer_artifacts=[art_log],
        enforce_causal_training_boundary=True,
    )
    cal_ev_2 = predict_calibrated_forecast_series(
        art_rf,
        ev_fvs,
        regime_classifier_calibrator=reg_cal_rf,
        regime_results=ev_regs,
        ensemble_peer_artifacts=[art_log],
        enforce_causal_training_boundary=True,
    )
    # Deterministic reproducibility & untouched raw model prediction compatibility
    assert cal_ev_1.series_checksum_sha256 == cal_ev_2.series_checksum_sha256
    for raw_o, cal_o in zip(raw_ev_direct.outputs, cal_ev_1.outputs, strict=True):
        assert cal_o.raw_forecast == raw_o
        if raw_o.status == ForecastStatus.VALID:
            assert cal_o.model_disagreement is not None
            assert cal_o.model_disagreement.member_count == 2

    # Mismatched target/calibrator type & regime calibrator artifact mismatch rejected cleanly
    with pytest.raises(CalibrationSchemaMismatchError):
        predict_calibrated_forecast_series(art_log, ev_fvs, classifier_calibrator=platt_rf)
    with pytest.raises(CalibrationSchemaMismatchError):
        predict_calibrated_forecast_series(
            art_log,
            ev_fvs,
            regime_classifier_calibrator=reg_cal_rf.model_copy(
                update={"fallback_to_unconditional_allowed": False}
            ),
            regime_results=ev_regs,
        )

    # Backward-smoothed regime rejected cleanly
    bad_regs = [ev_regs[0].model_copy(update={"is_forward_filtered": False}), *ev_regs[1:]]
    with pytest.raises(CalibrationCausalityError, match="backward-smoothed"):
        predict_calibrated_forecast_series(
            art_rf, ev_fvs, classifier_calibrator=platt_rf, regime_results=bad_regs
        )

    # 2. Full Walk-Forward Integration for Regression / Volatility & Classification
    spec_rv = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    tgt_rv = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_rv,
    )
    ds_rv = assemble_aligned_forecast_dataset(
        dataset_id="ds_p116_rv",
        feature_vectors=vectors,
        target_series=tgt_rv,
        target_spec=spec_rv,
        feature_ids=feat_ids,
    )
    valid_ts = [
        s.target_observation.issue_timestamp_utc
        for s in ds_rv.samples
        if s.target_observation.status == TargetObservationStatus.VALID
        and s.feature_vector.is_complete_valid
    ]
    wf_cfg = WalkForwardConfig(
        validation_id="wf_p116_rv",
        mode=WalkForwardMode.EXPANDING,
        train_window_seconds=int(
            (valid_ts[round(len(valid_ts) * 0.52)] - valid_ts[0]).total_seconds()
        ),
        test_window_seconds=int(timedelta(days=28).total_seconds()),
        step_seconds=int(timedelta(days=28).total_seconds()),
        pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
        embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
        holdout_start_utc=valid_ts[-12],
        max_folds=2,
    )
    cfg_krr = ForecastModelConfig(
        model_id="p115_krr",
        model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
        target_spec=spec_rv,
        feature_ids=feat_ids,
        kernel_alpha=1.0,
        min_training_samples=20,
    )
    rep_rv = run_calibrated_walk_forward_evaluation(
        ds_rv,
        evaluation_id="eval_p116_wf_rv",
        walk_forward_config=wf_cfg,
        model_config=cfg_krr,
        interval_method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
        nominal_coverage=0.90,
        in_fold_hmm_config=HMMRegimeConfig(n_states=2, min_samples_required=20, n_init=2),
        use_regime_conditional_calibration=True,
        min_regime_samples=15,
        is_synthetic_data=True,
    )
    assert rep_rv.holdout_touched is False
    assert rep_rv.is_synthetic_data is True
    assert len(rep_rv.fold_results) >= 1
    assert rep_rv.uncertainty_evaluation is not None
    assert rep_rv.uncertainty_evaluation.is_sufficient_sample is True
    assert math.isfinite(rep_rv.uncertainty_evaluation.mean_winkler_score or math.nan)

    # Also run Binary Classification GBDT end-to-end calibrated walk-forward
    valid_dir_ts = [
        s.target_observation.issue_timestamp_utc
        for s in ds_dir.samples
        if s.target_observation.status == TargetObservationStatus.VALID
    ]
    wf_dir = wf_cfg.model_copy(
        update={
            "validation_id": "wf_p116_dir",
            "train_window_seconds": int(
                (valid_dir_ts[round(len(valid_dir_ts) * 0.55)] - valid_dir_ts[0]).total_seconds()
            ),
            "holdout_start_utc": valid_dir_ts[-12],
        }
    )
    cfg_gbdt_c = ForecastModelConfig(
        model_id="p115_gbdt_c",
        model_family=ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
        target_spec=spec_dir,
        feature_ids=feat_ids,
        n_estimators=20,
        max_depth=2,
        learning_rate=0.08,
        min_training_samples=20,
        random_seed=9,
    )
    rep_dir = run_calibrated_walk_forward_evaluation(
        ds_dir,
        evaluation_id="eval_p116_wf_dir",
        walk_forward_config=wf_dir,
        model_config=cfg_gbdt_c,
        is_synthetic_data=True,
    )
    assert rep_dir.holdout_touched is False
    assert len(rep_dir.fold_results) >= 1
    assert rep_dir.classification_comparison is not None
    assert rep_dir.classification_comparison.sample_count > 0

    # Also verify Phase 11.4 EWMA & Ridge regression interval compatibility
    cfg_ridge_rv = ForecastModelConfig(
        model_id="p114_ridge_rv",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        target_spec=spec_rv,
        feature_ids=feat_ids,
        min_training_samples=20,
    )
    split_rv = split_chronological_calibration_windows(
        ds_rv, train_fraction=0.55, cal_fit_fraction=0.25, cal_select_fraction=0.0
    )
    rv_tcut = split_rv.train_samples[-1].target_observation.label_available_at_utc
    assert rv_tcut is not None
    art_ridge = fit_forecast_model(
        split_rv.train_samples, config=cfg_ridge_rv, training_cutoff_utc=rv_tcut
    )
    cf_ridge = predict_forecast_series(
        art_ridge, [s.feature_vector for s in split_rv.calibration_fit_samples]
    )
    int_ridge = fit_interval_calibrator(
        raw_predictions=[float(o.point_prediction or 0.0) for o in cf_ridge.outputs],
        true_targets=[
            float(s.target_observation.value or 0.0) for s in split_rv.calibration_fit_samples
        ],
        model_metadata=art_ridge.metadata,
        partition_metadata=build_calibration_partition_metadata(
            partition_id="cf_ridge_rv",
            role=CalibrationPartitionRole.CALIBRATION_FIT,
            samples=split_rv.calibration_fit_samples,
            model_metadata=art_ridge.metadata,
            dataset_target_spec=spec_rv,
        ),
        method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED,
        nominal_coverage=0.90,
        local_scales=[
            float(s.feature_vector.get("vol_realized_ann_20p").value or 0.1)
            for s in split_rv.calibration_fit_samples
        ],
    )
    reg_int_bundle = fit_regime_conditioned_interval_calibrator(
        samples=split_rv.calibration_fit_samples,
        raw_predictions=[float(o.point_prediction or 0.0) for o in cf_ridge.outputs],
        regime_results=infer_hmm_series(
            hmm,
            [s.feature_vector for s in split_rv.calibration_fit_samples],
            enforce_causal_training_boundary=True,
        ).results,
        model_metadata=art_ridge.metadata,
        partition_metadata=int_ridge.partition_metadata,
        method=RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_SYMMETRIC,
        min_regime_samples=100,  # forces fallback to unconditional cleanly
    )
    assert all(
        st == CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA
        for st in reg_int_bundle.regime_status_by_label.values()
    )
    cal_rv_fb = predict_calibrated_forecast_series(
        art_ridge,
        [s.feature_vector for s in split_rv.final_eval_samples],
        regime_interval_calibrator=reg_int_bundle,
        regime_results=infer_hmm_series(
            hmm,
            [s.feature_vector for s in split_rv.final_eval_samples],
            enforce_causal_training_boundary=True,
        ).results,
    )
    assert cal_rv_fb.interval_count == len(split_rv.final_eval_samples)
    assert all(o.regime_fallback_used is True for o in cal_rv_fb.outputs)
