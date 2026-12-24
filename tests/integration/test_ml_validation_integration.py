"""End-to-end integration tests for Phase 11.7 Walk-Forward ML Validation & Reliability."""

from __future__ import annotations

from datetime import datetime, timedelta

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import (
    EmbargoMode,
    MultipleTestingDependenceMode,
    WalkForwardMode,
)
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from ml.calibration import ClassificationCalibrationMethod, RegressionUncertaintyMethod
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastDataset,
    ForecastModelConfig,
    ForecastModelFamily,
    HyperparameterMetric,
    HyperparameterSearchGrid,
    assemble_aligned_forecast_dataset,
)
from ml.regimes import (
    DEFAULT_REGIME_FEATURE_IDS,
    HMMRegimeConfig,
    build_default_regime_feature_pipeline_config,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservationStatus,
    TargetSpecification,
    build_target_series_from_repository,
)
from ml.validation import (
    EmpiricalValidationStatus,
    RobustnessAnalysisCategory,
    RobustnessDimension,
    WalkForwardEvaluationSettings,
    load_walk_forward_report_json,
    run_comprehensive_walk_forward_validation,
    run_controlled_robustness_analysis,
    serialize_walk_forward_report_json,
)
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store


def _prepare_dataset(
    target_id: str, *, n_days: int = 280
) -> tuple[ForecastDataset, list[datetime], tuple[str, ...]]:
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
                view, canonical_instrument_id=_NIFTY_ID, prediction_timestamp_utc=ts
            ).feature_vector
        )
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve(target_id))
    tgts = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec,
    )
    ds = assemble_aligned_forecast_dataset(
        dataset_id=f"ds_integ_{target_id}",
        feature_vectors=vectors,
        target_series=tgts,
        target_spec=spec,
        feature_ids=feat_ids,
    )
    valid_ts = [
        s.target_observation.issue_timestamp_utc
        for s in ds.samples
        if s.target_observation.status == TargetObservationStatus.VALID
        and s.feature_vector.is_complete_valid
    ]
    return ds, valid_ts, feat_ids


def test_end_to_end_binary_classification_and_regression_validation_with_phase114_115_116() -> None:
    # 1. Binary Classification: Phase 11.4 Logistic + Phase 11.5 RF + Phase 11.6 Regime Calib
    ds_dir, dir_ts, feat_ids = _prepare_dataset("fwd_dir_up_1p", n_days=280)
    assert len(dir_ts) >= 180
    holdout_dir = dir_ts[-15]
    wf_dir = WalkForwardConfig(
        validation_id="wf_integ_dir",
        mode=WalkForwardMode.EXPANDING,
        train_window_seconds=int((dir_ts[95] - dir_ts[0]).total_seconds()),
        test_window_seconds=int(timedelta(days=35).total_seconds()),
        step_seconds=int(timedelta(days=35).total_seconds()),
        pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
        embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
        holdout_start_utc=holdout_dir,
        max_folds=2,
    )
    cfgs_dir = [
        ForecastModelConfig(
            model_id="majority_b",
            model_family=ForecastModelFamily.CLASSIFICATION_BASE_RATE,
            target_spec=ds_dir.target_spec,
            feature_ids=feat_ids,
            min_training_samples=15,
        ),
        ForecastModelConfig(
            model_id="logreg_m",
            model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
            target_spec=ds_dir.target_spec,
            feature_ids=feat_ids,
            min_training_samples=15,
        ),
        ForecastModelConfig(
            model_id="rf_cls_m",
            model_family=ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
            target_spec=ds_dir.target_spec,
            feature_ids=feat_ids,
            n_estimators=8,
            max_depth=3,
            min_training_samples=15,
        ),
    ]
    hmm_cfg = HMMRegimeConfig(min_samples_required=35)
    settings_dir = WalkForwardEvaluationSettings(
        evaluation_id="eval_integ_dir",
        benchmark_model_id="majority_b",
        candidate_classifier_methods=(
            ClassificationCalibrationMethod.IDENTITY,
            ClassificationCalibrationMethod.SIGMOID_PLATT,
            ClassificationCalibrationMethod.ISOTONIC_PAV,
        ),
        fdr_dependence_mode=MultipleTestingDependenceMode.ARBITRARY_DEPENDENCE,
        bootstrap_resamples=30,
        min_regime_subgroup_samples=6,
    )
    rep_dir = run_comprehensive_walk_forward_validation(
        ds_dir,
        walk_forward_config=wf_dir,
        model_configs=cfgs_dir,
        settings=settings_dir,
        in_fold_hmm_config=hmm_cfg,
        use_regime_conditional_calibration=True,
        min_regime_calibration_samples=10,
    )
    assert rep_dir.leakage_clean is True
    assert rep_dir.holdout_touched is False
    assert rep_dir.empirical_validation_status == EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
    assert len(rep_dir.diebold_mariano_results) == 2
    assert rep_dir.multiple_comparison_report is not None
    assert rep_dir.multiple_comparison_report.total_comparisons == 2
    for mid in ("logreg_m", "rf_cls_m"):
        assert len(rep_dir.fold_records_by_model[mid]) == 2
        assert rep_dir.fold_records_by_model[mid][0].classification_metrics is not None

    # 2. Volatility Regression: Phase 11.4 EWMA vs Phase 11.5 GBDT + Conformal Intervals
    ds_vol, vol_ts, _ = _prepare_dataset("fwd_rv_ann_5p", n_days=310)
    holdout_vol = vol_ts[-15]
    wf_vol = WalkForwardConfig(
        validation_id="wf_integ_vol",
        mode=WalkForwardMode.ROLLING,
        train_window_seconds=int((vol_ts[110] - vol_ts[0]).total_seconds()),
        test_window_seconds=int(timedelta(days=34).total_seconds()),
        step_seconds=int(timedelta(days=34).total_seconds()),
        pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
        embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
        holdout_start_utc=holdout_vol,
        max_folds=2,
    )
    hmm_vol_cfg = HMMRegimeConfig(n_states=2, min_samples_required=30)
    bench_vol = ForecastModelConfig(
        model_id="ewma_b",
        model_family=ForecastModelFamily.EWMA_VOLATILITY,
        target_spec=ds_vol.target_spec,
        feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
        min_training_samples=15,
    )
    gbdt_vol = ForecastModelConfig(
        model_id="gbdt_v",
        model_family=ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        target_spec=ds_vol.target_spec,
        feature_ids=feat_ids,
        n_estimators=10,
        max_depth=3,
        min_training_samples=15,
    )
    hp_grid = HyperparameterSearchGrid(
        search_id="gbdt_g",
        base_config=gbdt_vol,
        candidates=(
            gbdt_vol.model_copy(update={"max_depth": 2}),
            gbdt_vol.model_copy(update={"max_depth": 3}),
        ),
        selection_metric=HyperparameterMetric.RMSE,
        min_total_samples_for_tuning=30,
    )
    settings_vol = WalkForwardEvaluationSettings(
        evaluation_id="eval_integ_vol",
        benchmark_model_id="ewma_b",
        interval_method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED,
        local_scale_feature_id="vol_realized_ann_20p",
        bootstrap_resamples=30,
        min_marginal_coverage_samples=8,
        min_regime_subgroup_samples=6,
    )
    rep_vol = run_comprehensive_walk_forward_validation(
        ds_vol,
        walk_forward_config=wf_vol,
        model_configs=[bench_vol, gbdt_vol],
        settings=settings_vol,
        search_grids_by_model_id={"gbdt_v": hp_grid},
        in_fold_hmm_config=hmm_vol_cfg,
    )
    assert rep_vol.leakage_clean is True
    assert rep_vol.fold_records_by_model["gbdt_v"][0].regression_metrics is not None
    assert rep_vol.fold_records_by_model["gbdt_v"][0].regression_metrics.qlike is not None

    # Controlled robustness sweep over interval calibration method without feedback
    s_alt = settings_vol.model_copy(
        update={
            "evaluation_id": "eval_integ_vol_alt",
            "interval_method": RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
        }
    )
    sweep = run_controlled_robustness_analysis(
        ds_vol,
        sweep_id="sweep_cal_method",
        model_config=gbdt_vol,
        benchmark_config=bench_vol,
        dimension=RobustnessDimension.CALIBRATION_METHOD,
        variant_configs=[
            ("weighted", wf_vol, gbdt_vol, settings_vol),
            ("sym", wf_vol, gbdt_vol, s_alt),
        ],
        category=RobustnessAnalysisCategory.PREDECLARED,
    )
    assert len(sweep.checkpoints) == 2
    assert all(not cp.feeds_back_into_selection for cp in sweep.checkpoints)

    # Full JSON round-trip check
    json_str = serialize_walk_forward_report_json(rep_vol)
    rep_vol_back = load_walk_forward_report_json(json_str)
    assert rep_vol_back.report_checksum_sha256 == rep_vol.report_checksum_sha256
