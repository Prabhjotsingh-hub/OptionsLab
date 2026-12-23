"""End-to-end deterministic Phase 11.5 benchmark comparison workflow.

Uses deterministic SYNTHETIC historical storage fixtures only. Proves fair same-sample
comparison of Random Forest, ExtraTrees, GBDT, and RBF Kernel Ridge against Phase 11.4
Naive, Ridge, Logistic, EWMA, and HV Persistence baselines across purged walk-forward
folds with inner-fold hyperparameter selection and strict holdout quarantine — NOT
empirical NSE performance or trading signal profitability.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from market_data.historical.sqlite_store import SQLiteHistoricalStore
from ml.features.models import FeatureVector
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastEvaluationStatus,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastValidationError,
    HyperparameterMetric,
    HyperparameterSearchGrid,
    RegimeConditioningMode,
    assemble_aligned_forecast_dataset,
    run_advanced_model_benchmark_comparison,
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
from tests.unit.test_ml_regime_diagnostics_and_pipeline import _NIFTY_ID, _seed_regime_store


def _build_synthetic_pipeline_vectors(
    n_days: int = 230,
) -> tuple[SQLiteHistoricalStore, list[datetime], list[FeatureVector], tuple[str, ...]]:
    store, decision_times = _seed_regime_store(n_days)
    feat_ids = (*DEFAULT_REGIME_FEATURE_IDS, "ret_log_1p")
    feat_cfg = build_default_regime_feature_pipeline_config(feature_ids=feat_ids)
    pipeline = CausalFeaturePipeline(feat_cfg)

    clock = SimulationClock(decision_times[0])
    causal_view = CausalDataView(store, clock)
    vectors = []
    for ts in decision_times:
        clock.advance_to(ts)
        vectors.append(
            pipeline.compute(
                causal_view,
                canonical_instrument_id=_NIFTY_ID,
                prediction_timestamp_utc=ts,
            ).feature_vector
        )
    return store, decision_times, vectors, feat_ids


def test_end_to_end_synthetic_advanced_vs_baseline_volatility_and_direction() -> None:
    store, decision_times, vectors, feat_ids = _build_synthetic_pipeline_vectors(230)

    # 1. T3 Forward 5-day Realized Volatility: HV Persistence & EWMA vs RF, GBDT & KRR
    spec_rv5 = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    tgt_rv5 = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_rv5,
    )
    ds_rv = assemble_aligned_forecast_dataset(
        dataset_id="ds_p115_rv5",
        feature_vectors=vectors,
        target_series=tgt_rv5,
        target_spec=spec_rv5,
        feature_ids=feat_ids,
    )
    valid_ts = [
        s.target_observation.issue_timestamp_utc
        for s in ds_rv.samples
        if s.target_observation.status == TargetObservationStatus.VALID
        and s.feature_vector.is_complete_valid
    ]
    assert len(valid_ts) >= 120
    holdout_cutoff = valid_ts[-15]
    wf_cfg = WalkForwardConfig(
        validation_id="wf_p115_eval",
        mode=WalkForwardMode.EXPANDING,
        train_window_seconds=int((valid_ts[72] - valid_ts[0]).total_seconds()),
        test_window_seconds=int(timedelta(days=25).total_seconds()),
        step_seconds=int(timedelta(days=25).total_seconds()),
        pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
        embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=2),
        holdout_start_utc=holdout_cutoff,
        max_folds=2,
    )

    vol_models = [
        ForecastModelConfig(
            model_id="hv_pers",
            model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
            target_spec=spec_rv5,
            feature_ids=feat_ids,
            ar_vol_feature_id="vol_realized_ann_20p",
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="ewma_vol",
            model_family=ForecastModelFamily.EWMA_VOLATILITY,
            target_spec=spec_rv5,
            feature_ids=feat_ids,
            ewma_decay_lambda=0.94,
            ewma_return_feature_id="ret_log_1p",
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="rf_vol",
            model_family=ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
            target_spec=spec_rv5,
            feature_ids=feat_ids,
            n_estimators=25,
            max_depth=4,
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="gbdt_vol",
            model_family=ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
            target_spec=spec_rv5,
            feature_ids=feat_ids,
            n_estimators=30,
            max_depth=3,
            learning_rate=0.08,
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="krr_vol",
            model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
            target_spec=spec_rv5,
            feature_ids=feat_ids,
            kernel_alpha=1.0,
            min_training_samples=20,
        ),
    ]

    # Compact inner search grid for GBDT & KRR proving nested tuning without outer leakage
    grids = {
        "gbdt_vol": HyperparameterSearchGrid(
            search_id="sg_gbdt_vol",
            base_config=vol_models[3],
            candidates=(
                vol_models[3].model_copy(update={"max_depth": 2, "l2_leaf_reg": 2.0}),
                vol_models[3].model_copy(update={"max_depth": 3, "l2_leaf_reg": 5.0}),
            ),
            selection_metric=HyperparameterMetric.QLIKE,
            min_total_samples_for_tuning=40,
        ),
        "krr_vol": HyperparameterSearchGrid(
            search_id="sg_krr_vol",
            base_config=vol_models[4],
            candidates=(
                vol_models[4].model_copy(update={"kernel_alpha": 0.5}),
                vol_models[4].model_copy(update={"kernel_alpha": 5.0}),
            ),
            selection_metric=HyperparameterMetric.QLIKE,
            min_total_samples_for_tuning=40,
        ),
    }

    rep_vol = run_advanced_model_benchmark_comparison(
        ds_rv,
        evaluation_id="adv_cmp_rv5",
        walk_forward_config=wf_cfg,
        model_configs=vol_models,
        benchmark_model_id="hv_pers",
        search_grids_by_model_id=grids,
        in_fold_hmm_config=HMMRegimeConfig(n_states=2, min_samples_required=20, random_seed=11),
        regime_feature_ids=DEFAULT_REGIME_FEATURE_IDS,
        compute_feature_importance=True,
        importance_repeats=4,
        is_synthetic_data=True,
    )
    assert rep_vol.holdout_touched is False
    assert rep_vol.comparison.status == ForecastEvaluationStatus.COMPLETE
    # Exact same OOS evaluation sample count across baselines & advanced models (fair comparison!)
    counts = {m.sample_count for m in rep_vol.comparison.pooled_metrics_by_model.values()}
    assert len(counts) == 1
    assert len(rep_vol.selection_results_by_model["gbdt_vol"]) >= 1
    assert len(rep_vol.impurity_importance_by_model["rf_vol"]) >= 1
    assert len(rep_vol.validation_permutation_importance_by_model["krr_vol"]) >= 1
    for mid, tsum in rep_vol.timing_by_model.items():
        assert tsum.total_fit_seconds >= 0.0
        assert tsum.total_predict_seconds >= 0.0
        assert len(rep_vol.comparison.pooled_metrics_by_model[mid].regime_stratified) >= 1

    # 2. T2 Direction (1-day up/down): Base Rate & L2 Logistic vs ExtraTrees & GBDT Classifier
    spec_dir1 = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
    tgt_dir1 = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_dir1,
    )
    ds_dir = assemble_aligned_forecast_dataset(
        dataset_id="ds_p115_dir1",
        feature_vectors=vectors,
        target_series=tgt_dir1,
        target_spec=spec_dir1,
        feature_ids=feat_ids,
    )
    dir_models = [
        ForecastModelConfig(
            model_id="base_rate",
            model_family=ForecastModelFamily.CLASSIFICATION_BASE_RATE,
            target_spec=spec_dir1,
            feature_ids=feat_ids,
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="logistic_l2",
            model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
            target_spec=spec_dir1,
            feature_ids=feat_ids,
            logistic_l2_penalty=2.0,
            regime_conditioning_mode=RegimeConditioningMode.NONE,
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="et_dir",
            model_family=ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
            target_spec=spec_dir1,
            feature_ids=feat_ids,
            n_estimators=25,
            max_depth=4,
            min_training_samples=20,
        ),
        ForecastModelConfig(
            model_id="gbdt_dir",
            model_family=ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
            target_spec=spec_dir1,
            feature_ids=feat_ids,
            n_estimators=25,
            max_depth=2,
            learning_rate=0.08,
            min_training_samples=20,
        ),
    ]
    rep_dir = run_advanced_model_benchmark_comparison(
        ds_dir,
        evaluation_id="adv_cmp_dir1",
        walk_forward_config=wf_cfg,
        model_configs=dir_models,
        benchmark_model_id="base_rate",
        compute_feature_importance=True,
        importance_repeats=3,
        is_synthetic_data=True,
    )
    assert rep_dir.comparison.status == ForecastEvaluationStatus.COMPLETE
    for mid in ("base_rate", "logistic_l2", "et_dir", "gbdt_dir"):
        pm = rep_dir.comparison.pooled_metrics_by_model[mid]
        assert pm.brier_score is not None and pm.log_loss is not None

    # A115-M2: mismatched target_spec rejected cleanly at pipeline entry
    with pytest.raises(ForecastValidationError, match="mismatches dataset target_spec"):
        run_advanced_model_benchmark_comparison(
            ds_dir,
            evaluation_id="bad_tgt_cmp",
            walk_forward_config=wf_cfg,
            model_configs=[vol_models[0]],
            benchmark_model_id="hv_pers",
        )
