"""End-to-end deterministic integration workflow for Phase 11.4 baseline forecasting.

Uses deterministic SYNTHETIC historical storage fixtures only. Synthetic validation
proves causal correctness, determinism, schema compatibility, purged walk-forward
isolation, and artifact lineage — NOT empirical financial edge or trading profitability.
"""

from __future__ import annotations

from datetime import timedelta

from backtesting.events.causal_view import CausalDataView
from backtesting.events.clock import SimulationClock
from backtesting.validation.enums import EmbargoMode, WalkForwardMode
from backtesting.validation.models import EmbargoConfig, WalkForwardConfig
from ml.features.pipeline import CausalFeaturePipeline
from ml.forecasting import (
    ForecastEvaluationStatus,
    ForecastModelConfig,
    ForecastModelFamily,
    RegimeConditioningMode,
    assemble_aligned_forecast_dataset,
    run_purged_walk_forward_forecast_comparison,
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


def test_end_to_end_synthetic_volatility_and_direction_forecasting_workflow() -> None:
    store, decision_times = _seed_regime_store(230)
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

    # 1. Volatility T3 (5-day realized volatility) comparison: HV Persistence vs EWMA vs AR(1) Vol
    spec_rv5 = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
    tgt_rv5 = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_rv5,
    )
    ds_rv = assemble_aligned_forecast_dataset(
        dataset_id="ds_integ_rv5",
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
        validation_id="wf_integ_fc",
        mode=WalkForwardMode.EXPANDING,
        train_window_seconds=int((valid_ts[70] - valid_ts[0]).total_seconds()),
        test_window_seconds=int(timedelta(days=28).total_seconds()),
        step_seconds=int(timedelta(days=28).total_seconds()),
        pre_eval_purge_gap_seconds=int(timedelta(days=1).total_seconds()),
        embargo=EmbargoConfig(
            mode=EmbargoMode.OBSERVATION_COUNT,
            embargo_observation_count=2,
        ),
        holdout_start_utc=holdout_cutoff,
        max_folds=2,
    )

    vol_cfgs = [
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
            model_id="ar1_vol",
            model_family=ForecastModelFamily.AR1_VOLATILITY,
            target_spec=spec_rv5,
            feature_ids=feat_ids,
            ar_vol_feature_id="vol_realized_ann_20p",
            ridge_alpha=2.0,
            min_training_samples=20,
        ),
    ]
    res_vol = run_purged_walk_forward_forecast_comparison(
        ds_rv,
        evaluation_id="eval_integ_rv5",
        walk_forward_config=wf_cfg,
        model_configs=vol_cfgs,
        benchmark_model_id="hv_pers",
        in_fold_hmm_config=HMMRegimeConfig(n_states=2, min_samples_required=20, random_seed=11),
        regime_feature_ids=DEFAULT_REGIME_FEATURE_IDS,
        is_synthetic_data=True,
    )
    assert res_vol.status == ForecastEvaluationStatus.COMPLETE
    assert res_vol.holdout_touched is False
    for mid in ("hv_pers", "ewma_vol", "ar1_vol"):
        pm = res_vol.pooled_metrics_by_model[mid]
        assert pm.sample_count > 0
        assert pm.qlike is not None and pm.qlike >= 0.0
        # Causal HMM regime stratification must populate for unconditional vol models too
        assert len(pm.regime_stratified) >= 1

    # 2. Directional T2 (1-day up/down) comparison: Base Rate vs L2 Logistic Regression
    spec_dir1 = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
    tgt_dir1 = build_target_series_from_repository(
        store,
        canonical_instrument_id=_NIFTY_ID,
        decision_timestamps_utc=decision_times,
        spec=spec_dir1,
    )
    ds_dir = assemble_aligned_forecast_dataset(
        dataset_id="ds_integ_dir1",
        feature_vectors=vectors,
        target_series=tgt_dir1,
        target_spec=spec_dir1,
        feature_ids=feat_ids,
    )
    dir_cfgs = [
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
    ]
    res_dir = run_purged_walk_forward_forecast_comparison(
        ds_dir,
        evaluation_id="eval_integ_dir1",
        walk_forward_config=wf_cfg,
        model_configs=dir_cfgs,
        benchmark_model_id="base_rate",
        is_synthetic_data=True,
    )
    assert res_dir.status == ForecastEvaluationStatus.COMPLETE
    m_log = res_dir.pooled_metrics_by_model["logistic_l2"]
    assert m_log.log_loss is not None and m_log.brier_score is not None
