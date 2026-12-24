"""Integrated walk-forward validation, benchmark comparison, robustness & JSON reporting."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from backtesting.validation.enums import FoldPartitionRole
from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.leakage import detect_validation_leakage
from backtesting.validation.models import (
    InformationInterval,
    PreprocessingFitRecord,
    TemporalObservation,
    WalkForwardConfig,
)
from ml.calibration.classification import fit_classification_calibrator
from ml.calibration.enums import (
    CalibrationPartitionRole,
    ClassificationCalibrationMethod,
)
from ml.calibration.models import (
    FittedClassificationCalibrator,
    FittedIntervalCalibrator,
    PredictionIntervalOutput,
    RegimeCalibratedClassifierArtifact,
    RegimeIntervalCalibratorArtifact,
)
from ml.calibration.partitions import build_calibration_partition_metadata
from ml.calibration.pipeline import (
    fit_regime_conditioned_classification_calibrator,
    fit_regime_conditioned_interval_calibrator,
    predict_calibrated_forecast_series,
    select_classification_calibrator,
)
from ml.calibration.uncertainty import fit_interval_calibrator
from ml.forecasting.enums import ForecastStatus, RegimeConditioningMode
from ml.forecasting.hyperparameters import HyperparameterSearchGrid
from ml.forecasting.model_selection import select_hyperparameters_within_training_fold
from ml.forecasting.models import (
    AlignedTrainingSample,
    FittedForecastArtifact,
    ForecastDataset,
    ForecastModelConfig,
    ForecastOutput,
)
from ml.forecasting.pipeline import fit_forecast_model, predict_forecast_series
from ml.regimes.features import DEFAULT_REGIME_FEATURE_IDS
from ml.regimes.hmm import fit_hmm_regime_model, infer_hmm_series
from ml.regimes.models import HMMRegimeConfig, RegimeInferenceResult
from ml.targets.enums import TargetUnit
from ml.targets.models import TargetObservation
from ml.validation.eligibility import (
    validate_and_filter_dataset,
    verify_benchmark_sample_equivalence,
)
from ml.validation.enums import (
    EmpiricalValidationStatus,
    LossDifferentialFunction,
    RobustnessAnalysisCategory,
    RobustnessDimension,
    ValidationVerdict,
)
from ml.validation.exceptions import (
    MLValidationCausalityError,
    MLValidationConfigError,
    MLValidationDataQualityError,
    MLValidationPersistenceError,
)
from ml.validation.metrics import (
    aggregate_cross_fold_metrics,
    compute_extended_classification_metrics,
    compute_extended_regression_metrics,
    compute_regime_and_transition_metrics,
)
from ml.validation.models import (
    MAX_VALIDATION_MODELS,
    ML_VALIDATION_SCHEMA_VERSION,
    BenchmarkRelativeDifference,
    ComprehensiveWalkForwardReport,
    CrossFoldAggregationSummary,
    DieboldMarianoComparisonResult,
    ExtendedClassificationMetrics,
    ExtendedRegressionMetrics,
    IntegratedFoldMetricsRecord,
    IntegratedFoldSpecification,
    RegimeSplitMetrics,
    RegimeTransitionMetrics,
    RobustnessCheckPoint,
    RobustnessSweepSummary,
    WalkForwardEvaluationSettings,
)
from ml.validation.provenance import (
    canonical_ml_validation_json_dumps,
    compute_ml_validation_sha256,
)
from ml.validation.statistics import (
    apply_multiple_comparison_control,
    compute_diebold_mariano_test,
    compute_pointwise_loss_vector,
)

__all__ = [
    "load_walk_forward_report_json",
    "run_comprehensive_walk_forward_validation",
    "run_controlled_robustness_analysis",
    "serialize_walk_forward_report_json",
]


def _default_primary_metric_meta(
    target_unit: TargetUnit,
) -> tuple[str, bool, LossDifferentialFunction]:
    if target_unit == TargetUnit.BINARY_CLASS:
        return "log_loss", False, LossDifferentialFunction.LOG_LOSS
    if target_unit in (
        TargetUnit.ANNUALIZED_VOLATILITY,
        TargetUnit.ANNUALIZED_VARIANCE,
        TargetUnit.LOG_VARIANCE,
    ):
        return "qlike", False, LossDifferentialFunction.QLIKE
    return "rmse", False, LossDifferentialFunction.SQUARED_ERROR


def _extract_primary_reg(met: ExtendedRegressionMetrics, metric_name: str) -> float | None:
    if metric_name == "qlike":
        return met.qlike
    if metric_name == "mae":
        return met.mae
    return met.rmse


def _extract_primary_cls(met: ExtendedClassificationMetrics, metric_name: str) -> float:
    if met.calibrated_calibration is not None:
        return (
            met.calibrated_calibration.log_loss
            if metric_name == "log_loss"
            else met.calibrated_calibration.brier_score
        )
    return (
        met.raw_calibration.log_loss
        if metric_name == "log_loss"
        else met.raw_calibration.brier_score
    )


def run_comprehensive_walk_forward_validation(
    dataset: ForecastDataset,
    *,
    walk_forward_config: WalkForwardConfig,
    model_configs: Sequence[ForecastModelConfig],
    settings: WalkForwardEvaluationSettings,
    search_grids_by_model_id: Mapping[str, HyperparameterSearchGrid] | None = None,
    in_fold_hmm_config: HMMRegimeConfig | None = None,
    regime_feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    use_regime_conditional_calibration: bool = False,
    min_regime_calibration_samples: int = 20,
    is_synthetic_data: bool | None = None,
    repository_commit_sha: str | None = None,
) -> ComprehensiveWalkForwardReport:
    """Run unified Phase 11.7 walk-forward evaluation across forecasting & calibration."""
    if not model_configs:
        raise MLValidationConfigError("model_configs cannot be empty.")
    if len(model_configs) > MAX_VALIDATION_MODELS:
        raise MLValidationConfigError(
            f"model_configs count ({len(model_configs)}) exceeds max ({MAX_VALIDATION_MODELS})."
        )

    cfg_ids = [c.model_id for c in model_configs]
    if len(set(cfg_ids)) != len(cfg_ids):
        raise MLValidationConfigError("Duplicate model_id found in model_configs.")
    if settings.benchmark_model_id not in cfg_ids:
        raise MLValidationConfigError(
            f"benchmark_model_id '{settings.benchmark_model_id}' missing from model_configs."
        )

    grids = dict(search_grids_by_model_id or {})
    for mid, g in grids.items():
        if mid not in cfg_ids:
            raise MLValidationConfigError(f"search_grid key '{mid}' missing from model_configs.")
        mc = next(c for c in model_configs if c.model_id == mid)
        if g.base_config.model_family != mc.model_family:
            raise MLValidationConfigError(
                f"Search grid for '{mid}' mismatches model_family {mc.model_family.value}."
            )

    eligible_samples, elig_summary = validate_and_filter_dataset(
        dataset,
        model_configs=model_configs,
        holdout_start_utc=walk_forward_config.holdout_start_utc,
        expected_is_synthetic=is_synthetic_data,
    )
    if not eligible_samples:
        raise MLValidationDataQualityError("Zero eligible observations remain after quality audit.")

    sample_by_id = {s.sample_id: s for s in eligible_samples}
    temporal_obs = tuple(
        TemporalObservation(
            sample_id=s.sample_id,
            observation_timestamp_utc=s.target_observation.observation_timestamp_utc,
            signal_timestamp_utc=s.target_observation.issue_timestamp_utc,
            decision_timestamp_utc=s.target_observation.issue_timestamp_utc,
            label_available_at_utc=s.target_observation.label_available_at_utc
            or s.target_observation.issue_timestamp_utc,
            information_interval=InformationInterval(
                start_utc=s.target_observation.observation_timestamp_utc,
                end_utc=s.target_observation.label_available_at_utc
                or s.target_observation.issue_timestamp_utc,
            ),
        )
        for s in eligible_samples
    )

    schedule = generate_walk_forward_folds(observations=temporal_obs, config=walk_forward_config)
    prep_records: list[PreprocessingFitRecord] = []

    is_binary = dataset.target_spec.unit == TargetUnit.BINARY_CLASS
    uses_reg_cond = any(
        c.regime_conditioning_mode != RegimeConditioningMode.NONE for c in model_configs
    )

    fold_records: dict[str, list[IntegratedFoldMetricsRecord]] = {mid: [] for mid in cfg_ids}
    pooled_raw_outputs: dict[str, list[ForecastOutput]] = {mid: [] for mid in cfg_ids}
    pooled_cal_probs: dict[str, list[float]] = {mid: [] for mid in cfg_ids}
    pooled_intervals: dict[str, list[PredictionIntervalOutput]] = {mid: [] for mid in cfg_ids}
    pooled_targets: list[TargetObservation] = []
    pooled_regimes: list[RegimeInferenceResult] = []
    pooled_tr_means: dict[str, list[float]] = {mid: [] for mid in cfg_ids}

    feature_vers: dict[str, str] = {}
    for fid in dataset.feature_ids:
        feature_vers[fid] = eligible_samples[0].feature_vector.get(fid).version
    seen_outer_test_ts: set[datetime] = set()

    for fold in schedule.folds:
        fold_dev: list[AlignedTrainingSample] = []
        for sid in fold.train_sample_ids:
            cs = sample_by_id[sid]
            lbl = cs.target_observation.label_available_at_utc
            if lbl is not None and lbl <= fold.boundary.train_end_utc:
                fold_dev.append(cs)
        test_samples = [sample_by_id[sid] for sid in fold.test_sample_ids]
        n_dev = len(fold_dev)
        if n_dev < 24 or not test_samples:
            continue
        fold_te_ts = {s.target_observation.issue_timestamp_utc for s in test_samples}
        if seen_outer_test_ts & fold_te_ts:
            raise MLValidationConfigError(
                f"Overlapping outer test folds detected in fold '{fold.boundary.fold_id}'; "
                "ensure step_seconds >= test_window_seconds for valid pooled DM/coverage tests."
            )
        seen_outer_test_ts.update(fold_te_ts)

        idx_fit_end = max(12, math.floor(n_dev * settings.train_fit_fraction))
        if is_binary and settings.use_calibration_selection:
            cal_frac = settings.train_fit_fraction + settings.calibration_fit_fraction
            idx_cal_fit_end = max(idx_fit_end + 4, math.floor(n_dev * cal_frac))
        else:
            idx_cal_fit_end = n_dev

        if idx_fit_end >= n_dev - 3:
            continue

        t_fit_cutoff = fold_dev[idx_fit_end - 1].target_observation.issue_timestamp_utc
        t_fit_samples = [
            s
            for s in fold_dev[:idx_fit_end]
            if s.target_observation.label_available_at_utc is not None
            and s.target_observation.label_available_at_utc <= t_fit_cutoff
        ]
        if not t_fit_samples:
            continue

        if is_binary and settings.use_calibration_selection and idx_cal_fit_end < n_dev:
            cf_cutoff = fold_dev[idx_cal_fit_end - 1].target_observation.issue_timestamp_utc
            cal_fit_samples = [
                s
                for s in fold_dev[idx_fit_end:idx_cal_fit_end]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= cf_cutoff
                and s.target_observation.observation_timestamp_utc > t_fit_cutoff
                and s.target_observation.issue_timestamp_utc > t_fit_cutoff
            ]
            cal_sel_samples = [
                s
                for s in fold_dev[idx_cal_fit_end:]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= fold.boundary.train_end_utc
                and s.target_observation.observation_timestamp_utc > cf_cutoff
                and s.target_observation.issue_timestamp_utc > cf_cutoff
            ]
        else:
            cal_fit_samples = [
                s
                for s in fold_dev[idx_fit_end:]
                if s.target_observation.label_available_at_utc is not None
                and s.target_observation.label_available_at_utc <= fold.boundary.train_end_utc
                and s.target_observation.observation_timestamp_utc > t_fit_cutoff
                and s.target_observation.issue_timestamp_utc > t_fit_cutoff
            ]
            cal_sel_samples = []

        if not cal_fit_samples:
            continue

        t_fit_fvs = [s.feature_vector for s in t_fit_samples]
        cf_fvs = [s.feature_vector for s in cal_fit_samples]
        cs_fvs = [s.feature_vector for s in cal_sel_samples]
        te_fvs = [s.feature_vector for s in test_samples]
        te_tgts = [s.target_observation for s in test_samples]

        hmm_cf_regs: list[RegimeInferenceResult] | None = None
        hmm_cs_regs: list[RegimeInferenceResult] | None = None
        hmm_te_regs: list[RegimeInferenceResult] | None = None
        reg_art_id: str | None = None

        if (
            in_fold_hmm_config is not None
            and len(t_fit_fvs) >= in_fold_hmm_config.min_samples_required
        ):
            hmm_art = fit_hmm_regime_model(
                t_fit_fvs,
                feature_ids=regime_feature_ids,
                config=in_fold_hmm_config,
                training_start_utc=t_fit_fvs[0].prediction_timestamp_utc,
                training_end_utc=t_fit_cutoff,
            )
            reg_art_id = hmm_art.metadata.artifact_id
            tr_reg_ser = infer_hmm_series(
                hmm_art, t_fit_fvs, enforce_causal_training_boundary=False
            )
            t_fit_samples = [
                s.model_copy(update={"regime_result": tr_reg_ser.results[i]})
                for i, s in enumerate(t_fit_samples)
            ]
            cf_start_ts = cf_fvs[0].prediction_timestamp_utc
            post_tr_fvs = [
                s.feature_vector
                for s in eligible_samples
                if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cf_start_ts
            ]
            hmm_cf_regs = list(
                infer_hmm_series(
                    hmm_art,
                    cf_fvs,
                    burn_in_vectors=post_tr_fvs,
                    enforce_causal_training_boundary=True,
                ).results
            )
            if cs_fvs:
                cs_start_ts = cs_fvs[0].prediction_timestamp_utc
                post_cs_fvs = [
                    s.feature_vector
                    for s in eligible_samples
                    if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cs_start_ts
                ]
                hmm_cs_regs = list(
                    infer_hmm_series(
                        hmm_art,
                        cs_fvs,
                        burn_in_vectors=post_cs_fvs,
                        enforce_causal_training_boundary=True,
                    ).results
                )
            te_start_ts = te_fvs[0].prediction_timestamp_utc
            post_cf_fvs = [
                s.feature_vector
                for s in eligible_samples
                if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < te_start_ts
            ]
            hmm_te_regs = list(
                infer_hmm_series(
                    hmm_art,
                    te_fvs,
                    burn_in_vectors=post_cf_fvs,
                    enforce_causal_training_boundary=True,
                ).results
            )
        elif uses_reg_cond or all(s.regime_result is not None for s in test_samples):

            def _check_precomputed_regimes(
                sub_samples: Sequence[AlignedTrainingSample],
                cutoff: datetime,
            ) -> list[RegimeInferenceResult]:
                regs: list[RegimeInferenceResult] = []
                for s in sub_samples:
                    rr = s.regime_result
                    assert rr is not None
                    if not rr.is_forward_filtered:
                        raise MLValidationCausalityError(
                            "Precomputed regime input must be forward-filtered."
                        )
                    if (
                        rr.provenance.training_end_utc is not None
                        and rr.provenance.training_end_utc > cutoff
                    ):
                        raise MLValidationCausalityError(
                            "Precomputed regime training_end_utc "
                            f"({rr.provenance.training_end_utc.isoformat()}) "
                            f"exceeds fold training cutoff ({cutoff.isoformat()}); "
                            "in-sample parameter leakage blocked."
                        )
                    regs.append(rr)
                return regs

            if all(s.regime_result is not None for s in test_samples):
                hmm_te_regs = _check_precomputed_regimes(test_samples, t_fit_cutoff)
            if all(s.regime_result is not None for s in cal_fit_samples):
                hmm_cf_regs = _check_precomputed_regimes(cal_fit_samples, t_fit_cutoff)
            if cs_fvs and all(s.regime_result is not None for s in cal_sel_samples):
                hmm_cs_regs = _check_precomputed_regimes(cal_sel_samples, t_fit_cutoff)

        cf_first_ts = cf_fvs[0].prediction_timestamp_utc
        ewma_burn_cf = [
            s.feature_vector
            for s in eligible_samples
            if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cf_first_ts
        ]
        te_first_ts = te_fvs[0].prediction_timestamp_utc
        ewma_burn_te = [
            s.feature_vector
            for s in eligible_samples
            if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < te_first_ts
        ]

        fold_artifacts: dict[str, FittedForecastArtifact] = {}
        fold_raw_series: dict[str, list[ForecastOutput]] = {}
        fold_cal_probs_opt: dict[str, list[float | None]] = {}
        fold_intervals_opt: dict[str, list[PredictionIntervalOutput | None]] = {}
        fold_specs_by_mid: dict[str, IntegratedFoldSpecification] = {}

        t_fit_max_lbl = max(
            s.target_observation.label_available_at_utc or t_fit_cutoff for s in t_fit_samples
        )
        cf_max_lbl = max(
            s.target_observation.label_available_at_utc or s.target_observation.issue_timestamp_utc
            for s in cal_fit_samples
        )
        cal_all_max_lbl = (
            max(
                s.target_observation.label_available_at_utc
                or s.target_observation.issue_timestamp_utc
                for s in cal_sel_samples
            )
            if cal_sel_samples
            else cf_max_lbl
        )

        for cfg in model_configs:
            mid = cfg.model_id
            chosen_cfg = cfg
            tuning_deferred = False
            selected_cand_id: str | None = None
            val_start_ts = None
            val_end_ts = None
            val_cnt = 0

            if mid in grids:
                sel_res = select_hyperparameters_within_training_fold(
                    t_fit_samples,
                    fold_index=fold.boundary.fold_index,
                    train_start_utc=fold.boundary.train_start_utc,
                    train_cutoff_utc=t_fit_cutoff,
                    grid=grids[mid],
                    embargo=walk_forward_config.embargo,
                    pre_eval_purge_gap_seconds=walk_forward_config.pre_eval_purge_gap_seconds,
                    in_fold_hmm_config=in_fold_hmm_config,
                    regime_feature_ids=regime_feature_ids,
                )
                chosen_cfg = sel_res.selected_config
                tuning_deferred = sel_res.tuning_deferred
                selected_cand_id = sel_res.selected_candidate_id
                if sel_res.inner_fold_count > 0:
                    val_start_ts = t_fit_samples[0].target_observation.issue_timestamp_utc
                    val_end_ts = t_fit_cutoff
                    val_cnt = len(t_fit_samples)
            elif chosen_cfg.min_training_samples > len(t_fit_samples):
                chosen_cfg = chosen_cfg.model_copy(
                    update={"min_training_samples": len(t_fit_samples)}
                )

            base_art = fit_forecast_model(
                t_fit_samples, config=chosen_cfg, training_cutoff_utc=t_fit_cutoff
            )
            fold_artifacts[mid] = base_art
            tr_mean = base_art.metadata.training_diagnostics.get("train_target_mean")
            if tr_mean is not None:
                pooled_tr_means[mid].append(tr_mean)

            if base_art.preprocessing is not None:
                prep_records.append(
                    PreprocessingFitRecord(
                        transform_id=f"{mid}_pre_{fold.boundary.fold_index}",
                        transform_kind="forecast_preprocessing",
                        fold_id=fold.boundary.fold_id,
                        fitted_on_partition=FoldPartitionRole.TRAIN,
                        fitted_start_utc=fold.boundary.train_start_utc,
                        fitted_end_utc=t_fit_cutoff,
                        data_max_available_at_utc=base_art.metadata.training_max_label_available_at_utc,
                        feature_names=base_art.metadata.feature_ids,
                    )
                )

            cf_ser = predict_forecast_series(
                base_art,
                cf_fvs,
                regime_results=(
                    hmm_cf_regs
                    if chosen_cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
                    else None
                ),
                ewma_burn_in_vectors=ewma_burn_cf,
                enforce_causal_training_boundary=True,
            )
            cf_valid_idx = [
                i
                for i, o in enumerate(cf_ser.outputs)
                if o.status == ForecastStatus.VALID and o.point_prediction is not None
            ]
            if not cf_valid_idx:
                raise MLValidationDataQualityError(
                    f"Model '{mid}' produced zero VALID calibration-fit outputs in fold "
                    f"'{fold.boundary.fold_id}'."
                )
            cf_samples_v = [cal_fit_samples[i] for i in cf_valid_idx]
            cf_regs_v = [hmm_cf_regs[i] for i in cf_valid_idx] if hmm_cf_regs is not None else None
            cf_preds = [
                float(cf_ser.outputs[i].point_prediction)  # type: ignore[arg-type]
                for i in cf_valid_idx
            ]
            cf_ys = [
                float(val)
                for i in cf_valid_idx
                if (val := cal_fit_samples[i].target_observation.value) is not None
            ]
            cf_meta = build_calibration_partition_metadata(
                partition_id=f"{settings.evaluation_id}_f{fold.boundary.fold_index}_{mid}_cf",
                role=CalibrationPartitionRole.CALIBRATION_FIT,
                samples=cf_samples_v,
                model_metadata=base_art.metadata,
                dataset_target_spec=dataset.target_spec,
                purged_sample_count=len(fold.purged_train_sample_ids),
                embargoed_sample_count=len(fold.embargoed_sample_ids),
            )

            cls_cal: FittedClassificationCalibrator | None = None
            reg_cls_cal: RegimeCalibratedClassifierArtifact | None = None
            int_cal: FittedIntervalCalibrator | None = None
            reg_int_cal: RegimeIntervalCalibratorArtifact | None = None

            used_cal_select = False
            if is_binary:
                if cs_fvs and len(cal_sel_samples) >= 12:
                    cs_first_ts = cs_fvs[0].prediction_timestamp_utc
                    ewma_burn_cs = [
                        s.feature_vector
                        for s in eligible_samples
                        if t_fit_cutoff < s.feature_vector.prediction_timestamp_utc < cs_first_ts
                    ]
                    cs_ser = predict_forecast_series(
                        base_art,
                        cs_fvs,
                        regime_results=(
                            hmm_cs_regs
                            if chosen_cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
                            else None
                        ),
                        ewma_burn_in_vectors=ewma_burn_cs,
                        enforce_causal_training_boundary=True,
                    )
                    cs_valid_idx = [
                        i
                        for i, o in enumerate(cs_ser.outputs)
                        if o.status == ForecastStatus.VALID and o.point_prediction is not None
                    ]
                    if not cs_valid_idx:
                        raise MLValidationDataQualityError(
                            f"Model '{mid}' produced zero VALID calibration-select outputs in fold "
                            f"'{fold.boundary.fold_id}'."
                        )
                    cs_samples_v = [cal_sel_samples[i] for i in cs_valid_idx]
                    cs_preds = [
                        float(cs_ser.outputs[i].point_prediction)  # type: ignore[arg-type]
                        for i in cs_valid_idx
                    ]
                    cs_ys = [
                        float(val)
                        for i in cs_valid_idx
                        if (val := cal_sel_samples[i].target_observation.value) is not None
                    ]
                    cs_meta = build_calibration_partition_metadata(
                        partition_id=f"{settings.evaluation_id}_f{fold.boundary.fold_index}_{mid}_cs",
                        role=CalibrationPartitionRole.CALIBRATION_SELECT,
                        samples=cs_samples_v,
                        model_metadata=base_art.metadata,
                        dataset_target_spec=dataset.target_spec,
                    )
                    sel_cal = select_classification_calibrator(
                        fit_raw_probabilities=cf_preds,
                        fit_true_labels=cf_ys,
                        fit_partition_metadata=cf_meta,
                        select_raw_probabilities=cs_preds,
                        select_true_labels=cs_ys,
                        select_partition_metadata=cs_meta,
                        model_metadata=base_art.metadata,
                        candidate_methods=settings.candidate_classifier_methods,
                        random_seed=chosen_cfg.random_seed,
                    )
                    cls_cal = sel_cal.selected_calibrator
                    used_cal_select = True
                else:
                    meth_fb = (
                        ClassificationCalibrationMethod.SIGMOID_PLATT
                        if ClassificationCalibrationMethod.SIGMOID_PLATT
                        in settings.candidate_classifier_methods
                        else ClassificationCalibrationMethod.IDENTITY
                    )
                    cls_cal = fit_classification_calibrator(
                        raw_probabilities=cf_preds,
                        true_labels=cf_ys,
                        model_metadata=base_art.metadata,
                        partition_metadata=cf_meta,
                        method=meth_fb,
                        random_seed=chosen_cfg.random_seed,
                    )
                    if (
                        cls_cal.method == ClassificationCalibrationMethod.SIGMOID_PLATT
                        and cls_cal.sigmoid_params is not None
                        and cls_cal.sigmoid_params.non_positive_slope_warning
                        and ClassificationCalibrationMethod.IDENTITY
                        in settings.candidate_classifier_methods
                    ):
                        cls_cal = fit_classification_calibrator(
                            raw_probabilities=cf_preds,
                            true_labels=cf_ys,
                            model_metadata=base_art.metadata,
                            partition_metadata=cf_meta,
                            method=ClassificationCalibrationMethod.IDENTITY,
                            random_seed=chosen_cfg.random_seed,
                        )
                if use_regime_conditional_calibration and cf_regs_v is not None:
                    reg_cls_cal = fit_regime_conditioned_classification_calibrator(
                        samples=cf_samples_v,
                        raw_probabilities=cf_preds,
                        regime_results=cf_regs_v,
                        model_metadata=base_art.metadata,
                        partition_metadata=cf_meta,
                        method=cls_cal.method,
                        min_regime_samples=min_regime_calibration_samples,
                        random_seed=chosen_cfg.random_seed,
                    )
            else:
                if settings.local_scale_feature_id is not None:
                    cf_scales_list: list[float] = []
                    for s in cf_samples_v:
                        fval = s.feature_vector.get(settings.local_scale_feature_id).value
                        if fval is None:
                            raise MLValidationDataQualityError(
                                "Missing numeric local_scale feature "
                                f"'{settings.local_scale_feature_id}'."
                            )
                        cf_scales_list.append(float(fval))
                    cf_scales: list[float] | None = cf_scales_list
                else:
                    cf_scales = None
                int_cal = fit_interval_calibrator(
                    raw_predictions=cf_preds,
                    true_targets=cf_ys,
                    model_metadata=base_art.metadata,
                    partition_metadata=cf_meta,
                    method=settings.interval_method,
                    nominal_coverage=settings.nominal_coverage,
                    local_scales=cf_scales,
                    random_seed=chosen_cfg.random_seed,
                )
                if use_regime_conditional_calibration and cf_regs_v is not None:
                    reg_int_cal = fit_regime_conditioned_interval_calibrator(
                        samples=cf_samples_v,
                        raw_predictions=cf_preds,
                        regime_results=cf_regs_v,
                        model_metadata=base_art.metadata,
                        partition_metadata=cf_meta,
                        method=settings.interval_method,
                        nominal_coverage=settings.nominal_coverage,
                        local_scales=cf_scales,
                        min_regime_samples=min_regime_calibration_samples,
                        random_seed=chosen_cfg.random_seed,
                    )

            if settings.local_scale_feature_id is not None:
                te_scales_list: list[float] = []
                for s in test_samples:
                    fval = s.feature_vector.get(settings.local_scale_feature_id).value
                    if fval is None:
                        raise MLValidationDataQualityError(
                            "Missing numeric local_scale feature "
                            f"'{settings.local_scale_feature_id}'."
                        )
                    te_scales_list.append(float(fval))
                te_scales: list[float] | None = te_scales_list
            else:
                te_scales = None
            cal_te_ser = predict_calibrated_forecast_series(
                base_art,
                te_fvs,
                classifier_calibrator=cls_cal,
                regime_classifier_calibrator=reg_cls_cal,
                interval_calibrator=int_cal,
                regime_interval_calibrator=reg_int_cal,
                regime_results=hmm_te_regs,
                local_scales=te_scales,
                ewma_burn_in_vectors=ewma_burn_te,
                enforce_causal_training_boundary=True,
            )

            raw_list = [o.raw_forecast for o in cal_te_ser.outputs]
            fold_raw_series[mid] = raw_list
            if is_binary:
                c_opt: list[float | None] = [
                    float(o.calibrated_probability)
                    if o.calibrated_probability is not None
                    else (
                        float(o.raw_forecast.point_prediction)
                        if o.raw_forecast.point_prediction is not None
                        else None
                    )
                    for o in cal_te_ser.outputs
                ]
                fold_cal_probs_opt[mid] = c_opt
            else:
                iv_opt: list[PredictionIntervalOutput | None] = [
                    o.prediction_interval for o in cal_te_ser.outputs
                ]
                fold_intervals_opt[mid] = iv_opt

            fold_specs_by_mid[mid] = IntegratedFoldSpecification(
                fold_id=fold.boundary.fold_id,
                fold_index=fold.boundary.fold_index,
                mode=fold.boundary.mode,
                train_start_utc=fold.boundary.train_start_utc,
                train_end_utc=t_fit_cutoff,
                train_observation_count=len(t_fit_samples),
                validation_start_utc=val_start_ts,
                validation_end_utc=val_end_ts,
                validation_observation_count=val_cnt,
                calibration_fit_start_utc=cal_fit_samples[0].target_observation.issue_timestamp_utc,
                calibration_fit_end_utc=cal_fit_samples[-1].target_observation.issue_timestamp_utc,
                calibration_fit_observation_count=len(cal_fit_samples),
                calibration_select_start_utc=(
                    cal_sel_samples[0].target_observation.issue_timestamp_utc
                    if used_cal_select and cal_sel_samples
                    else None
                ),
                calibration_select_end_utc=(
                    cal_sel_samples[-1].target_observation.issue_timestamp_utc
                    if used_cal_select and cal_sel_samples
                    else None
                ),
                calibration_select_observation_count=len(cal_sel_samples) if used_cal_select else 0,
                evaluation_start_utc=te_fvs[0].prediction_timestamp_utc,
                evaluation_end_utc=te_fvs[-1].prediction_timestamp_utc,
                evaluation_observation_count=len(test_samples),
                train_label_availability_cutoff_utc=t_fit_max_lbl,
                calibration_label_availability_cutoff_utc=cal_all_max_lbl,
                purged_train_count=len(fold.purged_train_sample_ids),
                embargoed_count=len(fold.embargoed_sample_ids),
                holdout_start_utc=walk_forward_config.holdout_start_utc,
                holdout_touched=False,
                target_spec=dataset.target_spec,
                horizon_bars=dataset.target_spec.horizon_bars,
                feature_ids=chosen_cfg.feature_ids,
                feature_versions={fid: feature_vers[fid] for fid in chosen_cfg.feature_ids},
                model_id=chosen_cfg.model_id,
                model_family=chosen_cfg.model_family,
                model_version=chosen_cfg.model_version,
                base_artifact_id=base_art.metadata.artifact_id,
                hyperparameter_tuning_deferred=tuning_deferred,
                selected_candidate_id=selected_cand_id,
                classifier_calibrator_id=(
                    reg_cls_cal.artifact_id
                    if reg_cls_cal is not None
                    else (cls_cal.artifact_id if cls_cal is not None else None)
                ),
                classifier_calibration_method=cls_cal.method if cls_cal is not None else None,
                interval_calibrator_id=(
                    reg_int_cal.artifact_id
                    if reg_int_cal is not None
                    else (int_cal.artifact_id if int_cal is not None else None)
                ),
                interval_calibration_method=int_cal.method if int_cal is not None else None,
                regime_model_artifact_id=reg_art_id,
                source_data_origins=elig_summary.source_data_origins,
                is_synthetic_data=elig_summary.is_synthetic_source,
                random_seed=chosen_cfg.random_seed,
            )

        # Evaluate identical timestamps & masks across all models in this fold
        verify_benchmark_sample_equivalence(fold_raw_series)
        valid_te_idx = [
            i
            for i, o in enumerate(fold_raw_series[settings.benchmark_model_id])
            if o.status == ForecastStatus.VALID
            and o.point_prediction is not None
            and te_tgts[i].value is not None
        ]
        if not valid_te_idx:
            raise MLValidationDataQualityError(
                f"Zero VALID non-abstained evaluation forecasts in fold '{fold.boundary.fold_id}'."
            )

        te_tgts_v = [te_tgts[i] for i in valid_te_idx]
        te_ys = [float(t.value) for t in te_tgts_v if t.value is not None]
        hmm_te_regs_v = [hmm_te_regs[i] for i in valid_te_idx] if hmm_te_regs is not None else None
        pooled_targets.extend(te_tgts_v)
        if hmm_te_regs_v is not None:
            pooled_regimes.extend(hmm_te_regs_v)

        bench_preds_fold = [
            float(fold_raw_series[settings.benchmark_model_id][i].point_prediction)  # type: ignore[arg-type]
            for i in valid_te_idx
        ]

        for cfg in model_configs:
            mid = cfg.model_id
            m_raw_v = [fold_raw_series[mid][i] for i in valid_te_idx]
            pooled_raw_outputs[mid].extend(m_raw_v)
            m_preds = [
                float(o.point_prediction)  # type: ignore[arg-type]
                for o in m_raw_v
            ]
            reg_m: ExtendedRegressionMetrics | None = None
            cls_m: ExtendedClassificationMetrics | None = None
            r_splits: tuple[RegimeSplitMetrics, ...] = ()
            r_trans: RegimeTransitionMetrics | None = None

            if is_binary:
                c_p = [
                    float(fold_cal_probs_opt[mid][i])  # type: ignore[arg-type]
                    for i in valid_te_idx
                    if fold_cal_probs_opt[mid][i] is not None
                ]
                pooled_cal_probs[mid].extend(c_p)
                cls_m = compute_extended_classification_metrics(
                    m_preds, te_ys, calibrated_probabilities=c_p
                )
                if hmm_te_regs_v is not None:
                    r_splits, r_trans = compute_regime_and_transition_metrics(
                        raw_predictions=m_preds,
                        target_observations=te_tgts_v,
                        regime_results=hmm_te_regs_v,
                        calibrated_probabilities=c_p,
                        min_subgroup_samples=settings.min_regime_subgroup_samples,
                    )
            else:
                iv_f_all = [fold_intervals_opt[mid][i] for i in valid_te_idx]
                iv_f: list[PredictionIntervalOutput] | None = None
                if all(iv is not None for iv in iv_f_all):
                    iv_f = [iv for iv in iv_f_all if iv is not None]
                    pooled_intervals[mid].extend(iv_f)
                tr_m = fold_artifacts[mid].metadata.training_diagnostics.get("train_target_mean")
                b_fold = bench_preds_fold if mid != settings.benchmark_model_id else None
                reg_m = compute_extended_regression_metrics(
                    m_preds,
                    te_tgts_v,
                    benchmark_predictions=b_fold,
                    train_target_mean=tr_m,
                    intervals=iv_f,
                    regime_results=hmm_te_regs_v,
                    min_marginal_samples=min(
                        settings.min_marginal_coverage_samples, len(te_tgts_v)
                    ),
                    min_subgroup_samples=settings.min_regime_subgroup_samples,
                )
                if hmm_te_regs_v is not None:
                    r_splits, r_trans = compute_regime_and_transition_metrics(
                        raw_predictions=m_preds,
                        target_observations=te_tgts_v,
                        regime_results=hmm_te_regs_v,
                        intervals=iv_f,
                        min_subgroup_samples=settings.min_regime_subgroup_samples,
                    )

            fold_records[mid].append(
                IntegratedFoldMetricsRecord(
                    fold_spec=fold_specs_by_mid[mid],
                    regression_metrics=reg_m,
                    classification_metrics=cls_m,
                    regime_splits=r_splits,
                    regime_transition_metrics=r_trans,
                    fold_leakage_clean=True,
                )
            )

    if not pooled_targets or not any(fold_records.values()):
        raise MLValidationConfigError(
            "Insufficient chronological fold depth to run walk-forward calibration+eval."
        )

    # Phase 10.8 formal leakage detection over schedule + fitted preprocessing boundaries
    leak_report = detect_validation_leakage(
        audit_id=f"{settings.evaluation_id}_leakage_audit",
        schedule=schedule,
        observations=temporal_obs,
        preprocessing_fits=prep_records,
        raise_on_critical=False,
    )
    if leak_report.critical_or_high_count > 0:
        raise MLValidationCausalityError(
            f"Leakage audit detected {leak_report.critical_or_high_count} critical/high findings "
            f"(total={leak_report.total_findings})."
        )

    # Verify pooled benchmark equivalence
    verify_benchmark_sample_equivalence(pooled_raw_outputs)
    primary_name, higher_is_better, dm_loss_fn = _default_primary_metric_meta(
        dataset.target_spec.unit
    )

    pooled_ys = [float(t.value) for t in pooled_targets if t.value is not None]
    bench_mid = settings.benchmark_model_id
    bench_pooled_raw = [
        float(o.point_prediction)  # type: ignore[arg-type]
        for o in pooled_raw_outputs[bench_mid]
    ]
    bench_pooled_eval = pooled_cal_probs[bench_mid] if is_binary else bench_pooled_raw
    bench_fold_vals: list[float | None] = []
    for fr in fold_records[bench_mid]:
        if is_binary:
            assert fr.classification_metrics is not None
            bench_fold_vals.append(_extract_primary_cls(fr.classification_metrics, primary_name))
        else:
            assert fr.regression_metrics is not None
            bench_fold_vals.append(_extract_primary_reg(fr.regression_metrics, primary_name))

    aggs: dict[str, CrossFoldAggregationSummary] = {}
    pooled_scores: dict[str, float | None] = {}
    coverage_errs: dict[str, float | None] = {}
    cal_eces: dict[str, float | None] = {}
    dm_raw_list: list[DieboldMarianoComparisonResult] = []
    bench_losses = compute_pointwise_loss_vector(
        predictions=bench_pooled_eval,
        targets=pooled_ys,
        loss_function=dm_loss_fn,
        target_unit=dataset.target_spec.unit,
    )

    for cfg in model_configs:
        mid = cfg.model_id
        recs = fold_records[mid]
        fold_vals: list[float | None] = []
        fold_cnts = [
            (
                r.regression_metrics.sample_count
                if r.regression_metrics is not None
                else (
                    r.classification_metrics.sample_count
                    if r.classification_metrics is not None
                    else 0
                )
            )
            for r in recs
        ]

        if is_binary:
            for r in recs:
                assert r.classification_metrics is not None
                fold_vals.append(_extract_primary_cls(r.classification_metrics, primary_name))
            p_raw = [
                float(o.point_prediction)  # type: ignore[arg-type]
                for o in pooled_raw_outputs[mid]
            ]
            p_cal = pooled_cal_probs[mid]
            p_met_cls = compute_extended_classification_metrics(
                p_raw, pooled_ys, calibrated_probabilities=p_cal
            )
            pooled_v: float | None = _extract_primary_cls(p_met_cls, primary_name)
            cal_eces[mid] = (
                p_met_cls.calibrated_calibration.expected_calibration_error
                if p_met_cls.calibrated_calibration is not None
                else p_met_cls.raw_calibration.expected_calibration_error
            )
            cand_eval_vec = p_cal
        else:
            for r in recs:
                assert r.regression_metrics is not None
                fold_vals.append(_extract_primary_reg(r.regression_metrics, primary_name))
            p_raw = [
                float(o.point_prediction)  # type: ignore[arg-type]
                for o in pooled_raw_outputs[mid]
            ]
            iv_all = (
                pooled_intervals[mid] if len(pooled_intervals[mid]) == len(pooled_targets) else None
            )
            mean_tr = (
                float(sum(pooled_tr_means[mid]) / len(pooled_tr_means[mid]))
                if pooled_tr_means[mid]
                else None
            )
            p_regs = pooled_regimes if len(pooled_regimes) == len(pooled_targets) else None
            p_met_reg = compute_extended_regression_metrics(
                p_raw,
                pooled_targets,
                benchmark_predictions=bench_pooled_raw if mid != bench_mid else None,
                train_target_mean=mean_tr,
                intervals=iv_all,
                regime_results=p_regs,
                min_marginal_samples=min(
                    settings.min_marginal_coverage_samples, len(pooled_targets)
                ),
                min_subgroup_samples=settings.min_regime_subgroup_samples,
            )
            pooled_v = _extract_primary_reg(p_met_reg, primary_name)
            coverage_errs[mid] = (
                p_met_reg.uncertainty_summary.coverage_error
                if p_met_reg.uncertainty_summary is not None
                else None
            )
            cand_eval_vec = p_raw

        pooled_scores[mid] = pooled_v
        aggs[mid] = aggregate_cross_fold_metrics(
            model_id=mid,
            metric_name=primary_name,
            higher_is_better=higher_is_better,
            fold_values=fold_vals,
            fold_sample_counts=fold_cnts,
            pooled_value=pooled_v,
            benchmark_fold_values=bench_fold_vals if mid != bench_mid else None,
        )

        if mid != bench_mid:
            cand_losses = compute_pointwise_loss_vector(
                predictions=cand_eval_vec,
                targets=pooled_ys,
                loss_function=dm_loss_fn,
                target_unit=dataset.target_spec.unit,
            )
            dm_raw_list.append(
                compute_diebold_mariano_test(
                    hypothesis_id=f"dm_{mid}_vs_{bench_mid}",
                    model_id=mid,
                    benchmark_model_id=bench_mid,
                    target_id=dataset.target_spec.target_id,
                    horizon_bars=dataset.target_spec.horizon_bars,
                    loss_function=dm_loss_fn,
                    candidate_losses=cand_losses.tolist(),
                    benchmark_losses=bench_losses.tolist(),
                    bootstrap_resamples=settings.bootstrap_resamples,
                    bootstrap_block_length=settings.bootstrap_block_length,
                    seed=settings.random_seed,
                    is_synthetic_data=elig_summary.is_synthetic_source,
                )
            )

    dm_adj, fdr_rep = apply_multiple_comparison_control(
        dm_raw_list,
        fdr_alpha=settings.fdr_alpha,
        dependence_mode=settings.fdr_dependence_mode,
    )

    bench_comps: list[BenchmarkRelativeDifference] = []
    b_val = pooled_scores[bench_mid]
    for cfg in model_configs:
        mid = cfg.model_id
        if mid == bench_mid:
            continue
        m_val = pooled_scores[mid]
        abs_d = (m_val - b_val) if (m_val is not None and b_val is not None) else None
        imp_mag = (
            ((m_val - b_val) if higher_is_better else (b_val - m_val))
            if (m_val is not None and b_val is not None)
            else None
        )
        rel_pct = (
            (100.0 * imp_mag / abs(b_val))
            if (imp_mag is not None and b_val is not None and abs(b_val) > 1e-12)
            else None
        )
        bench_comps.append(
            BenchmarkRelativeDifference(
                model_id=mid,
                benchmark_model_id=bench_mid,
                metric_name=primary_name,
                higher_is_better=higher_is_better,
                identical_timestamps_verified=True,
                identical_sample_count=len(pooled_targets),
                model_pooled_value=m_val,
                benchmark_pooled_value=b_val,
                absolute_difference=abs_d,
                improvement_magnitude=imp_mag,
                relative_improvement_pct=rel_pct,
            )
        )

    # Verdict synthesis — never claim live market validity for synthetic data!
    if elig_summary.is_synthetic_source:
        emp_status = EmpiricalValidationStatus.SYNTHETIC_FIXTURE_ONLY
        verdict = ValidationVerdict.SYNTHETIC_FIXTURE_ONLY
        rationale = (
            "Walk-forward pipeline executed cleanly on SYNTHETIC_FIXTURE_ONLY data; validates "
            "causality, purging, calibration & statistical mechanics, NOT real NSE performance."
        )
    else:
        emp_status = EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
        challengers = list(bench_comps)
        dm_by_mid = {d.model_id: d for d in dm_adj}

        def _passes_stat_and_dom(bc: BenchmarkRelativeDifference) -> bool:
            dm_row = dm_by_mid.get(bc.model_id)
            sig_ok = (
                dm_row is not None
                and dm_row.is_valid_test
                and dm_row.mean_loss_differential > 0.0
                and dm_row.rejected_fdr is True
            )
            dom_ok = (aggs[bc.model_id].beats_benchmark_fraction or 0.0) >= (
                settings.min_fold_dominance_fraction
            )
            return (bc.improvement_magnitude or 0.0) > 1e-12 and sig_ok and dom_ok

        def _cov_ok(mid_c: str) -> bool:
            if not is_binary:
                err_v = coverage_errs.get(mid_c)
                if err_v is None or abs(err_v) > settings.coverage_tolerance:
                    return False
            else:
                ece_v = cal_eces.get(mid_c)
                if ece_v is not None and ece_v > settings.coverage_tolerance:
                    return False
            return True

        stat_sig_any = any(
            (bc.improvement_magnitude or 0.0) > 1e-12
            and (dm_by_mid.get(bc.model_id) is not None)
            and bool(dm_by_mid[bc.model_id].rejected_fdr)
            and dm_by_mid[bc.model_id].mean_loss_differential > 0.0
            for bc in challengers
        )
        passing_challengers = [
            bc for bc in challengers if _passes_stat_and_dom(bc) and _cov_ok(bc.model_id)
        ]

        if not challengers or all(
            aggs[bc.model_id].effective_total_samples < 30 for bc in challengers
        ):
            verdict = ValidationVerdict.INCONCLUSIVE_INSUFFICIENT_DATA
            rationale = (
                "Insufficient historical OOS observations for statistically meaningful verdict."
            )
        elif not stat_sig_any:
            verdict = ValidationVerdict.FAIL_BENCHMARK_NOT_BEATEN
            rationale = (
                "No candidate achieved FDR-significant improvement over benchmark in "
                "empirical OOS tests."
            )
        elif not any(_passes_stat_and_dom(bc) for bc in challengers):
            verdict = ValidationVerdict.FAIL_INSTABILITY_ACROSS_FOLDS
            rationale = (
                "Candidate improvement failed fold-stability dominance threshold across "
                "walk-forward folds."
            )
        elif not passing_challengers:
            verdict = ValidationVerdict.FAIL_CALIBRATION_OR_COVERAGE
            rationale = (
                "Empirical interval coverage unavailable/out-of-tolerance or "
                "probability ECE exceeded tolerance."
            )
        else:
            verdict = ValidationVerdict.PASS
            rationale = (
                "Candidate achieved FDR-significant OOS benchmark dominance, fold "
                "stability & acceptable coverage."
            )

    payload_chk = _compute_report_checksum(
        schema_version=ML_VALIDATION_SCHEMA_VERSION,
        evaluation_id=settings.evaluation_id,
        elig_checksum=elig_summary.eligibility_checksum_sha256,
        fold_records_by_model=fold_records,
        aggregations_by_model=aggs,
        benchmark_comparisons=bench_comps,
        diebold_mariano_results=dm_adj,
        multiple_comparison_report=fdr_rep,
        verdict=verdict,
        empirical_validation_status=emp_status,
        is_synthetic_data=elig_summary.is_synthetic_source,
        holdout_touched=False,
        leakage_clean=(leak_report.critical_or_high_count == 0),
    )
    return ComprehensiveWalkForwardReport(
        schema_version=ML_VALIDATION_SCHEMA_VERSION,
        evaluation_id=settings.evaluation_id,
        repository_commit_sha=repository_commit_sha,
        canonical_instrument_id=dataset.canonical_instrument_id,
        target_spec=dataset.target_spec,
        feature_ids=dataset.feature_ids,
        feature_versions=feature_vers,
        walk_forward_mode=walk_forward_config.mode,
        benchmark_model_id=bench_mid,
        settings=settings,
        eligibility_summary=elig_summary,
        fold_records_by_model={mid: tuple(recs) for mid, recs in fold_records.items()},
        aggregations_by_model=aggs,
        benchmark_comparisons=tuple(bench_comps),
        diebold_mariano_results=dm_adj,
        multiple_comparison_report=fdr_rep,
        leakage_clean=(leak_report.critical_or_high_count == 0),
        leakage_findings_count=leak_report.total_findings,
        verdict=verdict,
        verdict_rationale=rationale,
        empirical_validation_status=emp_status,
        is_synthetic_data=elig_summary.is_synthetic_source,
        holdout_touched=False,
        random_seed=settings.random_seed,
        report_checksum_sha256=payload_chk,
    )


def run_controlled_robustness_analysis(
    dataset: ForecastDataset,
    *,
    sweep_id: str,
    model_config: ForecastModelConfig,
    benchmark_config: ForecastModelConfig,
    dimension: RobustnessDimension,
    variant_configs: Sequence[
        tuple[str, WalkForwardConfig, ForecastModelConfig, WalkForwardEvaluationSettings]
    ],
    category: RobustnessAnalysisCategory = RobustnessAnalysisCategory.PREDECLARED,
    is_synthetic_data: bool | None = None,
    search_grids_by_model_id: Mapping[str, HyperparameterSearchGrid] | None = None,
    in_fold_hmm_config: HMMRegimeConfig | None = None,
    regime_feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    use_regime_conditional_calibration: bool = False,
) -> RobustnessSweepSummary:
    """Execute predeclared robustness variants without feeding back into model selection."""
    if not variant_configs:
        raise MLValidationConfigError("variant_configs cannot be empty.")

    checkpoints: list[RobustnessCheckPoint] = []
    metric_name = ""
    mid = model_config.model_id

    for label, wf_cfg, cand_cfg, eval_set in variant_configs:
        if cand_cfg.model_id != mid:
            raise MLValidationConfigError("All robustness checkpoints must track target model_id.")
        rep = run_comprehensive_walk_forward_validation(
            dataset,
            walk_forward_config=wf_cfg,
            model_configs=[benchmark_config, cand_cfg],
            settings=eval_set,
            search_grids_by_model_id=search_grids_by_model_id,
            in_fold_hmm_config=in_fold_hmm_config,
            regime_feature_ids=regime_feature_ids,
            use_regime_conditional_calibration=use_regime_conditional_calibration,
            is_synthetic_data=is_synthetic_data,
        )
        agg = rep.aggregations_by_model[mid]
        metric_name = agg.metric_name
        checkpoints.append(
            RobustnessCheckPoint(
                check_id=f"{sweep_id}_{label}",
                label=label,
                dimension=dimension,
                category=category,
                pooled_primary_metric=agg.pooled_metric_value,
                fold_count=agg.valid_fold_count,
                effective_samples=agg.effective_total_samples,
                verdict=rep.verdict,
                feeds_back_into_selection=False,
            )
        )

    vals = [c.pooled_primary_metric for c in checkpoints if c.pooled_primary_metric is not None]
    spread = (max(vals) - min(vals)) if len(vals) >= 2 else None
    scale_ref = max(abs(statistics.median(vals)), 1e-3) if vals else 1e-3
    is_stable = True if spread is None else (spread <= 0.25 * scale_ref)

    return RobustnessSweepSummary(
        sweep_id=sweep_id,
        model_id=mid,
        dimension=dimension,
        category=category,
        metric_name=metric_name or "primary_metric",
        checkpoints=tuple(checkpoints),
        metric_range_max_minus_min=spread,
        is_stable_across_checks=is_stable,
        robustness_note=(
            f"Evaluated {len(checkpoints)} {category.value} checkpoints over {dimension.value}; "
            "results are diagnostic only and NEVER feed back into hyperparameter/model selection."
        ),
    )


def _compute_report_checksum(
    *,
    schema_version: str,
    evaluation_id: str,
    elig_checksum: str,
    fold_records_by_model: Mapping[str, Sequence[IntegratedFoldMetricsRecord]],
    aggregations_by_model: Mapping[str, CrossFoldAggregationSummary],
    benchmark_comparisons: Sequence[BenchmarkRelativeDifference],
    diebold_mariano_results: Sequence[DieboldMarianoComparisonResult],
    multiple_comparison_report: Any,
    verdict: ValidationVerdict,
    empirical_validation_status: EmpiricalValidationStatus,
    is_synthetic_data: bool,
    holdout_touched: bool,
    leakage_clean: bool,
) -> str:
    return compute_ml_validation_sha256(
        {
            "schema": schema_version,
            "eval_id": evaluation_id,
            "elig": elig_checksum,
            "folds": {
                mid: [r.fold_spec.base_artifact_id for r in recs]
                for mid, recs in sorted(fold_records_by_model.items())
            },
            "aggs": {
                mid: agg.model_dump(mode="json")
                for mid, agg in sorted(aggregations_by_model.items())
            },
            "bench_comps": [b.model_dump(mode="json") for b in benchmark_comparisons],
            "dm": [d.model_dump(mode="json") for d in diebold_mariano_results],
            "fdr": (
                multiple_comparison_report.model_dump(mode="json")
                if multiple_comparison_report is not None
                else None
            ),
            "verdict": verdict.value,
            "emp_status": empirical_validation_status.value,
            "is_synth": is_synthetic_data,
            "holdout_touched": holdout_touched,
            "leakage_clean": leakage_clean,
        }
    )


def serialize_walk_forward_report_json(report: ComprehensiveWalkForwardReport) -> str:
    """Serialize frozen Phase 11.7 validation report cleanly to UTF-8 JSON (no pickle)."""
    return canonical_ml_validation_json_dumps(report.model_dump(mode="json"))


def load_walk_forward_report_json(raw_json: str) -> ComprehensiveWalkForwardReport:
    """Deserialize JSON report and verify schema integrity & SHA-256 provenance digest."""
    try:
        loaded = json.loads(raw_json)
        rep = ComprehensiveWalkForwardReport.model_validate(loaded)
    except (json.JSONDecodeError, PydanticValidationError) as exc:
        raise MLValidationPersistenceError(
            f"Invalid walk-forward validation report JSON: {exc}"
        ) from exc

    expected = _compute_report_checksum(
        schema_version=rep.schema_version,
        evaluation_id=rep.evaluation_id,
        elig_checksum=rep.eligibility_summary.eligibility_checksum_sha256,
        fold_records_by_model=rep.fold_records_by_model,
        aggregations_by_model=rep.aggregations_by_model,
        benchmark_comparisons=rep.benchmark_comparisons,
        diebold_mariano_results=rep.diebold_mariano_results,
        multiple_comparison_report=rep.multiple_comparison_report,
        verdict=rep.verdict,
        empirical_validation_status=rep.empirical_validation_status,
        is_synthetic_data=rep.is_synthetic_data,
        holdout_touched=rep.holdout_touched,
        leakage_clean=rep.leakage_clean,
    )
    if rep.report_checksum_sha256 != expected:
        raise MLValidationPersistenceError("Walk-forward report SHA-256 verification failed.")
    return rep
