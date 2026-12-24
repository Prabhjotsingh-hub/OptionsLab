"""End-to-end causal baseline training, inference & Phase 10.8 purged walk-forward comparison."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from backtesting.validation.folds import generate_walk_forward_folds
from backtesting.validation.models import (
    InformationInterval,
    TemporalObservation,
    WalkForwardConfig,
)
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector
from ml.forecasting.baselines import (
    fit_naive_baseline,
    predict_naive_series,
)
from ml.forecasting.enums import (
    ForecastEvaluationStatus,
    ForecastModelFamily,
    RegimeConditioningMode,
)
from ml.forecasting.evaluation import evaluate_forecast_outputs
from ml.forecasting.exceptions import (
    ForecastEvaluationError,
    ForecastValidationError,
)
from ml.forecasting.kernel_models import fit_kernel_ridge, predict_kernel_ridge_series
from ml.forecasting.linear import fit_linear_baseline, predict_linear_series
from ml.forecasting.models import (
    AlignedTrainingSample,
    BenchmarkComparisonResult,
    FittedForecastArtifact,
    FoldForecastEvaluation,
    ForecastDataset,
    ForecastMetricsSummary,
    ForecastModelConfig,
    ForecastOutput,
    ForecastSeries,
)
from ml.forecasting.provenance import compute_forecast_sha256
from ml.forecasting.tree_models import fit_tree_ensemble, predict_tree_ensemble_series
from ml.forecasting.volatility import (
    fit_volatility_baseline,
    initial_ewma_volatility_state,
    predict_volatility_series,
    predict_volatility_step,
)
from ml.regimes.features import DEFAULT_REGIME_FEATURE_IDS
from ml.regimes.hmm import fit_hmm_regime_model, infer_hmm_series
from ml.regimes.models import HMMRegimeConfig, RegimeInferenceResult, RegimeInferenceSeries
from ml.targets.enums import TargetObservationStatus
from ml.targets.models import TargetObservation, TargetSeries, TargetSpecification

__all__ = [
    "assemble_aligned_forecast_dataset",
    "fit_forecast_model",
    "predict_forecast_series",
    "run_purged_walk_forward_forecast_comparison",
]

_NAIVE_SET = frozenset(
    {
        ForecastModelFamily.NAIVE_ZERO,
        ForecastModelFamily.NAIVE_PERSISTENCE,
        ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
        ForecastModelFamily.NAIVE_HISTORICAL_MEDIAN,
        ForecastModelFamily.CLASSIFICATION_BASE_RATE,
    }
)
_VOL_SET = frozenset(
    {
        ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
        ForecastModelFamily.EWMA_VOLATILITY,
        ForecastModelFamily.AR1_VOLATILITY,
    }
)
_LINEAR_SET = frozenset(
    {
        ForecastModelFamily.RIDGE_REGRESSION,
        ForecastModelFamily.LOGISTIC_REGRESSION,
        ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
    }
)
_TREE_SET = frozenset(
    {
        ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
        ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
        ForecastModelFamily.EXTRA_TREES_REGRESSOR,
        ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
        ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
        ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
    }
)
_KERNEL_SET = frozenset({ForecastModelFamily.KERNEL_RIDGE_REGRESSION})


def fit_forecast_model(
    training_samples: Sequence[AlignedTrainingSample],
    *,
    config: ForecastModelConfig,
    training_cutoff_utc: datetime | None = None,
) -> FittedForecastArtifact:
    """Dispatch training to matching baseline, linear, tree, or kernel fitter."""
    fam = config.model_family
    if fam in _NAIVE_SET:
        return fit_naive_baseline(
            training_samples, config=config, training_cutoff_utc=training_cutoff_utc
        )
    if fam in _VOL_SET:
        return fit_volatility_baseline(
            training_samples, config=config, training_cutoff_utc=training_cutoff_utc
        )
    if fam in _LINEAR_SET:
        return fit_linear_baseline(
            training_samples, config=config, training_cutoff_utc=training_cutoff_utc
        )
    if fam in _TREE_SET:
        return fit_tree_ensemble(
            training_samples, config=config, training_cutoff_utc=training_cutoff_utc
        )
    if fam in _KERNEL_SET:
        return fit_kernel_ridge(
            training_samples, config=config, training_cutoff_utc=training_cutoff_utc
        )
    raise ForecastValidationError(f"Unsupported model_family: {fam.value}.")


def predict_forecast_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    regime_results: Sequence[RegimeInferenceResult | None] | None = None,
    ewma_burn_in_vectors: Sequence[FeatureVector] = (),
    enforce_causal_training_boundary: bool = True,
) -> ForecastSeries:
    """Run causal point-in-time batch inference using any Phase 11.4 artifact."""
    fam = artifact.metadata.model_family
    if fam in _NAIVE_SET:
        return predict_naive_series(
            artifact,
            feature_vectors,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    if fam in _VOL_SET:
        ewma_state = (
            initial_ewma_volatility_state(artifact)
            if fam == ForecastModelFamily.EWMA_VOLATILITY
            else None
        )
        if fam == ForecastModelFamily.EWMA_VOLATILITY and ewma_burn_in_vectors:
            first_ts = feature_vectors[0].prediction_timestamp_utc
            for bv in ewma_burn_in_vectors:
                if bv.prediction_timestamp_utc < first_ts:
                    _, ewma_state = predict_volatility_step(
                        artifact,
                        bv,
                        prior_ewma_state=ewma_state,
                        enforce_causal_training_boundary=False,
                    )
        return predict_volatility_series(
            artifact,
            feature_vectors,
            initial_ewma_state=ewma_state,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    if fam in _LINEAR_SET:
        return predict_linear_series(
            artifact,
            feature_vectors,
            regime_results=regime_results,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    if fam in _TREE_SET:
        return predict_tree_ensemble_series(
            artifact,
            feature_vectors,
            regime_results=regime_results,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    if fam in _KERNEL_SET:
        return predict_kernel_ridge_series(
            artifact,
            feature_vectors,
            regime_results=regime_results,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    raise ForecastValidationError(f"Unsupported model_family: {fam.value}.")


def assemble_aligned_forecast_dataset(
    *,
    dataset_id: str,
    feature_vectors: Sequence[FeatureVector],
    target_series: TargetSeries,
    target_spec: TargetSpecification,
    feature_ids: Sequence[str],
    regime_series: RegimeInferenceSeries | None = None,
) -> ForecastDataset:
    """Align Phase 11.2 FeatureVectors, Targets & optional forward-filtered Regimes."""
    fv_map = {fv.prediction_timestamp_utc: fv for fv in feature_vectors}
    reg_map = (
        {r.inference_timestamp_utc: r for r in regime_series.results}
        if regime_series is not None
        else {}
    )
    samples: list[AlignedTrainingSample] = []
    for idx, tgt in enumerate(target_series.observations):
        fv = fv_map.get(tgt.issue_timestamp_utc)
        if fv is None:
            continue
        samples.append(
            AlignedTrainingSample(
                sample_id=f"{dataset_id}_s_{idx:06d}",
                feature_vector=fv,
                target_observation=tgt,
                regime_result=reg_map.get(tgt.issue_timestamp_utc),
            )
        )
    if not samples:
        raise ForecastValidationError(
            "Zero aligned (FeatureVector, TargetObservation) pairs matched issue_timestamp_utc."
        )
    return ForecastDataset(
        dataset_id=dataset_id,
        canonical_instrument_id=target_series.canonical_instrument_id,
        target_spec=target_spec,
        feature_ids=tuple(feature_ids),
        samples=tuple(samples),
    )


def run_purged_walk_forward_forecast_comparison(
    dataset: ForecastDataset,
    *,
    evaluation_id: str,
    walk_forward_config: WalkForwardConfig,
    model_configs: Sequence[ForecastModelConfig],
    benchmark_model_id: str,
    in_fold_hmm_config: HMMRegimeConfig | None = None,
    regime_feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    is_synthetic_data: bool = True,
) -> BenchmarkComparisonResult:
    """Evaluate baseline & linear models strictly OOS using Phase 10.8 purged walk-forward folds."""
    if not model_configs:
        raise ForecastEvaluationError("model_configs cannot be empty.")
    cfg_ids = [c.model_id for c in model_configs]
    if len(set(cfg_ids)) != len(cfg_ids):
        raise ForecastEvaluationError("Duplicate model_id in model_configs.")
    if benchmark_model_id not in cfg_ids:
        raise ForecastEvaluationError(
            f"benchmark_model_id '{benchmark_model_id}' must be present in model_configs."
        )

    for cfg in model_configs:
        if (
            cfg.target_spec.target_id != dataset.target_spec.target_id
            or cfg.target_spec.version != dataset.target_spec.version
        ):
            raise ForecastValidationError(
                f"Model '{cfg.model_id}' target mismatches dataset target_spec."
            )

    eligible_samples: list[AlignedTrainingSample] = []
    sample_by_id: dict[str, AlignedTrainingSample] = {}
    temporal_obs: list[TemporalObservation] = []

    for s in dataset.samples:
        tgt = s.target_observation
        if tgt.status != TargetObservationStatus.VALID or tgt.label_available_at_utc is None:
            continue
        if not all(
            s.feature_vector.get(fid).status == FeatureObservationStatus.VALID
            for fid in dataset.feature_ids
        ):
            continue
        eligible_samples.append(s)
        sample_by_id[s.sample_id] = s
        temporal_obs.append(
            TemporalObservation(
                sample_id=s.sample_id,
                observation_timestamp_utc=tgt.observation_timestamp_utc,
                signal_timestamp_utc=tgt.issue_timestamp_utc,
                decision_timestamp_utc=tgt.issue_timestamp_utc,
                label_available_at_utc=tgt.label_available_at_utc,
                information_interval=InformationInterval(
                    start_utc=tgt.observation_timestamp_utc,
                    end_utc=tgt.label_available_at_utc,
                ),
            )
        )

    if not temporal_obs:
        raise ForecastEvaluationError("Zero eligible valid samples for walk-forward evaluation.")

    schedule = generate_walk_forward_folds(observations=temporal_obs, config=walk_forward_config)
    if not schedule.folds:
        raise ForecastEvaluationError("WalkForwardConfig generated zero usable folds.")

    uses_regime_cond = any(
        c.regime_conditioning_mode != RegimeConditioningMode.NONE for c in model_configs
    )

    fold_evals: dict[str, list[FoldForecastEvaluation]] = {mid: [] for mid in cfg_ids}
    pooled_outputs: dict[str, list[ForecastOutput]] = {mid: [] for mid in cfg_ids}
    pooled_targets: list[TargetObservation] = []
    pooled_regimes: list[RegimeInferenceResult] = []
    train_target_means: list[float] = []

    for fold in schedule.folds:
        # Double-enforce label_available_at_utc <= train_end_utc for all training items
        valid_train: list[AlignedTrainingSample] = []
        for sid in fold.train_sample_ids:
            samp = sample_by_id[sid]
            lbl_ts = samp.target_observation.label_available_at_utc
            if lbl_ts is not None and lbl_ts <= fold.boundary.train_end_utc:
                valid_train.append(samp)
        train_samples = tuple(valid_train)
        test_samples = tuple(sample_by_id[sid] for sid in fold.test_sample_ids)
        if not train_samples or not test_samples:
            continue

        # Effective causal cutoff must allow latest training feature availability <= train_end
        cutoff_ts = fold.boundary.train_end_utc
        train_fvs = [s.feature_vector for s in train_samples]
        test_fvs = [s.feature_vector for s in test_samples]
        test_tgts = [s.target_observation for s in test_samples]
        pooled_targets.extend(test_tgts)
        train_target_means.extend(
            float(s.target_observation.value)
            for s in train_samples
            if s.target_observation.value is not None
        )

        # Fit causal HMM regimes when explicitly configured or needed for regime conditioning
        fold_train_samples = train_samples
        fold_test_regs: Sequence[RegimeInferenceResult | None] | None = None
        if in_fold_hmm_config is not None:
            last_train_ts = train_fvs[-1].prediction_timestamp_utc
            first_test_ts = test_fvs[0].prediction_timestamp_utc
            burn_fvs = [
                s.feature_vector
                for s in eligible_samples
                if last_train_ts < s.feature_vector.prediction_timestamp_utc < first_test_ts
            ]
            hmm_art = fit_hmm_regime_model(
                train_fvs,
                feature_ids=regime_feature_ids,
                config=in_fold_hmm_config,
                training_start_utc=train_fvs[0].prediction_timestamp_utc,
                training_end_utc=last_train_ts,
            )
            tr_reg_ser = infer_hmm_series(
                hmm_art, train_fvs, enforce_causal_training_boundary=False
            )
            te_reg_ser = infer_hmm_series(
                hmm_art,
                test_fvs,
                burn_in_vectors=burn_fvs,
                enforce_causal_training_boundary=True,
            )
            fold_train_samples = tuple(
                s.model_copy(update={"regime_result": tr_reg_ser.results[i]})
                for i, s in enumerate(train_samples)
            )
            fold_test_regs = te_reg_ser.results
            pooled_regimes.extend(te_reg_ser.results)
        elif uses_regime_cond or any(s.regime_result is not None for s in test_samples):
            fold_test_regs = [s.regime_result for s in test_samples]
            eval_test_regs_init = (
                [r for r in fold_test_regs if r is not None]
                if all(r is not None for r in fold_test_regs)
                else None
            )
            if eval_test_regs_init is not None:
                pooled_regimes.extend(eval_test_regs_init)

        # Fit & score all models independently in this fold
        fold_series_by_id: dict[str, ForecastSeries] = {}
        fold_artifacts: dict[str, FittedForecastArtifact] = {}
        last_tr_ts = train_fvs[-1].prediction_timestamp_utc
        first_te_ts = test_fvs[0].prediction_timestamp_utc
        burn_ewma = [
            s.feature_vector
            for s in eligible_samples
            if last_tr_ts < s.feature_vector.prediction_timestamp_utc < first_te_ts
        ]

        for cfg in model_configs:
            tr_in = (
                fold_train_samples
                if cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
                else train_samples
            )
            fit_cutoff_ts = max(
                (
                    s.target_observation.label_available_at_utc
                    or s.feature_vector.prediction_timestamp_utc
                )
                for s in tr_in
            )
            art = fit_forecast_model(tr_in, config=cfg, training_cutoff_utc=fit_cutoff_ts)
            ser = predict_forecast_series(
                art,
                test_fvs,
                regime_results=(
                    fold_test_regs
                    if cfg.regime_conditioning_mode != RegimeConditioningMode.NONE
                    else None
                ),
                ewma_burn_in_vectors=burn_ewma,
                enforce_causal_training_boundary=True,
            )
            fold_artifacts[cfg.model_id] = art
            fold_series_by_id[cfg.model_id] = ser
            pooled_outputs[cfg.model_id].extend(ser.outputs)

        bench_ser = fold_series_by_id[benchmark_model_id]
        eval_test_regs: Sequence[RegimeInferenceResult] | None = (
            [r for r in fold_test_regs if r is not None]
            if fold_test_regs is not None and all(r is not None for r in fold_test_regs)
            else None
        )
        for cfg in model_configs:
            m_ser = fold_series_by_id[cfg.model_id]
            tr_mean = fold_artifacts[cfg.model_id].metadata.training_diagnostics.get(
                "train_target_mean"
            )
            metrics = evaluate_forecast_outputs(
                m_ser.outputs,
                test_tgts,
                benchmark_outputs=bench_ser.outputs if cfg.model_id != benchmark_model_id else None,
                train_target_mean=tr_mean,
                regime_results=eval_test_regs,
            )
            fold_evals[cfg.model_id].append(
                FoldForecastEvaluation(
                    fold_index=fold.boundary.fold_index,
                    model_id=cfg.model_id,
                    model_family=cfg.model_family,
                    train_start_utc=fold.boundary.train_start_utc,
                    train_cutoff_utc=cutoff_ts,
                    test_start_utc=fold.boundary.test_start_utc,
                    test_end_utc=fold.boundary.test_end_utc,
                    train_sample_count=len(train_samples),
                    purged_train_count=len(fold.purged_train_sample_ids),
                    embargoed_count=len(fold.embargoed_sample_ids),
                    test_sample_count=len(test_samples),
                    artifact_id=fold_artifacts[cfg.model_id].metadata.artifact_id,
                    metrics=metrics,
                    predictions_series=m_ser,
                )
            )

    if not pooled_targets:
        raise ForecastEvaluationError("Zero valid fold evaluations completed.")

    bench_pooled = pooled_outputs[benchmark_model_id]
    pooled_metrics: dict[str, ForecastMetricsSummary] = {}
    pooled_r2_rel: dict[str, float | None] = {}
    overall_tr_mean = (
        float(sum(train_target_means) / len(train_target_means)) if train_target_means else None
    )

    for cfg in model_configs:
        mid = cfg.model_id
        ms = evaluate_forecast_outputs(
            pooled_outputs[mid],
            pooled_targets,
            benchmark_outputs=bench_pooled if mid != benchmark_model_id else None,
            train_target_mean=overall_tr_mean,
            regime_results=(
                pooled_regimes
                if (pooled_regimes and len(pooled_regimes) == len(pooled_targets))
                else None
            ),
        )
        pooled_metrics[mid] = ms
        pooled_r2_rel[mid] = ms.oos_r2_vs_benchmark

    eval_chk = compute_forecast_sha256(
        {
            "eval_id": evaluation_id,
            "bench": benchmark_model_id,
            "models": {mid: [fe.artifact_id for fe in fold_evals[mid]] for mid in sorted(cfg_ids)},
        }
    )
    return BenchmarkComparisonResult(
        evaluation_id=evaluation_id,
        canonical_instrument_id=dataset.canonical_instrument_id,
        target_id=dataset.target_spec.target_id,
        target_version=dataset.target_spec.version,
        benchmark_model_id=benchmark_model_id,
        status=ForecastEvaluationStatus.COMPLETE,
        fold_evaluations_by_model={k: tuple(v) for k, v in fold_evals.items()},
        pooled_metrics_by_model=pooled_metrics,
        pooled_oos_r2_vs_benchmark_by_model=pooled_r2_rel,
        holdout_touched=False,
        is_synthetic_data=is_synthetic_data,
        evaluation_checksum_sha256=eval_chk,
    )
