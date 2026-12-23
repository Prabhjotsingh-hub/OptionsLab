"""Causal permutation and training-impurity feature importance diagnostics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector
from ml.forecasting.advanced_models import FeatureImportanceEntry, FeatureImportanceReport
from ml.forecasting.enums import FeatureImportanceMethod, HyperparameterMetric
from ml.forecasting.evaluation import evaluate_forecast_outputs
from ml.forecasting.exceptions import (
    ForecastCausalityError,
    ForecastEvaluationError,
    ForecastValidationError,
)
from ml.forecasting.model_selection import extract_selection_metric_value
from ml.forecasting.models import AlignedTrainingSample, FittedForecastArtifact
from ml.forecasting.pipeline import predict_forecast_series
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus, TargetUnit

__all__ = [
    "compute_permutation_feature_importance",
    "compute_training_impurity_importance",
]


def compute_training_impurity_importance(
    artifact: FittedForecastArtifact,
    *,
    fold_index: int | None = None,
) -> FeatureImportanceReport:
    """Extract normalized training-split impurity reduction from a fitted tree artifact."""
    if artifact.tree_payload is None:
        raise ForecastValidationError(
            "Training impurity importance requires a fitted tree ensemble artifact."
        )
    raw = artifact.tree_payload.training_impurity_importances
    fids = artifact.metadata.feature_ids
    scored = sorted(
        [(fid, float(raw.get(fid, 0.0))) for fid in fids],
        key=lambda kv: (-kv[1], kv[0]),
    )
    entries = tuple(
        FeatureImportanceEntry(
            feature_id=fid,
            importance_mean=val,
            importance_std=0.0,
            rank=idx + 1,
        )
        for idx, (fid, val) in enumerate(scored)
    )
    return FeatureImportanceReport(
        model_id=artifact.metadata.model_id,
        artifact_id=artifact.metadata.artifact_id,
        method=FeatureImportanceMethod.TRAINING_IMPURITY,
        fold_index=fold_index,
        evaluation_partition_role="TRAIN",
        sample_count=artifact.metadata.training_sample_count,
        n_repeats=1,
        metric_name="NORMALIZED_IMPURITY_REDUCTION",
        entries=entries,
        computed_at_cutoff_utc=artifact.metadata.training_cutoff_utc,
    )


def _replace_feature_value(
    fv: FeatureVector, *, feature_id: str, new_value: float
) -> FeatureVector:
    updated_obs = tuple(
        obs.model_copy(update={"value": new_value}) if obs.feature_id == feature_id else obs
        for obs in fv.observations
    )
    return fv.model_copy(update={"observations": updated_obs})


def compute_permutation_feature_importance(
    artifact: FittedForecastArtifact,
    eval_samples: Sequence[AlignedTrainingSample],
    *,
    evaluation_partition_role: str = "VALIDATION",
    metric: HyperparameterMetric | None = None,
    n_repeats: int = 8,
    random_seed: int = 42,
    fold_index: int | None = None,
    regime_results: Sequence[RegimeInferenceResult] | None = None,
) -> FeatureImportanceReport:
    """Compute causal fold-local out-of-sample permutation importance over a validation/eval split.

    Never accepts training samples (`<= training_cutoff_utc`) or `LOCKED_HOLDOUT` to prevent
    in-sample overfit attribution or holdout inspection leakage.
    """
    role_clean = evaluation_partition_role.strip().upper()
    if role_clean == "LOCKED_HOLDOUT":
        raise ForecastCausalityError(
            "Permutation feature importance must NOT inspect LOCKED_HOLDOUT."
        )
    if role_clean == "TRAIN":
        raise ForecastCausalityError(
            "Permutation importance requires held-out VALIDATION/EVALUATION samples, not TRAIN."
        )
    if not eval_samples:
        raise ForecastEvaluationError("Cannot compute permutation importance on empty samples.")
    if n_repeats < 1 or n_repeats > 50:
        raise ForecastValidationError("n_repeats must lie in [1, 50].")

    cutoff = artifact.metadata.training_cutoff_utc
    for s in eval_samples:
        if s.feature_vector.prediction_timestamp_utc <= cutoff:
            ts_iso = s.feature_vector.prediction_timestamp_utc.isoformat()
            raise ForecastCausalityError(
                f"Evaluation sample '{s.sample_id}' timestamp ({ts_iso}) "
                f"is not strictly after artifact training_cutoff_utc ({cutoff.isoformat()})."
            )
        if s.target_observation.status != TargetObservationStatus.VALID:
            raise ForecastEvaluationError(
                f"Evaluation sample '{s.sample_id}' target status is not VALID."
            )
        for fid in artifact.metadata.feature_ids:
            obs = s.feature_vector.get(fid)
            if obs.status != FeatureObservationStatus.VALID or obs.value is None:
                raise ForecastEvaluationError(
                    f"Evaluation sample '{s.sample_id}' feature '{fid}' is non-VALID/missing."
                )

    chosen_metric = metric
    if chosen_metric is None:
        if artifact.metadata.target_unit == TargetUnit.BINARY_CLASS:
            chosen_metric = HyperparameterMetric.LOG_LOSS
        elif artifact.metadata.target_unit in (
            TargetUnit.ANNUALIZED_VOLATILITY,
            TargetUnit.ANNUALIZED_VARIANCE,
            TargetUnit.LOG_VARIANCE,
        ):
            chosen_metric = HyperparameterMetric.QLIKE
        else:
            chosen_metric = HyperparameterMetric.RMSE

    fvs = [s.feature_vector for s in eval_samples]
    tgts = [s.target_observation for s in eval_samples]
    base_ser = predict_forecast_series(
        artifact,
        fvs,
        regime_results=regime_results,
        enforce_causal_training_boundary=True,
    )
    base_summary = evaluate_forecast_outputs(base_ser.outputs, tgts)
    base_score = extract_selection_metric_value(base_summary, chosen_metric)
    higher_is_better = chosen_metric == HyperparameterMetric.OOS_R2_VS_ZERO

    rng = np.random.Generator(np.random.PCG64(random_seed))
    n = len(eval_samples)
    deltas_by_fid: dict[str, list[float]] = {fid: [] for fid in artifact.metadata.feature_ids}

    for fid in artifact.metadata.feature_ids:
        orig_vals = [float(fv.get(fid).value or 0.0) for fv in fvs]
        for _ in range(n_repeats):
            perm_idx = rng.permutation(n)
            perm_fvs = [
                _replace_feature_value(
                    fvs[i], feature_id=fid, new_value=orig_vals[int(perm_idx[i])]
                )
                for i in range(n)
            ]
            perm_ser = predict_forecast_series(
                artifact,
                perm_fvs,
                regime_results=regime_results,
                enforce_causal_training_boundary=True,
            )
            perm_summary = evaluate_forecast_outputs(perm_ser.outputs, tgts)
            perm_score = extract_selection_metric_value(perm_summary, chosen_metric)
            # Positive importance = shuffling this feature degrades OOS score
            degradation = (
                (base_score - perm_score) if higher_is_better else (perm_score - base_score)
            )
            deltas_by_fid[fid].append(float(degradation))

    stats = [
        (
            fid,
            float(np.mean(deltas_by_fid[fid])),
            float(np.std(deltas_by_fid[fid], ddof=0)),
        )
        for fid in artifact.metadata.feature_ids
    ]
    stats.sort(key=lambda item: (-item[1], item[0]))
    entries = tuple(
        FeatureImportanceEntry(
            feature_id=fid,
            importance_mean=mu,
            importance_std=sd,
            rank=idx + 1,
        )
        for idx, (fid, mu, sd) in enumerate(stats)
    )
    return FeatureImportanceReport(
        model_id=artifact.metadata.model_id,
        artifact_id=artifact.metadata.artifact_id,
        method=FeatureImportanceMethod.PERMUTATION_VALIDATION,
        fold_index=fold_index,
        evaluation_partition_role=role_clean,
        sample_count=n,
        n_repeats=n_repeats,
        metric_name=chosen_metric.value,
        entries=entries,
        computed_at_cutoff_utc=cutoff,
    )
