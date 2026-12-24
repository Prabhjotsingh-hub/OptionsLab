"""Naive forecasting baselines and shared causal validation/extraction helpers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from market_data.historical.enums import DataOrigin
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureVector, validate_finite_float
from ml.forecasting.enums import (
    ForecastModelFamily,
    ForecastStatus,
    RegimeConditioningMode,
)
from ml.forecasting.exceptions import (
    ForecastCausalityError,
    ForecastFitError,
    ForecastInferenceError,
    ForecastSchemaMismatchError,
    ForecastValidationError,
)
from ml.forecasting.models import (
    AlignedTrainingSample,
    FittedForecastArtifact,
    FittedForecastModelMetadata,
    ForecastModelConfig,
    ForecastOutput,
    ForecastProvenance,
    ForecastSeries,
)
from ml.forecasting.provenance import (
    compute_forecast_dataset_fingerprint,
    compute_forecast_sha256,
)
from ml.regimes.features import extract_feature_vector_availability_utc
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus, TargetUnit

__all__ = [
    "extract_valid_training_arrays",
    "fit_naive_baseline",
    "predict_naive_series",
    "predict_naive_step",
    "validate_inference_compatibility",
]

_NAIVE_FAMILIES = frozenset(
    {
        ForecastModelFamily.NAIVE_ZERO,
        ForecastModelFamily.NAIVE_PERSISTENCE,
        ForecastModelFamily.NAIVE_HISTORICAL_MEAN,
        ForecastModelFamily.NAIVE_HISTORICAL_MEDIAN,
        ForecastModelFamily.CLASSIFICATION_BASE_RATE,
    }
)


def extract_valid_training_arrays(
    samples: Sequence[AlignedTrainingSample],
    *,
    feature_ids: Sequence[str],
    target_unit: TargetUnit,
    target_id: str,
    target_version: str,
    min_samples: int,
    training_cutoff_utc: datetime | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    dict[str, str],
    datetime,
    datetime,
    datetime,
    str,
]:
    """Validate aligned samples and materialize `(N, D)` features & `(N,)` labels causally."""
    if not samples:
        raise ForecastFitError("Cannot fit model from empty training samples.")
    if len(samples) < min_samples:
        raise ForecastFitError(
            f"Training requires at least {min_samples} samples; received {len(samples)}."
        )

    fids = tuple(feature_ids)
    inst_id = samples[0].feature_vector.canonical_instrument_id
    fvers: dict[str, str] = {}
    rows: list[list[float]] = []
    targets: list[float] = []
    issue_ts_list: list[datetime] = []
    label_avail_list: list[datetime] = []

    for s in samples:
        fv = s.feature_vector
        tgt = s.target_observation
        if fv.canonical_instrument_id != inst_id:
            raise ForecastValidationError("Mixed instrument IDs in training samples.")
        if tgt.target_id != target_id or tgt.version != target_version:
            raise ForecastSchemaMismatchError("Target ID/version mismatch across training samples.")
        if tgt.unit != target_unit:
            raise ForecastSchemaMismatchError("Target unit mismatch across training samples.")
        if tgt.status != TargetObservationStatus.VALID or tgt.value is None:
            raise ForecastFitError(
                f"Sample '{s.sample_id}' has non-VALID target status {tgt.status.value}."
            )
        if tgt.label_available_at_utc is None:
            raise ForecastCausalityError(f"Sample '{s.sample_id}' lacks label_available_at_utc.")
        if training_cutoff_utc is not None and tgt.label_available_at_utc > training_cutoff_utc:
            lbl_iso = tgt.label_available_at_utc.isoformat()
            cut_iso = training_cutoff_utc.isoformat()
            raise ForecastCausalityError(
                f"Sample '{s.sample_id}' label available at {lbl_iso} "
                f"exceeds training cutoff {cut_iso}."
            )

        row: list[float] = []
        for fid in fids:
            try:
                obs = fv.get(fid)
            except Exception as exc:
                raise ForecastSchemaMismatchError(
                    f"Feature '{fid}' missing in training vector."
                ) from exc
            if obs.status != FeatureObservationStatus.VALID or obs.value is None:
                raise ForecastFitError(
                    f"Sample '{s.sample_id}' feature '{fid}' "
                    f"has non-VALID status {obs.status.value}."
                )
            if fid not in fvers:
                fvers[fid] = obs.version
            elif fvers[fid] != obs.version:
                raise ForecastSchemaMismatchError(f"Inconsistent feature version for '{fid}'.")
            row.append(validate_finite_float(obs.value, fid))

        y_val = validate_finite_float(tgt.value, "target.value")
        rows.append(row)
        targets.append(y_val)
        issue_ts_list.append(tgt.issue_timestamp_utc)
        label_avail_list.append(tgt.label_available_at_utc)

    x_mat = np.asarray(rows, dtype=np.float64)
    y_vec = np.asarray(targets, dtype=np.float64)
    if not np.all(np.isfinite(x_mat)) or not np.all(np.isfinite(y_vec)):
        raise ForecastFitError("Non-finite values in extracted training arrays.")

    t_start = min(issue_ts_list)
    max_lbl = max(label_avail_list)
    t_cut = training_cutoff_utc if training_cutoff_utc is not None else max_lbl
    fp = compute_forecast_dataset_fingerprint(
        canonical_instrument_id=inst_id,
        target_id=target_id,
        target_version=target_version,
        feature_ids=fids,
        feature_versions=fvers,
        issue_timestamps_utc=issue_ts_list,
        label_available_timestamps_utc=label_avail_list,
    )
    return x_mat, y_vec, fvers, t_start, t_cut, max_lbl, fp


def validate_inference_compatibility(
    artifact: FittedForecastArtifact,
    feature_vector: FeatureVector,
    *,
    regime_result: RegimeInferenceResult | None = None,
    issue_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
) -> tuple[datetime, datetime, dict[str, str], tuple[DataOrigin, ...], bool, str | None]:
    """Verify schema, feature versions, and causal boundaries prior to inference."""
    meta = artifact.metadata
    issue_ts = issue_timestamp_utc or feature_vector.prediction_timestamp_utc
    if issue_ts < feature_vector.prediction_timestamp_utc:
        raise ForecastCausalityError(
            "issue_timestamp_utc cannot precede feature_vector.prediction_timestamp_utc."
        )
    if feature_vector.canonical_instrument_id != meta.canonical_instrument_id:
        raise ForecastSchemaMismatchError(
            f"FeatureVector instrument '{feature_vector.canonical_instrument_id}' mismatches "
            f"artifact '{meta.canonical_instrument_id}'."
        )
    if (
        enforce_causal_training_boundary
        and feature_vector.prediction_timestamp_utc <= meta.training_cutoff_utc
    ):
        raise ForecastCausalityError(
            f"OOS prediction timestamp ({feature_vector.prediction_timestamp_utc.isoformat()}) "
            f"must postdate artifact training_cutoff_utc ({meta.training_cutoff_utc.isoformat()})."
        )

    fvers: dict[str, str] = {}
    origins: set[DataOrigin] = set()
    is_synth = False
    missing_reason: str | None = None

    for fid in meta.feature_ids:
        try:
            obs = feature_vector.get(fid)
        except Exception as exc:
            raise ForecastSchemaMismatchError(
                f"Required feature '{fid}' missing from FeatureVector."
            ) from exc
        if obs.version != meta.feature_versions[fid]:
            raise ForecastSchemaMismatchError(
                f"Feature '{fid}' version '{obs.version}' mismatches artifact "
                f"'{meta.feature_versions[fid]}'."
            )
        fvers[fid] = obs.version
        origins.update(obs.provenance.source_data_origins)
        is_synth = is_synth or obs.provenance.is_synthetic_source
        if obs.available_at_utc is not None and obs.available_at_utc > issue_ts:
            raise ForecastCausalityError(
                f"Feature '{fid}' available_at_utc exceeds issue_timestamp_utc."
            )
        if obs.status != FeatureObservationStatus.VALID or obs.value is None:
            missing_reason = f"Feature '{fid}' unavailable (status={obs.status.value})."

    feat_avail = extract_feature_vector_availability_utc(feature_vector)
    if feat_avail > issue_ts:
        raise ForecastCausalityError("FeatureVector availability exceeds issue_timestamp_utc.")

    if regime_result is not None:
        if not regime_result.is_forward_filtered:
            raise ForecastCausalityError("Backward-smoothed regime inputs forbidden at inference.")
        if regime_result.canonical_instrument_id != meta.canonical_instrument_id:
            raise ForecastSchemaMismatchError("Regime instrument mismatches artifact instrument.")
        if regime_result.inference_timestamp_utc > issue_ts:
            raise ForecastCausalityError(
                "Regime inference_timestamp_utc exceeds forecast issue_timestamp_utc."
            )
        if regime_result.available_at_utc is not None and regime_result.available_at_utc > issue_ts:
            raise ForecastCausalityError("Regime available_at_utc exceeds forecast issue time.")
        if (
            meta.regime_model_artifact_id is not None
            and regime_result.artifact_id != meta.regime_model_artifact_id
        ):
            raise ForecastSchemaMismatchError(
                f"Regime artifact '{regime_result.artifact_id}' mismatches expected "
                f"'{meta.regime_model_artifact_id}'."
            )

    return (
        issue_ts,
        feat_avail,
        fvers,
        tuple(sorted(origins, key=lambda o: o.value)),
        is_synth,
        missing_reason,
    )


def fit_naive_baseline(
    training_samples: Sequence[AlignedTrainingSample],
    *,
    config: ForecastModelConfig,
    training_cutoff_utc: datetime | None = None,
) -> FittedForecastArtifact:
    """Fit naive benchmark model strictly using training samples and training cutoff."""
    if config.model_family not in _NAIVE_FAMILIES:
        raise ForecastValidationError(
            f"fit_naive_baseline received unsupported family {config.model_family.value}."
        )
    if config.regime_conditioning_mode != RegimeConditioningMode.NONE:
        raise ForecastValidationError("Naive baselines cannot enable regime conditioning.")

    _, y_vec, fvers, t_start, t_cut, max_lbl, fp = extract_valid_training_arrays(
        training_samples,
        feature_ids=config.feature_ids,
        target_unit=config.target_spec.unit,
        target_id=config.target_spec.target_id,
        target_version=config.target_spec.version,
        min_samples=config.min_training_samples,
        training_cutoff_utc=training_cutoff_utc,
    )

    fam = config.model_family
    if fam == ForecastModelFamily.NAIVE_ZERO:
        if config.target_spec.unit != TargetUnit.LOG_RETURN:
            raise ForecastValidationError("NAIVE_ZERO requires LOG_RETURN target.")
        scalar_val: float | None = 0.0
    elif fam == ForecastModelFamily.NAIVE_HISTORICAL_MEAN:
        scalar_val = float(np.mean(y_vec))
    elif fam == ForecastModelFamily.NAIVE_HISTORICAL_MEDIAN:
        scalar_val = float(np.median(y_vec))
    elif fam == ForecastModelFamily.CLASSIFICATION_BASE_RATE:
        if config.target_spec.unit != TargetUnit.BINARY_CLASS:
            raise ForecastValidationError("CLASSIFICATION_BASE_RATE requires BINARY_CLASS target.")
        if not np.all(np.isin(y_vec, [0.0, 1.0])):
            raise ForecastFitError("CLASSIFICATION_BASE_RATE expects exact 0.0/1.0 targets.")
        p_raw = float(np.mean(y_vec))
        scalar_val = min(max(p_raw, 1e-6), 1.0 - 1e-6)
    else:
        # NAIVE_PERSISTENCE reads explicit persistence_feature_id at inference time
        assert config.persistence_feature_id is not None
        if config.persistence_feature_id not in config.feature_ids:
            raise ForecastSchemaMismatchError(
                f"persistence_feature_id '{config.persistence_feature_id}' must be in feature_ids."
            )
        scalar_val = None

    diag = {
        "train_target_mean": float(np.mean(y_vec)),
        "train_target_std": float(np.std(y_vec, ddof=0)),
    }
    chk = compute_forecast_sha256(
        {
            "cfg": config.model_dump(mode="json"),
            "fp": fp,
            "scalar": repr(scalar_val),
        }
    )
    art_id = f"fc_{fam.value.lower()}_{chk[:16]}"
    meta = FittedForecastModelMetadata(
        artifact_id=art_id,
        model_id=config.model_id,
        model_family=fam,
        model_version=config.model_version,
        canonical_instrument_id=training_samples[0].feature_vector.canonical_instrument_id,
        target_id=config.target_spec.target_id,
        target_version=config.target_spec.version,
        target_unit=config.target_spec.unit,
        feature_ids=config.feature_ids,
        feature_versions=fvers,
        training_start_utc=t_start,
        training_cutoff_utc=t_cut,
        training_max_label_available_at_utc=max_lbl,
        training_sample_count=int(y_vec.size),
        training_diagnostics=diag,
        artifact_checksum_sha256=chk,
    )
    return FittedForecastArtifact(
        metadata=meta,
        config=config,
        scalar_state=scalar_val,
    )


def predict_naive_step(
    artifact: FittedForecastArtifact,
    feature_vector: FeatureVector,
    *,
    issue_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastOutput:
    """Emit deterministic point-in-time prediction from fitted naive baseline artifact."""
    if artifact.config.model_family not in _NAIVE_FAMILIES:
        raise ForecastValidationError("predict_naive_step requires a naive baseline artifact.")
    issue_ts, feat_avail, fvers, origins, is_synth, missing_reason = (
        validate_inference_compatibility(
            artifact,
            feature_vector,
            issue_timestamp_utc=issue_timestamp_utc,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    )
    prov = ForecastProvenance(
        input_feature_versions=fvers,
        source_data_origins=origins,
        is_synthetic_source=is_synth,
        training_start_utc=artifact.metadata.training_start_utc,
        training_cutoff_utc=artifact.metadata.training_cutoff_utc,
        preprocessing_artifact_id=None,
        model_artifact_id=artifact.metadata.artifact_id,
        is_out_of_sample=enforce_causal_training_boundary,
    )
    if missing_reason is not None:
        return ForecastOutput(
            canonical_instrument_id=feature_vector.canonical_instrument_id,
            target_id=artifact.metadata.target_id,
            target_version=artifact.metadata.target_version,
            horizon_bars=artifact.config.target_spec.horizon_bars,
            issue_timestamp_utc=issue_ts,
            feature_availability_cutoff_utc=feat_avail,
            model_id=artifact.metadata.model_id,
            model_family=artifact.metadata.model_family,
            model_version=artifact.metadata.model_version,
            artifact_id=artifact.metadata.artifact_id,
            status=ForecastStatus.ABSTAINED_MISSING_FEATURE,
            point_prediction=None,
            prediction_unit=artifact.metadata.target_unit,
            reason=missing_reason,
            provenance=prov,
        )

    fam = artifact.metadata.model_family
    if fam == ForecastModelFamily.NAIVE_PERSISTENCE:
        pfid = artifact.config.persistence_feature_id
        assert pfid is not None
        pred_val = validate_finite_float(feature_vector.get(pfid).value, pfid)
    else:
        if artifact.scalar_state is None:
            raise ForecastInferenceError(f"Missing scalar_state on naive artifact '{fam.value}'.")
        pred_val = validate_finite_float(artifact.scalar_state, "scalar_state")

    return ForecastOutput(
        canonical_instrument_id=feature_vector.canonical_instrument_id,
        target_id=artifact.metadata.target_id,
        target_version=artifact.metadata.target_version,
        horizon_bars=artifact.config.target_spec.horizon_bars,
        issue_timestamp_utc=issue_ts,
        feature_availability_cutoff_utc=feat_avail,
        model_id=artifact.metadata.model_id,
        model_family=artifact.metadata.model_family,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=ForecastStatus.VALID,
        point_prediction=pred_val,
        prediction_unit=artifact.metadata.target_unit,
        provenance=prov,
    )


def predict_naive_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    enforce_causal_training_boundary: bool = True,
) -> ForecastSeries:
    """Run causal naive inference over ordered FeatureVectors."""
    if not feature_vectors:
        raise ForecastValidationError("predict_naive_series requires >= 1 FeatureVector.")
    outputs = [
        predict_naive_step(
            artifact,
            fv,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        for fv in feature_vectors
    ]
    return ForecastSeries.from_outputs(artifact=artifact, outputs=outputs)
