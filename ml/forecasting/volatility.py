"""Volatility-specific forecasting baselines (HV persistence, RiskMetrics EWMA, AR(1))."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from ml.features.catalog import DEFAULT_FEATURE_CATALOG
from ml.features.enums import FeatureUnit
from ml.features.models import FeatureVector, validate_finite_float
from ml.forecasting.baselines import (
    extract_valid_training_arrays,
    validate_inference_compatibility,
)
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
from ml.forecasting.linear import _solve_weighted_ridge
from ml.forecasting.models import (
    MAX_FORECAST_FEATURES,
    AlignedTrainingSample,
    FittedForecastArtifact,
    FittedForecastModelMetadata,
    ForecastModelConfig,
    ForecastOutput,
    ForecastProvenance,
    ForecastSeries,
)
from ml.forecasting.provenance import compute_forecast_sha256
from ml.regimes.exceptions import RegimeCausalityError, RegimeFitError, RegimeValidationError
from ml.regimes.features import apply_preprocessing, fit_preprocessing_artifact
from ml.targets.enums import TargetFamily, TargetUnit

__all__ = [
    "EWMAVolatilityState",
    "fit_volatility_baseline",
    "initial_ewma_volatility_state",
    "predict_volatility_series",
    "predict_volatility_step",
]

_VOL_BASELINE_FAMILIES = frozenset(
    {
        ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
        ForecastModelFamily.EWMA_VOLATILITY,
        ForecastModelFamily.AR1_VOLATILITY,
    }
)


@dataclass(frozen=True, slots=True)
class EWMAVolatilityState:
    """Immutable daily squared-return variance carried across causal EWMA forecast steps."""

    variance_periodic: float
    initialized: bool = False


def initial_ewma_volatility_state(artifact: FittedForecastArtifact) -> EWMAVolatilityState:
    """Build initial EWMA state seeded strictly from training sample periodic variance."""
    if artifact.scalar_state is None or artifact.scalar_state <= 0.0:
        raise ForecastInferenceError(
            "EWMA_VOLATILITY artifact requires positive training seed variance."
        )
    return EWMAVolatilityState(variance_periodic=artifact.scalar_state, initialized=False)


def _project_annualized_variance_to_target(
    ann_var: float,
    *,
    unit: TargetUnit,
    variance_floor: float,
) -> float:
    safe_var = max(ann_var, variance_floor)
    if unit == TargetUnit.ANNUALIZED_VARIANCE:
        return safe_var
    if unit == TargetUnit.ANNUALIZED_VOLATILITY:
        return math.sqrt(safe_var)
    if unit == TargetUnit.LOG_VARIANCE:
        return math.log(safe_var)
    raise ForecastValidationError(f"Unsupported volatility target unit {unit.value}.")


def fit_volatility_baseline(
    training_samples: Sequence[AlignedTrainingSample],
    *,
    config: ForecastModelConfig,
    training_cutoff_utc: datetime | None = None,
) -> FittedForecastArtifact:
    """Fit causal volatility baseline strictly on training observations prior to cutoff."""
    if config.model_family not in _VOL_BASELINE_FAMILIES:
        raise ForecastValidationError(
            f"Unsupported volatility baseline family {config.model_family.value}."
        )
    if config.target_spec.family != TargetFamily.FWD_REALIZED_VOL:
        raise ForecastValidationError(
            "Volatility baselines require TargetFamily.FWD_REALIZED_VOL targets."
        )
    if config.regime_conditioning_mode != RegimeConditioningMode.NONE:
        raise ForecastValidationError(
            "Unconditional volatility baselines forbid regime conditioning."
        )

    x_mat, y_vec, fvers, t_start, t_cut, max_lbl, fp = extract_valid_training_arrays(
        training_samples,
        feature_ids=config.feature_ids,
        target_unit=config.target_spec.unit,
        target_id=config.target_spec.target_id,
        target_version=config.target_spec.version,
        min_samples=config.min_training_samples,
        training_cutoff_utc=training_cutoff_utc,
    )

    fam = config.model_family
    pre_art = None
    intercept = 0.0
    coefs: dict[str, float] = {}
    scalar_seed: float | None = None
    cond_num: float | None = None
    diag: dict[str, float] = {"train_target_mean": float(np.mean(y_vec))}

    if fam == ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE:
        vfid = config.ar_vol_feature_id
        assert vfid is not None
        if vfid not in config.feature_ids:
            raise ForecastSchemaMismatchError(
                f"ar_vol_feature_id '{vfid}' missing from feature_ids."
            )
        defn = DEFAULT_FEATURE_CATALOG.resolve(vfid)
        if defn.unit != FeatureUnit.ANNUALIZED_VOLATILITY:
            raise ForecastSchemaMismatchError(
                f"Persistence volatility feature '{vfid}' must have unit ANNUALIZED_VOLATILITY."
            )
    elif fam == ForecastModelFamily.EWMA_VOLATILITY:
        rfid = config.ewma_return_feature_id
        assert rfid is not None
        if rfid not in config.feature_ids:
            raise ForecastSchemaMismatchError(
                f"ewma_return_feature_id '{rfid}' missing from feature_ids."
            )
        r_idx = config.feature_ids.index(rfid)
        r_vals = x_mat[:, r_idx]
        mean_r2 = float(np.mean(r_vals * r_vals))
        scalar_seed = max(mean_r2, 1e-12)
        diag["train_periodic_var_seed"] = scalar_seed
    else:
        # AR1_VOLATILITY: Centered Ridge regression predicting target from volatility features
        if config.use_feature_scaling:
            train_vectors = [s.feature_vector for s in training_samples]
            try:
                pre_art = fit_preprocessing_artifact(
                    train_vectors,
                    feature_ids=config.feature_ids,
                    training_start_utc=t_start,
                    training_end_utc=t_cut,
                    max_features=MAX_FORECAST_FEATURES,
                )
                z_mat = apply_preprocessing(x_mat, pre_art)
            except RegimeCausalityError as exc:
                raise ForecastCausalityError(str(exc)) from exc
            except (RegimeFitError, RegimeValidationError) as exc:
                raise ForecastFitError(f"Volatility feature preprocessing failed: {exc}") from exc
        else:
            z_mat = x_mat
        intercept, w, cond_num = _solve_weighted_ridge(z_mat, y_vec, alpha=config.ridge_alpha)
        coefs = {config.feature_ids[i]: float(w[i]) for i in range(len(config.feature_ids))}
        diag["ridge_alpha"] = config.ridge_alpha

    chk = compute_forecast_sha256(
        {
            "cfg": config.model_dump(mode="json"),
            "fp": fp,
            "int": repr(intercept),
            "coef": {k: repr(v) for k, v in coefs.items()},
            "seed": repr(scalar_seed),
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
        preprocessing_artifact_id=pre_art.artifact_id if pre_art is not None else None,
        design_condition_number=cond_num,
        training_diagnostics=diag,
        artifact_checksum_sha256=chk,
    )
    return FittedForecastArtifact(
        metadata=meta,
        config=config,
        preprocessing=pre_art,
        intercept=intercept,
        coefficients=coefs,
        scalar_state=scalar_seed,
    )


def predict_volatility_step(
    artifact: FittedForecastArtifact,
    feature_vector: FeatureVector,
    *,
    prior_ewma_state: EWMAVolatilityState | None = None,
    issue_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
) -> tuple[ForecastOutput, EWMAVolatilityState | None]:
    """Execute one causal volatility forecast step, carrying immutable EWMA state when used."""
    fam = artifact.metadata.model_family
    if fam not in _VOL_BASELINE_FAMILIES:
        raise ForecastValidationError("predict_volatility_step requires a volatility artifact.")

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
        preprocessing_artifact_id=(
            artifact.preprocessing.artifact_id if artifact.preprocessing is not None else None
        ),
        model_artifact_id=artifact.metadata.artifact_id,
        is_out_of_sample=enforce_causal_training_boundary,
    )
    if missing_reason is not None:
        return (
            ForecastOutput(
                canonical_instrument_id=feature_vector.canonical_instrument_id,
                target_id=artifact.metadata.target_id,
                target_version=artifact.metadata.target_version,
                horizon_bars=artifact.config.target_spec.horizon_bars,
                issue_timestamp_utc=issue_ts,
                feature_availability_cutoff_utc=feat_avail,
                model_id=artifact.metadata.model_id,
                model_family=fam,
                model_version=artifact.metadata.model_version,
                artifact_id=artifact.metadata.artifact_id,
                status=ForecastStatus.ABSTAINED_MISSING_FEATURE,
                point_prediction=None,
                prediction_unit=artifact.metadata.target_unit,
                reason=missing_reason,
                provenance=prov,
            ),
            prior_ewma_state,
        )

    v_floor = artifact.config.target_spec.variance_floor
    next_state = prior_ewma_state

    if fam == ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE:
        vfid = artifact.config.ar_vol_feature_id
        assert vfid is not None
        ann_vol = validate_finite_float(feature_vector.get(vfid).value, vfid)
        pred_val = _project_annualized_variance_to_target(
            ann_vol * ann_vol,
            unit=artifact.metadata.target_unit,
            variance_floor=v_floor,
        )
    elif fam == ForecastModelFamily.EWMA_VOLATILITY:
        st = (
            prior_ewma_state
            if prior_ewma_state is not None
            else initial_ewma_volatility_state(artifact)
        )
        rfid = artifact.config.ewma_return_feature_id
        assert rfid is not None
        ret_t = validate_finite_float(feature_vector.get(rfid).value, rfid)
        lam = artifact.config.ewma_decay_lambda
        new_var = lam * st.variance_periodic + (1.0 - lam) * (ret_t * ret_t)
        if not math.isfinite(new_var) or new_var < 0.0:
            raise ForecastInferenceError("EWMA variance update produced invalid value.")
        next_state = EWMAVolatilityState(variance_periodic=new_var, initialized=True)
        ann_var = new_var * artifact.config.target_spec.annualization_factor
        pred_val = _project_annualized_variance_to_target(
            ann_var,
            unit=artifact.metadata.target_unit,
            variance_floor=v_floor,
        )
    else:
        raw_row = [
            validate_finite_float(feature_vector.get(fid).value, fid)
            for fid in artifact.metadata.feature_ids
        ]
        raw_arr = np.asarray([raw_row], dtype=np.float64)
        if artifact.preprocessing is not None:
            try:
                z_row = apply_preprocessing(raw_arr, artifact.preprocessing)[0]
            except (RegimeFitError, RegimeValidationError) as exc:
                raise ForecastInferenceError(f"Volatility feature scaling failed: {exc}") from exc
        else:
            z_row = raw_arr[0]
        w_vec = np.asarray(
            [artifact.coefficients[fid] for fid in artifact.metadata.feature_ids], dtype=np.float64
        )
        raw_pred = float(artifact.intercept + np.dot(z_row, w_vec))
        if artifact.metadata.target_unit == TargetUnit.ANNUALIZED_VOLATILITY:
            pred_val = max(raw_pred, math.sqrt(v_floor))
        elif artifact.metadata.target_unit == TargetUnit.ANNUALIZED_VARIANCE:
            pred_val = max(raw_pred, v_floor)
        elif artifact.metadata.target_unit == TargetUnit.LOG_VARIANCE:
            pred_val = max(raw_pred, math.log(v_floor))
        else:
            pred_val = raw_pred

    out = ForecastOutput(
        canonical_instrument_id=feature_vector.canonical_instrument_id,
        target_id=artifact.metadata.target_id,
        target_version=artifact.metadata.target_version,
        horizon_bars=artifact.config.target_spec.horizon_bars,
        issue_timestamp_utc=issue_ts,
        feature_availability_cutoff_utc=feat_avail,
        model_id=artifact.metadata.model_id,
        model_family=fam,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=ForecastStatus.VALID,
        point_prediction=validate_finite_float(pred_val, "volatility_forecast"),
        prediction_unit=artifact.metadata.target_unit,
        provenance=prov,
    )
    return out, next_state


def predict_volatility_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    initial_ewma_state: EWMAVolatilityState | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastSeries:
    """Execute sequential deterministic causal volatility predictions."""
    if not feature_vectors:
        raise ForecastValidationError("predict_volatility_series requires >= 1 FeatureVector.")
    state = (
        initial_ewma_state
        if initial_ewma_state is not None
        else (
            initial_ewma_volatility_state(artifact)
            if artifact.metadata.model_family == ForecastModelFamily.EWMA_VOLATILITY
            else None
        )
    )
    outputs: list[ForecastOutput] = []
    for fv in feature_vectors:
        out, state = predict_volatility_step(
            artifact,
            fv,
            prior_ewma_state=state,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        outputs.append(out)
    return ForecastSeries.from_outputs(artifact=artifact, outputs=outputs)
