"""Deterministic pure-NumPy RBF Kernel Ridge Regression (KRR) forecasting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from ml.features.models import FeatureVector, validate_finite_float
from ml.forecasting.advanced_models import MAX_EXACT_KRR_SAMPLES, KernelRidgePayload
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
    ForecastValidationError,
)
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
from ml.forecasting.tree_models import _apply_vol_floor_if_needed
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.exceptions import RegimeCausalityError, RegimeFitError, RegimeValidationError
from ml.regimes.features import apply_preprocessing, fit_preprocessing_artifact
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetUnit

__all__ = [
    "fit_kernel_ridge",
    "predict_kernel_ridge_series",
    "predict_kernel_ridge_step",
]


def _median_heuristic_gamma(z_mat: NDArray[np.float64]) -> float:
    n = z_mat.shape[0]
    if n < 2:
        return 1.0 / max(float(z_mat.shape[1]), 1.0)
    diffs = z_mat[:, None, :] - z_mat[None, :, :]
    sq_dists = np.sum(diffs * diffs, axis=2)
    triu_idx = np.triu_indices(n, k=1)
    pair_sq = sq_dists[triu_idx]
    med_sq = float(np.median(pair_sq)) if pair_sq.size > 0 else 1.0
    return 1.0 / max(med_sq, 1e-6)


def _solve_krr_payload(
    z_mat: NDArray[np.float64],
    y_vec: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    gamma: float,
    alpha: float,
) -> KernelRidgePayload:
    # Support weighted subset by solving exact weighted dual KRR:
    # diag(sqrt(w)) (K + alpha * W^-1) ... equivalently weighted Gram on active rows
    active = np.nonzero(weights > 0.0)[0]
    if active.size < 2:
        raise ForecastFitError("Kernel Ridge requires >= 2 positive-weight training points.")
    z_act = z_mat[active]
    y_act = y_vec[active]
    w_act = weights[active]
    w_sum = float(np.sum(w_act))
    y_mean = float(np.dot(w_act, y_act)) / w_sum
    yc = y_act - y_mean

    diffs = z_act[:, None, :] - z_act[None, :, :]
    sq_dists = np.sum(diffs * diffs, axis=2)
    gram_k = np.exp(np.clip(-gamma * sq_dists, -745.0, 0.0))

    sqrt_w = np.sqrt(w_act / np.mean(w_act))
    reg_mat = (sqrt_w[:, None] * gram_k * sqrt_w[None, :]) + float(alpha) * np.eye(
        z_act.shape[0], dtype=np.float64
    )
    cond = float(np.linalg.cond(reg_mat))
    try:
        solved = np.linalg.solve(reg_mat, sqrt_w * yc)
    except np.linalg.LinAlgError as exc:
        raise ForecastFitError(f"Kernel Ridge linear solve failed: {exc}") from exc
    dual_w = sqrt_w * solved
    if not np.all(np.isfinite(dual_w)) or not math.isfinite(cond):
        raise ForecastFitError("Kernel Ridge solver produced non-finite weights.")

    sv_rows = tuple(tuple(float(v) for v in z_act[i]) for i in range(z_act.shape[0]))
    return KernelRidgePayload(
        support_vectors_z=sv_rows,
        dual_weights=tuple(float(v) for v in dual_w),
        target_mean=y_mean,
        kernel_gamma=gamma,
        ridge_alpha=alpha,
        gram_condition_number=max(cond, 1e-12),
    )


def _predict_krr_payload_row(
    payload: KernelRidgePayload,
    z_row: NDArray[np.float64],
    *,
    config: ForecastModelConfig,
) -> float:
    sv = np.asarray(payload.support_vectors_z, dtype=np.float64)
    dw = np.asarray(payload.dual_weights, dtype=np.float64)
    diff = sv - z_row[None, :]
    sq_d = np.sum(diff * diff, axis=1)
    k_vec = np.exp(np.clip(-payload.kernel_gamma * sq_d, -745.0, 0.0))
    raw = payload.target_mean + float(np.dot(k_vec, dw))
    return _apply_vol_floor_if_needed(
        raw,
        target_family=config.target_spec.family,
        target_unit=config.target_spec.unit,
        variance_floor=config.target_spec.variance_floor,
    )


def fit_kernel_ridge(
    training_samples: Sequence[AlignedTrainingSample],
    *,
    config: ForecastModelConfig,
    training_cutoff_utc: datetime | None = None,
) -> FittedForecastArtifact:
    """Fit exact RBF Kernel Ridge Regression strictly within causal training split."""
    if config.model_family != ForecastModelFamily.KERNEL_RIDGE_REGRESSION:
        raise ForecastValidationError("fit_kernel_ridge requires KERNEL_RIDGE_REGRESSION config.")
    if config.target_spec.unit == TargetUnit.BINARY_CLASS:
        raise ForecastValidationError(
            "KERNEL_RIDGE_REGRESSION is a regression estimator and rejects BINARY_CLASS."
        )
    if len(training_samples) > MAX_EXACT_KRR_SAMPLES:
        raise ForecastFitError(
            f"Exact Kernel Ridge exceeds resource guard ({len(training_samples)} > "
            f"{MAX_EXACT_KRR_SAMPLES}); reduce training window to avoid O(N^2) blowup."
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

    pre_art = None
    if config.use_feature_scaling:
        try:
            pre_art = fit_preprocessing_artifact(
                [s.feature_vector for s in training_samples],
                feature_ids=config.feature_ids,
                training_start_utc=t_start,
                training_end_utc=t_cut,
                max_features=MAX_FORECAST_FEATURES,
            )
            z_mat = apply_preprocessing(x_mat, pre_art)
        except RegimeCausalityError as exc:
            raise ForecastCausalityError(str(exc)) from exc
        except (RegimeFitError, RegimeValidationError) as exc:
            raise ForecastFitError(f"Kernel Ridge preprocessing failed: {exc}") from exc
    else:
        z_mat = x_mat

    gamma = (
        config.kernel_gamma if config.kernel_gamma is not None else _median_heuristic_gamma(z_mat)
    )
    ones_w = np.ones(z_mat.shape[0], dtype=np.float64)
    base_payload = _solve_krr_payload(
        z_mat,
        y_vec,
        ones_w,
        gamma=gamma,
        alpha=config.kernel_alpha,
    )

    regime_payloads: dict[str, KernelRidgePayload] = {}
    regime_fallbacks: dict[str, bool] = {}
    regime_art_id: str | None = None
    if config.regime_conditioning_mode != RegimeConditioningMode.NONE:
        valid_regs: list[tuple[int, RegimeInferenceResult]] = []
        reg_art_ids: set[str] = set()
        for idx, s in enumerate(training_samples):
            rr = s.regime_result
            if rr is None:
                continue
            if not rr.is_forward_filtered:
                raise ForecastCausalityError("KRR regime conditioning forbids smoothed regimes.")
            if rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN):
                valid_regs.append((idx, rr))
                reg_art_ids.add(rr.artifact_id)
        if len(reg_art_ids) > 1:
            raise ForecastValidationError(
                f"Inconsistent regime artifacts in KRR training: {sorted(reg_art_ids)}."
            )
        regime_art_id = next(iter(reg_art_ids), None)
        all_lbls = sorted(
            {
                lbl
                for _, rr in valid_regs
                if rr.probability_vector is not None
                for lbl in rr.probability_vector.canonical_labels
            },
            key=lambda x: x.value,
        )
        for lbl in all_lbls:
            w_arr = np.zeros(z_mat.shape[0], dtype=np.float64)
            for idx, rr in valid_regs:
                pv = rr.probability_vector
                assert pv is not None
                if config.regime_conditioning_mode == RegimeConditioningMode.PROBABILISTIC_MIXTURES:
                    w_arr[idx] = pv.probabilities[pv.canonical_labels.index(lbl)]
                elif rr.canonical_label == lbl and not (
                    config.fallback_on_uncertain_regime and rr.is_uncertain
                ):
                    w_arr[idx] = 1.0
            eff_w = float(np.sum(w_arr))
            if eff_w < config.min_regime_effective_weight:
                regime_payloads[lbl.value] = base_payload
                regime_fallbacks[lbl.value] = True
            else:
                regime_payloads[lbl.value] = _solve_krr_payload(
                    z_mat,
                    y_vec,
                    w_arr,
                    gamma=gamma,
                    alpha=config.kernel_alpha,
                )
                regime_fallbacks[lbl.value] = False

    diag = {
        "train_target_mean": float(np.mean(y_vec)),
        "kernel_gamma": gamma,
        "kernel_alpha": config.kernel_alpha,
    }
    chk = compute_forecast_sha256(
        {
            "cfg": config.model_dump(mode="json"),
            "fp": fp,
            "gamma": repr(gamma),
            "dw": [repr(x) for x in base_payload.dual_weights],
            "cond": repr(base_payload.gram_condition_number),
            "reg_dw": {k: [repr(x) for x in pl.dual_weights] for k, pl in regime_payloads.items()},
            "reg_fb": regime_fallbacks,
        }
    )
    art_id = f"fc_kernel_ridge_regression_{chk[:16]}"
    meta = FittedForecastModelMetadata(
        artifact_id=art_id,
        model_id=config.model_id,
        model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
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
        regime_model_artifact_id=regime_art_id,
        design_condition_number=base_payload.gram_condition_number,
        training_diagnostics=diag,
        artifact_checksum_sha256=chk,
    )
    return FittedForecastArtifact(
        metadata=meta,
        config=config,
        preprocessing=pre_art,
        intercept=base_payload.target_mean,
        regime_fallback_flags=regime_fallbacks,
        kernel_payload=base_payload,
        regime_kernel_payloads=regime_payloads,
    )


def predict_kernel_ridge_step(
    artifact: FittedForecastArtifact,
    feature_vector: FeatureVector,
    *,
    regime_result: RegimeInferenceResult | None = None,
    issue_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastOutput:
    """Emit causal point-in-time prediction from fitted RBF Kernel Ridge artifact."""
    if (
        artifact.metadata.model_family != ForecastModelFamily.KERNEL_RIDGE_REGRESSION
        or artifact.kernel_payload is None
    ):
        raise ForecastValidationError("predict_kernel_ridge_step requires fitted KRR artifact.")

    issue_ts, feat_avail, fvers, origins, is_synth, missing_reason = (
        validate_inference_compatibility(
            artifact,
            feature_vector,
            regime_result=regime_result,
            issue_timestamp_utc=issue_timestamp_utc,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
    )
    reg_avail = regime_result.available_at_utc if regime_result is not None else None
    reg_lbl: CanonicalRegimeLabel | None = (
        regime_result.canonical_label if regime_result is not None else None
    )
    reg_st: RegimeInferenceStatus | None = (
        regime_result.status if regime_result is not None else None
    )
    reg_mode_str = artifact.config.regime_conditioning_mode.value

    def _make_prov(*, reg_fallback: bool) -> ForecastProvenance:
        return ForecastProvenance(
            input_feature_versions=fvers,
            source_data_origins=origins,
            is_synthetic_source=is_synth,
            training_start_utc=artifact.metadata.training_start_utc,
            training_cutoff_utc=artifact.metadata.training_cutoff_utc,
            preprocessing_artifact_id=(
                artifact.preprocessing.artifact_id if artifact.preprocessing is not None else None
            ),
            model_artifact_id=artifact.metadata.artifact_id,
            regime_model_artifact_id=artifact.metadata.regime_model_artifact_id,
            regime_input_mode=reg_mode_str,
            regime_input_available_at_utc=reg_avail,
            regime_fallback_used=reg_fallback,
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
            model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
            model_version=artifact.metadata.model_version,
            artifact_id=artifact.metadata.artifact_id,
            status=ForecastStatus.ABSTAINED_MISSING_FEATURE,
            point_prediction=None,
            prediction_unit=artifact.metadata.target_unit,
            regime_context_label=reg_lbl,
            regime_inference_status=reg_st,
            reason=missing_reason,
            provenance=_make_prov(reg_fallback=False),
        )

    raw_row = [
        validate_finite_float(feature_vector.get(fid).value, fid)
        for fid in artifact.metadata.feature_ids
    ]
    raw_arr = np.asarray([raw_row], dtype=np.float64)
    if artifact.preprocessing is not None:
        try:
            z_row = apply_preprocessing(raw_arr, artifact.preprocessing)[0]
        except (RegimeFitError, RegimeValidationError) as exc:
            raise ForecastInferenceError(f"Kernel Ridge feature scaling failed: {exc}") from exc
    else:
        z_row = raw_arr[0]

    fallback_used = False
    if artifact.config.regime_conditioning_mode == RegimeConditioningMode.NONE:
        pred_val = _predict_krr_payload_row(artifact.kernel_payload, z_row, config=artifact.config)
    else:
        can_reg = (
            regime_result is not None
            and regime_result.status
            in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
            and regime_result.probability_vector is not None
            and not (artifact.config.fallback_on_uncertain_regime and regime_result.is_uncertain)
            and bool(artifact.regime_kernel_payloads)
        )
        if not can_reg:
            fallback_used = True
            pred_val = _predict_krr_payload_row(
                artifact.kernel_payload, z_row, config=artifact.config
            )
        elif (
            artifact.config.regime_conditioning_mode
            == RegimeConditioningMode.PROBABILISTIC_MIXTURES
        ):
            assert regime_result is not None and regime_result.probability_vector is not None
            pv = regime_result.probability_vector
            acc = 0.0
            for lbl, prob in zip(pv.canonical_labels, pv.probabilities, strict=True):
                if lbl.value in artifact.regime_kernel_payloads:
                    sub_p = artifact.regime_kernel_payloads[lbl.value]
                    if artifact.regime_fallback_flags.get(lbl.value, False):
                        fallback_used = True
                else:
                    fallback_used = True
                    sub_p = artifact.kernel_payload
                acc += prob * _predict_krr_payload_row(sub_p, z_row, config=artifact.config)
            pred_val = acc
        else:
            assert regime_result is not None and regime_result.canonical_label is not None
            lkey = regime_result.canonical_label.value
            if lkey in artifact.regime_kernel_payloads:
                sub_p = artifact.regime_kernel_payloads[lkey]
                fallback_used = artifact.regime_fallback_flags.get(lkey, False)
            else:
                fallback_used = True
                sub_p = artifact.kernel_payload
            pred_val = _predict_krr_payload_row(sub_p, z_row, config=artifact.config)

    if not math.isfinite(pred_val):
        raise ForecastInferenceError("Kernel Ridge prediction produced non-finite value.")

    return ForecastOutput(
        canonical_instrument_id=feature_vector.canonical_instrument_id,
        target_id=artifact.metadata.target_id,
        target_version=artifact.metadata.target_version,
        horizon_bars=artifact.config.target_spec.horizon_bars,
        issue_timestamp_utc=issue_ts,
        feature_availability_cutoff_utc=feat_avail,
        model_id=artifact.metadata.model_id,
        model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
        model_version=artifact.metadata.model_version,
        artifact_id=artifact.metadata.artifact_id,
        status=ForecastStatus.VALID,
        point_prediction=pred_val,
        prediction_unit=artifact.metadata.target_unit,
        regime_context_label=reg_lbl,
        regime_inference_status=reg_st,
        provenance=_make_prov(reg_fallback=fallback_used),
    )


def predict_kernel_ridge_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    regime_results: Sequence[RegimeInferenceResult | None] | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastSeries:
    """Execute deterministic causal RBF Kernel Ridge inference over ordered FeatureVectors."""
    if not feature_vectors:
        raise ForecastValidationError("predict_kernel_ridge_series requires >= 1 FeatureVector.")
    if regime_results is not None and len(regime_results) != len(feature_vectors):
        raise ForecastValidationError(
            "regime_results length must match feature_vectors length when supplied."
        )
    outputs = [
        predict_kernel_ridge_step(
            artifact,
            feature_vectors[i],
            regime_result=regime_results[i] if regime_results is not None else None,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        for i in range(len(feature_vectors))
    ]
    return ForecastSeries.from_outputs(artifact=artifact, outputs=outputs)
