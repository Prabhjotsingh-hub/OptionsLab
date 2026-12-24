"""Linear baseline models (Ridge, Logistic, Regime-Conditioned Ridge) in pure NumPy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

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
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.exceptions import RegimeCausalityError, RegimeFitError, RegimeValidationError
from ml.regimes.features import apply_preprocessing, fit_preprocessing_artifact
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetFamily, TargetUnit

__all__ = [
    "fit_linear_baseline",
    "predict_linear_series",
    "predict_linear_step",
]

_LINEAR_FAMILIES = frozenset(
    {
        ForecastModelFamily.RIDGE_REGRESSION,
        ForecastModelFamily.LOGISTIC_REGRESSION,
        ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
    }
)


def _solve_weighted_ridge(
    z_mat: NDArray[np.float64],
    y_vec: NDArray[np.float64],
    *,
    alpha: float,
    sample_weights: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64], float]:
    n, d = z_mat.shape
    w = (
        np.ones(n, dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ForecastFitError("Sum of sample weights must be strictly positive.")
    w_norm = w / w_sum
    z_bar = w_norm @ z_mat
    y_bar = float(np.dot(w_norm, y_vec))
    zc = z_mat - z_bar[None, :]
    yc = y_vec - y_bar
    weighted_zc = zc * w[:, None]
    gram = weighted_zc.T @ zc + float(alpha) * np.eye(d, dtype=np.float64)
    cond = float(np.linalg.cond(gram))
    try:
        coef = np.linalg.solve(gram, weighted_zc.T @ yc)
    except np.linalg.LinAlgError as exc:
        raise ForecastFitError(f"Ridge linear solve failed: {exc}") from exc
    if not np.all(np.isfinite(coef)):
        raise ForecastFitError("Ridge solver produced non-finite coefficients.")
    intercept = y_bar - float(np.dot(z_bar, coef))
    return intercept, coef, cond


def _stable_sigmoid(eta: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(eta, -500.0, 500.0)
    out = np.empty_like(clipped, dtype=np.float64)
    pos = clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-clipped[pos]))
    exp_neg = np.exp(clipped[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _fit_l2_logistic_irls(
    z_mat: NDArray[np.float64],
    y_vec: NDArray[np.float64],
    *,
    l2_penalty: float,
    max_iter: int,
    tol: float,
) -> tuple[float, NDArray[np.float64], bool, int, float, float]:
    n, d = z_mat.shape
    if not np.all(np.isin(y_vec, [0.0, 1.0])):
        raise ForecastFitError("LOGISTIC_REGRESSION requires binary labels in {0.0, 1.0}.")
    pos_cnt = int(np.sum(y_vec == 1.0))
    if pos_cnt == 0 or pos_cnt == n:
        raise ForecastFitError(
            "LOGISTIC_REGRESSION training partition contains only a single class."
        )

    # Parameter vector theta = [intercept, w_0..w_{D-1}]; intercept is unpenalized
    w = np.zeros(d, dtype=np.float64)
    p0 = float(pos_cnt) / float(n)
    b = math.log(p0 / (1.0 - p0))
    reg = float(l2_penalty) / float(n)

    def _objective(b_cur: float, w_cur: NDArray[np.float64]) -> float:
        eta = b_cur + z_mat @ w_cur
        p = np.clip(_stable_sigmoid(eta), 1e-15, 1.0 - 1e-15)
        nll = -float(np.mean(y_vec * np.log(p) + (1.0 - y_vec) * np.log(1.0 - p)))
        return nll + 0.5 * reg * float(np.dot(w_cur, w_cur))

    converged = False
    iters = 0
    loss = _objective(b, w)
    grad_norm = math.inf
    z_aug = np.column_stack([np.ones(n, dtype=np.float64), z_mat])
    pen_diag = np.zeros(d + 1, dtype=np.float64)
    pen_diag[1:] = reg

    for it in range(1, max_iter + 1):
        iters = it
        eta = b + z_mat @ w
        probs = _stable_sigmoid(eta)
        err = (probs - y_vec) / float(n)
        grad_b = float(np.sum(err))
        grad_w = (z_mat.T @ err) + reg * w
        grad = np.concatenate([[grad_b], grad_w])
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= tol:
            converged = True
            break

        weights_hess = np.maximum(probs * (1.0 - probs), 1e-12) / float(n)
        hess = (z_aug * weights_hess[:, None]).T @ z_aug + np.diag(pen_diag)
        # Tiny stabilizing ridge on intercept diagonal only for rank safety
        hess[0, 0] += 1e-12
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise ForecastFitError(f"Logistic Newton step solve failed: {exc}") from exc

        step_size = 1.0
        accepted = False
        for _ in range(20):
            cand_b = b - step_size * float(step[0])
            cand_w = w - step_size * step[1:]
            cand_loss = _objective(cand_b, cand_w)
            if cand_loss <= loss + 1e-12:
                b, w, loss = cand_b, cand_w, cand_loss
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            break

    return b, w, converged, iters, grad_norm, loss


def fit_linear_baseline(
    training_samples: Sequence[AlignedTrainingSample],
    *,
    config: ForecastModelConfig,
    training_cutoff_utc: datetime | None = None,
) -> FittedForecastArtifact:
    """Fit Ridge, Logistic, or Regime-Conditioned Ridge strictly on training partition."""
    fam = config.model_family
    if fam not in _LINEAR_FAMILIES:
        raise ForecastValidationError(f"Unsupported linear baseline family {fam.value}.")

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
            raise ForecastFitError(f"Linear feature preprocessing failed: {exc}") from exc
    else:
        z_mat = x_mat

    cond_num: float | None = None
    regime_art_id: str | None = None
    regime_ints: dict[str, float] = {}
    regime_coefs: dict[str, dict[str, float]] = {}
    regime_fallbacks: dict[str, bool] = {}
    diag: dict[str, float] = {"train_target_mean": float(np.mean(y_vec))}

    if fam == ForecastModelFamily.RIDGE_REGRESSION:
        intercept, w_vec, cond_num = _solve_weighted_ridge(z_mat, y_vec, alpha=config.ridge_alpha)
        coefs = {config.feature_ids[i]: float(w_vec[i]) for i in range(len(config.feature_ids))}
        y_hat = intercept + z_mat @ w_vec
        diag["in_sample_rmse"] = float(np.sqrt(np.mean((y_vec - y_hat) ** 2)))
    elif fam == ForecastModelFamily.LOGISTIC_REGRESSION:
        if config.target_spec.unit != TargetUnit.BINARY_CLASS:
            raise ForecastValidationError("LOGISTIC_REGRESSION requires BINARY_CLASS target.")
        intercept, w_vec, conv, iters, gnorm, obj = _fit_l2_logistic_irls(
            z_mat,
            y_vec,
            l2_penalty=config.logistic_l2_penalty,
            max_iter=config.logistic_max_iter,
            tol=config.logistic_tol,
        )
        coefs = {config.feature_ids[i]: float(w_vec[i]) for i in range(len(config.feature_ids))}
        diag["converged"] = 1.0 if conv else 0.0
        diag["iterations"] = float(iters)
        diag["grad_norm"] = gnorm
        diag["regularized_nll"] = obj
    else:
        # REGIME_CONDITIONED_RIDGE: fit unconditional pooled fallback + regime-specific models
        intercept, w_vec, cond_num = _solve_weighted_ridge(z_mat, y_vec, alpha=config.ridge_alpha)
        coefs = {config.feature_ids[i]: float(w_vec[i]) for i in range(len(config.feature_ids))}
        valid_regs: list[tuple[int, RegimeInferenceResult]] = []
        reg_art_ids: set[str] = set()
        for idx, s in enumerate(training_samples):
            rr = s.regime_result
            if rr is None:
                continue
            if not rr.is_forward_filtered:
                raise ForecastValidationError("Regime conditioning forbids smoothed regime inputs.")
            if rr.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN):
                valid_regs.append((idx, rr))
                reg_art_ids.add(rr.artifact_id)

        if len(reg_art_ids) > 1:
            raise ForecastValidationError(
                f"Inconsistent regime model artifacts in training split: {sorted(reg_art_ids)}."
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
            w_arr = np.zeros(len(training_samples), dtype=np.float64)
            for idx, rr in valid_regs:
                pv = rr.probability_vector
                assert pv is not None
                if config.regime_conditioning_mode == RegimeConditioningMode.PROBABILISTIC_MIXTURES:
                    lbl_idx = pv.canonical_labels.index(lbl)
                    w_arr[idx] = pv.probabilities[lbl_idx]
                else:
                    w_arr[idx] = 1.0 if rr.canonical_label == lbl else 0.0

            eff_w = float(np.sum(w_arr))
            diag[f"regime_eff_weight_{lbl.value}"] = eff_w
            if eff_w < config.min_regime_effective_weight:
                regime_ints[lbl.value] = intercept
                regime_coefs[lbl.value] = dict(coefs)
                regime_fallbacks[lbl.value] = True
            else:
                r_int, r_w, _ = _solve_weighted_ridge(
                    z_mat, y_vec, alpha=config.ridge_alpha, sample_weights=w_arr
                )
                regime_ints[lbl.value] = r_int
                regime_coefs[lbl.value] = {
                    config.feature_ids[i]: float(r_w[i]) for i in range(len(config.feature_ids))
                }
                regime_fallbacks[lbl.value] = False

    chk = compute_forecast_sha256(
        {
            "cfg": config.model_dump(mode="json"),
            "fp": fp,
            "int": repr(intercept),
            "coef": {k: repr(v) for k, v in coefs.items()},
            "r_int": {k: repr(v) for k, v in regime_ints.items()},
            "r_coef": {
                k: {fk: repr(fv) for fk, fv in fdict.items()} for k, fdict in regime_coefs.items()
            },
            "r_fb": regime_fallbacks,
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
        regime_model_artifact_id=regime_art_id,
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
        regime_intercepts=regime_ints,
        regime_coefficients=regime_coefs,
        regime_fallback_flags=regime_fallbacks,
    )


def predict_linear_step(
    artifact: FittedForecastArtifact,
    feature_vector: FeatureVector,
    *,
    regime_result: RegimeInferenceResult | None = None,
    issue_timestamp_utc: datetime | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastOutput:
    """Emit point-in-time forecast from linear, logistic, or regime-conditioned baseline."""
    fam = artifact.metadata.model_family
    if fam not in _LINEAR_FAMILIES:
        raise ForecastValidationError("predict_linear_step requires linear baseline artifact.")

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
            model_family=fam,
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
            raise ForecastInferenceError(f"Linear feature scaling failed: {exc}") from exc
    else:
        z_row = raw_arr[0]

    fallback_used = False
    if fam == ForecastModelFamily.RIDGE_REGRESSION:
        w = np.asarray([artifact.coefficients[fid] for fid in artifact.metadata.feature_ids])
        pred_val = float(artifact.intercept + np.dot(z_row, w))
        if artifact.config.target_spec.family == TargetFamily.FWD_REALIZED_VOL:
            vf = artifact.config.target_spec.variance_floor
            if artifact.metadata.target_unit == TargetUnit.ANNUALIZED_VOLATILITY:
                pred_val = max(pred_val, math.sqrt(vf))
            elif artifact.metadata.target_unit == TargetUnit.ANNUALIZED_VARIANCE:
                pred_val = max(pred_val, vf)
            elif artifact.metadata.target_unit == TargetUnit.LOG_VARIANCE:
                pred_val = max(pred_val, math.log(vf))
    elif fam == ForecastModelFamily.LOGISTIC_REGRESSION:
        w = np.asarray([artifact.coefficients[fid] for fid in artifact.metadata.feature_ids])
        eta = float(artifact.intercept + np.dot(z_row, w))
        prob = float(_stable_sigmoid(np.asarray([eta], dtype=np.float64))[0])
        pred_val = min(max(prob, 1e-12), 1.0 - 1e-12)
    else:
        # REGIME_CONDITIONED_RIDGE
        can_use_regime = (
            regime_result is not None
            and regime_result.status
            in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN)
            and regime_result.probability_vector is not None
            and not (artifact.config.fallback_on_uncertain_regime and regime_result.is_uncertain)
            and bool(artifact.regime_intercepts)
        )
        if not can_use_regime:
            fallback_used = True
            w = np.asarray([artifact.coefficients[fid] for fid in artifact.metadata.feature_ids])
            pred_val = float(artifact.intercept + np.dot(z_row, w))
        elif (
            artifact.config.regime_conditioning_mode
            == RegimeConditioningMode.PROBABILISTIC_MIXTURES
        ):
            assert regime_result is not None and regime_result.probability_vector is not None
            pv = regime_result.probability_vector
            pred_acc = 0.0
            for lbl, prob in zip(pv.canonical_labels, pv.probabilities, strict=True):
                if lbl.value in artifact.regime_intercepts:
                    w_k = np.asarray(
                        [
                            artifact.regime_coefficients[lbl.value][fid]
                            for fid in artifact.metadata.feature_ids
                        ],
                        dtype=np.float64,
                    )
                    y_k = float(artifact.regime_intercepts[lbl.value] + np.dot(z_row, w_k))
                    if artifact.regime_fallback_flags.get(lbl.value, False):
                        fallback_used = True
                else:
                    fallback_used = True
                    w_u = np.asarray(
                        [artifact.coefficients[fid] for fid in artifact.metadata.feature_ids],
                        dtype=np.float64,
                    )
                    y_k = float(artifact.intercept + np.dot(z_row, w_u))
                pred_acc += prob * y_k
            pred_val = pred_acc
        else:
            # HARD_GROUPED
            assert regime_result is not None and regime_result.canonical_label is not None
            lbl_key = regime_result.canonical_label.value
            if lbl_key in artifact.regime_intercepts:
                w_k = np.asarray(
                    [
                        artifact.regime_coefficients[lbl_key][fid]
                        for fid in artifact.metadata.feature_ids
                    ],
                    dtype=np.float64,
                )
                pred_val = float(artifact.regime_intercepts[lbl_key] + np.dot(z_row, w_k))
                fallback_used = artifact.regime_fallback_flags.get(lbl_key, False)
            else:
                fallback_used = True
                w_u = np.asarray(
                    [artifact.coefficients[fid] for fid in artifact.metadata.feature_ids],
                    dtype=np.float64,
                )
                pred_val = float(artifact.intercept + np.dot(z_row, w_u))
        if artifact.config.target_spec.family == TargetFamily.FWD_REALIZED_VOL:
            vf = artifact.config.target_spec.variance_floor
            if artifact.metadata.target_unit == TargetUnit.ANNUALIZED_VOLATILITY:
                pred_val = max(pred_val, math.sqrt(vf))
            elif artifact.metadata.target_unit == TargetUnit.ANNUALIZED_VARIANCE:
                pred_val = max(pred_val, vf)
            elif artifact.metadata.target_unit == TargetUnit.LOG_VARIANCE:
                pred_val = max(pred_val, math.log(vf))

    if not math.isfinite(pred_val):
        raise ForecastInferenceError("Linear model prediction produced non-finite value.")

    return ForecastOutput(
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
        point_prediction=pred_val,
        prediction_unit=artifact.metadata.target_unit,
        regime_context_label=reg_lbl,
        regime_inference_status=reg_st,
        provenance=_make_prov(reg_fallback=fallback_used),
    )


def predict_linear_series(
    artifact: FittedForecastArtifact,
    feature_vectors: Sequence[FeatureVector],
    *,
    regime_results: Sequence[RegimeInferenceResult | None] | None = None,
    enforce_causal_training_boundary: bool = True,
) -> ForecastSeries:
    """Execute deterministic causal linear inference across ordered FeatureVectors."""
    if not feature_vectors:
        raise ForecastValidationError("predict_linear_series requires >= 1 FeatureVector.")
    if regime_results is not None and len(regime_results) != len(feature_vectors):
        raise ForecastValidationError(
            "regime_results length must match feature_vectors length when supplied."
        )
    outputs = [
        predict_linear_step(
            artifact,
            feature_vectors[i],
            regime_result=regime_results[i] if regime_results is not None else None,
            enforce_causal_training_boundary=enforce_causal_training_boundary,
        )
        for i in range(len(feature_vectors))
    ]
    return ForecastSeries.from_outputs(artifact=artifact, outputs=outputs)
