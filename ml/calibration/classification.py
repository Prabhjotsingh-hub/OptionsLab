"""Classification probability calibration (Identity, Sigmoid/Platt, Isotonic PAV)."""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError as PydanticValidationError

from ml.calibration.enums import (
    CalibrationAvailabilityStatus,
    ClassificationCalibrationMethod,
)
from ml.calibration.exceptions import (
    CalibrationFitError,
    CalibrationPersistenceError,
    CalibrationSchemaMismatchError,
    CalibrationValidationError,
)
from ml.calibration.models import (
    CALIBRATION_ARTIFACT_SCHEMA_VERSION,
    DEFAULT_CALIBRATION_RANDOM_SEED,
    DEFAULT_PROBABILITY_CLIP_EPS,
    MAX_ISOTONIC_BLOCKS,
    CalibrationPartitionMetadata,
    FittedClassificationCalibrator,
    IsotonicCalibrationBlock,
    IsotonicCalibratorParameters,
    SigmoidPlattParameters,
    validate_calibration_float,
)
from ml.calibration.provenance import canonical_calibration_json_dumps, compute_calibration_sha256
from ml.forecasting.models import FittedForecastModelMetadata
from ml.targets.enums import TargetUnit

__all__ = [
    "apply_classification_calibration_batch",
    "apply_classification_calibration_step",
    "fit_classification_calibrator",
    "load_classification_calibrator_json",
    "serialize_classification_calibrator_json",
]

_TIE_TOL: float = 1e-12


def _stable_sigmoid(eta: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(eta, -500.0, 500.0)
    out = np.empty_like(clipped, dtype=np.float64)
    pos = clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-clipped[pos]))
    exp_neg = np.exp(clipped[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _stable_sigmoid_scalar(eta: float) -> float:
    clipped = min(max(eta, -500.0), 500.0)
    if clipped >= 0.0:
        return 1.0 / (1.0 + math.exp(-clipped))
    ex = math.exp(clipped)
    return ex / (1.0 + ex)


def _prob_to_logit(probs: NDArray[np.float64], clip_eps: float) -> NDArray[np.float64]:
    p_safe = np.clip(probs, clip_eps, 1.0 - clip_eps)
    return np.log(p_safe / (1.0 - p_safe))


def _fit_sigmoid_platt_params(
    probs: NDArray[np.float64],
    y_true: NDArray[np.float64],
    *,
    clip_eps: float,
    l2_reg: float,
    max_iter: int,
    tol: float,
    prior_smoothing: bool,
) -> SigmoidPlattParameters:
    n = int(probs.size)
    pos_cnt = int(np.sum(y_true == 1.0))
    neg_cnt = n - pos_cnt
    if prior_smoothing:
        t_pos = float(pos_cnt + 1) / float(pos_cnt + 2)
        t_neg = 1.0 / float(neg_cnt + 2)
        t_vec = np.where(y_true == 1.0, t_pos, t_neg).astype(np.float64)
    else:
        t_vec = y_true.astype(np.float64)

    z = _prob_to_logit(probs, clip_eps)
    p0 = min(max(float(np.mean(t_vec)), clip_eps), 1.0 - clip_eps)
    a = 1.0
    b = math.log(p0 / (1.0 - p0)) - float(np.mean(z))
    reg_norm = float(l2_reg) / float(n)

    def _obj(a_val: float, b_val: float) -> float:
        eta = a_val * z + b_val
        p_hat = np.clip(_stable_sigmoid(eta), 1e-15, 1.0 - 1e-15)
        nll = -float(np.mean(t_vec * np.log(p_hat) + (1.0 - t_vec) * np.log(1.0 - p_hat)))
        return nll + 0.5 * reg_norm * ((a_val - 1.0) ** 2)

    cur_loss = _obj(a, b)
    converged = False
    iters = 0
    grad_norm = math.inf

    for it in range(1, max_iter + 1):
        iters = it
        eta = a * z + b
        p_hat = _stable_sigmoid(eta)
        err = (p_hat - t_vec) / float(n)
        g_a = float(np.dot(err, z)) + reg_norm * (a - 1.0)
        g_b = float(np.sum(err))
        grad = np.asarray([g_a, g_b], dtype=np.float64)
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm <= tol:
            converged = True
            break

        w_h = np.maximum(p_hat * (1.0 - p_hat), 1e-12) / float(n)
        h_aa = float(np.dot(w_h, z * z)) + reg_norm + 1e-12
        h_ab = float(np.dot(w_h, z))
        h_bb = float(np.sum(w_h)) + 1e-12
        hess = np.asarray([[h_aa, h_ab], [h_ab, h_bb]], dtype=np.float64)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise CalibrationFitError(f"Platt Newton step solve failed: {exc}") from exc

        step_size = 1.0
        accepted = False
        for _ in range(25):
            cand_a = a - step_size * float(step[0])
            cand_b = b - step_size * float(step[1])
            cand_loss = _obj(cand_a, cand_b)
            if math.isfinite(cand_loss) and cand_loss <= cur_loss + 1e-12:
                a, b, cur_loss = cand_a, cand_b, cand_loss
                accepted = True
                break
            step_size *= 0.5
        if not accepted:
            break

    # Final post-loop gradient check
    eta_f = a * z + b
    p_f = _stable_sigmoid(eta_f)
    err_f = (p_f - t_vec) / float(n)
    grad_norm = float(
        max(
            abs(float(np.dot(err_f, z)) + reg_norm * (a - 1.0)),
            abs(float(np.sum(err_f))),
        )
    )
    if grad_norm <= tol:
        converged = True

    if not math.isfinite(a) or not math.isfinite(b) or not math.isfinite(grad_norm):
        raise CalibrationFitError("Sigmoid Platt optimization yielded non-finite parameters.")

    return SigmoidPlattParameters(
        slope_a=float(a),
        intercept_b=float(b),
        use_logit_input=True,
        l2_regularization=l2_reg,
        prior_smoothing_applied=prior_smoothing,
        converged=converged,
        iterations=iters,
        grad_norm=float(grad_norm),
        clip_eps=clip_eps,
        non_positive_slope_warning=(a <= 0.0),
    )


def _fit_isotonic_pav_params(
    probs: NDArray[np.float64],
    y_true: NDArray[np.float64],
    *,
    clip_eps: float,
) -> IsotonicCalibratorParameters:
    order = np.argsort(probs, kind="mergesort")
    p_sorted = probs[order]
    y_sorted = y_true[order]

    # Step 1: Deterministic exact-tie grouping so ties cannot split across blocks
    blocks: list[list[float]] = []  # [min_p, max_p, count, y_sum]
    cur_min = float(p_sorted[0])
    cur_max = cur_min
    cur_cnt = 1.0
    cur_sum = float(y_sorted[0])

    for i in range(1, p_sorted.size):
        pi = float(p_sorted[i])
        yi = float(y_sorted[i])
        if pi - cur_max <= _TIE_TOL:
            cur_max = pi
            cur_cnt += 1.0
            cur_sum += yi
        else:
            blocks.append([cur_min, cur_max, cur_cnt, cur_sum])
            cur_min = pi
            cur_max = pi
            cur_cnt = 1.0
            cur_sum = yi
    blocks.append([cur_min, cur_max, cur_cnt, cur_sum])
    distinct_cnt = len(blocks)

    # Step 2: Pool Adjacent Violators enforcing non-decreasing block means
    pav: list[list[float]] = []
    for blk in blocks:
        pav.append(blk)
        while len(pav) >= 2:
            prev = pav[-2]
            curr = pav[-1]
            prev_val = prev[3] / prev[2]
            curr_val = curr[3] / curr[2]
            if prev_val > curr_val + 1e-15:
                merged = [prev[0], curr[1], prev[2] + curr[2], prev[3] + curr[3]]
                pav.pop()
                pav.pop()
                pav.append(merged)
            else:
                break

    if len(pav) > MAX_ISOTONIC_BLOCKS:
        raise CalibrationFitError(
            f"Isotonic PAV produced {len(pav)} blocks (> MAX_ISOTONIC_BLOCKS="
            f"{MAX_ISOTONIC_BLOCKS})."
        )

    out_blocks: list[IsotonicCalibrationBlock] = []
    for idx, grp in enumerate(pav):
        raw_p = grp[3] / grp[2]
        bounded_p = min(max(raw_p, clip_eps), 1.0 - clip_eps)
        out_blocks.append(
            IsotonicCalibrationBlock(
                block_index=idx,
                min_score=min(max(grp[0], 0.0), 1.0),
                max_score=min(max(grp[1], 0.0), 1.0),
                calibrated_probability=bounded_p,
                sample_count=round(grp[2]),
                positive_weight=max(0.0, grp[3]),
            )
        )

    return IsotonicCalibratorParameters(
        blocks=tuple(out_blocks),
        clip_eps=clip_eps,
        total_samples=int(probs.size),
        distinct_input_scores=distinct_cnt,
    )


def _apply_isotonic_scalar(params: IsotonicCalibratorParameters, raw_p: float) -> float:
    blocks = params.blocks
    if raw_p <= blocks[0].max_score:
        return blocks[0].calibrated_probability
    if raw_p >= blocks[-1].min_score:
        return blocks[-1].calibrated_probability

    max_scores = [b.max_score for b in blocks]
    idx = bisect_right(max_scores, raw_p)
    if idx <= 0:
        return blocks[0].calibrated_probability
    if idx >= len(blocks):
        return blocks[-1].calibrated_probability

    right_blk = blocks[idx]
    if raw_p >= right_blk.min_score:
        return right_blk.calibrated_probability

    left_blk = blocks[idx - 1]
    span = right_blk.min_score - left_blk.max_score
    if span <= 1e-15:
        return right_blk.calibrated_probability
    weight = (raw_p - left_blk.max_score) / span
    interp = left_blk.calibrated_probability + weight * (
        right_blk.calibrated_probability - left_blk.calibrated_probability
    )
    return min(max(interp, params.clip_eps), 1.0 - params.clip_eps)


def fit_classification_calibrator(
    *,
    raw_probabilities: Sequence[float],
    true_labels: Sequence[float],
    model_metadata: FittedForecastModelMetadata,
    partition_metadata: CalibrationPartitionMetadata,
    method: ClassificationCalibrationMethod,
    calibrator_role_label: str = "UNCONDITIONAL",
    min_samples: int | None = None,
    min_minority_class: int | None = None,
    min_distinct_scores: int = 5,
    clip_eps: float = DEFAULT_PROBABILITY_CLIP_EPS,
    platt_l2_reg: float = 1e-4,
    platt_max_iter: int = 200,
    platt_tol: float = 1e-9,
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED,
) -> FittedClassificationCalibrator:
    """Fit an immutable classification calibrator (`IDENTITY`, `SIGMOID_PLATT`, or `ISOTONIC_PAV`).

    Returns an explicit typed unavailable artifact (`status != AVAILABLE`) rather than
    fabricating parameters when sample size, minority-class support, or score variation
    is insufficient.
    """
    if model_metadata.target_unit != TargetUnit.BINARY_CLASS:
        raise CalibrationSchemaMismatchError(
            "Classification calibration requires BINARY_CLASS; "
            f"got {model_metadata.target_unit.value}."
        )
    if partition_metadata.target_spec.target_id != model_metadata.target_id:
        raise CalibrationSchemaMismatchError(
            f"Partition target '{partition_metadata.target_spec.target_id}' mismatches "
            f"model '{model_metadata.target_id}'."
        )
    if partition_metadata.target_spec.version != model_metadata.target_version:
        raise CalibrationSchemaMismatchError("Partition target version mismatches model metadata.")
    if partition_metadata.base_artifact_id != model_metadata.artifact_id:
        raise CalibrationSchemaMismatchError(
            "Partition base_artifact_id mismatches model metadata."
        )

    if len(raw_probabilities) != len(true_labels):
        raise CalibrationValidationError("raw_probabilities length must match true_labels length.")
    if partition_metadata.sample_count != len(raw_probabilities):
        raise CalibrationValidationError(
            f"partition_metadata.sample_count ({partition_metadata.sample_count}) mismatches "
            f"raw_probabilities length ({len(raw_probabilities)})."
        )

    eff_min_samples = (
        min_samples
        if min_samples is not None
        else (60 if method == ClassificationCalibrationMethod.ISOTONIC_PAV else 20)
    )
    eff_min_minority = (
        min_minority_class
        if min_minority_class is not None
        else (10 if method == ClassificationCalibrationMethod.ISOTONIC_PAV else 5)
    )

    p_clean = [validate_calibration_float(p, "raw_probability") for p in raw_probabilities]
    for idx, p in enumerate(p_clean):
        if not (0.0 <= p <= 1.0):
            raise CalibrationValidationError(
                f"raw_probabilities[{idx}]={p} must lie in [0.0, 1.0]."
            )
    y_clean = [validate_calibration_float(y, "true_label") for y in true_labels]
    for idx, y in enumerate(y_clean):
        if y not in (0.0, 1.0):
            raise CalibrationValidationError(f"true_labels[{idx}]={y} must be binary 0.0 or 1.0.")

    p_arr = np.asarray(p_clean, dtype=np.float64)
    y_arr = np.asarray(y_clean, dtype=np.float64)
    n = int(p_arr.size)

    def _build_artifact(
        *,
        status: CalibrationAvailabilityStatus,
        reason: str | None = None,
        sig: SigmoidPlattParameters | None = None,
        iso: IsotonicCalibratorParameters | None = None,
    ) -> FittedClassificationCalibrator:
        chk = compute_calibration_sha256(
            {
                "schema": CALIBRATION_ARTIFACT_SCHEMA_VERSION,
                "role": calibrator_role_label,
                "base_art": model_metadata.artifact_id,
                "part_chk": partition_metadata.partition_checksum_sha256,
                "method": method.value,
                "status": status.value,
                "sig": sig.model_dump(mode="json") if sig is not None else None,
                "iso": iso.model_dump(mode="json") if iso is not None else None,
            }
        )
        art_id = f"cal_cls_{method.value.lower()}_{chk[:16]}"
        return FittedClassificationCalibrator(
            schema_version=CALIBRATION_ARTIFACT_SCHEMA_VERSION,
            artifact_id=art_id,
            calibrator_role_label=calibrator_role_label,
            canonical_instrument_id=model_metadata.canonical_instrument_id,
            model_id=model_metadata.model_id,
            model_family=model_metadata.model_family,
            model_version=model_metadata.model_version,
            base_artifact_id=model_metadata.artifact_id,
            target_spec=partition_metadata.target_spec,
            feature_ids=model_metadata.feature_ids,
            feature_versions=model_metadata.feature_versions,
            method=method,
            status=status,
            reason=reason,
            partition_metadata=partition_metadata,
            sigmoid_params=sig,
            isotonic_params=iso,
            random_seed=random_seed,
            artifact_checksum_sha256=chk,
        )

    if method == ClassificationCalibrationMethod.IDENTITY:
        if n == 0:
            return _build_artifact(
                status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
                reason="IDENTITY calibration requires at least 1 observation.",
            )
        return _build_artifact(
            status=CalibrationAvailabilityStatus.AVAILABLE,
            reason="Identity calibration baseline preserves raw classifier probabilities verbatim.",
        )

    if n < eff_min_samples:
        return _build_artifact(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
            reason=(
                f"{method.value} requires >= {eff_min_samples} calibration observations; "
                f"received {n}."
            ),
        )

    pos_cnt = int(np.sum(y_arr == 1.0))
    neg_cnt = n - pos_cnt
    if pos_cnt == 0 or neg_cnt == 0:
        return _build_artifact(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_SINGLE_CLASS,
            reason=f"{method.value} calibration partition contains only a single class.",
        )
    if min(pos_cnt, neg_cnt) < eff_min_minority:
        return _build_artifact(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
            reason=(
                f"{method.value} requires minority class count >= {eff_min_minority}; "
                f"found pos={pos_cnt}, neg={neg_cnt}."
            ),
        )

    z_arr = _prob_to_logit(p_arr, clip_eps)
    if float(np.std(z_arr)) < 1e-12:
        return _build_artifact(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_DEGENERATE_SCORES,
            reason=f"{method.value} cannot fit degenerate constant input probabilities.",
        )

    if method == ClassificationCalibrationMethod.SIGMOID_PLATT:
        sig = _fit_sigmoid_platt_params(
            p_arr,
            y_arr,
            clip_eps=clip_eps,
            l2_reg=platt_l2_reg,
            max_iter=platt_max_iter,
            tol=platt_tol,
            prior_smoothing=True,
        )
        return _build_artifact(status=CalibrationAvailabilityStatus.AVAILABLE, sig=sig)

    # ISOTONIC_PAV
    rounded_distinct = len({round(float(x), 10) for x in p_arr})
    if rounded_distinct < min_distinct_scores:
        return _build_artifact(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_DEGENERATE_SCORES,
            reason=(
                f"ISOTONIC_PAV requires >= {min_distinct_scores} distinct score levels to avoid "
                f"step overfitting; found {rounded_distinct}."
            ),
        )
    iso = _fit_isotonic_pav_params(p_arr, y_arr, clip_eps=clip_eps)
    return _build_artifact(status=CalibrationAvailabilityStatus.AVAILABLE, iso=iso)


def apply_classification_calibration_step(
    calibrator: FittedClassificationCalibrator,
    raw_probability: float,
) -> tuple[float | None, CalibrationAvailabilityStatus, str | None]:
    """Map one raw probability through a frozen classification calibrator artifact."""
    p = validate_calibration_float(raw_probability, "raw_probability")
    if not (0.0 <= p <= 1.0):
        raise CalibrationValidationError(f"raw_probability ({p}) must lie in [0.0, 1.0].")
    if calibrator.status != CalibrationAvailabilityStatus.AVAILABLE:
        return None, calibrator.status, calibrator.reason

    if calibrator.method == ClassificationCalibrationMethod.IDENTITY:
        return p, CalibrationAvailabilityStatus.AVAILABLE, calibrator.reason

    if calibrator.method == ClassificationCalibrationMethod.SIGMOID_PLATT:
        assert calibrator.sigmoid_params is not None
        sp = calibrator.sigmoid_params
        p_clip = min(max(p, sp.clip_eps), 1.0 - sp.clip_eps)
        score = math.log(p_clip / (1.0 - p_clip)) if sp.use_logit_input else p_clip
        cal_p = _stable_sigmoid_scalar(sp.slope_a * score + sp.intercept_b)
        bounded = min(max(cal_p, sp.clip_eps), 1.0 - sp.clip_eps)
        return bounded, CalibrationAvailabilityStatus.AVAILABLE, None

    assert calibrator.isotonic_params is not None
    return (
        _apply_isotonic_scalar(calibrator.isotonic_params, p),
        CalibrationAvailabilityStatus.AVAILABLE,
        None,
    )


def apply_classification_calibration_batch(
    calibrator: FittedClassificationCalibrator,
    raw_probabilities: Sequence[float],
) -> tuple[float, ...]:
    """Apply an AVAILABLE classification calibrator across a sequence of probabilities."""
    if calibrator.status != CalibrationAvailabilityStatus.AVAILABLE:
        raise CalibrationFitError(
            f"Cannot batch-calibrate with unavailable calibrator status {calibrator.status.value}: "
            f"{calibrator.reason}"
        )
    out: list[float] = []
    for p in raw_probabilities:
        cal_p, st, rsn = apply_classification_calibration_step(calibrator, p)
        if cal_p is None:
            raise CalibrationFitError(f"Calibration failed with status {st.value}: {rsn}")
        out.append(cal_p)
    return tuple(out)


def serialize_classification_calibrator_json(
    calibrator: FittedClassificationCalibrator,
) -> str:
    """Serialize frozen classifier calibrator deterministically to JSON (no pickle)."""
    return canonical_calibration_json_dumps(calibrator.model_dump(mode="json"))


def load_classification_calibrator_json(
    raw_json: str,
) -> FittedClassificationCalibrator:
    """Deserialize JSON artifact and verify schema version & SHA-256 checksum."""
    try:
        loaded = json.loads(raw_json)
        art = FittedClassificationCalibrator.model_validate(loaded)
    except (json.JSONDecodeError, PydanticValidationError) as exc:
        raise CalibrationPersistenceError(
            f"Invalid classification calibrator JSON payload: {exc}"
        ) from exc

    expected = compute_calibration_sha256(
        {
            "schema": art.schema_version,
            "role": art.calibrator_role_label,
            "base_art": art.base_artifact_id,
            "part_chk": art.partition_metadata.partition_checksum_sha256,
            "method": art.method.value,
            "status": art.status.value,
            "sig": art.sigmoid_params.model_dump(mode="json")
            if art.sigmoid_params is not None
            else None,
            "iso": art.isotonic_params.model_dump(mode="json")
            if art.isotonic_params is not None
            else None,
        }
    )
    if art.artifact_checksum_sha256 != expected:
        raise CalibrationPersistenceError("Classification calibrator SHA-256 verification failed.")
    return art
