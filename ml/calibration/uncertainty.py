"""Regression predictive uncertainty intervals, conformal scaling & model disagreement."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

import numpy as np
from pydantic import ValidationError as PydanticValidationError

from ml.calibration.enums import (
    CalibrationAvailabilityStatus,
    RegressionUncertaintyMethod,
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
    MAX_ENSEMBLE_MEMBERS,
    CalibrationPartitionMetadata,
    FittedIntervalCalibrator,
    ModelDisagreementEstimate,
    PredictionIntervalOutput,
    validate_calibration_float,
)
from ml.calibration.provenance import canonical_calibration_json_dumps, compute_calibration_sha256
from ml.forecasting.enums import ForecastStatus
from ml.forecasting.models import FittedForecastModelMetadata, ForecastOutput
from ml.targets.enums import TargetUnit

__all__ = [
    "apply_interval_calibration_step",
    "compute_model_disagreement",
    "fit_interval_calibrator",
    "load_interval_calibrator_json",
    "serialize_interval_calibrator_json",
]

_ASSUMPTION_NOTES: dict[RegressionUncertaintyMethod, str] = {
    RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_SYMMETRIC: (
        "Symmetric empirical quantile of historical |y - y_hat| residuals over a chronological "
        "calibration window. Assumes residual scale stability and does NOT guarantee future "
        "coverage under regime shifts or non-stationary volatility clustering."
    ),
    RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE: (
        "Asymmetric empirical lower/upper quantiles of signed historical residuals (y - y_hat). "
        "Captures calibration residual skewness and bias; NOT conditional quantile regression "
        "and NOT a guarantee of future finite-sample coverage."
    ),
    RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC: (
        "Split-conformal rank ceil((n + 1) * nominal_coverage) over historical |y - y_hat|. "
        "Ordinary finite-sample marginal coverage theorems assume exchangeability, which "
        "does NOT strictly hold for serially dependent financial time series."
    ),
    RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED: (
        "Locally-weighted split-conformal quantile of |y - y_hat| / max(scale, floor) using "
        "strictly causal scale estimates. Finite-sample guarantees assume exchangeability and "
        "do NOT strictly hold for non-exchangeable time-series regimes."
    ),
}

_DISAGREEMENT_NOTE: str = (
    "Ensemble disagreement measures cross-model dispersion across shared-horizon predictions; "
    "it is NOT calibrated predictive uncertainty or an exact epistemic-vs-aleatoric "
    "decomposition, and members trained on shared features exhibit correlated errors."
)


def fit_interval_calibrator(
    *,
    raw_predictions: Sequence[float],
    true_targets: Sequence[float],
    model_metadata: FittedForecastModelMetadata,
    partition_metadata: CalibrationPartitionMetadata,
    method: RegressionUncertaintyMethod,
    nominal_coverage: float = 0.90,
    calibrator_role_label: str = "UNCONDITIONAL",
    local_scales: Sequence[float] | None = None,
    residual_scale_floor: float = 1e-8,
    min_samples: int = 20,
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED,
) -> FittedIntervalCalibrator:
    """Fit frozen chronological regression uncertainty interval calibrator."""
    if model_metadata.target_unit == TargetUnit.BINARY_CLASS:
        raise CalibrationSchemaMismatchError(
            "Regression interval calibration forbids BINARY_CLASS targets."
        )
    if partition_metadata.target_spec.target_id != model_metadata.target_id:
        raise CalibrationSchemaMismatchError(
            "Partition target_id mismatches model_metadata.target_id."
        )
    if partition_metadata.target_spec.version != model_metadata.target_version:
        raise CalibrationSchemaMismatchError(
            "Partition target_version mismatches model_metadata.target_version."
        )
    if partition_metadata.base_artifact_id != model_metadata.artifact_id:
        raise CalibrationSchemaMismatchError(
            "Partition base_artifact_id mismatches model metadata."
        )
    if len(raw_predictions) != len(true_targets):
        raise CalibrationValidationError("raw_predictions length must equal true_targets length.")
    if partition_metadata.sample_count != len(raw_predictions):
        raise CalibrationValidationError(
            f"partition_metadata.sample_count ({partition_metadata.sample_count}) mismatches "
            f"raw_predictions length ({len(raw_predictions)})."
        )

    cov = validate_calibration_float(nominal_coverage, "nominal_coverage", positive=True)
    if not (0.05 <= cov <= 0.999):
        raise CalibrationValidationError(f"nominal_coverage ({cov}) must lie in [0.05, 0.999].")
    scale_floor = validate_calibration_float(
        residual_scale_floor, "residual_scale_floor", positive=True
    )

    p_clean = [validate_calibration_float(x, "raw_prediction") for x in raw_predictions]
    y_clean = [validate_calibration_float(y, "true_target") for y in true_targets]
    n = len(p_clean)

    scales_arr = None
    if method == RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED:
        if local_scales is None:
            raise CalibrationValidationError(
                "SPLIT_CONFORMAL_LOCALLY_WEIGHTED requires causal local_scales."
            )
        if len(local_scales) != n:
            raise CalibrationValidationError("local_scales length must equal raw_predictions.")
        scales_clean = [
            validate_calibration_float(s, "local_scale", positive=True) for s in local_scales
        ]
        scales_arr = np.maximum(np.asarray(scales_clean, dtype=np.float64), scale_floor)

    def _build_art(
        *,
        status: CalibrationAvailabilityStatus,
        reason: str | None = None,
        low_off: float | None = None,
        hi_off: float | None = None,
        sym_hw: float | None = None,
        r_mean: float | None = None,
        r_std: float | None = None,
        r_mad: float | None = None,
    ) -> FittedIntervalCalibrator:
        central = method != RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE
        chk = compute_calibration_sha256(
            {
                "schema": CALIBRATION_ARTIFACT_SCHEMA_VERSION,
                "role": calibrator_role_label,
                "base_art": model_metadata.artifact_id,
                "part_chk": partition_metadata.partition_checksum_sha256,
                "method": method.value,
                "cov": repr(cov),
                "status": status.value,
                "low": repr(low_off) if low_off is not None else None,
                "hi": repr(hi_off) if hi_off is not None else None,
                "hw": repr(sym_hw) if sym_hw is not None else None,
            }
        )
        art_id = f"cal_int_{method.value.lower()}_{chk[:16]}"
        return FittedIntervalCalibrator(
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
            nominal_coverage=cov,
            requires_central_containment=central,
            lower_quantile_offset=low_off,
            upper_quantile_offset=hi_off,
            symmetric_half_width=sym_hw,
            residual_scale_floor=scale_floor,
            empirical_residual_mean=r_mean,
            empirical_residual_std=r_std,
            empirical_residual_mad=r_mad,
            partition_metadata=partition_metadata,
            assumptions_disclosure=_ASSUMPTION_NOTES[method],
            random_seed=random_seed,
            artifact_checksum_sha256=chk,
        )

    if n < min_samples:
        return _build_art(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
            reason=(
                f"{method.value} requires >= {min_samples} calibration observations; received {n}."
            ),
        )

    p_arr = np.asarray(p_clean, dtype=np.float64)
    y_arr = np.asarray(y_clean, dtype=np.float64)
    res = y_arr - p_arr
    r_mean = float(np.mean(res))
    r_std = float(np.std(res, ddof=1)) if n >= 2 else 0.0
    r_med = float(np.median(res))
    r_mad = float(np.median(np.abs(res - r_med)))

    alpha = 1.0 - cov
    if method == RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_SYMMETRIC:
        hw = float(np.quantile(np.abs(res), cov, method="linear"))
        return _build_art(
            status=CalibrationAvailabilityStatus.AVAILABLE,
            sym_hw=max(0.0, hw),
            r_mean=r_mean,
            r_std=r_std,
            r_mad=r_mad,
        )

    if method == RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE:
        q_lo = float(np.quantile(res, alpha / 2.0, method="linear"))
        q_hi = float(np.quantile(res, 1.0 - alpha / 2.0, method="linear"))
        if q_hi < q_lo:
            raise CalibrationFitError("Empirical quantile inversion violation detected.")
        return _build_art(
            status=CalibrationAvailabilityStatus.AVAILABLE,
            low_off=q_lo,
            hi_off=q_hi,
            r_mean=r_mean,
            r_std=r_std,
            r_mad=r_mad,
        )

    # Split-conformal finite-sample rank ceil((n + 1) * nominal_coverage)
    rank_k = math.ceil((n + 1) * cov)
    if rank_k > n:
        return _build_art(
            status=CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA,
            reason=(
                f"{method.value} finite-sample rank ceil(({n} + 1) * {cov:.4f})={rank_k} > {n}; "
                "need more calibration samples for requested nominal coverage."
            ),
            r_mean=r_mean,
            r_std=r_std,
            r_mad=r_mad,
        )

    if method == RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC:
        scores = np.abs(res)
    else:
        assert scales_arr is not None
        scores = np.abs(res) / scales_arr
    sorted_scores = np.sort(scores)
    q_conf = float(sorted_scores[rank_k - 1])
    return _build_art(
        status=CalibrationAvailabilityStatus.AVAILABLE,
        sym_hw=max(0.0, q_conf),
        r_mean=r_mean,
        r_std=r_std,
        r_mad=r_mad,
    )


def apply_interval_calibration_step(
    calibrator: FittedIntervalCalibrator,
    raw_output: ForecastOutput,
    *,
    local_scale: float | None = None,
) -> tuple[PredictionIntervalOutput | None, CalibrationAvailabilityStatus, str | None]:
    """Attach a validated prediction interval onto a causal regression `ForecastOutput`."""
    if raw_output.target_id != calibrator.target_spec.target_id:
        raise CalibrationSchemaMismatchError(
            f"Forecast target '{raw_output.target_id}' mismatches interval calibrator "
            f"'{calibrator.target_spec.target_id}'."
        )
    if raw_output.target_version != calibrator.target_spec.version:
        raise CalibrationSchemaMismatchError("Forecast target_version mismatches calibrator.")
    if raw_output.horizon_bars != calibrator.target_spec.horizon_bars:
        raise CalibrationSchemaMismatchError("Forecast horizon_bars mismatches calibrator.")
    if raw_output.prediction_unit != calibrator.target_spec.unit:
        raise CalibrationSchemaMismatchError("Forecast prediction_unit mismatches calibrator.")
    if raw_output.model_id != calibrator.model_id:
        raise CalibrationSchemaMismatchError("Forecast model_id mismatches interval calibrator.")
    if raw_output.artifact_id != calibrator.base_artifact_id:
        raise CalibrationSchemaMismatchError("Forecast artifact_id mismatches interval calibrator.")

    if raw_output.status != ForecastStatus.VALID or raw_output.point_prediction is None:
        return (
            None,
            CalibrationAvailabilityStatus.ABSTAINED_RAW_FORECAST,
            "Raw forecast abstained/blocked; no prediction interval produced.",
        )

    if calibrator.status != CalibrationAvailabilityStatus.AVAILABLE:
        return None, calibrator.status, calibrator.reason

    y_hat = validate_calibration_float(raw_output.point_prediction, "point_prediction")
    if calibrator.method == RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE:
        assert calibrator.lower_quantile_offset is not None
        assert calibrator.upper_quantile_offset is not None
        lo = y_hat + calibrator.lower_quantile_offset
        hi = y_hat + calibrator.upper_quantile_offset
    elif calibrator.method == RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED:
        if local_scale is None:
            raise CalibrationValidationError(
                "SPLIT_CONFORMAL_LOCALLY_WEIGHTED inference requires positive causal local_scale."
            )
        sc = max(
            validate_calibration_float(local_scale, "local_scale", positive=True),
            calibrator.residual_scale_floor,
        )
        assert calibrator.symmetric_half_width is not None
        hw = calibrator.symmetric_half_width * sc
        lo = y_hat - hw
        hi = y_hat + hw
    else:
        assert calibrator.symmetric_half_width is not None
        hw = calibrator.symmetric_half_width
        lo = y_hat - hw
        hi = y_hat + hw

    interval = PredictionIntervalOutput(
        nominal_coverage=calibrator.nominal_coverage,
        point_prediction=y_hat,
        lower_bound=lo,
        upper_bound=hi,
        interval_width=hi - lo,
        requires_central_containment=calibrator.requires_central_containment,
        method=calibrator.method,
        calibration_artifact_id=calibrator.artifact_id,
        calibrator_role_label=calibrator.calibrator_role_label,
        model_id=raw_output.model_id,
        model_version=raw_output.model_version,
        target_id=raw_output.target_id,
        target_version=raw_output.target_version,
        horizon_bars=raw_output.horizon_bars,
        prediction_unit=raw_output.prediction_unit,
        calibration_start_utc=calibrator.partition_metadata.calibration_start_utc,
        calibration_end_utc=calibrator.partition_metadata.calibration_end_utc,
        calibration_sample_count=calibrator.partition_metadata.sample_count,
        source_data_origins=calibrator.partition_metadata.source_data_origins,
        is_synthetic_source=calibrator.partition_metadata.is_synthetic_source,
        status=CalibrationAvailabilityStatus.AVAILABLE,
        assumptions_disclosure=calibrator.assumptions_disclosure,
    )
    return interval, CalibrationAvailabilityStatus.AVAILABLE, None


def compute_model_disagreement(
    member_outputs: Sequence[ForecastOutput],
) -> ModelDisagreementEstimate:
    """Compute cross-model dispersion separately from calibrated predictive uncertainty."""
    if len(member_outputs) < 2 or len(member_outputs) > MAX_ENSEMBLE_MEMBERS:
        raise CalibrationValidationError(
            f"compute_model_disagreement requires [2, {MAX_ENSEMBLE_MEMBERS}] members."
        )
    ref = member_outputs[0]
    seen_models: set[str] = set()
    pred_map: dict[str, float] = {}
    art_ids: list[str] = []
    vals: list[float] = []

    for out in member_outputs:
        if out.canonical_instrument_id != ref.canonical_instrument_id:
            raise CalibrationSchemaMismatchError("Ensemble members mismatch instrument ID.")
        if out.target_id != ref.target_id or out.target_version != ref.target_version:
            raise CalibrationSchemaMismatchError("Ensemble members mismatch target specification.")
        if out.horizon_bars != ref.horizon_bars or out.prediction_unit != ref.prediction_unit:
            raise CalibrationSchemaMismatchError("Ensemble members mismatch horizon or unit.")
        if out.issue_timestamp_utc != ref.issue_timestamp_utc:
            raise CalibrationSchemaMismatchError("Ensemble members mismatch issue_timestamp_utc.")
        if out.model_id in seen_models:
            raise CalibrationValidationError(
                f"Duplicate ensemble member model_id '{out.model_id}'."
            )
        if out.status != ForecastStatus.VALID or out.point_prediction is None:
            raise CalibrationValidationError(
                f"Ensemble member '{out.model_id}' lacks valid point_prediction."
            )
        seen_models.add(out.model_id)
        val = validate_calibration_float(out.point_prediction, f"{out.model_id}.point_prediction")
        pred_map[out.model_id] = val
        art_ids.append(out.artifact_id)
        vals.append(val)

    arr = np.asarray(vals, dtype=np.float64)
    q75, q25 = np.quantile(arr, [0.75, 0.25], method="linear")
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    return ModelDisagreementEstimate(
        issue_timestamp_utc=ref.issue_timestamp_utc,
        target_id=ref.target_id,
        target_version=ref.target_version,
        horizon_bars=ref.horizon_bars,
        prediction_unit=ref.prediction_unit,
        member_model_ids=tuple(out.model_id for out in member_outputs),
        member_artifact_ids=tuple(art_ids),
        member_predictions=pred_map,
        member_count=len(member_outputs),
        mean_prediction=float(np.mean(arr)),
        median_prediction=float(np.median(arr)),
        sample_std=float(np.std(arr, ddof=1)),
        iqr_spread=max(0.0, float(q75 - q25)),
        min_max_range=max(0.0, max_v - min_v),
        max_pairwise_abs_diff=max(0.0, max_v - min_v),
        disagreement_interpretation_note=_DISAGREEMENT_NOTE,
    )


def serialize_interval_calibrator_json(calibrator: FittedIntervalCalibrator) -> str:
    """Serialize frozen interval calibrator deterministically to JSON (no pickle)."""
    return canonical_calibration_json_dumps(calibrator.model_dump(mode="json"))


def load_interval_calibrator_json(raw_json: str) -> FittedIntervalCalibrator:
    """Deserialize JSON interval calibrator and verify SHA-256 integrity."""
    try:
        loaded = json.loads(raw_json)
        art = FittedIntervalCalibrator.model_validate(loaded)
    except (json.JSONDecodeError, PydanticValidationError) as exc:
        raise CalibrationPersistenceError(
            f"Invalid interval calibrator JSON payload: {exc}"
        ) from exc

    expected = compute_calibration_sha256(
        {
            "schema": art.schema_version,
            "role": art.calibrator_role_label,
            "base_art": art.base_artifact_id,
            "part_chk": art.partition_metadata.partition_checksum_sha256,
            "method": art.method.value,
            "cov": repr(art.nominal_coverage),
            "status": art.status.value,
            "low": repr(art.lower_quantile_offset)
            if art.lower_quantile_offset is not None
            else None,
            "hi": repr(art.upper_quantile_offset)
            if art.upper_quantile_offset is not None
            else None,
            "hw": repr(art.symmetric_half_width) if art.symmetric_half_width is not None else None,
        }
    )
    if art.artifact_checksum_sha256 != expected:
        raise CalibrationPersistenceError("Interval calibrator SHA-256 verification failed.")
    return art
