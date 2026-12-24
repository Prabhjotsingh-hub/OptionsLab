"""Regime feature selection and strictly training-only preprocessing transforms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from ml.features.catalog import DEFAULT_FEATURE_CATALOG
from ml.features.enums import FeatureObservationStatus
from ml.features.models import FeatureSpecification, FeatureVector, validate_finite_float
from ml.regimes.enums import PreprocessingMethod
from ml.regimes.exceptions import (
    RegimeCausalityError,
    RegimeFitError,
    RegimeResourceLimitError,
    RegimeValidationError,
)
from ml.regimes.models import (
    MAX_REGIME_FEATURES,
    MAX_REGIME_SAMPLES,
    FittedPreprocessingArtifact,
    RegimePreprocessingConfig,
    _val_utc,
)
from ml.regimes.provenance import build_training_data_fingerprint, compute_regime_sha256

__all__ = [
    "DEFAULT_REGIME_FEATURE_IDS",
    "REGIME_FEATURE_RATIONALES",
    "apply_preprocessing",
    "default_regime_feature_specs",
    "extract_regime_feature_matrix",
    "fit_preprocessing_artifact",
]

DEFAULT_REGIME_FEATURE_IDS: tuple[str, ...] = (
    "vol_realized_ann_20p",
    "vol_ratio_5p_20p",
    "trend_ewma_ratio_12_26",
    "trend_efficiency_20p",
    "range_atr_rel_14p",
)

REGIME_FEATURE_RATIONALES: Mapping[str, str] = {
    "vol_realized_ann_20p": (
        "Medium-horizon uncentered annualized RV (20p); primary volatility-level axis."
    ),
    "vol_ratio_5p_20p": (
        "Short-to-medium RV ratio (5p/20p); captures acute volatility shock transitions."
    ),
    "trend_ewma_ratio_12_26": (
        "Causal fixed-window EWMA(12)/EWMA(26)-1 ratio; separates drift from flat chop."
    ),
    "trend_efficiency_20p": (
        "Kaufman efficiency ratio (20p) in [0, 1]; separates trends from choppy noise."
    ),
    "range_atr_rel_14p": (
        "Relative 14-period ATR (ATR/close); reflects intraday range and gap stress."
    ),
}


def default_regime_feature_specs(
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
) -> tuple[FeatureSpecification, ...]:
    """Return validated FeatureSpecification tuple from Phase 11.2 catalog."""
    if not feature_ids:
        raise RegimeValidationError("feature_ids must be non-empty.")
    return tuple(
        FeatureSpecification.from_definition(DEFAULT_FEATURE_CATALOG.resolve(fid))
        for fid in feature_ids
    )


def extract_feature_vector_availability_utc(vector: FeatureVector) -> datetime:
    """Return latest contributing available_at_utc across all observations in a FeatureVector."""
    avail_times = [
        obs.available_at_utc for obs in vector.observations if obs.available_at_utc is not None
    ]
    if not avail_times:
        return vector.prediction_timestamp_utc
    return max(avail_times)


def extract_regime_feature_matrix(
    vectors: Sequence[FeatureVector],
    *,
    feature_ids: Sequence[str],
    expected_feature_versions: Mapping[str, str] | None = None,
    max_features: int = MAX_REGIME_FEATURES,
) -> tuple[NDArray[np.float64], tuple[datetime, ...], tuple[datetime, ...], dict[str, str]]:
    """Extract chronologically validated `(N, D)` float64 feature matrix from FeatureVectors."""
    if isinstance(vectors, (str, bytes)) or not isinstance(vectors, Sequence):
        raise RegimeValidationError("vectors must be a sequence of FeatureVector.")
    if len(vectors) == 0:
        raise RegimeValidationError("Cannot extract feature matrix from empty vector sequence.")
    if len(vectors) > MAX_REGIME_SAMPLES:
        raise RegimeResourceLimitError(
            f"Sample count ({len(vectors)}) exceeds MAX_REGIME_SAMPLES ({MAX_REGIME_SAMPLES})."
        )
    if not feature_ids or len(feature_ids) > max_features:
        raise RegimeValidationError(f"feature_ids must contain 1..{max_features} unique entries.")
    fids = tuple(feature_ids)
    if len(set(fids)) != len(fids):
        raise RegimeValidationError("Duplicate feature_id requested for extraction.")

    instrument_id = vectors[0].canonical_instrument_id
    prev_pred_ts: datetime | None = None
    obs_timestamps: list[datetime] = []
    avail_timestamps: list[datetime] = []
    resolved_versions: dict[str, str] = {}
    rows: list[list[float]] = []

    for vec in vectors:
        if not isinstance(vec, FeatureVector):
            raise RegimeValidationError("Every item must be a FeatureVector.")
        if vec.canonical_instrument_id != instrument_id:
            raise RegimeValidationError(
                f"Mixed instruments: '{vec.canonical_instrument_id}' vs '{instrument_id}'."
            )
        if prev_pred_ts is not None and vec.prediction_timestamp_utc <= prev_pred_ts:
            raise RegimeCausalityError(
                "FeatureVectors must have strictly increasing prediction_timestamp_utc."
            )
        prev_pred_ts = vec.prediction_timestamp_utc

        row: list[float] = []
        row_avail: list[datetime] = []
        row_obs: list[datetime] = []
        for fid in fids:
            try:
                obs = vec.get(fid)
            except Exception as exc:
                raise RegimeValidationError(
                    f"Feature '{fid}' missing at {vec.prediction_timestamp_utc.isoformat()}."
                ) from exc
            if obs.status != FeatureObservationStatus.VALID or obs.value is None:
                raise RegimeValidationError(
                    f"Feature '{fid}' has status {obs.status.value} (requires VALID) at "
                    f"{vec.prediction_timestamp_utc.isoformat()}."
                )
            if obs.available_at_utc is None or obs.observation_timestamp_utc is None:
                raise RegimeCausalityError(f"Feature '{fid}' missing causal timestamps.")
            if obs.available_at_utc > vec.prediction_timestamp_utc:
                raise RegimeCausalityError(
                    f"Feature '{fid}' available_at_utc exceeds prediction_timestamp_utc."
                )
            if expected_feature_versions is not None:
                exp_v = expected_feature_versions.get(fid)
                if exp_v is not None and obs.version != exp_v:
                    raise RegimeValidationError(
                        f"Feature '{fid}' version '{obs.version}' mismatches expected '{exp_v}'."
                    )
            if fid not in resolved_versions:
                resolved_versions[fid] = obs.version
            elif resolved_versions[fid] != obs.version:
                raise RegimeValidationError(f"Inconsistent versions observed for feature '{fid}'.")

            row.append(validate_finite_float(obs.value, f"{fid}"))
            row_avail.append(obs.available_at_utc)
            row_obs.append(obs.observation_timestamp_utc)

        rows.append(row)
        obs_timestamps.append(max(row_obs))
        avail_timestamps.append(max(row_avail))

    mat = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise RegimeValidationError("Extracted feature matrix contains non-finite values.")
    return mat, tuple(obs_timestamps), tuple(avail_timestamps), resolved_versions


def fit_preprocessing_artifact(
    training_vectors: Sequence[FeatureVector],
    *,
    feature_ids: Sequence[str] = DEFAULT_REGIME_FEATURE_IDS,
    config: RegimePreprocessingConfig | None = None,
    training_start_utc: datetime | None = None,
    training_end_utc: datetime | None = None,
    max_features: int = MAX_REGIME_FEATURES,
) -> FittedPreprocessingArtifact:
    """Fit standardization parameters strictly on validated training observations."""
    cfg = config or RegimePreprocessingConfig()
    mat, obs_ts, avail_ts, fvers = extract_regime_feature_matrix(
        training_vectors, feature_ids=feature_ids, max_features=max_features
    )
    if mat.shape[0] < 2:
        raise RegimeFitError("Preprocessing requires at least 2 training observations.")

    pred_times = [v.prediction_timestamp_utc for v in training_vectors]
    start_bound = (
        _val_utc(training_start_utc, "training_start_utc") if training_start_utc else pred_times[0]
    )
    end_bound = (
        _val_utc(training_end_utc, "training_end_utc") if training_end_utc else pred_times[-1]
    )
    if end_bound < start_bound:
        raise RegimeCausalityError("training_end_utc cannot precede training_start_utc.")

    if pred_times[0] < start_bound or pred_times[-1] > end_bound:
        raise RegimeCausalityError(
            "Training observations fall outside declared [training_start_utc, training_end_utc]."
        )
    max_avail = max(avail_ts)
    if max_avail > end_bound:
        raise RegimeCausalityError(
            f"Training feature available_at_utc ({max_avail.isoformat()}) exceeds "
            f"training_end_utc ({end_bound.isoformat()})."
        )

    centers: list[float] = []
    scales: list[float] = []
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            for col in range(mat.shape[1]):
                col_vals = mat[:, col]
                if cfg.method == PreprocessingMethod.STANDARD_ZSCORE:
                    c = float(np.mean(col_vals))
                    s = float(np.std(col_vals, ddof=0))
                else:
                    c = float(np.median(col_vals))
                    q75, q25 = np.percentile(col_vals, [75.0, 25.0])
                    s = float((q75 - q25) / 1.3489795003921634)
                if not np.isfinite(c) or not np.isfinite(s):
                    raise RegimeFitError(
                        f"Non-finite center/scale for feature '{feature_ids[col]}'."
                    )
                if s < cfg.min_scale_floor:
                    raise RegimeFitError(
                        f"Feature '{feature_ids[col]}' has near-zero training dispersion "
                        f"({s} < {cfg.min_scale_floor}); refusing constant/degenerate scaling."
                    )
                centers.append(c)
                scales.append(s)
        except FloatingPointError as exc:
            raise RegimeFitError(f"Numerical error during preprocessing fit: {exc}") from exc

    input_checksums = [
        obs.provenance.input_checksum_sha256
        for v in training_vectors
        for obs in (v.get(fid) for fid in feature_ids)
    ]
    fp = build_training_data_fingerprint(
        canonical_instrument_id=training_vectors[0].canonical_instrument_id,
        feature_ids=feature_ids,
        feature_versions=fvers,
        observation_timestamps_utc=obs_ts,
        available_timestamps_utc=avail_ts,
        input_checksums=input_checksums,
    )
    art_id = (
        "prep_"
        + compute_regime_sha256(
            {
                "method": cfg.method.value,
                "fids": list(feature_ids),
                "fvers": fvers,
                "start": start_bound.isoformat(),
                "end": end_bound.isoformat(),
                "fp": fp,
            }
        )[:16]
    )
    return FittedPreprocessingArtifact(
        artifact_id=art_id,
        method=cfg.method,
        canonical_instrument_id=training_vectors[0].canonical_instrument_id,
        feature_ids=tuple(feature_ids),
        feature_versions=fvers,
        training_start_utc=start_bound,
        training_end_utc=end_bound,
        training_max_available_at_utc=max_avail,
        sample_count=int(mat.shape[0]),
        centers=tuple(centers),
        scales=tuple(scales),
        min_scale_floor=cfg.min_scale_floor,
        max_abs_standardized_clip=cfg.max_abs_standardized_clip,
        training_data_fingerprint_sha256=fp,
    )


def apply_preprocessing(
    matrix: NDArray[np.float64],
    artifact: FittedPreprocessingArtifact,
) -> NDArray[np.float64]:
    """Deterministically apply fitted training standardization to `(N, D)` features."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(artifact.feature_ids):
        raise RegimeValidationError(
            f"Input matrix shape {arr.shape} mismatches preprocessing dimension "
            f"D={len(artifact.feature_ids)}."
        )
    if not np.all(np.isfinite(arr)):
        raise RegimeValidationError("Cannot preprocess matrix containing NaN or Inf values.")
    centers = np.asarray(artifact.centers, dtype=np.float64)
    scales = np.asarray(artifact.scales, dtype=np.float64)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            z = (arr - centers) / scales
            if artifact.max_abs_standardized_clip is not None:
                c = float(artifact.max_abs_standardized_clip)
                z = np.clip(z, -c, c)
        except FloatingPointError as exc:
            raise RegimeFitError(f"Numerical error during feature standardization: {exc}") from exc
    if not np.all(np.isfinite(z)):
        raise RegimeValidationError("Standardized features contain NaN or Inf values.")
    return z
