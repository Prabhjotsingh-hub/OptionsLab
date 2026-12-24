"""Immutable Pydantic v2 contracts for Phase 11.6 probability calibration & uncertainty."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import _validate_data_origin
from ml.calibration.enums import (
    BinningStrategy,
    CalibrationAvailabilityStatus,
    CalibrationPartitionRole,
    CalibrationSelectionCriterion,
    ClassificationCalibrationMethod,
    RegressionUncertaintyMethod,
)
from ml.calibration.exceptions import (
    CalibrationCausalityError,
    CalibrationResourceLimitError,
    CalibrationValidationError,
)
from ml.features.exceptions import FeatureCalculationError, MLValidationError
from ml.features.models import quantize_bounded_float_to_decimal, validate_finite_float
from ml.forecasting.enums import ForecastModelFamily
from ml.forecasting.models import ForecastOutput
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.targets.enums import TargetUnit
from ml.targets.models import TargetSpecification

__all__ = [
    "CALIBRATION_ARTIFACT_SCHEMA_VERSION",
    "DEFAULT_CALIBRATION_RANDOM_SEED",
    "DEFAULT_METRIC_PROB_CLIP_EPS",
    "DEFAULT_PROBABILITY_CLIP_EPS",
    "MAX_CALIBRATION_SAMPLES",
    "MAX_ENSEMBLE_MEMBERS",
    "MAX_ISOTONIC_BLOCKS",
    "MAX_RELIABILITY_BINS",
    "CalibratedForecastOutput",
    "CalibratedForecastSeries",
    "CalibrationPartitionMetadata",
    "CalibrationProvenance",
    "CalibratorSelectionCandidateResult",
    "CalibratorSelectionResult",
    "ClassificationCalibrationMetrics",
    "FittedClassificationCalibrator",
    "FittedIntervalCalibrator",
    "IsotonicCalibrationBlock",
    "IsotonicCalibratorParameters",
    "ModelDisagreementEstimate",
    "PredictionIntervalOutput",
    "RawVsCalibratedComparison",
    "RegimeCalibratedClassifierArtifact",
    "RegimeIntervalCalibratorArtifact",
    "ReliabilityBinRecord",
    "SigmoidPlattParameters",
    "SubgroupCoverageMetrics",
    "UncertaintyEvaluationSummary",
    "validate_calibration_float",
]

CALIBRATION_ARTIFACT_SCHEMA_VERSION: str = "1.0.0"
MAX_CALIBRATION_SAMPLES: int = 50_000
MAX_ISOTONIC_BLOCKS: int = 5_000
MAX_RELIABILITY_BINS: int = 50
MAX_ENSEMBLE_MEMBERS: int = 32
DEFAULT_PROBABILITY_CLIP_EPS: float = 1e-6
DEFAULT_METRIC_PROB_CLIP_EPS: float = 1e-12
DEFAULT_CALIBRATION_RANDOM_SEED: int = 42

_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _c_text(value: object, field_name: str, *, max_len: int = 256) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise CalibrationValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise CalibrationValidationError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _c_semver(value: object, field_name: str) -> str:
    cleaned = _c_text(value, field_name, max_len=32)
    if not _SEMVER_RE.match(cleaned):
        raise CalibrationValidationError(f"{field_name} '{cleaned}' must match MAJOR.MINOR.PATCH.")
    return cleaned


def _c_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise CalibrationValidationError(
            f"{field_name} must be a 64-character lowercase SHA-256 hex digest."
        )
    return value


def _c_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise CalibrationValidationError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise CalibrationValidationError(f"{field_name} out of supported UTC range.")
    return dt


def _c_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CalibrationValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise CalibrationValidationError(
            f"{field_name} ({value}) must lie in [{minimum}, {maximum}]."
        )
    return value


def _c_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise CalibrationValidationError(f"{field_name} must be bool, not {type(value).__name__}.")
    return value


def validate_calibration_float(value: object, field_name: str, *, positive: bool = False) -> float:
    """Validate float64 value and translate feature errors into CalibrationValidationError."""
    try:
        return validate_finite_float(value, field_name, positive=positive)
    except (FeatureCalculationError, MLValidationError) as exc:
        raise CalibrationValidationError(str(exc)) from exc


def _c_float(
    value: object,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    positive: bool = False,
) -> float:
    out = validate_calibration_float(value, field_name, positive=positive)
    if min_val is not None and out < min_val:
        raise CalibrationValidationError(f"{field_name} ({out}) must be >= {min_val}.")
    if max_val is not None and out > max_val:
        raise CalibrationValidationError(f"{field_name} ({out}) must be <= {max_val}.")
    return out


def _c_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _c_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise CalibrationValidationError(
                f"Unsupported {enum_cls.__name__}: '{value}'."
            ) from exc
    raise CalibrationValidationError(f"{field_name} must be a {enum_cls.__name__} or string.")


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise CalibrationValidationError(f"{field_name} must be a mapping.")
    return MappingProxyType(
        {
            _c_text(k, f"{field_name}.k", max_len=128): _c_text(
                v, f"{field_name}[{k!r}]", max_len=256
            )
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_float_map(value: object, field_name: str) -> Mapping[str, float]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise CalibrationValidationError(f"{field_name} must be a mapping.")
    return MappingProxyType(
        {
            _c_text(k, f"{field_name}.k", max_len=128): _c_float(v, f"{field_name}[{k!r}]")
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _val_origins(value: object) -> tuple[DataOrigin, ...]:
    if not isinstance(value, (list, tuple)):
        raise CalibrationValidationError("source_data_origins must be a sequence.")
    return tuple(sorted({_validate_data_origin(x) for x in value}, key=lambda o: o.value))


class CalibrationPartitionMetadata(BaseModel):
    """Strict chronological interval, purging & label-availability audit trail for calibration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CALIBRATION_ARTIFACT_SCHEMA_VERSION
    partition_id: str
    role: CalibrationPartitionRole
    canonical_instrument_id: str
    target_spec: TargetSpecification
    horizon_bars: int
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    model_id: str
    model_family: ForecastModelFamily
    model_version: str
    base_artifact_id: str
    training_start_utc: datetime
    training_cutoff_utc: datetime
    training_max_label_available_at_utc: datetime
    calibration_start_utc: datetime
    calibration_end_utc: datetime
    label_availability_cutoff_utc: datetime
    sample_count: int
    positive_count: int | None = None
    negative_count: int | None = None
    purged_sample_count: int = 0
    embargoed_sample_count: int = 0
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_source: bool = True
    partition_checksum_sha256: str

    @field_validator("schema_version", "model_version", mode="before")
    @classmethod
    def _v_vers(cls, value: object, info: Any) -> str:
        return _c_semver(value, str(info.field_name))

    @field_validator(
        "partition_id",
        "canonical_instrument_id",
        "model_id",
        "base_artifact_id",
        mode="before",
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _c_text(value, str(info.field_name), max_len=128)

    @field_validator("role", mode="before")
    @classmethod
    def _v_role(cls, value: object) -> CalibrationPartitionRole:
        return _c_enum(value, CalibrationPartitionRole, "role")

    @field_validator("horizon_bars", mode="before")
    @classmethod
    def _v_hor(cls, value: object) -> int:
        return _c_int(value, "horizon_bars", minimum=1, maximum=1_000)

    @field_validator("feature_ids", mode="before")
    @classmethod
    def _v_fids(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise CalibrationValidationError("feature_ids must be non-empty.")
        return tuple(_c_text(x, "feature_ids[]", max_len=64) for x in value)

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> ForecastModelFamily:
        return _c_enum(value, ForecastModelFamily, "model_family")

    @field_validator(
        "training_start_utc",
        "training_cutoff_utc",
        "training_max_label_available_at_utc",
        "calibration_start_utc",
        "calibration_end_utc",
        "label_availability_cutoff_utc",
        mode="before",
    )
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _c_utc(value, str(info.field_name))

    @field_validator("sample_count", mode="before")
    @classmethod
    def _v_scnt(cls, value: object) -> int:
        return _c_int(value, "sample_count", minimum=0, maximum=MAX_CALIBRATION_SAMPLES)

    @field_validator("positive_count", "negative_count", mode="before")
    @classmethod
    def _v_opt_cnt(cls, value: object, info: Any) -> int | None:
        if value is None:
            return None
        return _c_int(value, str(info.field_name), minimum=0, maximum=MAX_CALIBRATION_SAMPLES)

    @field_validator("purged_sample_count", "embargoed_sample_count", mode="before")
    @classmethod
    def _v_pe_cnt(cls, value: object, info: Any) -> int:
        return _c_int(value, str(info.field_name), minimum=0, maximum=MAX_CALIBRATION_SAMPLES)

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _val_origins(value)

    @field_validator("is_synthetic_source", mode="before")
    @classmethod
    def _v_synth(cls, value: object) -> bool:
        return _c_bool(value, "is_synthetic_source")

    @field_validator("partition_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _c_sha256(value, "partition_checksum_sha256")

    @model_validator(mode="after")
    def _v_invariants(self) -> CalibrationPartitionMetadata:
        if self.role in (CalibrationPartitionRole.TRAIN, CalibrationPartitionRole.LOCKED_HOLDOUT):
            raise CalibrationCausalityError(
                f"Calibration partition role cannot be {self.role.value}."
            )
        if self.horizon_bars != self.target_spec.horizon_bars:
            raise CalibrationValidationError("horizon_bars mismatches target_spec.horizon_bars.")
        if self.training_cutoff_utc < self.training_start_utc:
            raise CalibrationCausalityError("training_cutoff_utc precedes training_start_utc.")
        if self.training_max_label_available_at_utc > self.training_cutoff_utc:
            raise CalibrationCausalityError(
                "training_max_label_available_at_utc exceeds training_cutoff_utc."
            )
        if self.calibration_end_utc < self.calibration_start_utc:
            raise CalibrationCausalityError("calibration_end_utc precedes calibration_start_utc.")
        if self.calibration_start_utc <= self.training_cutoff_utc and self.sample_count > 0:
            raise CalibrationCausalityError(
                "Calibration start timestamp must follow base model training_cutoff_utc."
            )
        if self.label_availability_cutoff_utc > self.calibration_end_utc and self.sample_count > 0:
            raise CalibrationCausalityError(
                "label_availability_cutoff_utc cannot exceed calibration_end_utc."
            )
        if (self.positive_count is None) != (self.negative_count is None):
            raise CalibrationValidationError(
                "positive_count and negative_count must both be set or both None."
            )
        if (
            self.positive_count is not None
            and self.negative_count is not None
            and self.positive_count + self.negative_count != self.sample_count
        ):
            raise CalibrationValidationError(
                "positive_count + negative_count must equal sample_count."
            )
        return self


class SigmoidPlattParameters(BaseModel):
    """Fitted sigmoid / Platt logistic scaling parameters `sigma(a * score + b)`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slope_a: float
    intercept_b: float
    use_logit_input: bool = True
    l2_regularization: float = 1e-4
    prior_smoothing_applied: bool = True
    converged: bool
    iterations: int
    grad_norm: float
    clip_eps: float = DEFAULT_PROBABILITY_CLIP_EPS
    non_positive_slope_warning: bool = False

    @field_validator("slope_a", "intercept_b", "grad_norm", mode="before")
    @classmethod
    def _v_flts(cls, value: object, info: Any) -> float:
        return _c_float(value, str(info.field_name))

    @field_validator("l2_regularization", mode="before")
    @classmethod
    def _v_l2(cls, value: object) -> float:
        return _c_float(value, "l2_regularization", min_val=0.0, max_val=1e6)

    @field_validator("clip_eps", mode="before")
    @classmethod
    def _v_eps(cls, value: object) -> float:
        return _c_float(value, "clip_eps", min_val=1e-12, max_val=0.05)

    @field_validator("iterations", mode="before")
    @classmethod
    def _v_it(cls, value: object) -> int:
        return _c_int(value, "iterations", minimum=0, maximum=10_000)


class IsotonicCalibrationBlock(BaseModel):
    """Single contiguous non-decreasing PAV calibration block covering tied/pooled scores."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    block_index: int
    min_score: float
    max_score: float
    calibrated_probability: float
    sample_count: int
    positive_weight: float

    @field_validator("block_index", mode="before")
    @classmethod
    def _v_bidx(cls, value: object) -> int:
        return _c_int(value, "block_index", minimum=0, maximum=MAX_ISOTONIC_BLOCKS)

    @field_validator("min_score", "max_score", "calibrated_probability", mode="before")
    @classmethod
    def _v_prob_range(cls, value: object, info: Any) -> float:
        return _c_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @field_validator("sample_count", mode="before")
    @classmethod
    def _v_cnt(cls, value: object) -> int:
        return _c_int(value, "sample_count", minimum=1, maximum=MAX_CALIBRATION_SAMPLES)

    @field_validator("positive_weight", mode="before")
    @classmethod
    def _v_pw(cls, value: object) -> float:
        return _c_float(value, "positive_weight", min_val=0.0)

    @model_validator(mode="after")
    def _v_block(self) -> IsotonicCalibrationBlock:
        if self.max_score < self.min_score:
            raise CalibrationValidationError("Isotonic block max_score < min_score.")
        if self.positive_weight > float(self.sample_count) + 1e-9:
            raise CalibrationValidationError("Isotonic positive_weight exceeds sample_count.")
        return self


class IsotonicCalibratorParameters(BaseModel):
    """Monotonic PAV isotonic regression mapping over bounded probability scores."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    blocks: tuple[IsotonicCalibrationBlock, ...]
    clip_eps: float = DEFAULT_PROBABILITY_CLIP_EPS
    total_samples: int
    distinct_input_scores: int

    @field_validator("clip_eps", mode="before")
    @classmethod
    def _v_eps(cls, value: object) -> float:
        return _c_float(value, "clip_eps", min_val=1e-12, max_val=0.05)

    @field_validator("total_samples", "distinct_input_scores", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _c_int(value, str(info.field_name), minimum=1, maximum=MAX_CALIBRATION_SAMPLES)

    @model_validator(mode="after")
    def _v_iso(self) -> IsotonicCalibratorParameters:
        if not self.blocks or len(self.blocks) > MAX_ISOTONIC_BLOCKS:
            raise CalibrationResourceLimitError(
                f"Isotonic block count must lie in [1, {MAX_ISOTONIC_BLOCKS}]."
            )
        prev_max = -1.0
        prev_p = -1.0
        total = 0
        for idx, blk in enumerate(self.blocks):
            if blk.block_index != idx:
                raise CalibrationValidationError("Isotonic blocks must be sequentially indexed.")
            if blk.min_score < prev_max - 1e-12:
                raise CalibrationValidationError("Isotonic block score intervals must not overlap.")
            if blk.calibrated_probability < prev_p - 1e-12:
                raise CalibrationValidationError(
                    "Isotonic calibrated probabilities must be monotonically non-decreasing."
                )
            prev_max = blk.max_score
            prev_p = blk.calibrated_probability
            total += blk.sample_count
        if total != self.total_samples:
            raise CalibrationValidationError("Isotonic block sample counts sum != total_samples.")
        return self


class FittedClassificationCalibrator(BaseModel):
    """Frozen traceable binary classification probability calibrator artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CALIBRATION_ARTIFACT_SCHEMA_VERSION
    artifact_id: str
    calibrator_role_label: str = "UNCONDITIONAL"
    canonical_instrument_id: str
    model_id: str
    model_family: ForecastModelFamily
    model_version: str
    base_artifact_id: str
    target_spec: TargetSpecification
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    method: ClassificationCalibrationMethod
    status: CalibrationAvailabilityStatus
    reason: str | None = None
    partition_metadata: CalibrationPartitionMetadata
    sigmoid_params: SigmoidPlattParameters | None = None
    isotonic_params: IsotonicCalibratorParameters | None = None
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED
    artifact_checksum_sha256: str

    @field_validator("schema_version", "model_version", mode="before")
    @classmethod
    def _v_vers(cls, value: object, info: Any) -> str:
        return _c_semver(value, str(info.field_name))

    @field_validator(
        "artifact_id",
        "calibrator_role_label",
        "canonical_instrument_id",
        "model_id",
        "base_artifact_id",
        mode="before",
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _c_text(value, str(info.field_name), max_len=128)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> ForecastModelFamily:
        return _c_enum(value, ForecastModelFamily, "model_family")

    @field_validator("feature_ids", mode="before")
    @classmethod
    def _v_fids(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise CalibrationValidationError("feature_ids must be non-empty.")
        return tuple(_c_text(x, "feature_ids[]", max_len=64) for x in value)

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("method", mode="before")
    @classmethod
    def _v_meth(cls, value: object) -> ClassificationCalibrationMethod:
        return _c_enum(value, ClassificationCalibrationMethod, "method")

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> CalibrationAvailabilityStatus:
        return _c_enum(value, CalibrationAvailabilityStatus, "status")

    @field_validator("random_seed", mode="before")
    @classmethod
    def _v_seed(cls, value: object) -> int:
        return _c_int(value, "random_seed", minimum=0, maximum=2_147_483_647)

    @field_validator("artifact_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _c_sha256(value, "artifact_checksum_sha256")

    @model_validator(mode="after")
    def _v_cal_art(self) -> FittedClassificationCalibrator:
        if self.target_spec.unit != TargetUnit.BINARY_CLASS:
            raise CalibrationValidationError(
                "FittedClassificationCalibrator requires BINARY_CLASS target_spec."
            )
        if self.status == CalibrationAvailabilityStatus.AVAILABLE:
            if self.method == ClassificationCalibrationMethod.IDENTITY and (
                self.sigmoid_params is not None or self.isotonic_params is not None
            ):
                raise CalibrationValidationError(
                    "IDENTITY calibrator must not store fitted params."
                )
            if (
                self.method == ClassificationCalibrationMethod.SIGMOID_PLATT
                and self.sigmoid_params is None
            ):
                raise CalibrationValidationError(
                    "Available SIGMOID_PLATT calibrator requires sigmoid_params."
                )
            if (
                self.method == ClassificationCalibrationMethod.ISOTONIC_PAV
                and self.isotonic_params is None
            ):
                raise CalibrationValidationError(
                    "Available ISOTONIC_PAV calibrator requires isotonic_params."
                )
        return self


class RegimeCalibratedClassifierArtifact(BaseModel):
    """Regime-stratified + unconditional classification calibration bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CALIBRATION_ARTIFACT_SCHEMA_VERSION
    artifact_id: str
    base_artifact_id: str
    model_id: str
    target_spec: TargetSpecification
    unconditional_calibrator: FittedClassificationCalibrator
    regime_calibrators: Mapping[str, FittedClassificationCalibrator] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    regime_status_by_label: Mapping[str, CalibrationAvailabilityStatus] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    regime_model_artifact_id: str | None = None
    min_regime_samples_required: int
    min_minority_class_samples: int
    fallback_to_unconditional_allowed: bool = True
    artifact_checksum_sha256: str

    @field_validator("regime_calibrators", mode="before")
    @classmethod
    def _v_rcals(cls, value: object) -> Mapping[str, FittedClassificationCalibrator]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise CalibrationValidationError("regime_calibrators must be mapping.")
        cleaned: dict[str, FittedClassificationCalibrator] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if not isinstance(v, FittedClassificationCalibrator):
                raise CalibrationValidationError(
                    "regime_calibrators values must be FittedClassificationCalibrator."
                )
            cleaned[_c_text(k, "rcal_key", max_len=64)] = v
        return MappingProxyType(cleaned)

    @field_serializer("regime_calibrators")
    def _s_rcals(
        self, value: Mapping[str, FittedClassificationCalibrator]
    ) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_validator("regime_status_by_label", mode="before")
    @classmethod
    def _v_rstat(cls, value: object) -> Mapping[str, CalibrationAvailabilityStatus]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise CalibrationValidationError("regime_status_by_label must be mapping.")
        return MappingProxyType(
            {
                _c_text(k, "rst_key", max_len=64): _c_enum(
                    v, CalibrationAvailabilityStatus, f"regime_status[{k!r}]"
                )
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("regime_status_by_label")
    def _s_rstat(self, value: Mapping[str, CalibrationAvailabilityStatus]) -> dict[str, str]:
        return {k: v.value for k, v in value.items()}


class ReliabilityBinRecord(BaseModel):
    """Single bin of an empirical reliability diagram explicitly handling empty bins."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bin_index: int
    lower_bound: float
    upper_bound: float
    sample_count: int
    positive_count: int
    negative_count: int
    mean_predicted_prob: float | None = None
    empirical_positive_rate: float | None = None
    abs_calibration_gap: float | None = None

    @field_validator("bin_index", mode="before")
    @classmethod
    def _v_bi(cls, value: object) -> int:
        return _c_int(value, "bin_index", minimum=0, maximum=MAX_RELIABILITY_BINS - 1)

    @field_validator("lower_bound", "upper_bound", mode="before")
    @classmethod
    def _v_bnds(cls, value: object, info: Any) -> float:
        return _c_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @field_validator("sample_count", "positive_count", "negative_count", mode="before")
    @classmethod
    def _v_cnts(cls, value: object, info: Any) -> int:
        return _c_int(value, str(info.field_name), minimum=0, maximum=MAX_CALIBRATION_SAMPLES)

    @field_validator(
        "mean_predicted_prob", "empirical_positive_rate", "abs_calibration_gap", mode="before"
    )
    @classmethod
    def _v_opt_p(cls, value: object, info: Any) -> float | None:
        if value is None:
            return None
        return _c_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @model_validator(mode="after")
    def _v_bin(self) -> ReliabilityBinRecord:
        if self.upper_bound < self.lower_bound:
            raise CalibrationValidationError("ReliabilityBinRecord upper_bound < lower_bound.")
        if self.positive_count + self.negative_count != self.sample_count:
            raise CalibrationValidationError("Bin class counts != sample_count.")
        if self.sample_count == 0:
            if (
                self.mean_predicted_prob is not None
                or self.empirical_positive_rate is not None
                or self.abs_calibration_gap is not None
            ):
                raise CalibrationValidationError(
                    "Empty reliability bin must leave mean/empirical/gap as None."
                )
        else:
            if (
                self.mean_predicted_prob is None
                or self.empirical_positive_rate is None
                or self.abs_calibration_gap is None
            ):
                raise CalibrationValidationError(
                    "Non-empty reliability bin requires populated calibration statistics."
                )
        return self


class ClassificationCalibrationMetrics(BaseModel):
    """Proper scoring, ECE/MCE & logistic recalibration diagnostics for binary models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int
    positive_count: int
    negative_count: int
    base_rate: float
    prob_clip_eps: float
    binning_strategy: BinningStrategy
    n_bins: int
    non_empty_bin_count: int
    brier_score: float
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    base_rate_brier_score: float
    brier_skill_score: float | None = None
    log_loss: float
    base_rate_log_loss: float | None = None
    expected_calibration_error: float
    maximum_calibration_error: float
    calibration_in_the_large_intercept: float | None = None
    calibration_intercept: float | None = None
    calibration_slope: float | None = None
    recalibration_degenerate: bool = False
    recalibration_status_note: str | None = None
    positive_class_mean_prob: float | None = None
    negative_class_mean_prob: float | None = None
    discrimination_slope: float | None = None
    reliability_bins: tuple[ReliabilityBinRecord, ...]
    binning_sensitivity_note: str

    @model_validator(mode="after")
    def _v_metrics(self) -> ClassificationCalibrationMetrics:
        if self.sample_count < 1:
            raise CalibrationValidationError("Calibration metrics require sample_count >= 1.")
        if self.positive_count + self.negative_count != self.sample_count:
            raise CalibrationValidationError("positive_count + negative_count != sample_count.")
        if len(self.reliability_bins) != self.n_bins:
            raise CalibrationValidationError("reliability_bins length must equal n_bins.")
        return self


class RawVsCalibratedComparison(BaseModel):
    """Side-by-side comparison of raw probabilities versus calibrated probabilities."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    partition_role: CalibrationPartitionRole
    sample_count: int
    raw_metrics: ClassificationCalibrationMetrics
    calibrated_metrics: ClassificationCalibrationMetrics
    delta_log_loss: float
    delta_brier_score: float
    delta_ece: float
    improved_log_loss: bool
    improved_brier_score: bool


class CalibratorSelectionCandidateResult(BaseModel):
    """Out-of-sample evaluation summary on `CALIBRATION_SELECT` for one calibration candidate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: ClassificationCalibrationMethod
    fit_status: CalibrationAvailabilityStatus
    reason: str | None = None
    selection_metrics: ClassificationCalibrationMetrics | None = None
    objective_value: float | None = None
    delta_vs_identity: float | None = None


class CalibratorSelectionResult(BaseModel):
    """Chronological out-of-fit calibrator comparison and fallback selection report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selection_id: str
    selection_criterion: CalibrationSelectionCriterion
    min_improvement_threshold: float
    cal_fit_count: int
    cal_select_count: int
    winning_method: ClassificationCalibrationMethod
    identity_retained: bool
    selection_reason: str
    candidate_results: tuple[CalibratorSelectionCandidateResult, ...]
    selected_calibrator: FittedClassificationCalibrator
    selection_checksum_sha256: str


class FittedIntervalCalibrator(BaseModel):
    """Frozen chronological regression predictive interval artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CALIBRATION_ARTIFACT_SCHEMA_VERSION
    artifact_id: str
    calibrator_role_label: str = "UNCONDITIONAL"
    canonical_instrument_id: str
    model_id: str
    model_family: ForecastModelFamily
    model_version: str
    base_artifact_id: str
    target_spec: TargetSpecification
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    method: RegressionUncertaintyMethod
    status: CalibrationAvailabilityStatus
    reason: str | None = None
    nominal_coverage: float
    requires_central_containment: bool
    lower_quantile_offset: float | None = None
    upper_quantile_offset: float | None = None
    symmetric_half_width: float | None = None
    residual_scale_floor: float = 1e-8
    empirical_residual_mean: float | None = None
    empirical_residual_std: float | None = None
    empirical_residual_mad: float | None = None
    partition_metadata: CalibrationPartitionMetadata
    assumptions_disclosure: str
    random_seed: int = DEFAULT_CALIBRATION_RANDOM_SEED
    artifact_checksum_sha256: str

    @field_validator("schema_version", "model_version", mode="before")
    @classmethod
    def _v_vers(cls, value: object, info: Any) -> str:
        return _c_semver(value, str(info.field_name))

    @field_validator("nominal_coverage", mode="before")
    @classmethod
    def _v_cov(cls, value: object) -> float:
        out = _c_float(value, "nominal_coverage", min_val=0.05, max_val=0.999)
        if not (0.0 < out < 1.0):
            raise CalibrationValidationError("nominal_coverage must lie strictly in (0, 1).")
        return out

    @field_validator("residual_scale_floor", mode="before")
    @classmethod
    def _v_floor(cls, value: object) -> float:
        return _c_float(value, "residual_scale_floor", positive=True, max_val=1.0)

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("artifact_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _c_sha256(value, "artifact_checksum_sha256")

    @model_validator(mode="after")
    def _v_interval_art(self) -> FittedIntervalCalibrator:
        if self.target_spec.unit == TargetUnit.BINARY_CLASS:
            raise CalibrationValidationError(
                "FittedIntervalCalibrator cannot be constructed for BINARY_CLASS targets."
            )
        if self.status == CalibrationAvailabilityStatus.AVAILABLE:
            if self.method == RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE:
                if self.lower_quantile_offset is None or self.upper_quantile_offset is None:
                    raise CalibrationValidationError(
                        "Residual quantile calibrator requires lower/upper offsets."
                    )
                if self.upper_quantile_offset < self.lower_quantile_offset:
                    raise CalibrationValidationError("Quantile crossing detected in offsets.")
            else:
                if self.symmetric_half_width is None or self.symmetric_half_width < 0.0:
                    raise CalibrationValidationError(
                        "Symmetric/conformal calibrator requires non-negative symmetric_half_width."
                    )
                if not self.requires_central_containment:
                    raise CalibrationValidationError(
                        "Symmetric/conformal intervals must enforce central containment."
                    )
        return self


class RegimeIntervalCalibratorArtifact(BaseModel):
    """Regime-stratified + unconditional regression uncertainty calibration bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CALIBRATION_ARTIFACT_SCHEMA_VERSION
    artifact_id: str
    base_artifact_id: str
    model_id: str
    target_spec: TargetSpecification
    nominal_coverage: float
    unconditional_calibrator: FittedIntervalCalibrator
    regime_calibrators: Mapping[str, FittedIntervalCalibrator] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    regime_status_by_label: Mapping[str, CalibrationAvailabilityStatus] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    regime_model_artifact_id: str | None = None
    min_regime_samples_required: int
    fallback_to_unconditional_allowed: bool = True
    artifact_checksum_sha256: str

    @field_validator("regime_calibrators", mode="before")
    @classmethod
    def _v_ricals(cls, value: object) -> Mapping[str, FittedIntervalCalibrator]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise CalibrationValidationError("regime_calibrators must be mapping.")
        cleaned: dict[str, FittedIntervalCalibrator] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if not isinstance(v, FittedIntervalCalibrator):
                raise CalibrationValidationError(
                    "regime_calibrators values must be FittedIntervalCalibrator."
                )
            cleaned[_c_text(k, "rical_key", max_len=64)] = v
        return MappingProxyType(cleaned)

    @field_serializer("regime_calibrators")
    def _s_ricals(self, value: Mapping[str, FittedIntervalCalibrator]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_validator("regime_status_by_label", mode="before")
    @classmethod
    def _v_rstat(cls, value: object) -> Mapping[str, CalibrationAvailabilityStatus]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise CalibrationValidationError("regime_status_by_label must be mapping.")
        return MappingProxyType(
            {
                _c_text(k, "rst_key", max_len=64): _c_enum(
                    v, CalibrationAvailabilityStatus, f"regime_status[{k!r}]"
                )
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("regime_status_by_label")
    def _s_rstat(self, value: Mapping[str, CalibrationAvailabilityStatus]) -> dict[str, str]:
        return {k: v.value for k, v in value.items()}


class PredictionIntervalOutput(BaseModel):
    """Typed validated regression prediction interval emitted alongside a point prediction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nominal_coverage: float
    point_prediction: float
    lower_bound: float
    upper_bound: float
    interval_width: float
    requires_central_containment: bool
    method: RegressionUncertaintyMethod
    calibration_artifact_id: str
    calibrator_role_label: str = "UNCONDITIONAL"
    model_id: str
    model_version: str
    target_id: str
    target_version: str
    horizon_bars: int
    prediction_unit: TargetUnit
    calibration_start_utc: datetime
    calibration_end_utc: datetime
    calibration_sample_count: int
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_source: bool = True
    status: CalibrationAvailabilityStatus
    assumptions_disclosure: str

    @field_validator("nominal_coverage", mode="before")
    @classmethod
    def _v_cov(cls, value: object) -> float:
        out = _c_float(value, "nominal_coverage", min_val=0.05, max_val=0.999)
        if not (0.0 < out < 1.0):
            raise CalibrationValidationError("nominal_coverage must lie strictly in (0, 1).")
        return out

    @field_validator(
        "point_prediction", "lower_bound", "upper_bound", "interval_width", mode="before"
    )
    @classmethod
    def _v_fvals(cls, value: object, info: Any) -> float:
        return _c_float(value, str(info.field_name))

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _val_origins(value)

    @model_validator(mode="after")
    def _v_interval(self) -> PredictionIntervalOutput:
        if self.lower_bound > self.upper_bound:
            raise CalibrationValidationError(
                f"Invalid interval bounds: lower_bound ({self.lower_bound}) > "
                f"upper_bound ({self.upper_bound})."
            )
        expected_width = self.upper_bound - self.lower_bound
        if abs(expected_width - self.interval_width) > 1e-9:
            raise CalibrationValidationError("interval_width must equal upper_bound - lower_bound.")
        if self.requires_central_containment and not (
            self.lower_bound - 1e-12 <= self.point_prediction <= self.upper_bound + 1e-12
        ):
            raise CalibrationValidationError(
                "Central interval invariant violated: "
                "lower_bound <= point_prediction <= upper_bound."
            )
        return self


class SubgroupCoverageMetrics(BaseModel):
    """Subgroup prediction interval coverage suppressing rates below min sample count."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subgroup_type: str
    subgroup_label: str
    sample_count: int
    sufficient_sample_threshold: int
    is_sufficient_sample: bool
    empirical_coverage: float | None = None
    coverage_error: float | None = None
    mean_interval_width: float | None = None
    median_interval_width: float | None = None
    mean_winkler_score: float | None = None
    mean_pinball_loss_lower: float | None = None
    mean_pinball_loss_upper: float | None = None
    status_note: str | None = None

    @model_validator(mode="after")
    def _v_sub(self) -> SubgroupCoverageMetrics:
        if not self.is_sufficient_sample and (
            self.empirical_coverage is not None or self.coverage_error is not None
        ):
            raise CalibrationValidationError(
                "Insufficient subgroup must suppress empirical_coverage & coverage_error to None."
            )
        return self


class UncertaintyEvaluationSummary(BaseModel):
    """Marginal and stratified empirical prediction interval reliability evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nominal_coverage: float
    sample_count: int
    sufficient_sample_threshold: int
    is_sufficient_sample: bool
    empirical_coverage: float | None = None
    coverage_error: float | None = None
    mean_interval_width: float | None = None
    median_interval_width: float | None = None
    mean_winkler_score: float | None = None
    mean_pinball_loss_lower: float | None = None
    mean_pinball_loss_upper: float | None = None
    status_note: str | None = None
    horizon_stratified: tuple[SubgroupCoverageMetrics, ...] = ()
    regime_stratified: tuple[SubgroupCoverageMetrics, ...] = ()
    window_stratified: tuple[SubgroupCoverageMetrics, ...] = ()
    marginal_vs_conditional_note: str


class ModelDisagreementEstimate(BaseModel):
    """Cross-model dispersion diagnostic separated from calibrated predictive uncertainty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    issue_timestamp_utc: datetime
    target_id: str
    target_version: str
    horizon_bars: int
    prediction_unit: TargetUnit
    member_model_ids: tuple[str, ...]
    member_artifact_ids: tuple[str, ...]
    member_predictions: Mapping[str, float]
    member_count: int
    mean_prediction: float
    median_prediction: float
    sample_std: float
    iqr_spread: float
    min_max_range: float
    max_pairwise_abs_diff: float
    disagreement_interpretation_note: str

    @field_validator("member_predictions", mode="before")
    @classmethod
    def _v_mp(cls, value: object) -> Mapping[str, float]:
        return _freeze_float_map(value, "member_predictions")

    @field_serializer("member_predictions")
    def _s_mp(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @model_validator(mode="after")
    def _v_dis(self) -> ModelDisagreementEstimate:
        if self.member_count < 2 or self.member_count > MAX_ENSEMBLE_MEMBERS:
            raise CalibrationResourceLimitError(
                f"Model disagreement requires [2, {MAX_ENSEMBLE_MEMBERS}] ensemble members."
            )
        if (
            len(self.member_model_ids) != self.member_count
            or len(self.member_artifact_ids) != self.member_count
            or len(self.member_predictions) != self.member_count
        ):
            raise CalibrationValidationError("Ensemble member counts mismatch.")
        if self.sample_std < 0.0 or self.iqr_spread < 0.0 or self.min_max_range < 0.0:
            raise CalibrationValidationError("Dispersion metrics must be non-negative.")
        return self


class CalibrationProvenance(BaseModel):
    """Traceable calibration & uncertainty lineage attached to wrapped forecast outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = CALIBRATION_ARTIFACT_SCHEMA_VERSION
    base_model_artifact_id: str
    classifier_calibrator_artifact_id: str | None = None
    interval_calibrator_artifact_id: str | None = None
    classifier_method: ClassificationCalibrationMethod | None = None
    interval_method: RegressionUncertaintyMethod | None = None
    calibration_start_utc: datetime | None = None
    calibration_end_utc: datetime | None = None
    calibration_sample_count: int = 0
    regime_model_artifact_id: str | None = None
    regime_fallback_used: bool = False
    is_synthetic_source: bool = True


class CalibratedForecastOutput(BaseModel):
    """Forecast output separating raw predictions, calibrated probs, intervals & disagreement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_forecast: ForecastOutput
    calibration_status: CalibrationAvailabilityStatus
    calibrated_probability: float | None = None
    calibration_method: ClassificationCalibrationMethod | None = None
    prediction_interval: PredictionIntervalOutput | None = None
    model_disagreement: ModelDisagreementEstimate | None = None
    effective_regime_label: CanonicalRegimeLabel | None = None
    regime_inference_status: RegimeInferenceStatus | None = None
    regime_fallback_used: bool = False
    reason: str | None = None
    provenance: CalibrationProvenance

    @field_validator("calibrated_probability", mode="before")
    @classmethod
    def _v_cp(cls, value: object) -> float | None:
        if value is None:
            return None
        return _c_float(value, "calibrated_probability", min_val=0.0, max_val=1.0)

    @model_validator(mode="after")
    def _v_cfout(self) -> CalibratedForecastOutput:
        raw = self.raw_forecast
        if (
            self.calibrated_probability is not None
            and raw.prediction_unit != TargetUnit.BINARY_CLASS
        ):
            raise CalibrationValidationError(
                "calibrated_probability is permitted only for BINARY_CLASS predictions."
            )
        if self.prediction_interval is not None:
            if raw.prediction_unit == TargetUnit.BINARY_CLASS:
                raise CalibrationValidationError(
                    "Regression prediction_interval cannot be attached to BINARY_CLASS outputs."
                )
            if raw.point_prediction is None:
                raise CalibrationValidationError(
                    "prediction_interval requires non-None raw_forecast.point_prediction."
                )
            pred_diff = abs(raw.point_prediction - self.prediction_interval.point_prediction)
            if pred_diff > 1e-12:
                raise CalibrationValidationError(
                    "prediction_interval.point_prediction must match raw_forecast.point_prediction."
                )
        return self

    def calibrated_probability_decimal(self, *, decimal_places: int = 8) -> Decimal | None:
        """Convert valid calibrated probability cleanly into quantized Decimal."""
        if self.calibrated_probability is None:
            return None
        return quantize_bounded_float_to_decimal(
            self.calibrated_probability, decimal_places=decimal_places
        )


class CalibratedForecastSeries(BaseModel):
    """Immutable chronological sequence of calibrated & uncertainty-annotated forecasts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    target_id: str
    model_id: str
    base_artifact_id: str
    outputs: tuple[CalibratedForecastOutput, ...]
    valid_raw_count: int
    calibrated_count: int
    interval_count: int
    series_checksum_sha256: str
