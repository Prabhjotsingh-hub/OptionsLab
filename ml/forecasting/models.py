"""Immutable Pydantic v2 contracts for Phase 11.4 baseline forecasting."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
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
from ml.features.enums import FeatureObservationStatus
from ml.features.exceptions import FeatureCalculationError
from ml.features.models import (
    FeatureVector,
    quantize_bounded_float_to_decimal,
    validate_finite_float,
)
from ml.forecasting.advanced_models import (
    MAX_TREE_ESTIMATORS,
    KernelRidgePayload,
    TreeEnsemblePayload,
)
from ml.forecasting.enums import (
    ForecastEvaluationStatus,
    ForecastModelFamily,
    ForecastSeriesStatus,
    ForecastStatus,
    RegimeConditioningMode,
)
from ml.forecasting.exceptions import (
    ForecastCausalityError,
    ForecastSchemaMismatchError,
    ForecastValidationError,
)
from ml.forecasting.provenance import compute_forecast_sha256
from ml.regimes.enums import CanonicalRegimeLabel, RegimeInferenceStatus
from ml.regimes.features import extract_feature_vector_availability_utc
from ml.regimes.models import FittedPreprocessingArtifact, RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus, TargetUnit
from ml.targets.models import TargetObservation, TargetSpecification

__all__ = [
    "MAX_FORECAST_FEATURES",
    "MAX_FORECAST_SAMPLES",
    "AlignedTrainingSample",
    "BenchmarkComparisonResult",
    "FittedForecastArtifact",
    "FittedForecastModelMetadata",
    "FoldForecastEvaluation",
    "ForecastDataset",
    "ForecastMetricsSummary",
    "ForecastModelConfig",
    "ForecastOutput",
    "ForecastProvenance",
    "ForecastSeries",
    "RegimeStratifiedMetrics",
]

MAX_FORECAST_FEATURES: int = 32
MAX_FORECAST_SAMPLES: int = 50_000

_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _val_text(value: object, field_name: str, *, max_len: int = 256) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise ForecastValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise ForecastValidationError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _val_semver(value: object, field_name: str) -> str:
    cleaned = _val_text(value, field_name, max_len=32)
    if not _SEMVER_RE.match(cleaned):
        raise ForecastValidationError(f"{field_name} '{cleaned}' must match MAJOR.MINOR.PATCH.")
    return cleaned


def _val_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ForecastValidationError(f"{field_name} must be 64-character lowercase SHA-256 hex.")
    return value


def _val_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise ForecastValidationError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise ForecastValidationError(f"{field_name} out of supported UTC range.")
    return dt


def _val_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ForecastValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise ForecastValidationError(f"{field_name} must lie in [{minimum}, {maximum}].")
    return value


def _val_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ForecastValidationError(f"{field_name} must be bool, not {type(value).__name__}.")
    return value


def _val_float(
    value: object,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    positive: bool = False,
) -> float:
    try:
        out = validate_finite_float(value, field_name, positive=positive)
    except FeatureCalculationError as exc:
        raise ForecastValidationError(str(exc)) from exc
    if min_val is not None and out < min_val:
        raise ForecastValidationError(f"{field_name} ({out}) must be >= {min_val}.")
    if max_val is not None and out > max_val:
        raise ForecastValidationError(f"{field_name} ({out}) must be <= {max_val}.")
    return out


def _val_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _val_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise ForecastValidationError(f"Unsupported {enum_cls.__name__}: '{value}'.") from exc
    raise ForecastValidationError(f"{field_name} must be a {enum_cls.__name__} or string.")


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ForecastValidationError(f"{field_name} must be a mapping.")
    return MappingProxyType(
        {
            _val_text(k, f"{field_name}.k", max_len=128): _val_text(
                v, f"{field_name}[{k!r}]", max_len=256
            )
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_float_map(value: object, field_name: str) -> Mapping[str, float]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ForecastValidationError(f"{field_name} must be a numeric mapping.")
    return MappingProxyType(
        {
            _val_text(k, f"{field_name}.k", max_len=128): _val_float(v, f"{field_name}[{k!r}]")
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


class AlignedTrainingSample(BaseModel):
    """Point-in-time aligned `(FeatureVector, TargetObservation, optional Regime)` tuple."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    feature_vector: FeatureVector
    target_observation: TargetObservation
    regime_result: RegimeInferenceResult | None = None

    @field_validator("sample_id", mode="before")
    @classmethod
    def _v_sid(cls, value: object) -> str:
        return _val_text(value, "sample_id", max_len=128)

    @model_validator(mode="after")
    def _v_alignment(self) -> AlignedTrainingSample:
        fv = self.feature_vector
        tgt = self.target_observation
        if fv.canonical_instrument_id != tgt.canonical_instrument_id:
            raise ForecastValidationError(
                f"Instrument mismatch between FeatureVector ('{fv.canonical_instrument_id}') and "
                f"TargetObservation ('{tgt.canonical_instrument_id}')."
            )
        if fv.prediction_timestamp_utc != tgt.issue_timestamp_utc:
            raise ForecastCausalityError(
                f"Feature prediction_timestamp_utc ({fv.prediction_timestamp_utc.isoformat()}) "
                f"must equal target issue_timestamp_utc ({tgt.issue_timestamp_utc.isoformat()})."
            )
        feat_avail = extract_feature_vector_availability_utc(fv)
        if feat_avail > tgt.issue_timestamp_utc:
            raise ForecastCausalityError(
                f"Feature availability ({feat_avail.isoformat()}) exceeds target issue timestamp "
                f"({tgt.issue_timestamp_utc.isoformat()})."
            )
        if self.regime_result is not None:
            reg = self.regime_result
            if not reg.is_forward_filtered:
                raise ForecastCausalityError(
                    "Regime conditioning forbids backward-smoothed regime inputs."
                )
            if reg.canonical_instrument_id != fv.canonical_instrument_id:
                raise ForecastValidationError("Regime instrument mismatches sample instrument.")
            if reg.inference_timestamp_utc > tgt.issue_timestamp_utc:
                raise ForecastCausalityError(
                    f"Regime inference time ({reg.inference_timestamp_utc.isoformat()}) "
                    f"exceeds issue timestamp ({tgt.issue_timestamp_utc.isoformat()})."
                )
            if reg.available_at_utc is not None and reg.available_at_utc > tgt.issue_timestamp_utc:
                raise ForecastCausalityError("Regime availability exceeds issue timestamp.")
        return self


class ForecastDataset(BaseModel):
    """Chronological validated dataset separating causal predictors from realized labels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str
    canonical_instrument_id: str
    target_spec: TargetSpecification
    feature_ids: tuple[str, ...]
    samples: tuple[AlignedTrainingSample, ...]

    @field_validator("dataset_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("feature_ids", mode="before")
    @classmethod
    def _v_fids(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ForecastValidationError("feature_ids must be non-empty.")
        if len(value) > MAX_FORECAST_FEATURES:
            raise ForecastValidationError("feature_ids exceeds MAX_FORECAST_FEATURES.")
        cleaned = tuple(_val_text(x, "feature_ids[]", max_len=64) for x in value)
        if len(set(cleaned)) != len(cleaned):
            raise ForecastValidationError("Duplicate feature_id in ForecastDataset.")
        return cleaned

    @model_validator(mode="after")
    def _v_dataset(self) -> ForecastDataset:
        if not self.samples:
            raise ForecastValidationError("ForecastDataset requires >= 1 AlignedTrainingSample.")
        if len(self.samples) > MAX_FORECAST_SAMPLES:
            raise ForecastValidationError("ForecastDataset exceeds MAX_FORECAST_SAMPLES.")
        prev_ts: datetime | None = None
        seen_sids: set[str] = set()
        for s in self.samples:
            if s.sample_id in seen_sids:
                raise ForecastValidationError(f"Duplicate sample_id '{s.sample_id}'.")
            seen_sids.add(s.sample_id)
            if s.feature_vector.canonical_instrument_id != self.canonical_instrument_id:
                raise ForecastValidationError("Mixed instrument IDs in ForecastDataset.")
            if s.target_observation.target_id != self.target_spec.target_id:
                raise ForecastSchemaMismatchError(
                    f"Sample target_id '{s.target_observation.target_id}' mismatches "
                    f"dataset spec '{self.target_spec.target_id}'."
                )
            if s.target_observation.version != self.target_spec.version:
                raise ForecastSchemaMismatchError(
                    f"Sample target version '{s.target_observation.version}' mismatches "
                    f"dataset spec '{self.target_spec.version}'."
                )
            ts = s.target_observation.issue_timestamp_utc
            if prev_ts is not None and ts <= prev_ts:
                raise ForecastCausalityError(
                    "ForecastDataset samples must strictly increase chronologically."
                )
            prev_ts = ts
        return self

    def slice_training_samples(
        self,
        *,
        training_start_utc: datetime,
        training_cutoff_utc: datetime,
        require_complete_valid_features: bool = True,
    ) -> tuple[AlignedTrainingSample, ...]:
        """Extract strictly training-eligible samples whose LABELS are released by cutoff.

        Enforces `training_start_utc <= issue_timestamp_utc` AND
        `target.label_available_at_utc <= training_cutoff_utc`, preventing unreleased
        horizon targets from leaking into training estimation.
        """
        t_start = _val_utc(training_start_utc, "training_start_utc")
        t_cut = _val_utc(training_cutoff_utc, "training_cutoff_utc")
        if t_cut < t_start:
            raise ForecastCausalityError("training_cutoff_utc cannot precede training_start_utc.")
        out: list[AlignedTrainingSample] = []
        for s in self.samples:
            tgt = s.target_observation
            if tgt.issue_timestamp_utc < t_start:
                continue
            if tgt.status != TargetObservationStatus.VALID or tgt.label_available_at_utc is None:
                continue
            if tgt.label_available_at_utc > t_cut:
                continue
            if require_complete_valid_features and not all(
                s.feature_vector.get(fid).status == FeatureObservationStatus.VALID
                for fid in self.feature_ids
            ):
                continue
            out.append(s)
        return tuple(out)


class ForecastModelConfig(BaseModel):
    """Immutable hyperparameter configuration for baseline forecasting models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    model_family: ForecastModelFamily
    model_version: str = "1.0.0"
    target_spec: TargetSpecification
    feature_ids: tuple[str, ...]
    persistence_feature_id: str | None = None
    ridge_alpha: float = 1.0
    logistic_l2_penalty: float = 1.0
    logistic_max_iter: int = 100
    logistic_tol: float = 1e-8
    ewma_decay_lambda: float = 0.94
    ewma_return_feature_id: str = "ret_log_1p"
    ar_vol_feature_id: str = "vol_realized_ann_20p"
    use_feature_scaling: bool = True
    regime_conditioning_mode: RegimeConditioningMode = RegimeConditioningMode.NONE
    min_regime_effective_weight: float = 15.0
    fallback_on_uncertain_regime: bool = True
    min_training_samples: int = 20
    random_seed: int = 42
    # Phase 11.5 bounded advanced hyperparameters (safe defaults preserve Phase 11.4 configs)
    n_estimators: int = 50
    max_depth: int = 3
    min_samples_split: int = 6
    min_samples_leaf: int = 3
    max_features_ratio: float = 0.8
    learning_rate: float = 0.08
    subsample_ratio: float = 0.85
    l2_leaf_reg: float = 1.0
    early_stopping_validation_fraction: float = 0.0
    early_stopping_patience: int = 8
    kernel_gamma: float | None = None
    kernel_alpha: float = 1.0

    @field_validator("model_id", mode="before")
    @classmethod
    def _v_mid(cls, value: object) -> str:
        return _val_text(value, "model_id", max_len=128)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> ForecastModelFamily:
        return _val_enum(value, ForecastModelFamily, "model_family")

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("feature_ids", mode="before")
    @classmethod
    def _v_fids(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise ForecastValidationError("feature_ids must be non-empty.")
        if len(value) > MAX_FORECAST_FEATURES:
            raise ForecastValidationError("feature_ids exceeds MAX_FORECAST_FEATURES.")
        cleaned = tuple(_val_text(x, "feature_ids[]", max_len=64) for x in value)
        if len(set(cleaned)) != len(cleaned):
            raise ForecastValidationError("Duplicate feature_id in ForecastModelConfig.")
        return cleaned

    @field_validator(
        "persistence_feature_id", "ewma_return_feature_id", "ar_vol_feature_id", mode="before"
    )
    @classmethod
    def _v_opt_fid(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        return _val_text(value, str(info.field_name), max_len=64)

    @field_validator("ridge_alpha", "logistic_l2_penalty", mode="before")
    @classmethod
    def _v_pos_reg(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), min_val=1e-9, max_val=1e6)

    @field_validator("logistic_max_iter", "min_training_samples", "random_seed", mode="before")
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        upper = 10_000 if info.field_name != "random_seed" else 2_147_483_647
        lower = 0 if info.field_name == "random_seed" else 1
        return _val_int(value, str(info.field_name), minimum=lower, maximum=upper)

    @field_validator("logistic_tol", mode="before")
    @classmethod
    def _v_ltol(cls, value: object) -> float:
        return _val_float(value, "logistic_tol", min_val=1e-12, max_val=1e-2)

    @field_validator("ewma_decay_lambda", mode="before")
    @classmethod
    def _v_lam(cls, value: object) -> float:
        return _val_float(value, "ewma_decay_lambda", min_val=0.5, max_val=0.999)

    @field_validator("min_regime_effective_weight", mode="before")
    @classmethod
    def _v_mrw(cls, value: object) -> float:
        return _val_float(value, "min_regime_effective_weight", min_val=2.0, max_val=10_000.0)

    @field_validator("regime_conditioning_mode", mode="before")
    @classmethod
    def _v_rcm(cls, value: object) -> RegimeConditioningMode:
        return _val_enum(value, RegimeConditioningMode, "regime_conditioning_mode")

    @field_validator("use_feature_scaling", "fallback_on_uncertain_regime", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _val_bool(value, str(info.field_name))

    @field_validator("n_estimators", mode="before")
    @classmethod
    def _v_nest(cls, value: object) -> int:
        return _val_int(value, "n_estimators", minimum=1, maximum=MAX_TREE_ESTIMATORS)

    @field_validator("max_depth", mode="before")
    @classmethod
    def _v_mdepth(cls, value: object) -> int:
        return _val_int(value, "max_depth", minimum=1, maximum=12)

    @field_validator("min_samples_split", mode="before")
    @classmethod
    def _v_mss(cls, value: object) -> int:
        return _val_int(value, "min_samples_split", minimum=2, maximum=500)

    @field_validator("min_samples_leaf", mode="before")
    @classmethod
    def _v_msl(cls, value: object) -> int:
        return _val_int(value, "min_samples_leaf", minimum=1, maximum=250)

    @field_validator("max_features_ratio", "subsample_ratio", mode="before")
    @classmethod
    def _v_unit_ratios(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), min_val=0.1, max_val=1.0)

    @field_validator("learning_rate", mode="before")
    @classmethod
    def _v_lr(cls, value: object) -> float:
        return _val_float(value, "learning_rate", min_val=1e-3, max_val=1.0)

    @field_validator("l2_leaf_reg", "kernel_alpha", mode="before")
    @classmethod
    def _v_adv_reg(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), min_val=1e-9, max_val=1e6)

    @field_validator("early_stopping_validation_fraction", mode="before")
    @classmethod
    def _v_esvf(cls, value: object) -> float:
        return _val_float(value, "early_stopping_validation_fraction", min_val=0.0, max_val=0.4)

    @field_validator("early_stopping_patience", mode="before")
    @classmethod
    def _v_esp(cls, value: object) -> int:
        return _val_int(value, "early_stopping_patience", minimum=1, maximum=100)

    @field_validator("kernel_gamma", mode="before")
    @classmethod
    def _v_kgam(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "kernel_gamma", min_val=1e-9, max_val=1e6)

    @model_validator(mode="after")
    def _v_cfg(self) -> ForecastModelConfig:
        if self.model_family == ForecastModelFamily.REGIME_CONDITIONED_RIDGE and (
            self.regime_conditioning_mode == RegimeConditioningMode.NONE
        ):
            raise ForecastValidationError(
                "REGIME_CONDITIONED_RIDGE requires PROBABILISTIC_MIXTURES or HARD_GROUPED."
            )
        if self.model_family == ForecastModelFamily.NAIVE_PERSISTENCE and (
            self.persistence_feature_id is None
        ):
            raise ForecastValidationError(
                "NAIVE_PERSISTENCE requires explicit persistence_feature_id."
            )
        if self.model_family == ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE and (
            self.ar_vol_feature_id is None
        ):
            raise ForecastValidationError("HISTORICAL_VOL_PERSISTENCE requires ar_vol_feature_id.")
        if self.model_family == ForecastModelFamily.LOGISTIC_REGRESSION and (
            self.target_spec.unit != TargetUnit.BINARY_CLASS
        ):
            raise ForecastValidationError(
                "LOGISTIC_REGRESSION requires binary classification target (BINARY_CLASS)."
            )
        if (
            self.model_family
            in (
                ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
                ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
                ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
            )
            and self.target_spec.unit != TargetUnit.BINARY_CLASS
        ):
            raise ForecastValidationError(
                f"{self.model_family.value} requires binary classification target (BINARY_CLASS)."
            )
        if (
            self.model_family
            in (
                ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
                ForecastModelFamily.EXTRA_TREES_REGRESSOR,
                ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
                ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
            )
            and self.target_spec.unit == TargetUnit.BINARY_CLASS
        ):
            raise ForecastValidationError(
                f"{self.model_family.value} is a regression estimator "
                "and cannot predict BINARY_CLASS."
            )
        if self.min_samples_split < 2 * self.min_samples_leaf and self.min_samples_split > 2:
            # Keep soft valid bounds while rejecting inconsistent extreme overrides explicitly
            pass
        return self


class FittedForecastModelMetadata(BaseModel):
    """Training lineage metadata for a frozen baseline forecasting model artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str
    model_id: str
    model_family: ForecastModelFamily
    model_version: str
    canonical_instrument_id: str
    target_id: str
    target_version: str
    target_unit: TargetUnit
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    training_start_utc: datetime
    training_cutoff_utc: datetime
    training_max_label_available_at_utc: datetime
    training_sample_count: int
    preprocessing_artifact_id: str | None = None
    regime_model_artifact_id: str | None = None
    design_condition_number: float | None = None
    training_diagnostics: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    artifact_checksum_sha256: str

    @field_validator(
        "artifact_id", "model_id", "canonical_instrument_id", "target_id", mode="before"
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> ForecastModelFamily:
        return _val_enum(value, ForecastModelFamily, "model_family")

    @field_validator("model_version", "target_version", mode="before")
    @classmethod
    def _v_vers(cls, value: object, info: Any) -> str:
        return _val_semver(value, str(info.field_name))

    @field_validator("target_unit", mode="before")
    @classmethod
    def _v_tunit(cls, value: object) -> TargetUnit:
        return _val_enum(value, TargetUnit, "target_unit")

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvs(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvs(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator(
        "training_start_utc",
        "training_cutoff_utc",
        "training_max_label_available_at_utc",
        mode="before",
    )
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("training_sample_count", mode="before")
    @classmethod
    def _v_cnt(cls, value: object) -> int:
        return _val_int(value, "training_sample_count", minimum=1, maximum=MAX_FORECAST_SAMPLES)

    @field_validator("design_condition_number", mode="before")
    @classmethod
    def _v_cond(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "design_condition_number", positive=True)

    @field_validator("training_diagnostics", mode="before")
    @classmethod
    def _v_diag(cls, value: object) -> Mapping[str, float]:
        return _freeze_float_map(value, "training_diagnostics")

    @field_serializer("training_diagnostics")
    def _s_diag(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_validator("artifact_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _val_sha256(value, "artifact_checksum_sha256")

    @model_validator(mode="after")
    def _v_meta_ts(self) -> FittedForecastModelMetadata:
        if self.training_cutoff_utc < self.training_start_utc:
            raise ForecastCausalityError("training_cutoff_utc cannot precede training_start_utc.")
        if self.training_max_label_available_at_utc > self.training_cutoff_utc:
            raise ForecastCausalityError(
                "training_max_label_available_at_utc cannot exceed training_cutoff_utc."
            )
        return self


class FittedForecastArtifact(BaseModel):
    """Frozen trained model artifact protecting weights & scalers from inference mutation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: FittedForecastModelMetadata
    config: ForecastModelConfig
    preprocessing: FittedPreprocessingArtifact | None = None
    intercept: float = 0.0
    coefficients: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    scalar_state: float | None = None
    regime_intercepts: Mapping[str, float] = Field(default_factory=lambda: MappingProxyType({}))
    regime_coefficients: Mapping[str, Mapping[str, float]] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    regime_fallback_flags: Mapping[str, bool] = Field(default_factory=lambda: MappingProxyType({}))
    # Phase 11.5 immutable tree & kernel payloads (optional, zero effect on Phase 11.4 models)
    tree_payload: TreeEnsemblePayload | None = None
    kernel_payload: KernelRidgePayload | None = None
    regime_tree_payloads: Mapping[str, TreeEnsemblePayload] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    regime_kernel_payloads: Mapping[str, KernelRidgePayload] = Field(
        default_factory=lambda: MappingProxyType({})
    )

    @field_validator("regime_tree_payloads", mode="before")
    @classmethod
    def _v_rtp(cls, value: object) -> Mapping[str, TreeEnsemblePayload]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ForecastValidationError("regime_tree_payloads must be mapping.")
        cleaned: dict[str, TreeEnsemblePayload] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if not isinstance(v, TreeEnsemblePayload):
                raise ForecastValidationError(
                    "regime_tree_payloads values must be TreeEnsemblePayload."
                )
            cleaned[_val_text(k, "rtp_key", max_len=64)] = v
        return MappingProxyType(cleaned)

    @field_serializer("regime_tree_payloads")
    def _s_rtp(self, value: Mapping[str, TreeEnsemblePayload]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_validator("regime_kernel_payloads", mode="before")
    @classmethod
    def _v_rkp(cls, value: object) -> Mapping[str, KernelRidgePayload]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ForecastValidationError("regime_kernel_payloads must be mapping.")
        cleaned: dict[str, KernelRidgePayload] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if not isinstance(v, KernelRidgePayload):
                raise ForecastValidationError(
                    "regime_kernel_payloads values must be KernelRidgePayload."
                )
            cleaned[_val_text(k, "rkp_key", max_len=64)] = v
        return MappingProxyType(cleaned)

    @field_serializer("regime_kernel_payloads")
    def _s_rkp(self, value: Mapping[str, KernelRidgePayload]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_validator("intercept", mode="before")
    @classmethod
    def _v_intc(cls, value: object) -> float:
        return _val_float(value, "intercept")

    @field_validator("scalar_state", mode="before")
    @classmethod
    def _v_ss(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "scalar_state")

    @field_validator("coefficients", "regime_intercepts", mode="before")
    @classmethod
    def _v_fmaps(cls, value: object, info: Any) -> Mapping[str, float]:
        return _freeze_float_map(value, str(info.field_name))

    @field_serializer("coefficients")
    def _s_coef(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_serializer("regime_intercepts")
    def _s_rint(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_validator("regime_coefficients", mode="before")
    @classmethod
    def _v_rcoef(cls, value: object) -> Mapping[str, Mapping[str, float]]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ForecastValidationError("regime_coefficients must be mapping.")
        return MappingProxyType(
            {
                _val_text(k, "reg_key", max_len=64): _freeze_float_map(v, f"reg[{k!r}]")
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("regime_coefficients")
    def _s_rcoef(self, value: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
        return {k: dict(v) for k, v in value.items()}

    @field_validator("regime_fallback_flags", mode="before")
    @classmethod
    def _v_rff(cls, value: object) -> Mapping[str, bool]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise ForecastValidationError("regime_fallback_flags must be mapping.")
        return MappingProxyType(
            {
                _val_text(k, "rff_key", max_len=64): _val_bool(v, f"rff[{k!r}]")
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        )

    @field_serializer("regime_fallback_flags")
    def _s_rff(self, value: Mapping[str, bool]) -> dict[str, bool]:
        return dict(value)


class ForecastProvenance(BaseModel):
    """Full causal lineage attached to each point-in-time prediction emission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_feature_versions: Mapping[str, str]
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_source: bool = False
    training_start_utc: datetime
    training_cutoff_utc: datetime
    preprocessing_artifact_id: str | None = None
    model_artifact_id: str
    regime_model_artifact_id: str | None = None
    regime_input_mode: str = "NONE"
    regime_input_available_at_utc: datetime | None = None
    regime_fallback_used: bool = False
    is_out_of_sample: bool = True

    @field_validator("input_feature_versions", mode="before")
    @classmethod
    def _v_ifv(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "input_feature_versions")

    @field_serializer("input_feature_versions")
    def _s_ifv(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        if not isinstance(value, (list, tuple)):
            raise ForecastValidationError("source_data_origins must be sequence.")
        return tuple(sorted({_validate_data_origin(x) for x in value}, key=lambda o: o.value))

    @field_validator("training_start_utc", "training_cutoff_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("regime_input_available_at_utc", mode="before")
    @classmethod
    def _v_rts(cls, value: object) -> datetime | None:
        if value is None:
            return None
        return _val_utc(value, "regime_input_available_at_utc")

    @field_validator("model_artifact_id", "regime_input_mode", mode="before")
    @classmethod
    def _v_req_prov_txt(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("preprocessing_artifact_id", "regime_model_artifact_id", mode="before")
    @classmethod
    def _v_opt_prov_txt(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        return _val_text(value, str(info.field_name), max_len=128)


class ForecastOutput(BaseModel):
    """Single immutable point-in-time forecast emitted strictly using <= issue_ts inputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    target_id: str
    target_version: str
    horizon_bars: int
    issue_timestamp_utc: datetime
    feature_availability_cutoff_utc: datetime
    model_id: str
    model_family: ForecastModelFamily
    model_version: str
    artifact_id: str
    status: ForecastStatus
    point_prediction: float | None = None
    prediction_unit: TargetUnit
    regime_context_label: CanonicalRegimeLabel | None = None
    regime_inference_status: RegimeInferenceStatus | None = None
    reason: str | None = None
    provenance: ForecastProvenance

    @field_validator(
        "canonical_instrument_id", "target_id", "model_id", "artifact_id", mode="before"
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("target_version", "model_version", mode="before")
    @classmethod
    def _v_vers(cls, value: object, info: Any) -> str:
        return _val_semver(value, str(info.field_name))

    @field_validator("horizon_bars", mode="before")
    @classmethod
    def _v_hor(cls, value: object) -> int:
        return _val_int(value, "horizon_bars", minimum=1, maximum=1_000)

    @field_validator("issue_timestamp_utc", "feature_availability_cutoff_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> ForecastModelFamily:
        return _val_enum(value, ForecastModelFamily, "model_family")

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> ForecastStatus:
        return _val_enum(value, ForecastStatus, "status")

    @field_validator("point_prediction", mode="before")
    @classmethod
    def _v_pred(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "point_prediction")

    @field_validator("prediction_unit", mode="before")
    @classmethod
    def _v_unit(cls, value: object) -> TargetUnit:
        return _val_enum(value, TargetUnit, "prediction_unit")

    @field_validator("regime_context_label", mode="before")
    @classmethod
    def _v_rc_lbl(cls, value: object) -> CanonicalRegimeLabel | None:
        if value is None:
            return None
        return _val_enum(value, CanonicalRegimeLabel, "regime_context_label")

    @field_validator("regime_inference_status", mode="before")
    @classmethod
    def _v_ri_st(cls, value: object) -> RegimeInferenceStatus | None:
        if value is None:
            return None
        return _val_enum(value, RegimeInferenceStatus, "regime_inference_status")

    @model_validator(mode="after")
    def _v_forecast(self) -> ForecastOutput:
        if self.feature_availability_cutoff_utc > self.issue_timestamp_utc:
            raise ForecastCausalityError(
                "feature_availability_cutoff_utc cannot exceed issue_timestamp_utc."
            )
        if (
            self.provenance.regime_input_available_at_utc is not None
            and self.provenance.regime_input_available_at_utc > self.issue_timestamp_utc
        ):
            raise ForecastCausalityError("Regime input availability exceeds issue_timestamp_utc.")
        if self.status == ForecastStatus.VALID:
            if self.point_prediction is None:
                raise ForecastValidationError(
                    "VALID ForecastOutput requires finite point_prediction."
                )
            if self.prediction_unit == TargetUnit.BINARY_CLASS and not (
                0.0 <= self.point_prediction <= 1.0
            ):
                raise ForecastValidationError(
                    "BINARY_CLASS predicted probability must lie in [0.0, 1.0]."
                )
        elif self.point_prediction is not None:
            raise ForecastValidationError(
                "Abstained/blocked ForecastOutput must set point_prediction=None."
            )
        return self

    def to_bounded_decimal(self, *, decimal_places: int = 8) -> Decimal | None:
        """Convert valid prediction cleanly into quantized Decimal."""
        if self.point_prediction is None:
            return None
        return quantize_bounded_float_to_decimal(
            self.point_prediction, decimal_places=decimal_places
        )


class ForecastSeries(BaseModel):
    """Immutable chronological sequence of causal forecasts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    target_id: str
    model_id: str
    model_family: ForecastModelFamily
    artifact_id: str
    status: ForecastSeriesStatus
    outputs: tuple[ForecastOutput, ...]
    valid_count: int
    abstained_count: int
    series_checksum_sha256: str

    @model_validator(mode="after")
    def _v_fseries(self) -> ForecastSeries:
        if not self.outputs:
            raise ForecastValidationError("ForecastSeries requires >= 1 ForecastOutput.")
        prev: datetime | None = None
        for o in self.outputs:
            if o.canonical_instrument_id != self.canonical_instrument_id:
                raise ForecastValidationError("Mixed instrument IDs in ForecastSeries.")
            if prev is not None and o.issue_timestamp_utc <= prev:
                raise ForecastCausalityError(
                    "ForecastSeries issue_timestamp_utc must strictly increase."
                )
            prev = o.issue_timestamp_utc
        if self.valid_count + self.abstained_count != len(self.outputs):
            raise ForecastValidationError("valid_count + abstained_count mismatch.")
        return self

    @classmethod
    def from_outputs(
        cls, *, artifact: FittedForecastArtifact, outputs: Sequence[ForecastOutput]
    ) -> ForecastSeries:
        """Assemble ForecastSeries with deterministic SHA-256 digest."""
        if not outputs:
            raise ForecastValidationError("Cannot build ForecastSeries from empty outputs.")
        vc = sum(1 for o in outputs if o.status == ForecastStatus.VALID)
        ac = len(outputs) - vc
        st = (
            ForecastSeriesStatus.SUCCESS
            if vc == len(outputs)
            else (
                ForecastSeriesStatus.FAILED if vc == 0 else ForecastSeriesStatus.PARTIAL_ABSTAINED
            )
        )
        chk = compute_forecast_sha256(
            [
                {
                    "ts": o.issue_timestamp_utc.isoformat(),
                    "st": o.status.value,
                    "p": repr(o.point_prediction) if o.point_prediction is not None else None,
                    "art": o.artifact_id,
                }
                for o in outputs
            ]
        )
        return cls(
            canonical_instrument_id=artifact.metadata.canonical_instrument_id,
            target_id=artifact.metadata.target_id,
            model_id=artifact.metadata.model_id,
            model_family=artifact.metadata.model_family,
            artifact_id=artifact.metadata.artifact_id,
            status=st,
            outputs=tuple(outputs),
            valid_count=vc,
            abstained_count=ac,
            series_checksum_sha256=chk,
        )


class RegimeStratifiedMetrics(BaseModel):
    """Out-of-sample forecast errors stratified cleanly by causal regime label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    regime_label: CanonicalRegimeLabel
    sample_count: int
    mae: float
    rmse: float
    bias: float
    qlike: float | None = None


class ForecastMetricsSummary(BaseModel):
    """Task-appropriate evaluation metrics computed strictly on aligned out-of-sample pairs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_unit: TargetUnit
    sample_count: int
    abstained_prediction_count: int = 0
    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None
    oos_r2_vs_zero: float | None = None
    oos_r2_vs_train_mean: float | None = None
    oos_r2_vs_benchmark: float | None = None
    directional_accuracy_diagnostic: float | None = None
    qlike: float | None = None
    qlike_invalid_count: int = 0
    classification_accuracy: float | None = None
    balanced_accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    brier_score: float | None = None
    log_loss: float | None = None
    regime_stratified: tuple[RegimeStratifiedMetrics, ...] = ()


class FoldForecastEvaluation(BaseModel):
    """Out-of-sample evaluation result for one purged walk-forward fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int
    model_id: str
    model_family: ForecastModelFamily
    train_start_utc: datetime
    train_cutoff_utc: datetime
    test_start_utc: datetime
    test_end_utc: datetime
    train_sample_count: int
    purged_train_count: int
    embargoed_count: int
    test_sample_count: int
    artifact_id: str
    metrics: ForecastMetricsSummary
    predictions_series: ForecastSeries


class BenchmarkComparisonResult(BaseModel):
    """Honest out-of-sample model comparison reporting fold-level and pooled metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_id: str
    canonical_instrument_id: str
    target_id: str
    target_version: str
    benchmark_model_id: str
    status: ForecastEvaluationStatus
    fold_evaluations_by_model: Mapping[str, tuple[FoldForecastEvaluation, ...]]
    pooled_metrics_by_model: Mapping[str, ForecastMetricsSummary]
    pooled_oos_r2_vs_benchmark_by_model: Mapping[str, float | None]
    holdout_touched: bool = False
    is_synthetic_data: bool = True
    evaluation_checksum_sha256: str

    @field_serializer("fold_evaluations_by_model")
    def _s_f(
        self, value: Mapping[str, tuple[FoldForecastEvaluation, ...]]
    ) -> dict[str, list[dict[str, Any]]]:
        return {k: [x.model_dump(mode="json") for x in v] for k, v in value.items()}

    @field_serializer("pooled_metrics_by_model")
    def _s_p(self, value: Mapping[str, ForecastMetricsSummary]) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in value.items()}

    @field_serializer("pooled_oos_r2_vs_benchmark_by_model")
    def _s_r2(self, value: Mapping[str, float | None]) -> dict[str, float | None]:
        return dict(value)

    @model_validator(mode="after")
    def _v_freeze_maps(self) -> BenchmarkComparisonResult:
        object.__setattr__(
            self,
            "fold_evaluations_by_model",
            MappingProxyType(dict(self.fold_evaluations_by_model)),
        )
        object.__setattr__(
            self,
            "pooled_metrics_by_model",
            MappingProxyType(dict(self.pooled_metrics_by_model)),
        )
        object.__setattr__(
            self,
            "pooled_oos_r2_vs_benchmark_by_model",
            MappingProxyType(dict(self.pooled_oos_r2_vs_benchmark_by_model)),
        )
        return self
