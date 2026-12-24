"""Immutable Pydantic v2 contracts for OptionsLab Phase 11.3 market-regime detection."""

from __future__ import annotations

import math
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
from ml.features.exceptions import FeatureCalculationError
from ml.features.models import (
    isolated_ml_decimal_context,
    quantize_bounded_float_to_decimal,
    validate_finite_float,
)
from ml.regimes.enums import (
    CanonicalizationBasis,
    CanonicalRegimeLabel,
    CovarianceRegularizationMode,
    HMMInitDistributionMode,
    InitializationStrategy,
    PreprocessingMethod,
    RegimeInferenceStatus,
    RegimeModelFamily,
    RegimeSeriesStatus,
    RegimeTrendDescriptor,
)
from ml.regimes.exceptions import (
    RegimeCausalityError,
    RegimeResourceLimitError,
    RegimeValidationError,
)
from ml.regimes.provenance import compute_regime_sha256

__all__ = [
    "MAX_REGIME_COMPONENTS",
    "MAX_REGIME_FEATURES",
    "MAX_REGIME_SAMPLES",
    "PROBABILITY_SUM_TOLERANCE",
    "FittedGMMArtifact",
    "FittedHMMArtifact",
    "FittedPreprocessingArtifact",
    "FittedRegimeModelMetadata",
    "GMMRegimeConfig",
    "GaussianEmissionParams",
    "HMMRegimeConfig",
    "RegimeDiagnostics",
    "RegimeInferenceResult",
    "RegimeInferenceSeries",
    "RegimePreprocessingConfig",
    "RegimeProbabilityVector",
    "RegimeProvenance",
    "RegimeStateDefinition",
    "RegimeTransitionEvent",
    "RuleHysteresisConfig",
    "canonical_labels_for_k",
]

MAX_REGIME_COMPONENTS: int = 4
MAX_REGIME_FEATURES: int = 16
MAX_PREPROCESSING_FEATURES: int = 32
MAX_REGIME_SAMPLES: int = 50_000
PROBABILITY_SUM_TOLERANCE: float = 1e-9

_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def canonical_labels_for_k(k: int) -> tuple[CanonicalRegimeLabel, ...]:
    """Return canonical ascending-volatility labels matching component count K in {2, 3, 4}."""
    if k == 2:
        return (
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
        )
    if k == 3:
        return (
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.NORMAL_VOLATILITY,
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
        )
    if k == 4:
        return (
            CanonicalRegimeLabel.LOW_VOLATILITY,
            CanonicalRegimeLabel.NORMAL_VOLATILITY,
            CanonicalRegimeLabel.ELEVATED_VOLATILITY,
            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
        )
    raise RegimeValidationError(
        f"Unsupported regime component count K={k}; must be in {{2, 3, 4}}."
    )


def _val_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise RegimeValidationError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise RegimeValidationError(
            f"{field_name} ({dt.isoformat()}) must lie within "
            f"[{_MIN_UTC.isoformat()}, {_MAX_UTC.isoformat()}]."
        )
    return dt


def _val_text(value: object, field_name: str, *, max_len: int = 256) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise RegimeValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise RegimeResourceLimitError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _val_semver(value: object, field_name: str) -> str:
    cleaned = _val_text(value, field_name, max_len=32)
    if not _SEMVER_RE.match(cleaned):
        raise RegimeValidationError(f"{field_name} '{cleaned}' must follow MAJOR.MINOR.PATCH.")
    return cleaned


def _val_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise RegimeValidationError(f"{field_name} must be a 64-character lowercase SHA-256 hex.")
    return value


def _val_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RegimeValidationError(f"{field_name} must be an int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise RegimeValidationError(f"{field_name} must be in [{minimum}, {maximum}]; got {value}.")
    return value


def _val_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise RegimeValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _val_float(
    value: object, field_name: str, *, min_val: float | None = None, max_val: float | None = None
) -> float:
    try:
        out = validate_finite_float(value, field_name)
    except FeatureCalculationError as exc:
        raise RegimeValidationError(str(exc)) from exc
    if min_val is not None and out < min_val:
        raise RegimeValidationError(f"{field_name} ({out}) must be >= {min_val}.")
    if max_val is not None and out > max_val:
        raise RegimeValidationError(f"{field_name} ({out}) must be <= {max_val}.")
    return out


def _val_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _val_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise RegimeValidationError(f"Unsupported {enum_cls.__name__}: '{value}'.") from exc
    raise RegimeValidationError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise RegimeValidationError(f"{field_name} must be a mapping.")
    cleaned = {
        _val_text(k, f"{field_name}.key", max_len=128): _val_text(
            v, f"{field_name}[{k!r}]", max_len=256
        )
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
    }
    return MappingProxyType(cleaned)


class RegimePreprocessingConfig(BaseModel):
    """Configuration governing strictly training-only preprocessing estimation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: PreprocessingMethod = PreprocessingMethod.ROBUST_MEDIAN_IQR
    min_scale_floor: float = 1e-8
    max_abs_standardized_clip: float | None = None

    @field_validator("method", mode="before")
    @classmethod
    def _v_method(cls, value: object) -> PreprocessingMethod:
        return _val_enum(value, PreprocessingMethod, "method")

    @field_validator("min_scale_floor", mode="before")
    @classmethod
    def _v_floor(cls, value: object) -> float:
        return _val_float(value, "min_scale_floor", min_val=1e-12, max_val=1e-2)

    @field_validator("max_abs_standardized_clip", mode="before")
    @classmethod
    def _v_clip(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "max_abs_standardized_clip", min_val=2.0, max_val=100.0)


class RuleHysteresisConfig(BaseModel):
    """Explicit configurable research-default thresholds for R1 rule-based classifier.

    Note: Default threshold magnitudes represent transparent research heuristics for initial
    benchmarking, not empirically calibrated market truths.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str = "1.0.0"
    vol_feature_id: str = "vol_realized_ann_20p"
    vol_ratio_feature_id: str = "vol_ratio_5p_20p"
    trend_feature_id: str | None = "trend_ewma_ratio_12_26"
    low_vol_enter_threshold: float = 0.12
    low_vol_exit_threshold: float = 0.145
    stress_vol_enter_threshold: float = 0.22
    stress_vol_exit_threshold: float = 0.19
    stress_ratio_enter_threshold: float = 1.45
    stress_ratio_exit_threshold: float = 1.25
    trend_neutral_band: float = 0.01
    low_enter_confirm_bars: int = 2
    low_exit_confirm_bars: int = 2
    stress_enter_confirm_bars: int = 1
    stress_exit_confirm_bars: int = 2
    initial_regime: CanonicalRegimeLabel = CanonicalRegimeLabel.NORMAL_VOLATILITY
    initialize_from_first_valid: bool = True
    uncertainty_entropy_threshold: float = 0.70

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("vol_feature_id", "vol_ratio_feature_id", mode="before")
    @classmethod
    def _v_fids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=64)

    @field_validator("trend_feature_id", mode="before")
    @classmethod
    def _v_trend_fid(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_text(value, "trend_feature_id", max_len=64)

    @field_validator(
        "low_vol_enter_threshold",
        "low_vol_exit_threshold",
        "stress_vol_enter_threshold",
        "stress_vol_exit_threshold",
        "stress_ratio_enter_threshold",
        "stress_ratio_exit_threshold",
        "trend_neutral_band",
        "uncertainty_entropy_threshold",
        mode="before",
    )
    @classmethod
    def _v_floats(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), min_val=0.0, max_val=100.0)

    @field_validator(
        "low_enter_confirm_bars",
        "low_exit_confirm_bars",
        "stress_enter_confirm_bars",
        "stress_exit_confirm_bars",
        mode="before",
    )
    @classmethod
    def _v_bars(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=1, maximum=30)

    @field_validator("initial_regime", mode="before")
    @classmethod
    def _v_init_reg(cls, value: object) -> CanonicalRegimeLabel:
        reg = _val_enum(value, CanonicalRegimeLabel, "initial_regime")
        if reg == CanonicalRegimeLabel.ELEVATED_VOLATILITY:
            raise RegimeValidationError(
                "R1 uses 3 core tiers: LOW_VOLATILITY, NORMAL_VOLATILITY, HIGH_VOLATILITY_STRESS."
            )
        return reg

    @field_validator("initialize_from_first_valid", mode="before")
    @classmethod
    def _v_bool(cls, value: object) -> bool:
        return _val_bool(value, "initialize_from_first_valid")

    @model_validator(mode="after")
    def _v_hysteresis_order(self) -> RuleHysteresisConfig:
        if self.low_vol_enter_threshold <= 0.0:
            raise RegimeValidationError("low_vol_enter_threshold must be strictly positive.")
        if self.low_vol_exit_threshold < self.low_vol_enter_threshold:
            raise RegimeValidationError(
                "low_vol_exit_threshold must be >= low_vol_enter_threshold (hysteresis gap)."
            )
        if self.stress_vol_exit_threshold <= self.low_vol_exit_threshold:
            raise RegimeValidationError(
                "stress_vol_exit_threshold must strictly exceed low_vol_exit_threshold."
            )
        if self.stress_vol_enter_threshold < self.stress_vol_exit_threshold:
            raise RegimeValidationError(
                "stress_vol_enter_threshold must be >= stress_vol_exit_threshold (hysteresis gap)."
            )
        if self.stress_ratio_enter_threshold < self.stress_ratio_exit_threshold:
            raise RegimeValidationError(
                "stress_ratio_enter_threshold must be >= stress_ratio_exit_threshold."
            )
        if self.uncertainty_entropy_threshold > 1.0:
            raise RegimeValidationError("uncertainty_entropy_threshold must be <= 1.0.")
        return self


class GMMRegimeConfig(BaseModel):
    """Configuration for R2 Regularized Gaussian Mixture Model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str = "1.0.0"
    n_components: int = 3
    covariance_mode: CovarianceRegularizationMode = CovarianceRegularizationMode.FULL_RIDGE
    covariance_regularization: float = 1e-3
    max_iter: int = 200
    tol: float = 1e-6
    n_init: int = 5
    random_seed: int = 42
    init_strategy: InitializationStrategy = InitializationStrategy.KMEANS_PLUS_PLUS
    min_component_occupancy_ratio: float = 0.05
    min_samples_required: int = 30
    canonical_volatility_feature_id: str = "vol_realized_ann_20p"
    uncertainty_max_prob_threshold: float = 0.65
    uncertainty_entropy_threshold: float = 0.70

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("n_components", mode="before")
    @classmethod
    def _v_k(cls, value: object) -> int:
        return _val_int(value, "n_components", minimum=2, maximum=MAX_REGIME_COMPONENTS)

    @field_validator("covariance_mode", mode="before")
    @classmethod
    def _v_cmode(cls, value: object) -> CovarianceRegularizationMode:
        return _val_enum(value, CovarianceRegularizationMode, "covariance_mode")

    @field_validator("init_strategy", mode="before")
    @classmethod
    def _v_istrat(cls, value: object) -> InitializationStrategy:
        return _val_enum(value, InitializationStrategy, "init_strategy")

    @field_validator("covariance_regularization", mode="before")
    @classmethod
    def _v_reg(cls, value: object) -> float:
        return _val_float(value, "covariance_regularization", min_val=1e-6, max_val=1.0)

    @field_validator("tol", mode="before")
    @classmethod
    def _v_tol(cls, value: object) -> float:
        return _val_float(value, "tol", min_val=1e-12, max_val=1e-1)

    @field_validator("max_iter", mode="before")
    @classmethod
    def _v_iter(cls, value: object) -> int:
        return _val_int(value, "max_iter", minimum=1, maximum=5_000)

    @field_validator("n_init", mode="before")
    @classmethod
    def _v_ninit(cls, value: object) -> int:
        return _val_int(value, "n_init", minimum=1, maximum=50)

    @field_validator("random_seed", mode="before")
    @classmethod
    def _v_seed(cls, value: object) -> int:
        return _val_int(value, "random_seed", minimum=0, maximum=2_147_483_647)

    @field_validator("min_component_occupancy_ratio", mode="before")
    @classmethod
    def _v_occ(cls, value: object) -> float:
        return _val_float(value, "min_component_occupancy_ratio", min_val=0.01, max_val=0.30)

    @field_validator("min_samples_required", mode="before")
    @classmethod
    def _v_min_s(cls, value: object) -> int:
        return _val_int(value, "min_samples_required", minimum=10, maximum=10_000)

    @field_validator("canonical_volatility_feature_id", mode="before")
    @classmethod
    def _v_cfid(cls, value: object) -> str:
        return _val_text(value, "canonical_volatility_feature_id", max_len=64)

    @field_validator(
        "uncertainty_max_prob_threshold", "uncertainty_entropy_threshold", mode="before"
    )
    @classmethod
    def _v_uthr(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @model_validator(mode="after")
    def _v_occ_sum(self) -> GMMRegimeConfig:
        if self.n_components * self.min_component_occupancy_ratio >= 1.0:
            raise RegimeValidationError(
                "n_components * min_component_occupancy_ratio must be strictly < 1.0."
            )
        return self


class HMMRegimeConfig(BaseModel):
    """Configuration for R3 Forward-Filtered Gaussian Hidden Markov Model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_version: str = "1.0.0"
    n_states: int = 3
    covariance_mode: CovarianceRegularizationMode = CovarianceRegularizationMode.FULL_RIDGE
    covariance_regularization: float = 1e-3
    transition_smoothing_alpha: float = 0.0
    sticky_diagonal_prior: float = 0.85
    max_iter: int = 200
    tol: float = 1e-6
    n_init: int = 5
    random_seed: int = 42
    init_distribution_mode: HMMInitDistributionMode = (
        HMMInitDistributionMode.STATIONARY_DISTRIBUTION
    )
    min_state_occupancy_ratio: float = 0.05
    min_samples_required: int = 40
    canonical_volatility_feature_id: str = "vol_realized_ann_20p"
    uncertainty_max_prob_threshold: float = 0.65
    uncertainty_entropy_threshold: float = 0.70

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("n_states", mode="before")
    @classmethod
    def _v_k(cls, value: object) -> int:
        return _val_int(value, "n_states", minimum=2, maximum=MAX_REGIME_COMPONENTS)

    @field_validator("covariance_mode", mode="before")
    @classmethod
    def _v_cmode(cls, value: object) -> CovarianceRegularizationMode:
        return _val_enum(value, CovarianceRegularizationMode, "covariance_mode")

    @field_validator("init_distribution_mode", mode="before")
    @classmethod
    def _v_initm(cls, value: object) -> HMMInitDistributionMode:
        return _val_enum(value, HMMInitDistributionMode, "init_distribution_mode")

    @field_validator("covariance_regularization", mode="before")
    @classmethod
    def _v_reg(cls, value: object) -> float:
        return _val_float(value, "covariance_regularization", min_val=1e-6, max_val=1.0)

    @field_validator("transition_smoothing_alpha", mode="before")
    @classmethod
    def _v_tsm(cls, value: object) -> float:
        return _val_float(value, "transition_smoothing_alpha", min_val=0.0, max_val=1.0)

    @field_validator("sticky_diagonal_prior", mode="before")
    @classmethod
    def _v_sticky(cls, value: object) -> float:
        return _val_float(value, "sticky_diagonal_prior", min_val=0.35, max_val=0.98)

    @field_validator("tol", mode="before")
    @classmethod
    def _v_tol(cls, value: object) -> float:
        return _val_float(value, "tol", min_val=1e-12, max_val=1e-1)

    @field_validator("max_iter", mode="before")
    @classmethod
    def _v_iter(cls, value: object) -> int:
        return _val_int(value, "max_iter", minimum=1, maximum=5_000)

    @field_validator("n_init", mode="before")
    @classmethod
    def _v_ninit(cls, value: object) -> int:
        return _val_int(value, "n_init", minimum=1, maximum=50)

    @field_validator("random_seed", mode="before")
    @classmethod
    def _v_seed(cls, value: object) -> int:
        return _val_int(value, "random_seed", minimum=0, maximum=2_147_483_647)

    @field_validator("min_state_occupancy_ratio", mode="before")
    @classmethod
    def _v_occ(cls, value: object) -> float:
        return _val_float(value, "min_state_occupancy_ratio", min_val=0.01, max_val=0.30)

    @field_validator("min_samples_required", mode="before")
    @classmethod
    def _v_min_s(cls, value: object) -> int:
        return _val_int(value, "min_samples_required", minimum=15, maximum=10_000)

    @field_validator("canonical_volatility_feature_id", mode="before")
    @classmethod
    def _v_cfid(cls, value: object) -> str:
        return _val_text(value, "canonical_volatility_feature_id", max_len=64)

    @field_validator(
        "uncertainty_max_prob_threshold", "uncertainty_entropy_threshold", mode="before"
    )
    @classmethod
    def _v_uthr(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @model_validator(mode="after")
    def _v_occ_sum(self) -> HMMRegimeConfig:
        if self.n_states * self.min_state_occupancy_ratio >= 1.0:
            raise RegimeValidationError(
                "n_states * min_state_occupancy_ratio must be strictly < 1.0."
            )
        return self


class RegimeStateDefinition(BaseModel):
    """Definition mapping raw component/state index to canonical statistical label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_state_index: int
    canonical_state_index: int
    canonical_label: CanonicalRegimeLabel
    economic_interpretation: str

    @field_validator("raw_state_index", "canonical_state_index", mode="before")
    @classmethod
    def _v_idx(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=0, maximum=MAX_REGIME_COMPONENTS - 1)

    @field_validator("canonical_label", mode="before")
    @classmethod
    def _v_clabel(cls, value: object) -> CanonicalRegimeLabel:
        return _val_enum(value, CanonicalRegimeLabel, "canonical_label")

    @field_validator("economic_interpretation", mode="before")
    @classmethod
    def _v_interp(cls, value: object) -> str:
        return _val_text(value, "economic_interpretation", max_len=256)


class FittedPreprocessingArtifact(BaseModel):
    """Immutable preprocessing transform estimated strictly from training observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str
    artifact_version: str = "1.0.0"
    method: PreprocessingMethod
    canonical_instrument_id: str
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    training_start_utc: datetime
    training_end_utc: datetime
    training_max_available_at_utc: datetime
    sample_count: int
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    min_scale_floor: float
    max_abs_standardized_clip: float | None = None
    training_data_fingerprint_sha256: str

    @field_validator("artifact_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("artifact_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "artifact_version")

    @field_validator("method", mode="before")
    @classmethod
    def _v_method(cls, value: object) -> PreprocessingMethod:
        return _val_enum(value, PreprocessingMethod, "method")

    @field_validator("feature_ids", mode="before")
    @classmethod
    def _v_fids(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError("feature_ids must be a non-empty sequence.")
        if len(value) > MAX_PREPROCESSING_FEATURES:
            raise RegimeResourceLimitError("feature_ids exceeds MAX_PREPROCESSING_FEATURES.")
        cleaned = [_val_text(x, "feature_ids[]", max_len=64) for x in value]
        if len(set(cleaned)) != len(cleaned):
            raise RegimeValidationError("Duplicate feature_id in FittedPreprocessingArtifact.")
        return tuple(cleaned)

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator(
        "training_start_utc",
        "training_end_utc",
        "training_max_available_at_utc",
        mode="before",
    )
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("sample_count", mode="before")
    @classmethod
    def _v_cnt(cls, value: object) -> int:
        return _val_int(value, "sample_count", minimum=1, maximum=MAX_REGIME_SAMPLES)

    @field_validator("centers", "scales", mode="before")
    @classmethod
    def _v_vecs(cls, value: object, info: Any) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError(f"{info.field_name} must be a non-empty numeric tuple.")
        return tuple(_val_float(x, f"{info.field_name}[]") for x in value)

    @field_validator("min_scale_floor", mode="before")
    @classmethod
    def _v_floor(cls, value: object) -> float:
        return _val_float(value, "min_scale_floor", min_val=1e-12, max_val=1e-2)

    @field_validator("max_abs_standardized_clip", mode="before")
    @classmethod
    def _v_clip(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "max_abs_standardized_clip", min_val=2.0, max_val=100.0)

    @field_validator("training_data_fingerprint_sha256", mode="before")
    @classmethod
    def _v_fp(cls, value: object) -> str:
        return _val_sha256(value, "training_data_fingerprint_sha256")

    @model_validator(mode="after")
    def _v_preproc(self) -> FittedPreprocessingArtifact:
        d = len(self.feature_ids)
        if len(self.centers) != d or len(self.scales) != d:
            raise RegimeValidationError("centers and scales must match len(feature_ids).")
        if set(self.feature_versions.keys()) != set(self.feature_ids):
            raise RegimeValidationError("feature_versions keys must match feature_ids.")
        if any(s < self.min_scale_floor or s <= 0.0 for s in self.scales):
            raise RegimeValidationError("Every scale must be strictly positive and >= floor.")
        if self.training_end_utc < self.training_start_utc:
            raise RegimeCausalityError("training_end_utc cannot precede training_start_utc.")
        if self.training_max_available_at_utc > self.training_end_utc:
            raise RegimeCausalityError(
                "training_max_available_at_utc cannot exceed training_end_utc."
            )
        return self


class GaussianEmissionParams(BaseModel):
    """Immutable regularized Gaussian emission parameters for one regime state/component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_index: int
    canonical_index: int
    canonical_label: CanonicalRegimeLabel
    occupancy_weight: float
    mean_vector: tuple[float, ...]
    covariance_matrix: tuple[tuple[float, ...], ...]
    min_eigenvalue: float
    condition_number: float
    expected_occupancy_count: float

    @field_validator("raw_index", "canonical_index", mode="before")
    @classmethod
    def _v_idx(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=0, maximum=MAX_REGIME_COMPONENTS - 1)

    @field_validator("canonical_label", mode="before")
    @classmethod
    def _v_clabel(cls, value: object) -> CanonicalRegimeLabel:
        return _val_enum(value, CanonicalRegimeLabel, "canonical_label")

    @field_validator("occupancy_weight", mode="before")
    @classmethod
    def _v_ow(cls, value: object) -> float:
        return _val_float(value, "occupancy_weight", min_val=0.0, max_val=1.0)

    @field_validator("mean_vector", mode="before")
    @classmethod
    def _v_mean(cls, value: object) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError("mean_vector must be non-empty.")
        return tuple(_val_float(x, "mean_vector[]") for x in value)

    @field_validator("covariance_matrix", mode="before")
    @classmethod
    def _v_cov(cls, value: object) -> tuple[tuple[float, ...], ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError("covariance_matrix must be non-empty 2D sequence.")
        rows: list[tuple[float, ...]] = []
        for row in value:
            if not isinstance(row, (list, tuple)):
                raise RegimeValidationError("covariance_matrix rows must be sequences.")
            rows.append(tuple(_val_float(x, "covariance_matrix[][]") for x in row))
        return tuple(rows)

    @field_validator(
        "min_eigenvalue", "condition_number", "expected_occupancy_count", mode="before"
    )
    @classmethod
    def _v_pos(cls, value: object, info: Any) -> float:
        out = _val_float(value, str(info.field_name))
        if out <= 0.0:
            raise RegimeValidationError(f"{info.field_name} must be strictly positive.")
        return out

    @model_validator(mode="after")
    def _v_matrix_dims(self) -> GaussianEmissionParams:
        d = len(self.mean_vector)
        if len(self.covariance_matrix) != d or any(len(r) != d for r in self.covariance_matrix):
            raise RegimeValidationError("covariance_matrix dimensions must be D x D matching mean.")
        return self


class FittedRegimeModelMetadata(BaseModel):
    """Metadata and validation summary for a fitted regime model artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str
    model_family: RegimeModelFamily
    model_version: str
    canonical_instrument_id: str
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    training_start_utc: datetime
    training_end_utc: datetime
    training_max_available_at_utc: datetime
    training_sample_count: int
    preprocessing_artifact_id: str | None = None
    canonicalization_basis: CanonicalizationBasis
    state_definitions: tuple[RegimeStateDefinition, ...]
    converged: bool
    n_iterations_executed: int
    training_log_likelihood: float | None = None
    aic: float | None = None
    bic: float | None = None
    max_covariance_condition_number: float | None = None
    min_covariance_eigenvalue: float | None = None
    artifact_checksum_sha256: str

    @field_validator("artifact_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> RegimeModelFamily:
        return _val_enum(value, RegimeModelFamily, "model_family")

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("feature_ids", mode="before")
    @classmethod
    def _v_fids(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError("feature_ids must be non-empty.")
        return tuple(_val_text(x, "feature_ids[]", max_len=64) for x in value)

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator(
        "training_start_utc",
        "training_end_utc",
        "training_max_available_at_utc",
        mode="before",
    )
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("training_sample_count", mode="before")
    @classmethod
    def _v_cnt(cls, value: object) -> int:
        return _val_int(value, "training_sample_count", minimum=0, maximum=MAX_REGIME_SAMPLES)

    @field_validator("preprocessing_artifact_id", mode="before")
    @classmethod
    def _v_pre_id(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_text(value, "preprocessing_artifact_id", max_len=128)

    @field_validator("canonicalization_basis", mode="before")
    @classmethod
    def _v_cb(cls, value: object) -> CanonicalizationBasis:
        return _val_enum(value, CanonicalizationBasis, "canonicalization_basis")

    @field_validator("converged", mode="before")
    @classmethod
    def _v_conv(cls, value: object) -> bool:
        return _val_bool(value, "converged")

    @field_validator("n_iterations_executed", mode="before")
    @classmethod
    def _v_niter(cls, value: object) -> int:
        return _val_int(value, "n_iterations_executed", minimum=0, maximum=10_000)

    @field_validator(
        "training_log_likelihood",
        "aic",
        "bic",
        "max_covariance_condition_number",
        "min_covariance_eigenvalue",
        mode="before",
    )
    @classmethod
    def _v_opt_f(cls, value: object, info: Any) -> float | None:
        if value is None:
            return None
        return _val_float(value, str(info.field_name))

    @field_validator("artifact_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _val_sha256(value, "artifact_checksum_sha256")

    @model_validator(mode="after")
    def _v_meta_invariants(self) -> FittedRegimeModelMetadata:
        if self.training_end_utc < self.training_start_utc:
            raise RegimeCausalityError("training_end_utc cannot precede training_start_utc.")
        if self.training_max_available_at_utc > self.training_end_utc:
            raise RegimeCausalityError(
                "training_max_available_at_utc cannot exceed training_end_utc."
            )
        if len(self.state_definitions) < 2:
            raise RegimeValidationError("state_definitions must contain at least 2 regimes.")
        canon_indices = [s.canonical_state_index for s in self.state_definitions]
        if sorted(canon_indices) != list(range(len(self.state_definitions))):
            raise RegimeValidationError("state_definitions canonical_state_index must be 0..K-1.")
        return self


class FittedGMMArtifact(BaseModel):
    """Frozen fitted R2 Regularized Gaussian Mixture Model artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: FittedRegimeModelMetadata
    config: GMMRegimeConfig
    preprocessing: FittedPreprocessingArtifact
    emissions: tuple[GaussianEmissionParams, ...]

    @model_validator(mode="after")
    def _v_gmm_artifact(self) -> FittedGMMArtifact:
        if self.metadata.model_family != RegimeModelFamily.REGULARIZED_GMM:
            raise RegimeValidationError("FittedGMMArtifact metadata must be REGULARIZED_GMM.")
        if len(self.emissions) != self.config.n_components:
            raise RegimeValidationError("emissions length must match config.n_components.")
        if self.metadata.preprocessing_artifact_id != self.preprocessing.artifact_id:
            raise RegimeValidationError("preprocessing_artifact_id mismatch on GMM artifact.")
        if self.metadata.feature_ids != self.preprocessing.feature_ids:
            raise RegimeValidationError("feature_ids mismatch between metadata and preprocessing.")
        weights = [e.occupancy_weight for e in self.emissions]
        if abs(sum(weights) - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise RegimeValidationError("GMM component weights must sum to 1.0 within tolerance.")
        expected_d = len(self.preprocessing.feature_ids)
        for expected_idx, em in enumerate(self.emissions):
            if em.canonical_index != expected_idx:
                raise RegimeValidationError(
                    "GMM emissions must be stored in canonical order 0..K-1."
                )
            if len(em.mean_vector) != expected_d or len(em.covariance_matrix) != expected_d:
                raise RegimeValidationError(
                    f"GMM emission {expected_idx} dimension mismatches preprocessing "
                    f"D={expected_d}."
                )
        return self


class FittedHMMArtifact(BaseModel):
    """Frozen fitted R3 Causal Forward-Filtered Gaussian HMM artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: FittedRegimeModelMetadata
    config: HMMRegimeConfig
    preprocessing: FittedPreprocessingArtifact
    emissions: tuple[GaussianEmissionParams, ...]
    initial_distribution: tuple[float, ...]
    stationary_distribution: tuple[float, ...]
    transition_matrix: tuple[tuple[float, ...], ...]

    @field_validator("initial_distribution", "stationary_distribution", mode="before")
    @classmethod
    def _v_dist(cls, value: object, info: Any) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError(f"{info.field_name} must be non-empty.")
        return tuple(_val_float(x, f"{info.field_name}[]", min_val=0.0, max_val=1.0) for x in value)

    @field_validator("transition_matrix", mode="before")
    @classmethod
    def _v_tmat(cls, value: object) -> tuple[tuple[float, ...], ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise RegimeValidationError("transition_matrix must be non-empty.")
        rows: list[tuple[float, ...]] = []
        for row in value:
            if not isinstance(row, (list, tuple)):
                raise RegimeValidationError("transition_matrix rows must be sequences.")
            rows.append(
                tuple(_val_float(x, "transition_matrix[][]", min_val=0.0, max_val=1.0) for x in row)
            )
        return tuple(rows)

    @model_validator(mode="after")
    def _v_hmm_artifact(self) -> FittedHMMArtifact:
        if self.metadata.model_family != RegimeModelFamily.FORWARD_FILTERED_HMM:
            raise RegimeValidationError("FittedHMMArtifact metadata must be FORWARD_FILTERED_HMM.")
        k = self.config.n_states
        if len(self.emissions) != k:
            raise RegimeValidationError("emissions length must match config.n_states.")
        if self.metadata.preprocessing_artifact_id != self.preprocessing.artifact_id:
            raise RegimeValidationError("preprocessing_artifact_id mismatch on HMM artifact.")
        if self.metadata.feature_ids != self.preprocessing.feature_ids:
            raise RegimeValidationError("feature_ids mismatch between metadata and preprocessing.")
        if len(self.initial_distribution) != k or len(self.stationary_distribution) != k:
            raise RegimeValidationError("Initial/stationary distributions must match n_states.")
        if abs(sum(self.initial_distribution) - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise RegimeValidationError("initial_distribution must sum to 1.0.")
        if abs(sum(self.stationary_distribution) - 1.0) > 1e-6:
            raise RegimeValidationError("stationary_distribution must sum to 1.0.")
        if len(self.transition_matrix) != k or any(len(r) != k for r in self.transition_matrix):
            raise RegimeValidationError("transition_matrix must be square K x K.")
        for idx, row in enumerate(self.transition_matrix):
            if abs(sum(row) - 1.0) > PROBABILITY_SUM_TOLERANCE:
                raise RegimeValidationError(
                    f"HMM transition_matrix row {idx} sums to {sum(row)}; must equal 1.0."
                )
        expected_d = len(self.preprocessing.feature_ids)
        for expected_idx, em in enumerate(self.emissions):
            if em.canonical_index != expected_idx:
                raise RegimeValidationError(
                    "HMM emissions must be stored in canonical order 0..K-1."
                )
            if len(em.mean_vector) != expected_d or len(em.covariance_matrix) != expected_d:
                raise RegimeValidationError(
                    f"HMM emission {expected_idx} dimension mismatches preprocessing "
                    f"D={expected_d}."
                )
        return self


class RegimeProbabilityVector(BaseModel):
    """Normalized immutable probability simplex over canonical regime states."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_labels: tuple[CanonicalRegimeLabel, ...]
    probabilities: tuple[float, ...]
    raw_state_probabilities: Mapping[str, float] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    is_hard_rule_indicator: bool = False

    @field_validator("canonical_labels", mode="before")
    @classmethod
    def _v_clabels(cls, value: object) -> tuple[CanonicalRegimeLabel, ...]:
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            raise RegimeValidationError("canonical_labels requires at least 2 regimes.")
        out = tuple(_val_enum(x, CanonicalRegimeLabel, "canonical_labels[]") for x in value)
        if len(set(out)) != len(out):
            raise RegimeValidationError("canonical_labels cannot contain duplicates.")
        return out

    @field_validator("probabilities", mode="before")
    @classmethod
    def _v_probs(cls, value: object) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            raise RegimeValidationError("probabilities requires at least 2 entries.")
        return tuple(_val_float(p, "probabilities[]", min_val=0.0, max_val=1.0) for p in value)

    @field_validator("raw_state_probabilities", mode="before")
    @classmethod
    def _v_raw_map(cls, value: object) -> Mapping[str, float]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise RegimeValidationError("raw_state_probabilities must be a mapping.")
        cleaned = {
            _val_text(k, "raw_key", max_len=64): _val_float(v, "raw_prob", min_val=0.0, max_val=1.0)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
        return MappingProxyType(cleaned)

    @field_serializer("raw_state_probabilities")
    def _s_raw_map(self, value: Mapping[str, float]) -> dict[str, float]:
        return dict(value)

    @field_validator("is_hard_rule_indicator", mode="before")
    @classmethod
    def _v_bool(cls, value: object) -> bool:
        return _val_bool(value, "is_hard_rule_indicator")

    @model_validator(mode="after")
    def _v_simplex(self) -> RegimeProbabilityVector:
        if len(self.probabilities) != len(self.canonical_labels):
            raise RegimeValidationError("probabilities length must match canonical_labels.")
        total = sum(self.probabilities)
        if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise RegimeValidationError(
                f"Probability sum {total} differs from 1.0 beyond {PROBABILITY_SUM_TOLERANCE}."
            )
        if self.raw_state_probabilities:
            raw_sum = sum(self.raw_state_probabilities.values())
            if abs(raw_sum - 1.0) > PROBABILITY_SUM_TOLERANCE:
                raise RegimeValidationError(
                    f"raw_state_probabilities sum {raw_sum} differs from 1.0."
                )
        return self

    def normalized_entropy(self) -> float:
        """Return Shannon entropy normalized to [0, 1] via 1/ln(K)."""
        k = len(self.probabilities)
        denom = math.log(float(k))
        ent = 0.0
        for p in self.probabilities:
            if p > 0.0:
                ent -= p * math.log(max(p, 1e-15))
        return min(max(ent / denom, 0.0), 1.0)

    def to_bounded_decimals(self, *, decimal_places: int = 8) -> tuple[Decimal, ...]:
        """Convert probability simplex to bounded Decimals summing cleanly to 1."""
        raw = [
            quantize_bounded_float_to_decimal(p, decimal_places=decimal_places)
            for p in self.probabilities
        ]
        if not raw:
            return ()
        quantum = Decimal("1") if decimal_places == 0 else Decimal(f"1e-{decimal_places}")
        with isolated_ml_decimal_context():
            target = Decimal("1").quantize(quantum)
            diff = target - sum(raw, Decimal("0"))
            max_idx = max(range(len(raw)), key=lambda i: raw[i])
            raw[max_idx] = max(Decimal("0").quantize(quantum), raw[max_idx] + diff)
            return tuple(raw)


class RegimeProvenance(BaseModel):
    """Causal lineage metadata attached to regime inference emissions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_versions: Mapping[str, str]
    feature_pipeline_checksum_sha256: str | None = None
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_source: bool = False
    training_start_utc: datetime | None = None
    training_end_utc: datetime | None = None
    preprocessing_artifact_id: str | None = None
    model_artifact_id: str
    is_out_of_sample: bool = True

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("feature_pipeline_checksum_sha256", mode="before")
    @classmethod
    def _v_pchk(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_sha256(value, "feature_pipeline_checksum_sha256")

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        if not isinstance(value, (list, tuple)):
            raise RegimeValidationError("source_data_origins must be a sequence.")
        seen: set[DataOrigin] = set()
        for item in value:
            seen.add(_validate_data_origin(item))
        return tuple(sorted(seen, key=lambda o: o.value))

    @field_validator("training_start_utc", "training_end_utc", mode="before")
    @classmethod
    def _v_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return _val_utc(value, str(info.field_name))

    @field_validator("preprocessing_artifact_id", mode="before")
    @classmethod
    def _v_pre_id(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_text(value, "preprocessing_artifact_id", max_len=128)

    @field_validator("model_artifact_id", mode="before")
    @classmethod
    def _v_mod_id(cls, value: object) -> str:
        return _val_text(value, "model_artifact_id", max_len=128)

    @field_validator("is_synthetic_source", "is_out_of_sample", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _val_bool(value, str(info.field_name))


class RegimeInferenceResult(BaseModel):
    """Point-in-time causal regime inference emission (never future-smoothed)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    observation_timestamp_utc: datetime | None = None
    available_at_utc: datetime | None = None
    inference_timestamp_utc: datetime
    model_family: RegimeModelFamily
    model_version: str
    artifact_id: str
    status: RegimeInferenceStatus
    raw_state_id: str | None = None
    canonical_state_id: int | None = None
    canonical_label: CanonicalRegimeLabel | None = None
    trend_descriptor: RegimeTrendDescriptor = RegimeTrendDescriptor.UNAVAILABLE
    probability_vector: RegimeProbabilityVector | None = None
    most_likely_regime: CanonicalRegimeLabel | None = None
    model_reported_max_probability: float | None = None
    posterior_entropy: float | None = None
    is_uncertain: bool = False
    uncertainty_reason: str | None = None
    transition_occurred: bool = False
    dwell_bars: int = 0
    is_forward_filtered: bool = True
    log_predictive_likelihood: float | None = None
    reason: str | None = None
    provenance: RegimeProvenance

    @field_validator("canonical_instrument_id", "artifact_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _v_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return _val_utc(value, str(info.field_name))

    @field_validator("inference_timestamp_utc", mode="before")
    @classmethod
    def _v_inf_ts(cls, value: object) -> datetime:
        return _val_utc(value, "inference_timestamp_utc")

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> RegimeModelFamily:
        return _val_enum(value, RegimeModelFamily, "model_family")

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("status", mode="before")
    @classmethod
    def _v_stat(cls, value: object) -> RegimeInferenceStatus:
        return _val_enum(value, RegimeInferenceStatus, "status")

    @field_validator("raw_state_id", "uncertainty_reason", "reason", mode="before")
    @classmethod
    def _v_opt_txt(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        return _val_text(value, str(info.field_name), max_len=512)

    @field_validator("canonical_state_id", mode="before")
    @classmethod
    def _v_csid(cls, value: object) -> int | None:
        if value is None:
            return None
        return _val_int(value, "canonical_state_id", minimum=0, maximum=MAX_REGIME_COMPONENTS - 1)

    @field_validator("canonical_label", "most_likely_regime", mode="before")
    @classmethod
    def _v_opt_lbl(cls, value: object, info: Any) -> CanonicalRegimeLabel | None:
        if value is None:
            return None
        return _val_enum(value, CanonicalRegimeLabel, str(info.field_name))

    @field_validator("trend_descriptor", mode="before")
    @classmethod
    def _v_tr(cls, value: object) -> RegimeTrendDescriptor:
        return _val_enum(value, RegimeTrendDescriptor, "trend_descriptor")

    @field_validator("model_reported_max_probability", "posterior_entropy", mode="before")
    @classmethod
    def _v_prob_range(cls, value: object, info: Any) -> float | None:
        if value is None:
            return None
        return _val_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @field_validator("log_predictive_likelihood", mode="before")
    @classmethod
    def _v_ll(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "log_predictive_likelihood")

    @field_validator("is_uncertain", "transition_occurred", "is_forward_filtered", mode="before")
    @classmethod
    def _v_bools(cls, value: object, info: Any) -> bool:
        return _val_bool(value, str(info.field_name))

    @field_validator("dwell_bars", mode="before")
    @classmethod
    def _v_dwell(cls, value: object) -> int:
        return _val_int(value, "dwell_bars", minimum=0, maximum=MAX_REGIME_SAMPLES)

    @model_validator(mode="after")
    def _v_inf_invariants(self) -> RegimeInferenceResult:
        if not self.is_forward_filtered:
            raise RegimeCausalityError(
                "Causal production RegimeInferenceResult must set is_forward_filtered=True."
            )
        if self.observation_timestamp_utc is not None and self.available_at_utc is not None:
            if self.available_at_utc < self.observation_timestamp_utc:
                raise RegimeCausalityError(
                    "available_at_utc cannot precede observation_timestamp_utc."
                )
            if self.available_at_utc > self.inference_timestamp_utc:
                raise RegimeCausalityError(
                    f"Causal leakage: available_at_utc ({self.available_at_utc.isoformat()}) "
                    f"exceeds inference_timestamp_utc ({self.inference_timestamp_utc.isoformat()})."
                )
        if self.status in (RegimeInferenceStatus.VALID, RegimeInferenceStatus.VALID_BURN_IN):
            if (
                self.canonical_label is None
                or self.probability_vector is None
                or self.raw_state_id is None
                or self.canonical_state_id is None
            ):
                raise RegimeValidationError(
                    "VALID regime inference requires canonical label, state IDs, and probabilities."
                )
            if self.observation_timestamp_utc is None or self.available_at_utc is None:
                raise RegimeValidationError(
                    "VALID regime inference requires observation and availability timestamps."
                )
        elif self.probability_vector is not None or self.canonical_label is not None:
            raise RegimeValidationError(
                f"Abstained/blocked inference ({self.status.value}) must carry None regime/probs."
            )
        return self


class RegimeTransitionEvent(BaseModel):
    """Recorded deterministic regime transition at causal inference time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    transition_timestamp_utc: datetime
    available_at_utc: datetime
    from_raw_state_id: str
    to_raw_state_id: str
    from_regime: CanonicalRegimeLabel
    to_regime: CanonicalRegimeLabel
    prior_dwell_bars: int
    post_transition_probability: float

    @field_validator(
        "canonical_instrument_id", "from_raw_state_id", "to_raw_state_id", mode="before"
    )
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("transition_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _v_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("from_regime", "to_regime", mode="before")
    @classmethod
    def _v_lbl(cls, value: object, info: Any) -> CanonicalRegimeLabel:
        return _val_enum(value, CanonicalRegimeLabel, str(info.field_name))

    @field_validator("prior_dwell_bars", mode="before")
    @classmethod
    def _v_dwell(cls, value: object) -> int:
        return _val_int(value, "prior_dwell_bars", minimum=1, maximum=MAX_REGIME_SAMPLES)

    @field_validator("post_transition_probability", mode="before")
    @classmethod
    def _v_p(cls, value: object) -> float:
        return _val_float(value, "post_transition_probability", min_val=0.0, max_val=1.0)

    @model_validator(mode="after")
    def _v_trans(self) -> RegimeTransitionEvent:
        if self.available_at_utc > self.transition_timestamp_utc:
            raise RegimeCausalityError("Transition event available_at_utc exceeds transition time.")
        if self.from_regime == self.to_regime:
            raise RegimeValidationError("RegimeTransitionEvent requires distinct regimes.")
        return self


class RegimeDiagnostics(BaseModel):
    """Empirical usability, stability, and collapse diagnostics over a regime series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_observations: int
    valid_observations: int
    abstained_observations: int
    regime_counts: Mapping[CanonicalRegimeLabel, int]
    regime_occupancy: Mapping[CanonicalRegimeLabel, float]
    rare_regimes: tuple[CanonicalRegimeLabel, ...]
    transition_count: int
    transition_churn_rate: float
    observed_transition_matrix: tuple[tuple[float, ...], ...]
    average_durations: Mapping[CanonicalRegimeLabel, float]
    mean_posterior_entropy: float | None = None
    uncertain_fraction: float | None = None
    collapse_detected: bool
    collapse_reasons: tuple[str, ...] = ()
    predictive_log_likelihood_sum: float | None = None
    predictive_log_likelihood_mean: float | None = None
    max_covariance_condition_number: float | None = None
    min_covariance_eigenvalue: float | None = None

    @field_validator(
        "total_observations",
        "valid_observations",
        "abstained_observations",
        "transition_count",
        mode="before",
    )
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=0, maximum=MAX_REGIME_SAMPLES)

    @field_validator("transition_churn_rate", mode="before")
    @classmethod
    def _v_churn(cls, value: object) -> float:
        return _val_float(value, "transition_churn_rate", min_val=0.0, max_val=1.0)

    @field_validator("mean_posterior_entropy", "uncertain_fraction", mode="before")
    @classmethod
    def _v_opt_unit(cls, value: object, info: Any) -> float | None:
        if value is None:
            return None
        return _val_float(value, str(info.field_name), min_val=0.0, max_val=1.0)

    @field_validator(
        "predictive_log_likelihood_sum",
        "predictive_log_likelihood_mean",
        "max_covariance_condition_number",
        "min_covariance_eigenvalue",
        mode="before",
    )
    @classmethod
    def _v_opt_f(cls, value: object, info: Any) -> float | None:
        if value is None:
            return None
        return _val_float(value, str(info.field_name))

    @field_validator("regime_counts", mode="after")
    @classmethod
    def _v_counts(
        cls, value: Mapping[CanonicalRegimeLabel, int]
    ) -> Mapping[CanonicalRegimeLabel, int]:
        cleaned = {
            _val_enum(k, CanonicalRegimeLabel, "regime_counts.key"): _val_int(
                v, "regime_counts.value", minimum=0, maximum=MAX_REGIME_SAMPLES
            )
            for k, v in value.items()
        }
        return MappingProxyType(cleaned)

    @field_validator("regime_occupancy", mode="after")
    @classmethod
    def _v_occ_map(
        cls, value: Mapping[CanonicalRegimeLabel, float]
    ) -> Mapping[CanonicalRegimeLabel, float]:
        cleaned = {
            _val_enum(k, CanonicalRegimeLabel, "regime_occupancy.key"): _val_float(
                v, "regime_occupancy.value", min_val=0.0, max_val=1.0
            )
            for k, v in value.items()
        }
        return MappingProxyType(cleaned)

    @field_validator("average_durations", mode="after")
    @classmethod
    def _v_dur_map(
        cls, value: Mapping[CanonicalRegimeLabel, float]
    ) -> Mapping[CanonicalRegimeLabel, float]:
        cleaned = {
            _val_enum(k, CanonicalRegimeLabel, "average_durations.key"): _val_float(
                v, "average_durations.value", min_val=0.0
            )
            for k, v in value.items()
        }
        return MappingProxyType(cleaned)

    @field_serializer("regime_counts")
    def _s_counts(self, value: Mapping[CanonicalRegimeLabel, int]) -> dict[str, int]:
        return {k.value: v for k, v in value.items()}

    @field_serializer("regime_occupancy")
    def _s_occ(self, value: Mapping[CanonicalRegimeLabel, float]) -> dict[str, float]:
        return {k.value: v for k, v in value.items()}

    @field_serializer("average_durations")
    def _s_dur(self, value: Mapping[CanonicalRegimeLabel, float]) -> dict[str, float]:
        return {k.value: v for k, v in value.items()}


class RegimeInferenceSeries(BaseModel):
    """Immutable ordered sequence of causal regime inference results and diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    model_family: RegimeModelFamily
    model_version: str
    artifact_id: str
    status: RegimeSeriesStatus
    results: tuple[RegimeInferenceResult, ...]
    transitions: tuple[RegimeTransitionEvent, ...]
    diagnostics: RegimeDiagnostics
    series_checksum_sha256: str

    @field_validator("canonical_instrument_id", "artifact_id", mode="before")
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return _val_text(value, str(info.field_name), max_len=128)

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> RegimeModelFamily:
        return _val_enum(value, RegimeModelFamily, "model_family")

    @field_validator("model_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "model_version")

    @field_validator("status", mode="before")
    @classmethod
    def _v_st(cls, value: object) -> RegimeSeriesStatus:
        return _val_enum(value, RegimeSeriesStatus, "status")

    @field_validator("series_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _val_sha256(value, "series_checksum_sha256")

    @model_validator(mode="after")
    def _v_series_order(self) -> RegimeInferenceSeries:
        if not self.results:
            raise RegimeValidationError("RegimeInferenceSeries requires >= 1 result.")
        prev_ts: datetime | None = None
        for r in self.results:
            if r.canonical_instrument_id != self.canonical_instrument_id:
                raise RegimeValidationError("Mixed instrument IDs in RegimeInferenceSeries.")
            if prev_ts is not None and r.inference_timestamp_utc <= prev_ts:
                raise RegimeCausalityError(
                    "RegimeInferenceSeries inference_timestamp_utc must strictly increase."
                )
            prev_ts = r.inference_timestamp_utc
        return self

    def slice_prefix_results(self, length: int) -> tuple[RegimeInferenceResult, ...]:
        """Return first `length` results deterministically for prefix-invariance checks."""
        if length < 0 or length > len(self.results):
            raise RegimeValidationError("Prefix length out of bounds.")
        return self.results[:length]


def compute_series_checksum(results: Sequence[RegimeInferenceResult]) -> str:
    """Compute canonical SHA-256 checksum across ordered regime inference results."""
    payload = [
        {
            "ts": r.inference_timestamp_utc.isoformat(),
            "status": r.status.value,
            "raw": r.raw_state_id,
            "canon": r.canonical_state_id,
            "probs": [repr(p) for p in r.probability_vector.probabilities]
            if r.probability_vector is not None
            else None,
            "dwell": r.dwell_bars,
            "art": r.artifact_id,
        }
        for r in results
    ]
    return compute_regime_sha256(payload)
