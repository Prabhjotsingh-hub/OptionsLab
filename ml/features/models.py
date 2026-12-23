"""Validated domain models and contracts for Phase 11.2 historical feature engineering."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, Overflow, localcontext
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from core.enums import BarInterval, DataQualityStatus
from core.models.market_data import _validate_bar_interval, _validate_quality_status
from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import _validate_data_origin
from ml.features.enums import (
    FeatureComputationStatus,
    FeatureFamily,
    FeatureObservationStatus,
    FeatureUnit,
    MissingDataPolicy,
    PriceSeriesBasis,
    VolatilityAnnualizationBasis,
    WarmupPolicy,
)
from ml.features.exceptions import (
    CausalFeatureLeakageError,
    FeatureCalculationError,
    FeatureDefinitionError,
    FeatureResourceLimitError,
    MLValidationError,
)

__all__ = [
    "MAX_FEATURE_CATALOG_SIZE",
    "MAX_PIPELINE_BARS_PER_QUERY",
    "MAX_PIPELINE_FEATURES",
    "FeatureCatalog",
    "FeatureComputationResult",
    "FeatureDefinition",
    "FeatureObservation",
    "FeaturePipelineConfig",
    "FeatureProvenance",
    "FeatureSpecification",
    "FeatureVector",
    "isolated_ml_decimal_context",
    "quantize_bounded_float_to_decimal",
    "validate_finite_float",
]

MAX_FEATURE_CATALOG_SIZE: int = 256
MAX_PIPELINE_FEATURES: int = 128
MAX_PIPELINE_BARS_PER_QUERY: int = 25_000
_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_FEATURE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}\Z")
_SEMVER_PATTERN = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}\Z")


@contextmanager
def isolated_ml_decimal_context() -> Iterator[None]:
    """Isolate Decimal rounding/precision from caller thread-local Decimal mutations."""
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_EVEN
        ctx.Emin = -999_999
        ctx.Emax = 999_999
        ctx.traps[InvalidOperation] = True
        ctx.traps[Overflow] = True
        yield


def validate_finite_float(value: object, field_name: str, *, positive: bool = False) -> float:
    """Validate scalar numeric input as finite IEEE-754 float64 (rejecting bool, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MLValidationError(
            f"{field_name} must be a finite int or float, not {type(value).__name__}."
        )
    try:
        out = float(value)
    except (OverflowError, ValueError) as exc:
        raise MLValidationError(f"{field_name} cannot be converted to finite float64.") from exc
    if not math.isfinite(out):
        raise FeatureCalculationError(f"{field_name} must be finite; received {value!r}.")
    if positive and out <= 0.0:
        raise MLValidationError(f"{field_name} must be strictly positive; received {out}.")
    return out


def quantize_bounded_float_to_decimal(value: float, *, decimal_places: int = 8) -> Decimal:
    """Convert validated finite float64 into quantized Decimal safely using isolated context."""
    clean = validate_finite_float(value, "value")
    if isinstance(decimal_places, bool) or not isinstance(decimal_places, int):
        raise MLValidationError("decimal_places must be an int.")
    if decimal_places < 0 or decimal_places > 16:
        raise MLValidationError("decimal_places must lie in [0, 16].")
    quantum = Decimal("1") if decimal_places == 0 else Decimal(f"1e-{decimal_places}")
    with isolated_ml_decimal_context():
        try:
            dec = Decimal(repr(clean))
            quantized = dec.quantize(quantum)
        except (InvalidOperation, Overflow, ValueError) as exc:
            raise FeatureCalculationError(
                f"Cannot safely convert float {clean!r} to Decimal at scale 1e-{decimal_places}."
            ) from exc
        if quantized == Decimal("0"):
            return Decimal(f"0.{'0' * decimal_places}") if decimal_places > 0 else Decimal("0")
        return quantized


def _validate_feature_id(value: object, field_name: str = "feature_id") -> str:
    if not isinstance(value, str):
        raise FeatureDefinitionError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not _FEATURE_ID_PATTERN.match(cleaned):
        raise FeatureDefinitionError(
            f"{field_name} '{cleaned}' must match ^[a-z][a-z0-9_]{{1,63}}$."
        )
    return cleaned


def _validate_semver(value: object, field_name: str = "version") -> str:
    if not isinstance(value, str):
        raise FeatureDefinitionError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not _SEMVER_PATTERN.match(cleaned):
        raise FeatureDefinitionError(f"{field_name} '{cleaned}' must be valid MAJOR.MINOR.PATCH.")
    return cleaned


def _validate_ml_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise MLValidationError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise MLValidationError(
            f"{field_name} ({dt.isoformat()}) must lie within "
            f"[{_MIN_UTC.isoformat()}, {_MAX_UTC.isoformat()}]."
        )
    return dt


def _validate_text(value: object, field_name: str, *, max_len: int = 512) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise MLValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise FeatureResourceLimitError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _validate_int(
    value: object,
    field_name: str,
    *,
    minimum: int = 0,
    maximum: int = 100_000,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MLValidationError(f"{field_name} must be an int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise MLValidationError(
            f"{field_name} must be in [{minimum}, {maximum}]; received {value}."
        )
    return value


def _validate_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise MLValidationError(f"{field_name} must be a bool, not {type(value).__name__}.")
    return value


def _validate_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_PATTERN.match(value):
        raise MLValidationError(
            f"{field_name} must be a 64-character lowercase SHA-256 hex digest."
        )
    return value


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLValidationError(f"{field_name} must be a mapping of strings.")
    cleaned: dict[str, str] = {}
    for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
        ck = _validate_text(k, f"{field_name} key", max_len=128)
        cv = _validate_text(v, f"{field_name}['{ck}']", max_len=256)
        cleaned[ck] = cv
    return MappingProxyType(cleaned)


def _validate_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _validate_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise FeatureDefinitionError(f"Unsupported {enum_cls.__name__}: '{value}'.") from exc
    raise FeatureDefinitionError(f"{field_name} must be a {enum_cls.__name__} enum or string.")


def _validate_interval_safe(value: object) -> BarInterval:
    try:
        return _validate_bar_interval(value)
    except Exception as exc:
        raise FeatureDefinitionError(str(exc)) from exc


def _validate_quality_tuple(value: object, field_name: str) -> tuple[DataQualityStatus, ...]:
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise FeatureDefinitionError(f"{field_name} must be a non-empty sequence.")
    out: list[DataQualityStatus] = []
    seen: set[DataQualityStatus] = set()
    for item in value:
        try:
            qs = _validate_quality_status(item)
        except Exception as exc:
            raise FeatureDefinitionError(str(exc)) from exc
        if qs not in seen:
            seen.add(qs)
            out.append(qs)
    return tuple(sorted(out, key=lambda q: q.value))


class FeatureDefinition(BaseModel):
    """Canonical immutable definition of a quantitative point-in-time ML feature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_id: str
    version: str
    family: FeatureFamily
    formula_description: str
    source_fields: tuple[str, ...]
    lookback_bars: int
    warmup_bars: int
    sampling_interval: BarInterval = BarInterval.ONE_DAY
    supported_intervals: tuple[BarInterval, ...] = tuple(BarInterval)
    unit: FeatureUnit
    missing_data_policy: MissingDataPolicy = MissingDataPolicy.ABSTAIN_ON_GAP
    warmup_policy: WarmupPolicy = WarmupPolicy.ABSTAIN_UNTIL_READY
    price_basis: PriceSeriesBasis = PriceSeriesBasis.UNADJUSTED_CLOSE
    annualization_basis: VolatilityAnnualizationBasis | None = None
    required_quality_statuses: tuple[DataQualityStatus, ...] = (DataQualityStatus.VALID,)
    requires_adjusted_series: bool = False
    parameters: Mapping[str, str] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("feature_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return _validate_feature_id(value, "feature_id")

    @field_validator("version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return _validate_semver(value, "version")

    @field_validator("family", mode="before")
    @classmethod
    def _val_fam(cls, value: object) -> FeatureFamily:
        return _validate_enum(value, FeatureFamily, "family")

    @field_validator("formula_description", mode="before")
    @classmethod
    def _val_formula(cls, value: object) -> str:
        return _validate_text(value, "formula_description", max_len=512)

    @field_validator("source_fields", mode="before")
    @classmethod
    def _val_sources(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise FeatureDefinitionError("source_fields must be a non-empty sequence.")
        allowed = {"open", "high", "low", "close", "adjusted_close", "volume"}
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            field = _validate_text(item, "source_fields[]", max_len=32).lower()
            if field not in allowed:
                raise FeatureDefinitionError(
                    f"Unsupported source field '{field}'; allowed fields: {sorted(allowed)}."
                )
            if field not in seen:
                seen.add(field)
                cleaned.append(field)
        return tuple(cleaned)

    @field_validator("lookback_bars", "warmup_bars", mode="before")
    @classmethod
    def _val_bars(cls, value: object, info: Any) -> int:
        return _validate_int(
            value, str(info.field_name), minimum=1, maximum=MAX_PIPELINE_BARS_PER_QUERY
        )

    @field_validator("sampling_interval", mode="before")
    @classmethod
    def _val_interval(cls, value: object) -> BarInterval:
        return _validate_interval_safe(value)

    @field_validator("supported_intervals", mode="before")
    @classmethod
    def _val_supp_intervals(cls, value: object) -> tuple[BarInterval, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise FeatureDefinitionError("supported_intervals must be a non-empty sequence.")
        seen: dict[BarInterval, None] = {}
        for item in value:
            seen[_validate_interval_safe(item)] = None
        return tuple(seen.keys())

    @field_validator("unit", mode="before")
    @classmethod
    def _val_unit(cls, value: object) -> FeatureUnit:
        return _validate_enum(value, FeatureUnit, "unit")

    @field_validator("missing_data_policy", mode="before")
    @classmethod
    def _val_missing(cls, value: object) -> MissingDataPolicy:
        return _validate_enum(value, MissingDataPolicy, "missing_data_policy")

    @field_validator("warmup_policy", mode="before")
    @classmethod
    def _val_warmup_pol(cls, value: object) -> WarmupPolicy:
        return _validate_enum(value, WarmupPolicy, "warmup_policy")

    @field_validator("price_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> PriceSeriesBasis:
        return _validate_enum(value, PriceSeriesBasis, "price_basis")

    @field_validator("annualization_basis", mode="before")
    @classmethod
    def _val_ann(cls, value: object) -> VolatilityAnnualizationBasis | None:
        if value is None:
            return None
        return _validate_enum(value, VolatilityAnnualizationBasis, "annualization_basis")

    @field_validator("required_quality_statuses", mode="before")
    @classmethod
    def _val_qual(cls, value: object) -> tuple[DataQualityStatus, ...]:
        return _validate_quality_tuple(value, "required_quality_statuses")

    @field_validator("requires_adjusted_series", mode="before")
    @classmethod
    def _val_req_adj(cls, value: object) -> bool:
        return _validate_bool(value, "requires_adjusted_series")

    @field_validator("parameters", mode="before")
    @classmethod
    def _val_params(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "parameters")

    @field_serializer("parameters")
    def _ser_params(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _val_invariants(self) -> FeatureDefinition:
        if self.warmup_bars < self.lookback_bars:
            raise FeatureDefinitionError(
                f"warmup_bars ({self.warmup_bars}) cannot be less than "
                f"lookback_bars ({self.lookback_bars}) for '{self.feature_id}'."
            )
        if self.requires_adjusted_series and self.price_basis != PriceSeriesBasis.ADJUSTED_CLOSE:
            raise FeatureDefinitionError(
                f"Feature '{self.feature_id}' sets requires_adjusted_series=True cleanly "
                f"only when price_basis is ADJUSTED_CLOSE."
            )
        if self.sampling_interval not in self.supported_intervals:
            raise FeatureDefinitionError(
                f"Default sampling_interval {self.sampling_interval.value} must be listed in "
                f"supported_intervals for '{self.feature_id}'."
            )
        if self.unit == FeatureUnit.ANNUALIZED_VOLATILITY and self.annualization_basis is None:
            raise FeatureDefinitionError(
                f"Annualized volatility feature '{self.feature_id}' must declare "
                "annualization_basis."
            )
        return self


class FeatureSpecification(BaseModel):
    """Concrete pipeline binding for a single requested feature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_id: str
    version: str
    sampling_interval: BarInterval = BarInterval.ONE_DAY
    supported_intervals: tuple[BarInterval, ...] = tuple(BarInterval)
    unit: FeatureUnit
    price_basis: PriceSeriesBasis = PriceSeriesBasis.UNADJUSTED_CLOSE
    lookback_bars: int
    warmup_bars: int
    missing_data_policy: MissingDataPolicy = MissingDataPolicy.ABSTAIN_ON_GAP
    warmup_policy: WarmupPolicy = WarmupPolicy.ABSTAIN_UNTIL_READY
    allowed_quality_statuses: tuple[DataQualityStatus, ...] = (DataQualityStatus.VALID,)

    @field_validator("feature_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return _validate_feature_id(value, "feature_id")

    @field_validator("version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return _validate_semver(value, "version")

    @field_validator("sampling_interval", mode="before")
    @classmethod
    def _val_interval(cls, value: object) -> BarInterval:
        return _validate_interval_safe(value)

    @field_validator("supported_intervals", mode="before")
    @classmethod
    def _val_supp_intervals(cls, value: object) -> tuple[BarInterval, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise FeatureDefinitionError("supported_intervals must be a non-empty sequence.")
        seen: dict[BarInterval, None] = {}
        for item in value:
            seen[_validate_interval_safe(item)] = None
        return tuple(seen.keys())

    @field_validator("unit", mode="before")
    @classmethod
    def _val_unit(cls, value: object) -> FeatureUnit:
        return _validate_enum(value, FeatureUnit, "unit")

    @field_validator("price_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> PriceSeriesBasis:
        return _validate_enum(value, PriceSeriesBasis, "price_basis")

    @field_validator("lookback_bars", "warmup_bars", mode="before")
    @classmethod
    def _val_bars(cls, value: object, info: Any) -> int:
        return _validate_int(
            value, str(info.field_name), minimum=1, maximum=MAX_PIPELINE_BARS_PER_QUERY
        )

    @field_validator("missing_data_policy", mode="before")
    @classmethod
    def _val_missing(cls, value: object) -> MissingDataPolicy:
        return _validate_enum(value, MissingDataPolicy, "missing_data_policy")

    @field_validator("warmup_policy", mode="before")
    @classmethod
    def _val_warmup_pol(cls, value: object) -> WarmupPolicy:
        return _validate_enum(value, WarmupPolicy, "warmup_policy")

    @field_validator("allowed_quality_statuses", mode="before")
    @classmethod
    def _val_qual(cls, value: object) -> tuple[DataQualityStatus, ...]:
        return _validate_quality_tuple(value, "allowed_quality_statuses")

    @model_validator(mode="after")
    def _val_spec(self) -> FeatureSpecification:
        if self.warmup_bars < self.lookback_bars:
            raise FeatureDefinitionError(
                f"FeatureSpecification '{self.feature_id}' warmup_bars ({self.warmup_bars}) "
                f"< lookback_bars ({self.lookback_bars})."
            )
        return self

    @classmethod
    def from_definition(
        cls,
        definition: FeatureDefinition,
        *,
        price_basis: PriceSeriesBasis | None = None,
        sampling_interval: BarInterval | None = None,
        missing_data_policy: MissingDataPolicy | None = None,
        warmup_policy: WarmupPolicy | None = None,
    ) -> FeatureSpecification:
        """Create a validated FeatureSpecification inheriting canonical metadata."""
        return cls(
            feature_id=definition.feature_id,
            version=definition.version,
            sampling_interval=sampling_interval or definition.sampling_interval,
            unit=definition.unit,
            price_basis=price_basis or definition.price_basis,
            lookback_bars=definition.lookback_bars,
            warmup_bars=definition.warmup_bars,
            missing_data_policy=missing_data_policy or definition.missing_data_policy,
            warmup_policy=warmup_policy or definition.warmup_policy,
            allowed_quality_statuses=definition.required_quality_statuses,
        )


class FeatureProvenance(BaseModel):
    """Cryptographic and causal source provenance attached to features and pipelines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_dataset_ids: tuple[str, ...] = ()
    source_names: tuple[str, ...] = ()
    source_data_origins: tuple[DataOrigin, ...] = ()
    source_record_count: int = 0
    earliest_observation_utc: datetime | None = None
    latest_observation_utc: datetime | None = None
    max_available_at_utc: datetime | None = None
    instrument_version_id: str | None = None
    corporate_action_policy_checked: bool = False
    is_synthetic_source: bool = False
    input_checksum_sha256: str

    @field_validator("source_dataset_ids", "source_names", mode="before")
    @classmethod
    def _val_str_tuples(cls, value: object, info: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise MLValidationError(f"{info.field_name} must be a sequence of strings.")
        out: list[str] = []
        seen: set[str] = set()
        for item in value:
            cleaned = _validate_text(item, f"{info.field_name}[]", max_len=128)
            if cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return tuple(sorted(out))

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _val_origins(cls, value: object) -> tuple[DataOrigin, ...]:
        if not isinstance(value, (list, tuple)):
            raise MLValidationError("source_data_origins must be a sequence of DataOrigin values.")
        seen: set[DataOrigin] = set()
        for item in value:
            try:
                origin = _validate_data_origin(item)
            except Exception as exc:
                raise MLValidationError(str(exc)) from exc
            seen.add(origin)
        return tuple(sorted(seen, key=lambda o: o.value))

    @field_validator("source_record_count", mode="before")
    @classmethod
    def _val_count(cls, value: object) -> int:
        return _validate_int(
            value, "source_record_count", minimum=0, maximum=MAX_PIPELINE_BARS_PER_QUERY
        )

    @field_validator(
        "earliest_observation_utc", "latest_observation_utc", "max_available_at_utc", mode="before"
    )
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return _validate_ml_utc(value, str(info.field_name))

    @field_validator("instrument_version_id", mode="before")
    @classmethod
    def _val_inst_ver(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "instrument_version_id", max_len=128)

    @field_validator("corporate_action_policy_checked", "is_synthetic_source", mode="before")
    @classmethod
    def _val_flags(cls, value: object, info: Any) -> bool:
        return _validate_bool(value, str(info.field_name))

    @field_validator("input_checksum_sha256", mode="before")
    @classmethod
    def _val_hash(cls, value: object) -> str:
        return _validate_sha256(value, "input_checksum_sha256")

    @model_validator(mode="after")
    def _val_prov_timestamps(self) -> FeatureProvenance:
        if self.source_record_count == 0:
            if (
                self.earliest_observation_utc is not None
                or self.latest_observation_utc is not None
                or self.max_available_at_utc is not None
            ):
                raise MLValidationError(
                    "Empty provenance (source_record_count=0) cannot carry observation timestamps."
                )
            return self
        if (
            self.earliest_observation_utc is None
            or self.latest_observation_utc is None
            or self.max_available_at_utc is None
        ):
            raise MLValidationError(
                "Non-empty provenance requires earliest, latest, and max_available_at_utc."
            )
        if self.earliest_observation_utc > self.latest_observation_utc:
            raise MLValidationError(
                "earliest_observation_utc cannot follow latest_observation_utc."
            )
        if self.latest_observation_utc > self.max_available_at_utc:
            raise CausalFeatureLeakageError(
                "latest_observation_utc cannot exceed max_available_at_utc."
            )
        return self


class FeatureObservation(BaseModel):
    """Single causally bound point-in-time feature observation with explicit status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature_id: str
    version: str
    canonical_instrument_id: str
    observation_timestamp_utc: datetime | None
    available_at_utc: datetime | None
    prediction_timestamp_utc: datetime
    computed_at_utc: datetime
    value: float | None = None
    unit: FeatureUnit
    status: FeatureObservationStatus
    quality_statuses_observed: tuple[DataQualityStatus, ...] = ()
    reason: str | None = None
    provenance: FeatureProvenance

    @field_validator("feature_id", mode="before")
    @classmethod
    def _val_id(cls, value: object) -> str:
        return _validate_feature_id(value, "feature_id")

    @field_validator("version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return _validate_semver(value, "version")

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _val_inst(cls, value: object) -> str:
        return _validate_text(value, "canonical_instrument_id", max_len=128)

    @field_validator("observation_timestamp_utc", "available_at_utc", mode="before")
    @classmethod
    def _val_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return _validate_ml_utc(value, str(info.field_name))

    @field_validator("prediction_timestamp_utc", "computed_at_utc", mode="before")
    @classmethod
    def _val_req_ts(cls, value: object, info: Any) -> datetime:
        return _validate_ml_utc(value, str(info.field_name))

    @field_validator("value", mode="before")
    @classmethod
    def _val_scalar(cls, value: object) -> float | None:
        if value is None:
            return None
        return validate_finite_float(value, "value")

    @field_validator("unit", mode="before")
    @classmethod
    def _val_unit(cls, value: object) -> FeatureUnit:
        return _validate_enum(value, FeatureUnit, "unit")

    @field_validator("status", mode="before")
    @classmethod
    def _val_status(cls, value: object) -> FeatureObservationStatus:
        return _validate_enum(value, FeatureObservationStatus, "status")

    @field_validator("quality_statuses_observed", mode="before")
    @classmethod
    def _val_quals(cls, value: object) -> tuple[DataQualityStatus, ...]:
        if not isinstance(value, (list, tuple)):
            raise MLValidationError("quality_statuses_observed must be a sequence.")
        if len(value) == 0:
            return ()
        return _validate_quality_tuple(value, "quality_statuses_observed")

    @field_validator("reason", mode="before")
    @classmethod
    def _val_reason(cls, value: object) -> str | None:
        if value is None:
            return None
        return _validate_text(value, "reason", max_len=512)

    @model_validator(mode="after")
    def _val_obs_invariants(self) -> FeatureObservation:
        if self.status == FeatureObservationStatus.VALID:
            if self.value is None:
                raise MLValidationError("VALID FeatureObservation must carry finite scalar value.")
            if self.observation_timestamp_utc is None or self.available_at_utc is None:
                raise MLValidationError(
                    "VALID FeatureObservation requires observation and availability timestamps."
                )
        elif self.value is not None:
            raise MLValidationError(
                f"Non-VALID FeatureObservation ({self.status.value}) must carry value=None."
            )

        if self.observation_timestamp_utc is not None and self.available_at_utc is not None:
            if self.available_at_utc < self.observation_timestamp_utc:
                raise CausalFeatureLeakageError(
                    "available_at_utc cannot precede observation_timestamp_utc."
                )
            if self.available_at_utc > self.prediction_timestamp_utc:
                raise CausalFeatureLeakageError(
                    f"Causal leakage: feature '{self.feature_id}' available_at_utc "
                    f"({self.available_at_utc.isoformat()}) exceeds prediction_timestamp_utc "
                    f"({self.prediction_timestamp_utc.isoformat()})."
                )
            if self.computed_at_utc < self.available_at_utc:
                raise CausalFeatureLeakageError(
                    "computed_at_utc cannot precede feature available_at_utc."
                )
        elif self.observation_timestamp_utc is not None or self.available_at_utc is not None:
            raise MLValidationError(
                "observation_timestamp_utc and available_at_utc must be both set or both None."
            )

        if self.computed_at_utc < self.prediction_timestamp_utc:
            raise CausalFeatureLeakageError(
                "computed_at_utc cannot precede prediction_timestamp_utc."
            )
        return self

    def to_bounded_decimal(self, *, decimal_places: int = 8) -> Decimal | None:
        """Convert scalar feature into bounded Decimal if VALID, otherwise None."""
        if self.value is None:
            return None
        return quantize_bounded_float_to_decimal(self.value, decimal_places=decimal_places)


class FeatureVector(BaseModel):
    """Deterministic ordered feature vector for one `(instrument, prediction_timestamp_utc)`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    prediction_timestamp_utc: datetime
    computed_at_utc: datetime
    observations: tuple[FeatureObservation, ...]

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _val_inst(cls, value: object) -> str:
        return _validate_text(value, "canonical_instrument_id", max_len=128)

    @field_validator("prediction_timestamp_utc", "computed_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return _validate_ml_utc(value, str(info.field_name))

    @field_validator("observations", mode="before")
    @classmethod
    def _val_obs_seq(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise MLValidationError("FeatureVector requires at least one FeatureObservation.")
        if len(value) > MAX_PIPELINE_FEATURES:
            raise FeatureResourceLimitError(
                f"FeatureVector exceeds MAX_PIPELINE_FEATURES ({MAX_PIPELINE_FEATURES})."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _val_vec_invariants(self) -> FeatureVector:
        if self.computed_at_utc < self.prediction_timestamp_utc:
            raise CausalFeatureLeakageError(
                "FeatureVector computed_at_utc cannot precede prediction_timestamp_utc."
            )
        seen_ids: set[str] = set()
        for obs in self.observations:
            if obs.canonical_instrument_id != self.canonical_instrument_id:
                raise MLValidationError(
                    f"FeatureObservation instrument '{obs.canonical_instrument_id}' mismatches "
                    f"FeatureVector instrument '{self.canonical_instrument_id}'."
                )
            if obs.prediction_timestamp_utc != self.prediction_timestamp_utc:
                raise CausalFeatureLeakageError(
                    f"FeatureObservation prediction timestamp differs from FeatureVector "
                    f"prediction_timestamp_utc for '{obs.feature_id}'."
                )
            if obs.feature_id in seen_ids:
                raise FeatureDefinitionError(
                    f"Duplicate feature_id '{obs.feature_id}' inside FeatureVector."
                )
            seen_ids.add(obs.feature_id)
        return self

    @property
    def feature_ids(self) -> tuple[str, ...]:
        """Return ordered feature identifiers matching observations tuple order."""
        return tuple(obs.feature_id for obs in self.observations)

    @property
    def is_complete_valid(self) -> bool:
        """Return True iff every feature observation in the vector has VALID status."""
        return all(obs.status == FeatureObservationStatus.VALID for obs in self.observations)

    def get(self, feature_id: str) -> FeatureObservation:
        """Lookup single observation by feature_id."""
        for obs in self.observations:
            if obs.feature_id == feature_id:
                return obs
        raise FeatureDefinitionError(f"Feature '{feature_id}' not found in FeatureVector.")

    def to_float_dict(self) -> dict[str, float | None]:
        """Return ordered dictionary mapping feature_id -> finite float64 or None."""
        return {obs.feature_id: obs.value for obs in self.observations}

    def to_decimal_dict(self, *, decimal_places: int = 8) -> dict[str, Decimal | None]:
        """Return ordered dictionary mapping feature_id -> bounded quantized Decimal or None."""
        return {
            obs.feature_id: obs.to_bounded_decimal(decimal_places=decimal_places)
            for obs in self.observations
        }

    def to_numpy_array(self) -> NDArray[np.float64]:
        """Materialize dense 1D float64 array; fail closed if any feature is not VALID."""
        if not self.is_complete_valid:
            invalid = [
                f"{obs.feature_id}:{obs.status.value}"
                for obs in self.observations
                if obs.status != FeatureObservationStatus.VALID
            ]
            raise FeatureCalculationError(
                f"Cannot materialize dense NumPy feature array with non-VALID features: {invalid}."
            )
        arr = np.asarray([obs.value for obs in self.observations], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise FeatureCalculationError("Materialized feature NumPy array contains NaN or Inf.")
        return arr


class FeatureCatalog(BaseModel):
    """Immutable validated registry of canonical Phase 11.2 feature definitions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    catalog_version: str
    definitions: tuple[FeatureDefinition, ...]

    @field_validator("catalog_version", mode="before")
    @classmethod
    def _val_ver(cls, value: object) -> str:
        return _validate_semver(value, "catalog_version")

    @field_validator("definitions", mode="before")
    @classmethod
    def _val_defs(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise FeatureDefinitionError("FeatureCatalog requires at least one FeatureDefinition.")
        if len(value) > MAX_FEATURE_CATALOG_SIZE:
            raise FeatureResourceLimitError(
                f"FeatureCatalog exceeds MAX_FEATURE_CATALOG_SIZE ({MAX_FEATURE_CATALOG_SIZE})."
            )
        return tuple(value)

    @model_validator(mode="after")
    def _val_unique_ids(self) -> FeatureCatalog:
        seen: set[str] = set()
        for d in self.definitions:
            if d.feature_id in seen:
                raise FeatureDefinitionError(
                    f"Duplicate feature_id '{d.feature_id}' in FeatureCatalog."
                )
            seen.add(d.feature_id)
        return self

    def resolve(self, feature_id: str, *, expected_version: str | None = None) -> FeatureDefinition:
        """Resolve a FeatureDefinition by ID, verifying exact version when specified."""
        clean_id = _validate_feature_id(feature_id, "feature_id")
        for d in self.definitions:
            if d.feature_id == clean_id:
                if expected_version is not None and d.version != expected_version:
                    raise FeatureDefinitionError(
                        f"Feature '{clean_id}' version mismatch: expected "
                        f"'{expected_version}', catalog has '{d.version}'."
                    )
                return d
        raise FeatureDefinitionError(f"Unknown feature_id '{clean_id}' in FeatureCatalog.")

    def validate_specification(self, spec: FeatureSpecification) -> FeatureDefinition:
        """Verify FeatureSpecification consistency against its registered FeatureDefinition."""
        defn = self.resolve(spec.feature_id, expected_version=spec.version)
        if spec.unit != defn.unit:
            raise FeatureDefinitionError(
                f"Unit mismatch for '{spec.feature_id}': spec uses {spec.unit.value}, "
                f"catalog defines {defn.unit.value}."
            )
        if spec.sampling_interval not in defn.supported_intervals:
            raise FeatureDefinitionError(
                f"Sampling interval mismatch for '{spec.feature_id}': spec uses "
                f"{spec.sampling_interval.value}, catalog supports "
                f"{[i.value for i in defn.supported_intervals]}."
            )
        if not set(spec.allowed_quality_statuses).issubset(set(defn.required_quality_statuses)):
            raise FeatureDefinitionError(
                f"Quality status policy for '{spec.feature_id}' cannot widen beyond catalog "
                f"required_quality_statuses {[q.value for q in defn.required_quality_statuses]}."
            )
        if spec.lookback_bars < defn.lookback_bars:
            raise FeatureDefinitionError(
                f"Specification lookback_bars ({spec.lookback_bars}) cannot be smaller than "
                f"catalog lookback_bars ({defn.lookback_bars}) for '{spec.feature_id}'."
            )
        if spec.warmup_bars < defn.warmup_bars:
            raise FeatureDefinitionError(
                f"Specification warmup_bars ({spec.warmup_bars}) cannot be smaller than "
                f"catalog warmup_bars ({defn.warmup_bars}) for '{spec.feature_id}'."
            )
        return defn


class FeaturePipelineConfig(BaseModel):
    """Immutable configuration governing causal execution of CausalFeaturePipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline_id: str
    pipeline_version: str
    sampling_interval: BarInterval = BarInterval.ONE_DAY
    price_basis: PriceSeriesBasis = PriceSeriesBasis.UNADJUSTED_CLOSE
    annualization_factor: float = 252.0
    annualization_basis: VolatilityAnnualizationBasis = (
        VolatilityAnnualizationBasis.TRADING_DAYS_252
    )
    feature_specs: tuple[FeatureSpecification, ...]
    allowed_quality_statuses: tuple[DataQualityStatus, ...] = (DataQualityStatus.VALID,)
    enforce_exchange_calendar: bool = True
    allow_missing_sessions: bool = False
    require_instrument_lifecycle_check: bool = True
    require_verified_corporate_actions_for_adjusted: bool = True
    max_bars_per_query: int = 1_000
    numeric_precision_decimals: int = 8

    @field_validator("pipeline_id", mode="before")
    @classmethod
    def _val_pid(cls, value: object) -> str:
        return _validate_text(value, "pipeline_id", max_len=128)

    @field_validator("pipeline_version", mode="before")
    @classmethod
    def _val_pver(cls, value: object) -> str:
        return _validate_semver(value, "pipeline_version")

    @field_validator("sampling_interval", mode="before")
    @classmethod
    def _val_intv(cls, value: object) -> BarInterval:
        return _validate_interval_safe(value)

    @field_validator("price_basis", mode="before")
    @classmethod
    def _val_basis(cls, value: object) -> PriceSeriesBasis:
        return _validate_enum(value, PriceSeriesBasis, "price_basis")

    @field_validator("annualization_factor", mode="before")
    @classmethod
    def _val_ann_factor(cls, value: object) -> float:
        return validate_finite_float(value, "annualization_factor", positive=True)

    @field_validator("annualization_basis", mode="before")
    @classmethod
    def _val_ann_basis(cls, value: object) -> VolatilityAnnualizationBasis:
        return _validate_enum(value, VolatilityAnnualizationBasis, "annualization_basis")

    @field_validator("feature_specs", mode="before")
    @classmethod
    def _val_specs(cls, value: object) -> tuple[object, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise FeatureDefinitionError(
                "FeaturePipelineConfig requires at least one FeatureSpecification."
            )
        if len(value) > MAX_PIPELINE_FEATURES:
            raise FeatureResourceLimitError(
                f"feature_specs exceeds MAX_PIPELINE_FEATURES ({MAX_PIPELINE_FEATURES})."
            )
        return tuple(value)

    @field_validator("allowed_quality_statuses", mode="before")
    @classmethod
    def _val_quals(cls, value: object) -> tuple[DataQualityStatus, ...]:
        return _validate_quality_tuple(value, "allowed_quality_statuses")

    @field_validator(
        "enforce_exchange_calendar",
        "allow_missing_sessions",
        "require_instrument_lifecycle_check",
        "require_verified_corporate_actions_for_adjusted",
        mode="before",
    )
    @classmethod
    def _val_bools(cls, value: object, info: Any) -> bool:
        return _validate_bool(value, str(info.field_name))

    @field_validator("max_bars_per_query", mode="before")
    @classmethod
    def _val_max_bars(cls, value: object) -> int:
        return _validate_int(
            value, "max_bars_per_query", minimum=2, maximum=MAX_PIPELINE_BARS_PER_QUERY
        )

    @field_validator("numeric_precision_decimals", mode="before")
    @classmethod
    def _val_prec(cls, value: object) -> int:
        return _validate_int(value, "numeric_precision_decimals", minimum=0, maximum=16)

    @model_validator(mode="after")
    def _val_pipeline_invariants(self) -> FeaturePipelineConfig:
        seen_ids: set[str] = set()
        max_warmup = 1
        for spec in self.feature_specs:
            if spec.feature_id in seen_ids:
                raise FeatureDefinitionError(
                    f"Duplicate feature_id '{spec.feature_id}' in FeaturePipelineConfig."
                )
            if spec.sampling_interval != self.sampling_interval:
                raise FeatureDefinitionError(
                    f"Spec '{spec.feature_id}' sampling_interval "
                    f"({spec.sampling_interval.value}) mismatches pipeline sampling_interval "
                    f"({self.sampling_interval.value})."
                )
            if spec.price_basis != self.price_basis:
                raise FeatureDefinitionError(
                    f"Spec '{spec.feature_id}' price_basis ({spec.price_basis.value}) "
                    f"mismatches pipeline price_basis ({self.price_basis.value})."
                )
            seen_ids.add(spec.feature_id)
            max_warmup = max(max_warmup, spec.warmup_bars)

        if max_warmup > self.max_bars_per_query:
            raise FeatureDefinitionError(
                f"Required max warmup_bars ({max_warmup}) exceeds max_bars_per_query "
                f"({self.max_bars_per_query})."
            )
        basis_expected = {
            VolatilityAnnualizationBasis.TRADING_DAYS_252: 252.0,
            VolatilityAnnualizationBasis.WEEKLY_52: 52.0,
            VolatilityAnnualizationBasis.MONTHLY_12: 12.0,
            VolatilityAnnualizationBasis.CALENDAR_DAYS_365: 365.0,
        }.get(self.annualization_basis)
        if basis_expected is not None and abs(self.annualization_factor - basis_expected) > 1e-12:
            raise FeatureDefinitionError(
                f"annualization_factor ({self.annualization_factor}) disagrees with "
                f"annualization_basis ({self.annualization_basis.value})."
            )
        return self


class FeatureComputationResult(BaseModel):
    """End-to-end deterministic output bundle from CausalFeaturePipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline_id: str
    pipeline_version: str
    canonical_instrument_id: str
    prediction_timestamp_utc: datetime
    computed_at_utc: datetime
    status: FeatureComputationStatus
    feature_vector: FeatureVector
    valid_count: int
    abstained_count: int
    failed_count: int
    blocking_reasons: tuple[str, ...] = ()
    provenance: FeatureProvenance
    pipeline_checksum_sha256: str

    @field_validator("pipeline_id", "canonical_instrument_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str:
        return _validate_text(value, str(info.field_name), max_len=128)

    @field_validator("pipeline_version", mode="before")
    @classmethod
    def _val_pver(cls, value: object) -> str:
        return _validate_semver(value, "pipeline_version")

    @field_validator("prediction_timestamp_utc", "computed_at_utc", mode="before")
    @classmethod
    def _val_ts(cls, value: object, info: Any) -> datetime:
        return _validate_ml_utc(value, str(info.field_name))

    @field_validator("status", mode="before")
    @classmethod
    def _val_status(cls, value: object) -> FeatureComputationStatus:
        return _validate_enum(value, FeatureComputationStatus, "status")

    @field_validator("valid_count", "abstained_count", "failed_count", mode="before")
    @classmethod
    def _val_counts(cls, value: object, info: Any) -> int:
        return _validate_int(value, str(info.field_name), minimum=0, maximum=MAX_PIPELINE_FEATURES)

    @field_validator("blocking_reasons", mode="before")
    @classmethod
    def _val_reasons(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise MLValidationError("blocking_reasons must be a sequence.")
        return tuple(_validate_text(item, "blocking_reasons[]", max_len=512) for item in value)

    @field_validator("pipeline_checksum_sha256", mode="before")
    @classmethod
    def _val_chk(cls, value: object) -> str:
        return _validate_sha256(value, "pipeline_checksum_sha256")

    @model_validator(mode="after")
    def _val_res_invariants(self) -> FeatureComputationResult:
        if self.computed_at_utc < self.prediction_timestamp_utc:
            raise CausalFeatureLeakageError(
                "FeatureComputationResult computed_at_utc cannot precede prediction_timestamp_utc."
            )
        total = len(self.feature_vector.observations)
        if self.valid_count + self.abstained_count + self.failed_count != total:
            raise MLValidationError(
                "valid_count + abstained_count + failed_count must equal observation count."
            )
        if self.status == FeatureComputationStatus.SUCCESS and self.valid_count != total:
            raise MLValidationError("SUCCESS status requires all observations to be VALID.")
        if self.status == FeatureComputationStatus.FAILED and self.valid_count != 0:
            raise MLValidationError("FAILED status requires zero VALID observations.")
        if self.status == FeatureComputationStatus.PARTIAL_ABSTAINED and (
            self.valid_count == 0 or self.valid_count == total
        ):
            raise MLValidationError(
                "PARTIAL_ABSTAINED requires strictly partial validity (0 < valid_count < total)."
            )
        return self
