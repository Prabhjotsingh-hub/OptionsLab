"""Immutable Pydantic v2 contracts for Phase 11.4 causal forecasting targets."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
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

from core.enums import BarInterval, DataQualityStatus
from core.models.market_data import _validate_bar_interval, _validate_quality_status
from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import _validate_data_origin
from ml.features.enums import MissingDataPolicy, PriceSeriesBasis, VolatilityAnnualizationBasis
from ml.features.exceptions import FeatureCalculationError
from ml.features.models import validate_finite_float
from ml.targets.enums import (
    TargetFamily,
    TargetObservationStatus,
    TargetSeriesStatus,
    TargetUnit,
)
from ml.targets.exceptions import TargetCausalityError, TargetValidationError

__all__ = [
    "DEFAULT_TARGET_CATALOG",
    "DEFAULT_TARGET_CATALOG_VERSION",
    "TargetCatalog",
    "TargetDefinition",
    "TargetObservation",
    "TargetProvenance",
    "TargetSeries",
    "TargetSpecification",
]

DEFAULT_TARGET_CATALOG_VERSION: str = "1.0.0"

_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}\Z")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _t_sha256(payload: object) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _val_text(value: object, field_name: str, *, max_len: int = 256) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise TargetValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise TargetValidationError(f"{field_name} exceeds maximum length {max_len}.")
    return cleaned


def _val_id(value: object, field_name: str) -> str:
    cleaned = _val_text(value, field_name, max_len=64)
    if not _ID_RE.match(cleaned):
        raise TargetValidationError(
            f"{field_name} '{cleaned}' must match ^[a-z][a-z0-9_]{{1,63}}$."
        )
    return cleaned


def _val_semver(value: object, field_name: str) -> str:
    cleaned = _val_text(value, field_name, max_len=32)
    if not _SEMVER_RE.match(cleaned):
        raise TargetValidationError(f"{field_name} '{cleaned}' must match MAJOR.MINOR.PATCH.")
    return cleaned


def _val_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise TargetValidationError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise TargetValidationError(f"{field_name} out of supported UTC range.")
    return dt


def _val_int(value: object, field_name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TargetValidationError(f"{field_name} must be an int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise TargetValidationError(f"{field_name} must lie in [{minimum}, {maximum}].")
    return value


def _val_float(
    value: object, field_name: str, *, min_val: float | None = None, positive: bool = False
) -> float:
    try:
        out = validate_finite_float(value, field_name, positive=positive)
    except FeatureCalculationError as exc:
        raise TargetValidationError(str(exc)) from exc
    if min_val is not None and out < min_val:
        raise TargetValidationError(f"{field_name} ({out}) must be >= {min_val}.")
    return out


def _val_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _val_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise TargetValidationError(f"Unsupported {enum_cls.__name__}: '{value}'.") from exc
    raise TargetValidationError(f"{field_name} must be a {enum_cls.__name__} or string.")


class TargetDefinition(BaseModel):
    """Canonical immutable definition of a causal forecasting target."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_id: str
    version: str
    family: TargetFamily
    formula_description: str
    horizon_bars: int
    execution_lag_bars: int = 1
    minimum_history_bars: int = 1
    sampling_interval: BarInterval = BarInterval.ONE_DAY
    supported_intervals: tuple[BarInterval, ...] = tuple(BarInterval)
    unit: TargetUnit
    price_basis: PriceSeriesBasis = PriceSeriesBasis.UNADJUSTED_CLOSE
    annualization_basis: VolatilityAnnualizationBasis | None = None
    annualization_factor: float = 252.0
    cost_threshold: float = 0.0
    variance_floor: float = 1e-10
    missing_data_policy: MissingDataPolicy = MissingDataPolicy.ABSTAIN_ON_GAP
    required_quality_statuses: tuple[DataQualityStatus, ...] = (DataQualityStatus.VALID,)
    parameters: Mapping[str, str] = Field(default_factory=lambda: MappingProxyType({}))

    @field_validator("target_id", mode="before")
    @classmethod
    def _v_id(cls, value: object) -> str:
        return _val_id(value, "target_id")

    @field_validator("version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "version")

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> TargetFamily:
        return _val_enum(value, TargetFamily, "family")

    @field_validator("formula_description", mode="before")
    @classmethod
    def _v_desc(cls, value: object) -> str:
        return _val_text(value, "formula_description", max_len=512)

    @field_validator("horizon_bars", "execution_lag_bars", "minimum_history_bars", mode="before")
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=1, maximum=1_000)

    @field_validator("sampling_interval", mode="before")
    @classmethod
    def _v_intv(cls, value: object) -> BarInterval:
        try:
            return _validate_bar_interval(value)
        except Exception as exc:
            raise TargetValidationError(str(exc)) from exc

    @field_validator("supported_intervals", mode="before")
    @classmethod
    def _v_sup(cls, value: object) -> tuple[BarInterval, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise TargetValidationError("supported_intervals must be non-empty.")
        seen: dict[BarInterval, None] = {}
        for x in value:
            try:
                seen[_validate_bar_interval(x)] = None
            except Exception as exc:
                raise TargetValidationError(str(exc)) from exc
        return tuple(seen.keys())

    @field_validator("unit", mode="before")
    @classmethod
    def _v_unit(cls, value: object) -> TargetUnit:
        return _val_enum(value, TargetUnit, "unit")

    @field_validator("price_basis", mode="before")
    @classmethod
    def _v_pb(cls, value: object) -> PriceSeriesBasis:
        return _val_enum(value, PriceSeriesBasis, "price_basis")

    @field_validator("annualization_basis", mode="before")
    @classmethod
    def _v_ab(cls, value: object) -> VolatilityAnnualizationBasis | None:
        if value is None:
            return None
        return _val_enum(value, VolatilityAnnualizationBasis, "annualization_basis")

    @field_validator("annualization_factor", "variance_floor", mode="before")
    @classmethod
    def _v_pos_f(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), positive=True)

    @field_validator("cost_threshold", mode="before")
    @classmethod
    def _v_cost(cls, value: object) -> float:
        return _val_float(value, "cost_threshold", min_val=0.0)

    @field_validator("missing_data_policy", mode="before")
    @classmethod
    def _v_mdp(cls, value: object) -> MissingDataPolicy:
        return _val_enum(value, MissingDataPolicy, "missing_data_policy")

    @field_validator("required_quality_statuses", mode="before")
    @classmethod
    def _v_rqs(cls, value: object) -> tuple[DataQualityStatus, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise TargetValidationError("required_quality_statuses must be non-empty.")
        seen: set[DataQualityStatus] = set()
        for item in value:
            try:
                seen.add(_validate_quality_status(item))
            except Exception as exc:
                raise TargetValidationError(str(exc)) from exc
        return tuple(sorted(seen, key=lambda q: q.value))

    @field_validator("parameters", mode="before")
    @classmethod
    def _v_params(cls, value: object) -> Mapping[str, str]:
        if value is None:
            return MappingProxyType({})
        if not isinstance(value, Mapping):
            raise TargetValidationError("parameters must be a mapping.")
        cleaned = {
            _val_text(k, "param_key", max_len=64): _val_text(v, "param_val", max_len=128)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
        return MappingProxyType(cleaned)

    @field_serializer("parameters")
    def _s_params(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _v_def_invariants(self) -> TargetDefinition:
        if self.sampling_interval not in self.supported_intervals:
            raise TargetValidationError("sampling_interval must be in supported_intervals.")
        if self.family == TargetFamily.FWD_LOG_RETURN and self.unit != TargetUnit.LOG_RETURN:
            raise TargetValidationError("FWD_LOG_RETURN requires unit=LOG_RETURN.")
        if self.family == TargetFamily.DIR_UP_DOWN and self.unit != TargetUnit.BINARY_CLASS:
            raise TargetValidationError("DIR_UP_DOWN requires unit=BINARY_CLASS.")
        if self.family == TargetFamily.FWD_REALIZED_VOL:
            if self.unit not in (
                TargetUnit.ANNUALIZED_VOLATILITY,
                TargetUnit.ANNUALIZED_VARIANCE,
                TargetUnit.LOG_VARIANCE,
            ):
                raise TargetValidationError("FWD_REALIZED_VOL requires volatility/variance unit.")
            if self.annualization_basis is None:
                raise TargetValidationError("FWD_REALIZED_VOL requires annualization_basis.")
        return self


class TargetSpecification(BaseModel):
    """Concrete validated target request bound into forecasting pipelines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_id: str
    version: str
    family: TargetFamily
    horizon_bars: int
    execution_lag_bars: int = 1
    sampling_interval: BarInterval = BarInterval.ONE_DAY
    unit: TargetUnit
    price_basis: PriceSeriesBasis = PriceSeriesBasis.UNADJUSTED_CLOSE
    annualization_factor: float = 252.0
    cost_threshold: float = 0.0
    variance_floor: float = 1e-10
    missing_data_policy: MissingDataPolicy = MissingDataPolicy.ABSTAIN_ON_GAP
    allowed_quality_statuses: tuple[DataQualityStatus, ...] = (DataQualityStatus.VALID,)

    @field_validator("target_id", mode="before")
    @classmethod
    def _v_id(cls, value: object) -> str:
        return _val_id(value, "target_id")

    @field_validator("version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "version")

    @field_validator("family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> TargetFamily:
        return _val_enum(value, TargetFamily, "family")

    @field_validator("horizon_bars", "execution_lag_bars", mode="before")
    @classmethod
    def _v_ints(cls, value: object, info: Any) -> int:
        return _val_int(value, str(info.field_name), minimum=1, maximum=1_000)

    @field_validator("sampling_interval", mode="before")
    @classmethod
    def _v_intv(cls, value: object) -> BarInterval:
        try:
            return _validate_bar_interval(value)
        except Exception as exc:
            raise TargetValidationError(str(exc)) from exc

    @field_validator("unit", mode="before")
    @classmethod
    def _v_unit(cls, value: object) -> TargetUnit:
        return _val_enum(value, TargetUnit, "unit")

    @field_validator("price_basis", mode="before")
    @classmethod
    def _v_pb(cls, value: object) -> PriceSeriesBasis:
        return _val_enum(value, PriceSeriesBasis, "price_basis")

    @field_validator("annualization_factor", "variance_floor", mode="before")
    @classmethod
    def _v_pos_f(cls, value: object, info: Any) -> float:
        return _val_float(value, str(info.field_name), positive=True)

    @field_validator("cost_threshold", mode="before")
    @classmethod
    def _v_cost(cls, value: object) -> float:
        return _val_float(value, "cost_threshold", min_val=0.0)

    @field_validator("missing_data_policy", mode="before")
    @classmethod
    def _v_mdp(cls, value: object) -> MissingDataPolicy:
        return _val_enum(value, MissingDataPolicy, "missing_data_policy")

    @field_validator("allowed_quality_statuses", mode="before")
    @classmethod
    def _v_aqs(cls, value: object) -> tuple[DataQualityStatus, ...]:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            raise TargetValidationError("allowed_quality_statuses must be non-empty.")
        seen: set[DataQualityStatus] = set()
        for item in value:
            try:
                seen.add(_validate_quality_status(item))
            except Exception as exc:
                raise TargetValidationError(str(exc)) from exc
        return tuple(sorted(seen, key=lambda q: q.value))

    @classmethod
    def from_definition(
        cls,
        defn: TargetDefinition,
        *,
        sampling_interval: BarInterval | None = None,
        price_basis: PriceSeriesBasis | None = None,
        missing_data_policy: MissingDataPolicy | None = None,
    ) -> TargetSpecification:
        """Create validated TargetSpecification inheriting canonical definition metadata."""
        return cls(
            target_id=defn.target_id,
            version=defn.version,
            family=defn.family,
            horizon_bars=defn.horizon_bars,
            execution_lag_bars=defn.execution_lag_bars,
            sampling_interval=sampling_interval or defn.sampling_interval,
            unit=defn.unit,
            price_basis=price_basis or defn.price_basis,
            annualization_factor=defn.annualization_factor,
            cost_threshold=defn.cost_threshold,
            variance_floor=defn.variance_floor,
            missing_data_policy=missing_data_policy or defn.missing_data_policy,
            allowed_quality_statuses=defn.required_quality_statuses,
        )


class TargetProvenance(BaseModel):
    """Lineage metadata proving zero target fabrication and exact price provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_dataset_ids: tuple[str, ...] = ()
    source_names: tuple[str, ...] = ()
    source_data_origins: tuple[DataOrigin, ...] = ()
    source_record_count: int = 0
    is_synthetic_source: bool = False
    corporate_action_policy_checked: bool = False
    input_checksum_sha256: str

    @field_validator("source_dataset_ids", "source_names", mode="before")
    @classmethod
    def _v_strs(cls, value: object, info: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise TargetValidationError(f"{info.field_name} must be a sequence.")
        return tuple(sorted({_val_text(x, f"{info.field_name}[]", max_len=128) for x in value}))

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        if not isinstance(value, (list, tuple)):
            raise TargetValidationError("source_data_origins must be a sequence.")
        seen = {_validate_data_origin(x) for x in value}
        return tuple(sorted(seen, key=lambda o: o.value))

    @field_validator("source_record_count", mode="before")
    @classmethod
    def _v_cnt(cls, value: object) -> int:
        return _val_int(value, "source_record_count", minimum=0, maximum=10_000)

    @field_validator("input_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        if not isinstance(value, str) or not _SHA256_RE.match(value):
            raise TargetValidationError("input_checksum_sha256 must be 64-char SHA-256 hex.")
        return value


class TargetObservation(BaseModel):
    """Single realized target label enforcing t_obs <= t_issue <= t_start < t_end <= t_label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_id: str
    version: str
    canonical_instrument_id: str
    observation_timestamp_utc: datetime
    issue_timestamp_utc: datetime
    target_start_utc: datetime | None = None
    target_end_utc: datetime | None = None
    label_available_at_utc: datetime | None = None
    value: float | None = None
    unit: TargetUnit
    status: TargetObservationStatus
    reason: str | None = None
    provenance: TargetProvenance

    @field_validator("target_id", mode="before")
    @classmethod
    def _v_id(cls, value: object) -> str:
        return _val_id(value, "target_id")

    @field_validator("version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "version")

    @field_validator("canonical_instrument_id", mode="before")
    @classmethod
    def _v_inst(cls, value: object) -> str:
        return _val_text(value, "canonical_instrument_id", max_len=128)

    @field_validator("observation_timestamp_utc", "issue_timestamp_utc", mode="before")
    @classmethod
    def _v_req_ts(cls, value: object, info: Any) -> datetime:
        return _val_utc(value, str(info.field_name))

    @field_validator("target_start_utc", "target_end_utc", "label_available_at_utc", mode="before")
    @classmethod
    def _v_opt_ts(cls, value: object, info: Any) -> datetime | None:
        if value is None:
            return None
        return _val_utc(value, str(info.field_name))

    @field_validator("value", mode="before")
    @classmethod
    def _v_val(cls, value: object) -> float | None:
        if value is None:
            return None
        return _val_float(value, "value")

    @field_validator("unit", mode="before")
    @classmethod
    def _v_unit(cls, value: object) -> TargetUnit:
        return _val_enum(value, TargetUnit, "unit")

    @field_validator("status", mode="before")
    @classmethod
    def _v_stat(cls, value: object) -> TargetObservationStatus:
        return _val_enum(value, TargetObservationStatus, "status")

    @field_validator("reason", mode="before")
    @classmethod
    def _v_reason(cls, value: object) -> str | None:
        if value is None:
            return None
        return _val_text(value, "reason", max_len=512)

    @model_validator(mode="after")
    def _v_target_invariants(self) -> TargetObservation:
        if self.issue_timestamp_utc < self.observation_timestamp_utc:
            raise TargetCausalityError(
                "issue_timestamp_utc cannot precede observation_timestamp_utc."
            )
        if self.status == TargetObservationStatus.VALID:
            if self.value is None:
                raise TargetValidationError("VALID TargetObservation requires finite value.")
            if (
                self.target_start_utc is None
                or self.target_end_utc is None
                or self.label_available_at_utc is None
            ):
                raise TargetValidationError(
                    "VALID TargetObservation requires target_start_utc, "
                    "target_end_utc, and label_available_at_utc."
                )
            if self.target_start_utc < self.issue_timestamp_utc:
                raise TargetCausalityError("target_start_utc cannot precede issue_timestamp_utc.")
            if self.target_end_utc <= self.target_start_utc:
                raise TargetCausalityError("target_end_utc must strictly follow target_start_utc.")
            if self.label_available_at_utc < self.target_end_utc:
                raise TargetCausalityError("label_available_at_utc cannot precede target_end_utc.")
            if self.unit == TargetUnit.BINARY_CLASS and self.value not in (0.0, 1.0):
                raise TargetValidationError("BINARY_CLASS target value must be exact 0.0 or 1.0.")
            if (
                self.unit in (TargetUnit.ANNUALIZED_VOLATILITY, TargetUnit.ANNUALIZED_VARIANCE)
                and self.value < 0.0
            ):
                raise TargetValidationError(f"{self.unit.value} target cannot be negative.")
        elif self.value is not None:
            raise TargetValidationError(
                f"Non-VALID TargetObservation ({self.status.value}) must set value=None."
            )
        return self


class TargetCatalog(BaseModel):
    """Immutable validated registry of canonical Phase 11.4 targets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    catalog_version: str
    definitions: tuple[TargetDefinition, ...]

    @field_validator("catalog_version", mode="before")
    @classmethod
    def _v_ver(cls, value: object) -> str:
        return _val_semver(value, "catalog_version")

    @model_validator(mode="after")
    def _v_unique(self) -> TargetCatalog:
        if not self.definitions:
            raise TargetValidationError("TargetCatalog requires at least one TargetDefinition.")
        seen: set[str] = set()
        for d in self.definitions:
            if d.target_id in seen:
                raise TargetValidationError(
                    f"Duplicate target_id '{d.target_id}' in TargetCatalog."
                )
            seen.add(d.target_id)
        return self

    def resolve(self, target_id: str, *, expected_version: str | None = None) -> TargetDefinition:
        """Resolve canonical TargetDefinition by ID and optional version."""
        clean = _val_id(target_id, "target_id")
        for d in self.definitions:
            if d.target_id == clean:
                if expected_version is not None and d.version != expected_version:
                    raise TargetValidationError(
                        f"Target '{clean}' version mismatch: expected '{expected_version}', "
                        f"found '{d.version}'."
                    )
                return d
        raise TargetValidationError(f"Unknown target_id '{clean}' in TargetCatalog.")

    def validate_specification(self, spec: TargetSpecification) -> TargetDefinition:
        """Verify TargetSpecification compatibility against registered TargetDefinition."""
        defn = self.resolve(spec.target_id, expected_version=spec.version)
        if spec.family != defn.family:
            raise TargetValidationError(f"Family mismatch for target '{spec.target_id}'.")
        if spec.unit != defn.unit:
            raise TargetValidationError(f"Unit mismatch for target '{spec.target_id}'.")
        if spec.sampling_interval not in defn.supported_intervals:
            raise TargetValidationError(
                f"Interval {spec.sampling_interval.value} unsupported for '{spec.target_id}'."
            )
        if spec.horizon_bars != defn.horizon_bars:
            raise TargetValidationError(
                f"horizon_bars ({spec.horizon_bars}) mismatches "
                f"catalog definition ({defn.horizon_bars})."
            )
        if spec.execution_lag_bars < defn.execution_lag_bars:
            raise TargetValidationError(
                f"execution_lag_bars ({spec.execution_lag_bars}) cannot be shorter than "
                f"catalog definition ({defn.execution_lag_bars})."
            )
        return defn


class TargetSeries(BaseModel):
    """Chronologically ordered collection of realized target observations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    canonical_instrument_id: str
    target_id: str
    target_version: str
    status: TargetSeriesStatus
    observations: tuple[TargetObservation, ...]
    valid_count: int
    abstained_count: int
    series_checksum_sha256: str

    @model_validator(mode="after")
    def _v_series(self) -> TargetSeries:
        if not self.observations:
            raise TargetValidationError("TargetSeries requires >= 1 observation.")
        prev: datetime | None = None
        for obs in self.observations:
            if obs.canonical_instrument_id != self.canonical_instrument_id:
                raise TargetValidationError("Mixed instrument IDs in TargetSeries.")
            if obs.target_id != self.target_id or obs.version != self.target_version:
                raise TargetValidationError("Mixed target definitions in TargetSeries.")
            if prev is not None and obs.issue_timestamp_utc <= prev:
                raise TargetCausalityError(
                    "TargetSeries issue_timestamp_utc must strictly increase."
                )
            prev = obs.issue_timestamp_utc
        if self.valid_count + self.abstained_count != len(self.observations):
            raise TargetValidationError(
                "valid_count + abstained_count must match observations length."
            )
        return self

    @classmethod
    def from_observations(
        cls, *, spec: TargetSpecification, observations: Sequence[TargetObservation]
    ) -> TargetSeries:
        """Assemble validated TargetSeries computing counts and canonical SHA-256 digest."""
        if not observations:
            raise TargetValidationError("Cannot build TargetSeries from empty observations.")
        valid_c = sum(1 for o in observations if o.status == TargetObservationStatus.VALID)
        abs_c = len(observations) - valid_c
        if valid_c == len(observations):
            st = TargetSeriesStatus.SUCCESS
        elif valid_c == 0:
            st = TargetSeriesStatus.FAILED
        else:
            st = TargetSeriesStatus.PARTIAL_ABSTAINED
        chk = _t_sha256(
            [
                {
                    "issue": o.issue_timestamp_utc.isoformat(),
                    "st": o.status.value,
                    "val": repr(o.value) if o.value is not None else None,
                    "lbl_ts": o.label_available_at_utc.isoformat()
                    if o.label_available_at_utc
                    else None,
                }
                for o in observations
            ]
        )
        return cls(
            canonical_instrument_id=observations[0].canonical_instrument_id,
            target_id=spec.target_id,
            target_version=spec.version,
            status=st,
            observations=tuple(observations),
            valid_count=valid_c,
            abstained_count=abs_c,
            series_checksum_sha256=chk,
        )


_DEFAULT_TARGET_DEFS: tuple[TargetDefinition, ...] = (
    TargetDefinition(
        target_id="fwd_log_ret_1p",
        version="1.0.0",
        family=TargetFamily.FWD_LOG_RETURN,
        formula_description="ln(P_{start + 1} / P_{start}) with execution_lag >= 1",
        horizon_bars=1,
        execution_lag_bars=1,
        unit=TargetUnit.LOG_RETURN,
    ),
    TargetDefinition(
        target_id="fwd_log_ret_5p",
        version="1.0.0",
        family=TargetFamily.FWD_LOG_RETURN,
        formula_description="ln(P_{start + 5} / P_{start}) with execution_lag >= 1",
        horizon_bars=5,
        execution_lag_bars=1,
        unit=TargetUnit.LOG_RETURN,
    ),
    TargetDefinition(
        target_id="fwd_log_ret_20p",
        version="1.0.0",
        family=TargetFamily.FWD_LOG_RETURN,
        formula_description="ln(P_{start + 20} / P_{start}) with execution_lag >= 1",
        horizon_bars=20,
        execution_lag_bars=1,
        unit=TargetUnit.LOG_RETURN,
    ),
    TargetDefinition(
        target_id="fwd_dir_up_1p",
        version="1.0.0",
        family=TargetFamily.DIR_UP_DOWN,
        formula_description="1.0 if ln(P_{start + 1} / P_{start}) > cost_threshold else 0.0",
        horizon_bars=1,
        execution_lag_bars=1,
        unit=TargetUnit.BINARY_CLASS,
    ),
    TargetDefinition(
        target_id="fwd_dir_up_5p",
        version="1.0.0",
        family=TargetFamily.DIR_UP_DOWN,
        formula_description="1.0 if ln(P_{start + 5} / P_{start}) > cost_threshold else 0.0",
        horizon_bars=5,
        execution_lag_bars=1,
        unit=TargetUnit.BINARY_CLASS,
    ),
    TargetDefinition(
        target_id="fwd_rv_ann_5p",
        version="1.0.0",
        family=TargetFamily.FWD_REALIZED_VOL,
        formula_description="sqrt((A / 5) * sum_{k=1..5} (ln(P_{start+k}/P_{start+k-1}))^2)",
        horizon_bars=5,
        execution_lag_bars=1,
        unit=TargetUnit.ANNUALIZED_VOLATILITY,
        annualization_basis=VolatilityAnnualizationBasis.TRADING_DAYS_252,
    ),
    TargetDefinition(
        target_id="fwd_rv_ann_20p",
        version="1.0.0",
        family=TargetFamily.FWD_REALIZED_VOL,
        formula_description="sqrt((A / 20) * sum_{k=1..20} (ln(P_{start+k}/P_{start+k-1}))^2)",
        horizon_bars=20,
        execution_lag_bars=1,
        unit=TargetUnit.ANNUALIZED_VOLATILITY,
        annualization_basis=VolatilityAnnualizationBasis.TRADING_DAYS_252,
    ),
    TargetDefinition(
        target_id="fwd_logvar_20p",
        version="1.0.0",
        family=TargetFamily.FWD_REALIZED_VOL,
        formula_description="ln(max((A / 20) * sum_{k=1..20} r_k^2, variance_floor))",
        horizon_bars=20,
        execution_lag_bars=1,
        unit=TargetUnit.LOG_VARIANCE,
        annualization_basis=VolatilityAnnualizationBasis.TRADING_DAYS_252,
    ),
)

DEFAULT_TARGET_CATALOG: TargetCatalog = TargetCatalog(
    catalog_version=DEFAULT_TARGET_CATALOG_VERSION,
    definitions=_DEFAULT_TARGET_DEFS,
)
