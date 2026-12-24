"""Immutable domain models for Phase 11.8 model registry, lineage, governance & reproducibility."""

from __future__ import annotations

import re
from collections.abc import Mapping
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

from core.validators import validate_non_blank_text, validate_utc_timestamp
from market_data.historical.enums import DataOrigin
from market_data.historical.quotes import _validate_data_origin
from ml.calibration.enums import RegressionUncertaintyMethod
from ml.features.exceptions import FeatureCalculationError
from ml.features.models import validate_finite_float
from ml.forecasting.enums import ForecastModelFamily
from ml.forecasting.models import ForecastModelConfig
from ml.registry.enums import (
    ArtifactKind,
    ArtifactSerializationFormat,
    IntegrityVerificationStatus,
    LineageEdgeKind,
    ModelLifecycleState,
    ReproducibilityCheckLevel,
    TrainingRunOutcome,
)
from ml.registry.exceptions import (
    MLRegistryGovernanceError,
    MLRegistryLineageError,
    MLRegistrySecurityError,
    MLRegistryValidationError,
)
from ml.registry.provenance import REGISTRY_SCHEMA_VERSION
from ml.targets.models import TargetSpecification
from ml.validation.enums import EmpiricalValidationStatus, ValidationVerdict

__all__ = [
    "PERMITTED_LIFECYCLE_TRANSITIONS",
    "ArtifactManifest",
    "EnvironmentFingerprint",
    "LifecycleTransitionRecord",
    "LineageEdge",
    "ModelLineageGraph",
    "ModelVersionRecord",
    "RegisteredModelIdentity",
    "ReproducibilityMetadata",
    "ReproducibilityVerificationReport",
    "TrainingRunRecord",
    "validate_registry_identifier",
]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_FILESYSTEM_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_MIN_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_UTC = datetime(2100, 1, 1, tzinfo=UTC)

PERMITTED_LIFECYCLE_TRANSITIONS: Mapping[ModelLifecycleState, frozenset[ModelLifecycleState]] = (
    MappingProxyType(
        {
            ModelLifecycleState.REGISTERED: frozenset(
                {ModelLifecycleState.TRAINED, ModelLifecycleState.REJECTED}
            ),
            ModelLifecycleState.TRAINED: frozenset(
                {
                    ModelLifecycleState.VALIDATION_PENDING,
                    ModelLifecycleState.REJECTED,
                    ModelLifecycleState.RETIRED,
                }
            ),
            ModelLifecycleState.VALIDATION_PENDING: frozenset(
                {ModelLifecycleState.VALIDATED, ModelLifecycleState.REJECTED}
            ),
            ModelLifecycleState.VALIDATED: frozenset(
                {
                    ModelLifecycleState.CANDIDATE,
                    ModelLifecycleState.REJECTED,
                    ModelLifecycleState.RETIRED,
                }
            ),
            ModelLifecycleState.CANDIDATE: frozenset(
                {
                    ModelLifecycleState.PROMOTED,
                    ModelLifecycleState.REJECTED,
                    ModelLifecycleState.RETIRED,
                }
            ),
            ModelLifecycleState.PROMOTED: frozenset(
                {ModelLifecycleState.SUSPENDED, ModelLifecycleState.RETIRED}
            ),
            ModelLifecycleState.SUSPENDED: frozenset(
                {ModelLifecycleState.PROMOTED, ModelLifecycleState.RETIRED}
            ),
            ModelLifecycleState.RETIRED: frozenset(),
            ModelLifecycleState.REJECTED: frozenset(),
        }
    )
)


def validate_registry_identifier(
    value: object,
    field_name: str,
    *,
    filesystem_safe: bool = True,
) -> str:
    """Validate strict non-traversal identifier safe for keys and local storage filenames."""
    if not isinstance(value, str):
        raise MLRegistryValidationError(f"{field_name} must be a string.")
    if "\x00" in value or "/" in value or "\\" in value or ".." in value:
        raise MLRegistrySecurityError(
            f"{field_name} '{value}' contains prohibited path or traversal characters."
        )
    cleaned = value.strip()
    if cleaned != value or not cleaned:
        raise MLRegistryValidationError(f"{field_name} cannot be blank or have outer whitespace.")
    if filesystem_safe and cleaned.endswith("."):
        raise MLRegistrySecurityError(f"{field_name} cannot end with '.' for path safety.")
    pattern = _FILESYSTEM_SAFE_ID_RE if filesystem_safe else _SAFE_ID_RE
    if not pattern.match(cleaned):
        raise MLRegistryValidationError(
            f"{field_name} '{value}' contains unsupported identifier characters."
        )
    return cleaned


def _r_text(value: object, field_name: str, *, max_len: int = 512) -> str:
    try:
        cleaned = validate_non_blank_text(value, field_name)
    except Exception as exc:
        raise MLRegistryValidationError(str(exc)) from exc
    if len(cleaned) > max_len:
        raise MLRegistryValidationError(f"{field_name} exceeds max length {max_len}.")
    return cleaned


def _r_sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise MLRegistryValidationError(f"{field_name} must be 64-character lowercase SHA-256 hex.")
    return value


def _r_semver(value: object, field_name: str) -> str:
    cleaned = _r_text(value, field_name, max_len=32)
    if not _SEMVER_RE.match(cleaned):
        raise MLRegistryValidationError(f"{field_name} '{cleaned}' must match MAJOR.MINOR.PATCH.")
    return cleaned


def _r_utc(value: object, field_name: str) -> datetime:
    try:
        dt = validate_utc_timestamp(value, field_name)
    except Exception as exc:
        raise MLRegistryValidationError(str(exc)) from exc
    if dt < _MIN_UTC or dt > _MAX_UTC:
        raise MLRegistryValidationError(f"{field_name} out of supported UTC range [1970, 2100].")
    return dt


def _r_int(value: object, field_name: str, *, minimum: int = 0, maximum: int = 100_000_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MLRegistryValidationError(f"{field_name} must be int, not {type(value).__name__}.")
    if value < minimum or value > maximum:
        raise MLRegistryValidationError(
            f"{field_name} ({value}) must lie in [{minimum}, {maximum}]."
        )
    return value


def _r_float(value: object, field_name: str) -> float:
    try:
        out = validate_finite_float(value, field_name)
    except FeatureCalculationError as exc:
        raise MLRegistryValidationError(str(exc)) from exc
    return float(out)


def _r_enum[EnumT: Enum](value: object, enum_cls: type[EnumT], field_name: str) -> EnumT:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        cleaned = _r_text(value, field_name, max_len=64).upper()
        try:
            return enum_cls(cleaned)
        except ValueError as exc:
            raise MLRegistryValidationError(f"Unsupported {enum_cls.__name__}: '{value}'.") from exc
    raise MLRegistryValidationError(f"{field_name} must be {enum_cls.__name__} or string.")


def _freeze_str_map(value: object, field_name: str) -> Mapping[str, str]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLRegistryValidationError(f"{field_name} must be a mapping.")
    return MappingProxyType(
        {
            _r_text(k, f"{field_name}.k", max_len=128): _r_text(
                v, f"{field_name}[{k!r}]", max_len=512
            )
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_int_map(value: object, field_name: str) -> Mapping[str, int]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLRegistryValidationError(f"{field_name} must be a mapping.")
    return MappingProxyType(
        {
            _r_text(k, f"{field_name}.k", max_len=128): _r_int(v, f"{field_name}[{k!r}]")
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    )


def _freeze_param_map(
    value: object, field_name: str
) -> Mapping[str, str | int | float | bool | None]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise MLRegistryValidationError(f"{field_name} must be a mapping.")
    cleaned: dict[str, str | int | float | bool | None] = {}
    for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
        ks = _r_text(k, f"{field_name}.k", max_len=128)
        if v is None or isinstance(v, (bool, int, str)):
            cleaned[ks] = v
        elif isinstance(v, float):
            cleaned[ks] = _r_float(v, f"{field_name}[{ks}]")
        elif isinstance(v, Enum):
            cleaned[ks] = str(v.value)
        else:
            raise MLRegistryValidationError(
                f"Unsupported hyperparameter value type for '{ks}': {type(v).__name__}."
            )
    return MappingProxyType(cleaned)


def _freeze_origins(value: object) -> tuple[DataOrigin, ...]:
    if not isinstance(value, (list, tuple)):
        raise MLRegistryValidationError("source_data_origins must be a sequence.")
    return tuple(sorted({_validate_data_origin(x) for x in value}, key=lambda o: o.value))


class RegisteredModelIdentity(BaseModel):
    """Stable identity for an ML model distinct from its individual version snapshots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = REGISTRY_SCHEMA_VERSION
    model_id: str
    model_family: ForecastModelFamily
    prediction_task: str
    target_spec: TargetSpecification
    horizon_bars: int
    feature_ids: tuple[str, ...]
    description: str
    creation_provenance: str
    creation_operational_utc: datetime | None = None
    identity_checksum_sha256: str

    @field_validator("schema_version", mode="before")
    @classmethod
    def _v_sv(cls, value: object) -> str:
        return _r_semver(value, "schema_version")

    @field_validator("model_id", mode="before")
    @classmethod
    def _v_mid(cls, value: object) -> str:
        return validate_registry_identifier(value, "model_id")

    @field_validator("model_family", mode="before")
    @classmethod
    def _v_fam(cls, value: object) -> ForecastModelFamily:
        return _r_enum(value, ForecastModelFamily, "model_family")

    @field_validator("prediction_task", "description", "creation_provenance", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _r_text(value, str(info.field_name), max_len=512)

    @field_validator("horizon_bars", mode="before")
    @classmethod
    def _v_hor(cls, value: object) -> int:
        return _r_int(value, "horizon_bars", minimum=1, maximum=3650)

    @field_validator("creation_operational_utc", mode="before")
    @classmethod
    def _v_opt_ts(cls, value: object) -> datetime | None:
        return None if value is None else _r_utc(value, "creation_operational_utc")

    @field_validator("identity_checksum_sha256", mode="before")
    @classmethod
    def _v_chk(cls, value: object) -> str:
        return _r_sha256(value, "identity_checksum_sha256")

    @model_validator(mode="after")
    def _v_id_invariants(self) -> RegisteredModelIdentity:
        if not self.feature_ids:
            raise MLRegistryValidationError("RegisteredModelIdentity requires >= 1 feature_id.")
        if self.horizon_bars != self.target_spec.horizon_bars:
            raise MLRegistryValidationError(
                "RegisteredModelIdentity horizon_bars mismatches target_spec.horizon_bars."
            )
        return self


class EnvironmentFingerprint(BaseModel):
    """Deterministic capture of Python runtime, core ML packages, and optional Git commit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    python_version: str
    platform_system: str
    platform_machine: str
    package_versions: Mapping[str, str]
    code_commit_sha: str | None = None
    fingerprint_sha256: str

    @field_validator("package_versions", mode="before")
    @classmethod
    def _v_pvers(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "package_versions")

    @field_serializer("package_versions")
    def _s_pvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("fingerprint_sha256", mode="before")
    @classmethod
    def _v_fp(cls, value: object) -> str:
        return _r_sha256(value, "fingerprint_sha256")


class ArtifactManifest(BaseModel):
    """Content-addressed typed manifest with exact byte length and SHA-256 verification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = REGISTRY_SCHEMA_VERSION
    artifact_id: str
    artifact_kind: ArtifactKind
    artifact_schema_version: str
    content_sha256: str
    serialization_format: ArtifactSerializationFormat = (
        ArtifactSerializationFormat.CANONICAL_JSON_UTF8
    )
    byte_length: int
    storage_key: str
    model_id: str | None = None
    model_version_id: str | None = None
    is_synthetic_source: bool = True
    provenance_summary: Mapping[str, str] = Field(default_factory=lambda: MappingProxyType({}))
    integrity_status: IntegrityVerificationStatus = IntegrityVerificationStatus.VERIFIED

    @field_validator("schema_version", "artifact_schema_version", mode="before")
    @classmethod
    def _v_vers(cls, value: object, info: Any) -> str:
        return _r_semver(value, str(info.field_name))

    @field_validator("artifact_id", "storage_key", mode="before")
    @classmethod
    def _v_aids(cls, value: object, info: Any) -> str:
        return validate_registry_identifier(value, str(info.field_name))

    @field_validator("model_id", "model_version_id", mode="before")
    @classmethod
    def _v_opt_ids(cls, value: object, info: Any) -> str | None:
        if value is None:
            return None
        return validate_registry_identifier(value, str(info.field_name))

    @field_validator("artifact_kind", mode="before")
    @classmethod
    def _v_ak(cls, value: object) -> ArtifactKind:
        return _r_enum(value, ArtifactKind, "artifact_kind")

    @field_validator("serialization_format", mode="before")
    @classmethod
    def _v_sf(cls, value: object) -> ArtifactSerializationFormat:
        return _r_enum(value, ArtifactSerializationFormat, "serialization_format")

    @field_validator("integrity_status", mode="before")
    @classmethod
    def _v_is(cls, value: object) -> IntegrityVerificationStatus:
        return _r_enum(value, IntegrityVerificationStatus, "integrity_status")

    @field_validator("content_sha256", mode="before")
    @classmethod
    def _v_sha(cls, value: object) -> str:
        return _r_sha256(value, "content_sha256")

    @field_validator("byte_length", mode="before")
    @classmethod
    def _v_blen(cls, value: object) -> int:
        return _r_int(value, "byte_length", minimum=2, maximum=100_000_000)

    @field_validator("provenance_summary", mode="before")
    @classmethod
    def _v_psum(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "provenance_summary")

    @field_serializer("provenance_summary")
    def _s_psum(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)


class TrainingRunRecord(BaseModel):
    """Immutable provenance ledger for a single ML model training execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = REGISTRY_SCHEMA_VERSION
    run_id: str
    model_id: str
    model_config_snapshot: ForecastModelConfig
    hyperparameters: Mapping[str, str | int | float | bool | None]
    hyperparameter_selected_candidate_id: str | None = None
    training_start_utc: datetime | None = None
    training_end_utc: datetime | None = None
    training_cutoff_utc: datetime
    label_availability_cutoff_utc: datetime
    training_observation_count: int
    excluded_observation_count: int = 0
    excluded_counts_by_reason: Mapping[str, int] = Field(
        default_factory=lambda: MappingProxyType({})
    )
    target_spec: TargetSpecification
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    training_data_provenance_sha256: str
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_data: bool = True
    random_seed: int
    output_artifact_hashes: Mapping[str, str] = Field(default_factory=lambda: MappingProxyType({}))
    outcome: TrainingRunOutcome
    error_message: str | None = None
    operational_execution_utc: datetime | None = None
    run_checksum_sha256: str

    @field_validator("run_id", "model_id", mode="before")
    @classmethod
    def _v_rids(cls, value: object, info: Any) -> str:
        return validate_registry_identifier(value, str(info.field_name))

    @field_validator("hyperparameters", mode="before")
    @classmethod
    def _v_hp(cls, value: object) -> Mapping[str, str | int | float | bool | None]:
        return _freeze_param_map(value, "hyperparameters")

    @field_serializer("hyperparameters")
    def _s_hp(self, value: Mapping[str, str | int | float | bool | None]) -> dict[str, Any]:
        return dict(value)

    @field_validator("excluded_counts_by_reason", mode="before")
    @classmethod
    def _v_ec(cls, value: object) -> Mapping[str, int]:
        return _freeze_int_map(value, "excluded_counts_by_reason")

    @field_serializer("excluded_counts_by_reason")
    def _s_ec(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)

    @field_validator("feature_versions", "output_artifact_hashes", mode="before")
    @classmethod
    def _v_maps(cls, value: object, info: Any) -> Mapping[str, str]:
        return _freeze_str_map(value, str(info.field_name))

    @field_serializer("feature_versions")
    def _s_fvers(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_serializer("output_artifact_hashes")
    def _s_oah(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _freeze_origins(value)

    @field_validator(
        "training_cutoff_utc",
        "label_availability_cutoff_utc",
        mode="before",
    )
    @classmethod
    def _v_req_ts(cls, value: object, info: Any) -> datetime:
        return _r_utc(value, str(info.field_name))

    @field_validator(
        "training_start_utc",
        "training_end_utc",
        "operational_execution_utc",
        mode="before",
    )
    @classmethod
    def _v_opt_ts(cls, value: object, info: Any) -> datetime | None:
        return None if value is None else _r_utc(value, str(info.field_name))

    @field_validator("training_data_provenance_sha256", "run_checksum_sha256", mode="before")
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _r_sha256(value, str(info.field_name))

    @field_validator("outcome", mode="before")
    @classmethod
    def _v_out(cls, value: object) -> TrainingRunOutcome:
        return _r_enum(value, TrainingRunOutcome, "outcome")

    @model_validator(mode="after")
    def _v_run(self) -> TrainingRunRecord:
        if self.label_availability_cutoff_utc > self.training_cutoff_utc:
            raise MLRegistryValidationError(
                "TrainingRunRecord label_availability_cutoff_utc exceeds training_cutoff_utc."
            )
        if (
            self.training_start_utc is not None
            and self.training_end_utc is not None
            and self.training_end_utc < self.training_start_utc
        ):
            raise MLRegistryValidationError("training_end_utc precedes training_start_utc.")
        if self.outcome == TrainingRunOutcome.FAILED and not self.error_message:
            raise MLRegistryValidationError("Failed training runs require explicit error_message.")
        if self.outcome == TrainingRunOutcome.SUCCEEDED and not self.output_artifact_hashes:
            raise MLRegistryValidationError(
                "Succeeded training runs must record output_artifact_hashes."
            )
        if DataOrigin.SYNTHETIC in self.source_data_origins and not self.is_synthetic_data:
            raise MLRegistryValidationError(
                "TrainingRunRecord with DataOrigin.SYNTHETIC must keep is_synthetic_data=True."
            )
        if not self.is_synthetic_data and DataOrigin.OBSERVED not in self.source_data_origins:
            raise MLRegistryValidationError(
                "Non-synthetic TrainingRunRecord requires DataOrigin.OBSERVED in "
                "source_data_origins."
            )
        return self


class ReproducibilityMetadata(BaseModel):
    """Contract distinguishing configuration/provenance equivalence from bitwise claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    model_version_id: str
    training_run_id: str
    model_family: ForecastModelFamily
    config_sha256: str
    hyperparameters_sha256: str
    training_data_checksum_sha256: str
    feature_versions: Mapping[str, str]
    target_version: str
    training_cutoff_utc: datetime
    random_seed: int
    environment: EnvironmentFingerprint
    bitwise_reproducibility_claimed: bool = False
    reproducibility_disclosure: str = (
        "Guarantees configuration, provenance, and deterministic procedural repeatability under "
        "fixed inputs/seeds; cross-platform bitwise artifact equality is not guaranteed."
    )

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fvs(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fvs(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @model_validator(mode="after")
    def _v_repro(self) -> ReproducibilityMetadata:
        if self.bitwise_reproducibility_claimed:
            raise MLRegistryValidationError(
                "bitwise_reproducibility_claimed cannot be set to True across float platforms."
            )
        return self


class ReproducibilityVerificationReport(BaseModel):
    """Outcome of configuration, provenance, artifact-numeric & prediction repeatability checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_level: ReproducibilityCheckLevel
    reference_version_id: str
    candidate_version_id: str
    passed: bool
    config_equivalent: bool
    provenance_equivalent: bool
    exact_artifact_hash_equal: bool
    numerical_artifact_max_abs_diff: float | None = None
    max_prediction_abs_diff: float | None = None
    prediction_tolerance: float | None = None
    details: str
    disclosure: str


class LifecycleTransitionRecord(BaseModel):
    """Append-only governance audit entry recording every lifecycle state change."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sequence_index: int
    from_state: ModelLifecycleState | None = None
    to_state: ModelLifecycleState
    reason: str
    actor: str
    supporting_validation_report_id: str | None = None
    supporting_monitoring_report_id: str | None = None
    rollback_from_version_id: str | None = None
    recorded_operational_utc: datetime | None = None
    transition_checksum_sha256: str

    @field_validator("sequence_index", mode="before")
    @classmethod
    def _v_seq(cls, value: object) -> int:
        return _r_int(value, "sequence_index", minimum=0, maximum=100_000)

    @field_validator("reason", "actor", mode="before")
    @classmethod
    def _v_txt(cls, value: object, info: Any) -> str:
        return _r_text(value, str(info.field_name), max_len=512)

    @field_validator("transition_checksum_sha256", mode="before")
    @classmethod
    def _v_sha(cls, value: object) -> str:
        return _r_sha256(value, "transition_checksum_sha256")


class LineageEdge(BaseModel):
    """Directed acyclic provenance relationship between registry entities."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    edge_id: str
    source_node_id: str
    target_node_id: str
    edge_kind: LineageEdgeKind
    metadata_note: str | None = None

    @field_validator("edge_id", "source_node_id", "target_node_id", mode="before")
    @classmethod
    def _v_nids(cls, value: object, info: Any) -> str:
        return validate_registry_identifier(value, str(info.field_name), filesystem_safe=False)

    @model_validator(mode="after")
    def _v_no_self_loop(self) -> LineageEdge:
        if self.source_node_id == self.target_node_id:
            raise MLRegistryLineageError(
                f"Self-loop lineage edge disallowed on node '{self.source_node_id}'."
            )
        return self


class ModelLineageGraph(BaseModel):
    """Resolved lineage DAG and explicit missing-provenance disclosures for a model version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    version_id: str
    edges: tuple[LineageEdge, ...]
    missing_provenance_fields: tuple[str, ...] = ()
    has_cycle: bool = False

    @model_validator(mode="after")
    def _v_dag(self) -> ModelLineageGraph:
        adj: dict[str, list[str]] = {}
        for e in self.edges:
            adj.setdefault(e.source_node_id, []).append(e.target_node_id)
        visiting: set[str] = set()
        visited: set[str] = set()

        def _dfs(node: str) -> None:
            if node in visited:
                return
            if node in visiting:
                raise MLRegistryLineageError(f"Cycle detected in lineage DAG at '{node}'.")
            visiting.add(node)
            for nxt in adj.get(node, ()):
                _dfs(nxt)
            visiting.remove(node)
            visited.add(node)

        for n in adj:
            _dfs(n)
        return self


class ModelVersionRecord(BaseModel):
    """Governed immutable version snapshot of a trained ML model & associated artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = REGISTRY_SCHEMA_VERSION
    model_id: str
    version_id: str
    model_family: ForecastModelFamily
    model_config_snapshot: ForecastModelConfig
    hyperparameters: Mapping[str, str | int | float | bool | None]
    training_run_id: str
    training_data_provenance_sha256: str
    source_data_origins: tuple[DataOrigin, ...] = ()
    is_synthetic_data: bool = True
    feature_ids: tuple[str, ...]
    feature_versions: Mapping[str, str]
    target_version: str
    training_start_utc: datetime | None = None
    training_cutoff_utc: datetime
    label_availability_cutoff_utc: datetime
    random_seed: int
    code_commit_sha: str | None = None
    environment: EnvironmentFingerprint
    artifact_manifests: tuple[ArtifactManifest, ...]
    primary_artifact_id: str
    regime_model_artifact_id: str | None = None
    calibration_artifact_id: str | None = None
    uncertainty_method: RegressionUncertaintyMethod | None = None
    interval_artifact_id: str | None = None
    validation_report_id: str | None = None
    validation_verdict: ValidationVerdict | None = None
    empirical_validation_status: EmpiricalValidationStatus = (
        EmpiricalValidationStatus.EMPIRICAL_VALIDATION_PENDING
    )
    lifecycle_state: ModelLifecycleState = ModelLifecycleState.TRAINED
    is_live_trading_authorized: bool = False
    parent_version_id: str | None = None
    transition_history: tuple[LifecycleTransitionRecord, ...]
    reproducibility: ReproducibilityMetadata
    creation_operational_utc: datetime | None = None
    immutable_core_checksum_sha256: str
    version_checksum_sha256: str

    @field_validator(
        "model_id", "version_id", "training_run_id", "primary_artifact_id", mode="before"
    )
    @classmethod
    def _v_ids(cls, value: object, info: Any) -> str:
        return validate_registry_identifier(value, str(info.field_name))

    @field_validator("hyperparameters", mode="before")
    @classmethod
    def _v_hp(cls, value: object) -> Mapping[str, str | int | float | bool | None]:
        return _freeze_param_map(value, "hyperparameters")

    @field_serializer("hyperparameters")
    def _s_hp(self, value: Mapping[str, str | int | float | bool | None]) -> dict[str, Any]:
        return dict(value)

    @field_validator("feature_versions", mode="before")
    @classmethod
    def _v_fv(cls, value: object) -> Mapping[str, str]:
        return _freeze_str_map(value, "feature_versions")

    @field_serializer("feature_versions")
    def _s_fv(self, value: Mapping[str, str]) -> dict[str, str]:
        return dict(value)

    @field_validator("source_data_origins", mode="before")
    @classmethod
    def _v_orig(cls, value: object) -> tuple[DataOrigin, ...]:
        return _freeze_origins(value)

    @field_validator("immutable_core_checksum_sha256", "version_checksum_sha256", mode="before")
    @classmethod
    def _v_shas(cls, value: object, info: Any) -> str:
        return _r_sha256(value, str(info.field_name))

    @model_validator(mode="after")
    def _v_version_governance(self) -> ModelVersionRecord:
        if self.is_live_trading_authorized is not False:
            raise MLRegistryGovernanceError(
                "Registry promotion NEVER authorizes live trading (live_auth must stay False)."
            )
        if DataOrigin.SYNTHETIC in self.source_data_origins and not self.is_synthetic_data:
            raise MLRegistryValidationError(
                "ModelVersionRecord with DataOrigin.SYNTHETIC must keep is_synthetic_data=True."
            )
        if not self.is_synthetic_data and DataOrigin.OBSERVED not in self.source_data_origins:
            raise MLRegistryValidationError(
                "Non-synthetic ModelVersionRecord requires DataOrigin.OBSERVED in "
                "source_data_origins."
            )
        if not self.artifact_manifests:
            raise MLRegistryValidationError("ModelVersionRecord requires >= 1 ArtifactManifest.")
        manifest_ids = {m.artifact_id for m in self.artifact_manifests}
        if self.primary_artifact_id not in manifest_ids:
            raise MLRegistryValidationError(
                "primary_artifact_id must appear in artifact_manifests."
            )
        if self.parent_version_id is not None and self.parent_version_id == self.version_id:
            raise MLRegistryLineageError("ModelVersionRecord parent_version_id cannot equal self.")
        if not self.transition_history:
            raise MLRegistryValidationError(
                "ModelVersionRecord requires initial transition_history."
            )
        if self.transition_history[-1].to_state != self.lifecycle_state:
            raise MLRegistryGovernanceError(
                "Latest transition_history entry mismatches lifecycle_state."
            )
        if self.lifecycle_state in (
            ModelLifecycleState.CANDIDATE,
            ModelLifecycleState.PROMOTED,
        ) and (self.validation_report_id is None or self.validation_verdict is None):
            raise MLRegistryGovernanceError(
                f"Cannot enter {self.lifecycle_state.value} without validation_report_id."
            )
        if self.lifecycle_state == ModelLifecycleState.PROMOTED:
            if self.is_synthetic_data:
                raise MLRegistryGovernanceError(
                    "Synthetic-fixture-only models cannot enter PROMOTED state."
                )
            if (
                self.empirical_validation_status
                != EmpiricalValidationStatus.HISTORICAL_MARKET_DATA_EVALUATED
            ):
                raise MLRegistryGovernanceError(
                    "PROMOTED state requires HISTORICAL_MARKET_DATA_EVALUATED status."
                )
            if self.validation_verdict != ValidationVerdict.PASS:
                raise MLRegistryGovernanceError(
                    f"PROMOTED requires ValidationVerdict.PASS; got {self.validation_verdict}."
                )
        return self
