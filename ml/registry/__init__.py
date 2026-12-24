"""OptionsLab Phase 11.8 model registry, lineage, governance & reproducibility."""

from __future__ import annotations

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
    MLRegistryConflictError,
    MLRegistryError,
    MLRegistryGovernanceError,
    MLRegistryIntegrityError,
    MLRegistryLineageError,
    MLRegistryNotFoundError,
    MLRegistrySecurityError,
    MLRegistryStorageError,
    MLRegistryValidationError,
)
from ml.registry.models import (
    PERMITTED_LIFECYCLE_TRANSITIONS,
    ArtifactManifest,
    EnvironmentFingerprint,
    LifecycleTransitionRecord,
    LineageEdge,
    ModelLineageGraph,
    ModelVersionRecord,
    RegisteredModelIdentity,
    ReproducibilityMetadata,
    ReproducibilityVerificationReport,
    TrainingRunRecord,
    validate_registry_identifier,
)
from ml.registry.provenance import (
    REGISTRY_SCHEMA_VERSION,
    canonical_registry_json_dumps,
    capture_reproducibility_environment_dict,
    compute_bytes_sha256,
    compute_registry_sha256,
)
from ml.registry.service import ModelRegistry, open_local_model_registry
from ml.registry.storage import LocalFileRegistryStorage, RegistryStorageProvider

__all__ = [
    "PERMITTED_LIFECYCLE_TRANSITIONS",
    "REGISTRY_SCHEMA_VERSION",
    "ArtifactKind",
    "ArtifactManifest",
    "ArtifactSerializationFormat",
    "EnvironmentFingerprint",
    "IntegrityVerificationStatus",
    "LifecycleTransitionRecord",
    "LineageEdge",
    "LineageEdgeKind",
    "LocalFileRegistryStorage",
    "MLRegistryConflictError",
    "MLRegistryError",
    "MLRegistryGovernanceError",
    "MLRegistryIntegrityError",
    "MLRegistryLineageError",
    "MLRegistryNotFoundError",
    "MLRegistrySecurityError",
    "MLRegistryStorageError",
    "MLRegistryValidationError",
    "ModelLifecycleState",
    "ModelLineageGraph",
    "ModelRegistry",
    "ModelVersionRecord",
    "RegisteredModelIdentity",
    "RegistryStorageProvider",
    "ReproducibilityCheckLevel",
    "ReproducibilityMetadata",
    "ReproducibilityVerificationReport",
    "TrainingRunOutcome",
    "TrainingRunRecord",
    "canonical_registry_json_dumps",
    "capture_reproducibility_environment_dict",
    "compute_bytes_sha256",
    "compute_registry_sha256",
    "open_local_model_registry",
    "validate_registry_identifier",
]
