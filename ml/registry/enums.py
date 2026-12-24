"""Enumerations for OptionsLab Phase 11.8 ML model registry, reproducibility & governance."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "ArtifactKind",
    "ArtifactSerializationFormat",
    "IntegrityVerificationStatus",
    "LineageEdgeKind",
    "ModelLifecycleState",
    "ReproducibilityCheckLevel",
    "TrainingRunOutcome",
]


class ModelLifecycleState(StrEnum):
    """Governed offline lifecycle states (PROMOTED never authorizes live trading)."""

    REGISTERED = "REGISTERED"
    TRAINED = "TRAINED"
    VALIDATION_PENDING = "VALIDATION_PENDING"
    VALIDATED = "VALIDATED"
    CANDIDATE = "CANDIDATE"
    PROMOTED = "PROMOTED"
    SUSPENDED = "SUSPENDED"
    RETIRED = "RETIRED"
    REJECTED = "REJECTED"


class TrainingRunOutcome(StrEnum):
    """Explicit outcome recorded for an immutable ML training run."""

    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    DEFERRED_INSUFFICIENT_DATA = "DEFERRED_INSUFFICIENT_DATA"
    ABORTED = "ABORTED"


class ArtifactKind(StrEnum):
    """Typed artifact classes managed under SHA-256 content-addressed manifests."""

    FORECAST_MODEL = "FORECAST_MODEL"
    REGIME_MODEL = "REGIME_MODEL"
    CLASSIFICATION_CALIBRATOR = "CLASSIFICATION_CALIBRATOR"
    INTERVAL_CALIBRATOR = "INTERVAL_CALIBRATOR"
    REGIME_CLASSIFICATION_CALIBRATOR = "REGIME_CLASSIFICATION_CALIBRATOR"
    REGIME_INTERVAL_CALIBRATOR = "REGIME_INTERVAL_CALIBRATOR"
    FEATURE_PREPROCESSING = "FEATURE_PREPROCESSING"
    VALIDATION_REPORT = "VALIDATION_REPORT"
    MONITORING_BASELINE = "MONITORING_BASELINE"
    MONITORING_REPORT = "MONITORING_REPORT"


class ArtifactSerializationFormat(StrEnum):
    """Approved non-executable serialization formats (pickle strictly forbidden)."""

    CANONICAL_JSON_UTF8 = "CANONICAL_JSON_UTF8"


class IntegrityVerificationStatus(StrEnum):
    """Outcome of SHA-256, schema-version, and payload deserialization verification."""

    VERIFIED = "VERIFIED"
    HASH_MISMATCH = "HASH_MISMATCH"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    CORRUPT_PAYLOAD = "CORRUPT_PAYLOAD"
    MISSING_PAYLOAD = "MISSING_PAYLOAD"


class LineageEdgeKind(StrEnum):
    """Directed acyclic provenance relationships linking ML assets."""

    TRAINED_BY = "TRAINED_BY"
    DERIVED_FROM_PARENT = "DERIVED_FROM_PARENT"
    USES_TRAINING_DATASET = "USES_TRAINING_DATASET"
    USES_FEATURE_SPEC = "USES_FEATURE_SPEC"
    USES_TARGET_SPEC = "USES_TARGET_SPEC"
    TUNED_BY_SELECTION = "TUNED_BY_SELECTION"
    CALIBRATED_BY = "CALIBRATED_BY"
    UNCERTAINTY_BY = "UNCERTAINTY_BY"
    VALIDATED_BY_REPORT = "VALIDATED_BY_REPORT"
    MONITORED_AGAINST_BASELINE = "MONITORED_AGAINST_BASELINE"


class ReproducibilityCheckLevel(StrEnum):
    """Explicit verification tiers distinguishing config/provenance match from bitwise equality."""

    CONFIGURATION_EQUIVALENCE = "CONFIGURATION_EQUIVALENCE"
    PROVENANCE_EQUIVALENCE = "PROVENANCE_EQUIVALENCE"
    DETERMINISTIC_TRAINING_REPEATABILITY = "DETERMINISTIC_TRAINING_REPEATABILITY"
    NUMERICAL_ARTIFACT_COMPARISON = "NUMERICAL_ARTIFACT_COMPARISON"
    PREDICTION_EQUIVALENCE = "PREDICTION_EQUIVALENCE"
