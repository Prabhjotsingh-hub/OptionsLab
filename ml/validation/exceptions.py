"""Typed exception hierarchy for OptionsLab Phase 11.7 ML walk-forward validation."""

from __future__ import annotations

from ml.features.exceptions import MLError, MLValidationError

__all__ = [
    "MLValidationCausalityError",
    "MLValidationConfigError",
    "MLValidationDataQualityError",
    "MLValidationFrameworkError",
    "MLValidationPersistenceError",
    "MLValidationStatisticalError",
]


class MLValidationFrameworkError(MLError):
    """Base exception for OptionsLab Phase 11.7 ML walk-forward validation."""


class MLValidationConfigError(MLValidationError, MLValidationFrameworkError):
    """Raised when validation configs, model compatibility, or fold boundaries fail invariants."""


class MLValidationCausalityError(MLValidationFrameworkError):
    """Raised on partition overlap, future label usage, regime smoothing, or holdout breach."""


class MLValidationDataQualityError(MLValidationFrameworkError):
    """Raised when duplicate samples, missing provenance, or corrupted datasets block validation."""


class MLValidationStatisticalError(MLValidationFrameworkError):
    """Raised when statistical test inputs or multiple-comparison contracts are invalid."""


class MLValidationPersistenceError(MLValidationFrameworkError):
    """Raised when validation JSON serialization or SHA-256 verification fails."""
