"""Typed exception hierarchy for OptionsLab Phase 11.3 market-regime detection."""

from __future__ import annotations

from ml.features.exceptions import MLError, MLValidationError

__all__ = [
    "RegimeCausalityError",
    "RegimeError",
    "RegimeFitError",
    "RegimeInferenceError",
    "RegimeModelSelectionError",
    "RegimeResourceLimitError",
    "RegimeSerializationError",
    "RegimeValidationError",
]


class RegimeError(MLError):
    """Base exception for all Phase 11.3 market-regime detection errors."""


class RegimeValidationError(MLValidationError, RegimeError):
    """Raised when regime configs, probability vectors, or artifacts fail validation."""


class RegimeCausalityError(RegimeError):
    """Raised when timestamps, availability, or preprocessing violate causality."""


class RegimeFitError(RegimeError):
    """Raised on empty/collapsed components, singular covariance, or failed convergence."""


class RegimeInferenceError(RegimeError):
    """Raised when regime inference fails domain, schema, or numerical checks."""


class RegimeModelSelectionError(RegimeError):
    """Raised when fold-isolated model selection fails or receives invalid fold structure."""


class RegimeSerializationError(RegimeError):
    """Raised when artifact serialization, schema version, or checksum verification fails."""


class RegimeResourceLimitError(RegimeError):
    """Raised when sample size, dimensionality, or iteration limits exceed safe bounds."""
