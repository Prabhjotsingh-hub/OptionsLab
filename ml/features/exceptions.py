"""Typed exception hierarchy for OptionsLab Phase 11 ML feature engineering."""

from __future__ import annotations

from core.exceptions import DomainValidationError, OptionsLabError

__all__ = [
    "CausalFeatureLeakageError",
    "FeatureCalculationError",
    "FeatureCorporateActionError",
    "FeatureDefinitionError",
    "FeatureLifecycleError",
    "FeatureMissingDataError",
    "FeatureResourceLimitError",
    "FeatureWarmupError",
    "MLError",
    "MLValidationError",
]


class MLError(OptionsLabError):
    """Base exception for all Phase 11 OptionsLab ML components."""


class MLValidationError(MLError, DomainValidationError):
    """Raised when an ML contract, feature schema, or input violates invariants.

    Inherits from DomainValidationError (and ValueError) so Pydantic v2 models
    cleanly validate inputs while external callers can catch typed ML errors.
    """


class FeatureDefinitionError(MLValidationError):
    """Raised on duplicate feature IDs, invalid versions, or schema mismatches."""


class CausalFeatureLeakageError(MLError):
    """Raised when any future observation, clock violation, or lookahead input is detected."""


class FeatureWarmupError(MLError):
    """Raised when causal lookback history violates strict warmup prerequisites."""


class FeatureMissingDataError(MLError):
    """Raised when missing trading sessions or invalid bars block strict computation."""


class FeatureCalculationError(MLError):
    """Raised on numerical overflow, NaN, Inf, or invalid domain math in feature kernels."""


class FeatureCorporateActionError(MLError):
    """Raised on unverified split/bonus adjustments or mixed adjusted/unadjusted series."""


class FeatureLifecycleError(MLError):
    """Raised when instrument versions are expired, suspended, inactive, or incompatible."""


class FeatureResourceLimitError(MLError):
    """Raised when query or feature-pipeline bounds exceed configured safety ceilings."""
