"""Typed exception hierarchy for OptionsLab Phase 11 ML target construction."""

from __future__ import annotations

from ml.features.exceptions import MLError, MLValidationError

__all__ = [
    "TargetCausalityError",
    "TargetError",
    "TargetMissingDataError",
    "TargetValidationError",
]


class TargetError(MLError):
    """Base exception for ML target definitions and historical label engineering."""


class TargetValidationError(MLValidationError, TargetError):
    """Raised when target specifications, timestamps, or bounds fail validation."""


class TargetCausalityError(TargetError):
    """Raised when label availability or target horizon timestamps violate temporal order."""


class TargetMissingDataError(TargetError):
    """Raised when required horizon bars or sessions are absent under FAIL_CLOSED."""
