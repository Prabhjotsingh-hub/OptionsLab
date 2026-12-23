"""Typed exception hierarchy for OptionsLab Phase 11.6 calibration & uncertainty."""

from __future__ import annotations

from ml.features.exceptions import MLError, MLValidationError

__all__ = [
    "CalibrationCausalityError",
    "CalibrationError",
    "CalibrationEvaluationError",
    "CalibrationFitError",
    "CalibrationInsufficientDataError",
    "CalibrationPersistenceError",
    "CalibrationResourceLimitError",
    "CalibrationSchemaMismatchError",
    "CalibrationValidationError",
]


class CalibrationError(MLError):
    """Base exception for OptionsLab probability calibration & uncertainty."""


class CalibrationValidationError(MLValidationError, CalibrationError):
    """Raised when calibration configurations, inputs, or interval invariants fail."""


class CalibrationCausalityError(CalibrationError):
    """Raised on chronological overlap, future label usage, or locked-holdout leakage."""


class CalibrationFitError(CalibrationError):
    """Raised when classifier calibration or residual interval estimation fails numerically."""


class CalibrationInsufficientDataError(CalibrationError):
    """Raised when strict minimum sample or class support thresholds are not satisfied."""


class CalibrationSchemaMismatchError(CalibrationValidationError):
    """Raised when model, target, horizon, feature, or unit identities mismatch."""


class CalibrationEvaluationError(CalibrationError):
    """Raised when calibration or interval coverage evaluation receives invalid data."""


class CalibrationResourceLimitError(CalibrationError):
    """Raised when dataset size, bin counts, or ensemble sizes exceed safety bounds."""


class CalibrationPersistenceError(CalibrationError):
    """Raised when JSON artifact serialization, schema validation, or checksum fails."""
