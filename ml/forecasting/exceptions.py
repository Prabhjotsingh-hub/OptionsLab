"""Typed exception hierarchy for OptionsLab Phase 11.4 baseline forecasting."""

from __future__ import annotations

from ml.features.exceptions import MLError, MLValidationError

__all__ = [
    "ForecastCausalityError",
    "ForecastError",
    "ForecastEvaluationError",
    "ForecastFitError",
    "ForecastInferenceError",
    "ForecastSchemaMismatchError",
    "ForecastValidationError",
]


class ForecastError(MLError):
    """Base exception for OptionsLab ML forecasting models and evaluation."""


class ForecastValidationError(MLValidationError, ForecastError):
    """Raised when forecasting configurations, datasets, or outputs fail invariants."""


class ForecastCausalityError(ForecastError):
    """Raised on label leakage, out-of-time fitting, or future regime/feature contamination."""


class ForecastFitError(ForecastError):
    """Raised when baseline/linear/EWMA training fails numerical or sample requirements."""


class ForecastInferenceError(ForecastError):
    """Raised when prediction violates finiteness, probability bounds, or runtime invariants."""


class ForecastSchemaMismatchError(ForecastValidationError):
    """Raised when feature versions, target specs, or artifact schemas are incompatible."""


class ForecastEvaluationError(ForecastError):
    """Raised when walk-forward evaluation folds, metrics, or benchmarks fail invariants."""
