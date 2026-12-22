"""Exceptions for Phase 10.8 purged walk-forward validation and leakage governance."""

from __future__ import annotations

from backtesting.events.exceptions import BacktestError

__all__ = [
    "FoldConstructionError",
    "HoldoutContaminationError",
    "LeakageDetectionError",
    "PurgingEmbargoError",
    "SelectionContaminationError",
    "ValidationError",
    "ValidationPersistenceError",
    "ValidationResourceLimitError",
    "ValidationStatisticalError",
]


class ValidationError(BacktestError, ValueError):
    """Base error for Phase 10.8 validation contracts and invariants."""


class FoldConstructionError(ValidationError):
    """Raised when chronological walk-forward folds cannot be safely constructed."""


class PurgingEmbargoError(ValidationError):
    """Raised on invalid information intervals, purging rules, or embargo configs."""


class SelectionContaminationError(ValidationError):
    """Raised when parameter selection accesses test/holdout data or exceeds reuse limits."""


class HoldoutContaminationError(ValidationError):
    """Raised on locked-holdout boundary violations, peeking, or post-holdout tuning."""


class LeakageDetectionError(ValidationError):
    """Raised when critical leakage invalidates strict validation execution."""


class ValidationStatisticalError(ValidationError):
    """Raised on malformed inputs to DSR, FDR, bootstrap, or aggregate evaluators."""


class ValidationResourceLimitError(BacktestError):
    """Raised when observation, fold, candidate, bootstrap, or byte bounds are exceeded."""


class ValidationPersistenceError(BacktestError):
    """Raised on validation report / holdout registry corruption or unsafe file paths."""
