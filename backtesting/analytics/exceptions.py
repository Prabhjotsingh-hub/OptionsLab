"""Typed exception hierarchy for Phase 10.7 performance analytics & sweeps."""

from __future__ import annotations

from backtesting.events.exceptions import (
    BacktestError,
    BacktestResourceLimitError,
    BacktestValidationError,
)

__all__ = [
    "AnalyticsCalculationError",
    "AnalyticsError",
    "AnalyticsPersistenceError",
    "AnalyticsResourceLimitError",
    "AnalyticsValidationError",
    "BenchmarkAlignmentError",
    "FrictionSweepError",
]


class AnalyticsError(BacktestError):
    """Base exception for performance analytics, drawdown, benchmark & sweep workflows."""


class AnalyticsValidationError(BacktestValidationError, AnalyticsError):
    """Raised on invalid analytics inputs, timestamps, configs, or malformed series."""


class AnalyticsResourceLimitError(BacktestResourceLimitError, AnalyticsError):
    """Raised when equity points, trades, benchmarks, scenarios, or payload exceed bounds."""


class AnalyticsCalculationError(AnalyticsError):
    """Raised on unrecoverable numerical failure or invalid accounting state."""


class FrictionSweepError(AnalyticsError):
    """Raised on invalid or infeasible execution-friction sweep scenario definitions."""


class BenchmarkAlignmentError(AnalyticsError):
    """Raised when benchmark alignment, currency, cadence, or timestamps conflict."""


class AnalyticsPersistenceError(AnalyticsError):
    """Raised when serialized analytics report exceeds bounds or fails integrity checks."""
