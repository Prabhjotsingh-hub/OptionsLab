"""Typed exception hierarchy for Phase 10.9 empirical VaR & ES backtesting."""

from __future__ import annotations

from backtesting.events.exceptions import BacktestError

__all__ = [
    "RiskAlignmentError",
    "RiskBacktestError",
    "RiskBacktestPersistenceError",
    "RiskBacktestResourceLimitError",
    "RiskBacktestValidationError",
    "RiskStatisticalError",
]


class RiskBacktestError(BacktestError, ValueError):
    """Base error for Phase 10.9 empirical risk backtesting and model validation."""


class RiskBacktestValidationError(RiskBacktestError):
    """Raised on invalid risk validation inputs, confidence levels, timestamps, or invariants."""


class RiskAlignmentError(RiskBacktestError):
    """Raised on duplicate forecast/outcome keys, causal leakage, or incompatible alignments."""


class RiskStatisticalError(RiskBacktestError):
    """Raised on malformed statistical parameters, invalid probabilities, or numerical errors."""


class RiskBacktestResourceLimitError(BacktestError):
    """Raised when observation, exceedance, model, or serialized byte limits are exceeded."""


class RiskBacktestPersistenceError(BacktestError):
    """Raised on unsafe paths, JSON deserialization errors, or SHA-256 verification errors."""
