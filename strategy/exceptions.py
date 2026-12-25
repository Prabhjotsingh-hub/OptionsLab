"""Typed exception hierarchy for OptionsLab Phase 12 Strategy Engine."""

from __future__ import annotations

from core.exceptions import OptionsLabError

__all__ = [
    "StrategyConstructionError",
    "StrategyContextError",
    "StrategyDataProvenanceError",
    "StrategyEligibilityError",
    "StrategyEngineError",
    "StrategyEvaluationError",
    "StrategyPortfolioError",
    "StrategyRankingError",
    "StrategyResourceLimitError",
    "StrategyStaleDataError",
    "StrategyValidationError",
]


class StrategyEngineError(OptionsLabError):
    """Base exception for all Phase 12 Strategy Recommendations & Signal Engine errors."""


class StrategyValidationError(StrategyEngineError, ValueError):
    """Raised when a strategy domain model, config, or invariant fails validation.

    Inherits `ValueError` so Pydantic v2 model/field validators cleanly integrate with
    direct exception handling while preserving a typed hierarchy under `OptionsLabError`.
    """


class StrategyContextError(StrategyEngineError):
    """Raised when Market Context construction encounters inconsistent or causal errors."""


class StrategyStaleDataError(StrategyContextError):
    """Raised when market quotes, chains, or ML forecasts exceed staleness limits or leak."""


class StrategyDataProvenanceError(StrategyContextError):
    """Raised when synthetic, unverified, or forbidden data origins violate operating mode."""


class StrategyEligibilityError(StrategyEngineError):
    """Raised when an ineligible or structurally unsupported strategy request cannot proceed."""


class StrategyConstructionError(StrategyEngineError):
    """Raised when strategy candidate construction violates contract, quote, or leg rules."""


class StrategyEvaluationError(StrategyEngineError):
    """Raised when physical/risk-neutral strategy evaluation fails numerical or domain gates."""


class StrategyPortfolioError(StrategyEngineError):
    """Raised when Phase 9 portfolio compatibility overlay encounters inconsistent inputs."""


class StrategyRankingError(StrategyEngineError):
    """Raised when ranking weights, normalization bounds, or selection invariants fail."""


class StrategyResourceLimitError(StrategyEngineError):
    """Raised when strategy inputs or candidate counts exceed configured bounded limits."""
