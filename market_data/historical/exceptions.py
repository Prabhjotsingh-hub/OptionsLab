"""Exception hierarchy for OptionsLab historical market-data models and validation."""

from __future__ import annotations

from core.exceptions import DomainValidationError, MarketDataError

__all__ = [
    "HistoricalCausalityError",
    "HistoricalDataError",
    "HistoricalDataQualityError",
    "HistoricalResourceLimitError",
    "HistoricalValidationError",
]


class HistoricalDataError(MarketDataError):
    """Base exception for historical market-data domain, calendar, and lifecycle errors."""


class HistoricalValidationError(DomainValidationError, HistoricalDataError):
    """Raised when a historical instrument, contract, calendar, or quote violates invariants.

    Inherits from both `DomainValidationError` and `HistoricalDataError` so Pydantic v2
    validators and explicit callers handle historical invariant errors consistently.
    """


class HistoricalCausalityError(HistoricalValidationError):
    """Raised when an observation violates point-in-time causality or effective-date order."""


class HistoricalDataQualityError(HistoricalValidationError):
    """Raised when historical data fails mandatory grade or integrity thresholds."""


class HistoricalResourceLimitError(HistoricalDataError):
    """Raised when historical validation inputs exceed bounded safety limits."""
