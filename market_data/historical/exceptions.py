"""Exception hierarchy for OptionsLab historical market-data models and validation."""

from __future__ import annotations

from core.exceptions import DomainValidationError, MarketDataError

__all__ = [
    "BhavcopyParseError",
    "HistoricalCausalityError",
    "HistoricalConflictError",
    "HistoricalDataError",
    "HistoricalDataQualityError",
    "HistoricalIngestionError",
    "HistoricalIntegrityError",
    "HistoricalProviderError",
    "HistoricalResourceLimitError",
    "HistoricalStorageError",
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


class HistoricalStorageError(HistoricalDataError):
    """Raised when SQLite or JSONL historical storage operations fail or corrupt."""


class HistoricalIntegrityError(HistoricalStorageError):
    """Raised on schema mismatch, checksum mismatch, or repository corruption."""


class HistoricalConflictError(HistoricalStorageError):
    """Raised when conflicting observations collide under FAIL_ON_CONFLICT policy."""


class HistoricalProviderError(HistoricalDataError):
    """Raised when a historical data provider fails rather than returning empty results."""


class HistoricalIngestionError(HistoricalDataError):
    """Raised on unrecoverable historical ingestion coordinator failures."""


class BhavcopyParseError(HistoricalDataError):
    """Raised when NSE Bhavcopy files use unsupported formats, bad archives, or bad headers."""
