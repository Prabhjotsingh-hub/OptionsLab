"""Typed exception hierarchy for Phase 13.2 historical foundation infrastructure."""

from __future__ import annotations

from market_data.historical.exceptions import HistoricalDataError

__all__ = [
    "ChainAssemblyError",
    "FoundationError",
    "FoundationValidationError",
    "IncompleteManifestError",
    "RawArchiveIntegrityError",
    "UnverifiedSourceFormatError",
]


class FoundationError(HistoricalDataError):
    """Base exception for all Phase 13.2 historical data foundation failures."""


class FoundationValidationError(FoundationError):
    """Raised when a canonical record, field format, or invariant fails validation."""


class UnverifiedSourceFormatError(FoundationError):
    """Raised when attempting raw parsing of a format lacking an inspected official sample."""


class IncompleteManifestError(FoundationError):
    """Raised when a SourceManifest omits mandatory provenance, checksum, or version metadata."""


class RawArchiveIntegrityError(FoundationError):
    """Raised when immutable archive checksums, paths, or version locks are violated."""


class ChainAssemblyError(FoundationError):
    """Raised when historical option-chain reconstruction violates safety or data contracts."""
