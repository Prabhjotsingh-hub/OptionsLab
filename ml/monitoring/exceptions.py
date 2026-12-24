"""Exception hierarchy for OptionsLab Phase 11.8 offline model monitoring."""

from __future__ import annotations

__all__ = [
    "MLMonitoringCausalityError",
    "MLMonitoringCompatibilityError",
    "MLMonitoringConfigError",
    "MLMonitoringDataError",
    "MLMonitoringError",
    "MLMonitoringPersistenceError",
]


class MLMonitoringError(Exception):
    """Base exception for Phase 11.8 offline ML model monitoring."""


class MLMonitoringConfigError(MLMonitoringError, ValueError):
    """Raised on invalid threshold, binning, or sample configuration."""


class MLMonitoringCompatibilityError(MLMonitoringError):
    """Raised when monitoring inputs mismatch baseline model/feature versions or horizon."""


class MLMonitoringCausalityError(MLMonitoringError):
    """Raised on feature lookahead or premature evaluation of unreleased target labels."""


class MLMonitoringDataError(MLMonitoringError):
    """Raised on empty reference windows or invalid non-finite monitoring batches."""


class MLMonitoringPersistenceError(MLMonitoringError):
    """Raised on corrupt JSON or SHA-256 mismatch when loading monitoring baselines or reports."""
