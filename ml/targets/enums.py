"""Enumerations for OptionsLab Phase 11.4 causal forecasting target definitions."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "TargetFamily",
    "TargetObservationStatus",
    "TargetSeriesStatus",
    "TargetUnit",
]


class TargetFamily(StrEnum):
    """Defensible Phase 11.4 historical target families grounded in OHLCV data."""

    FWD_LOG_RETURN = "FWD_LOG_RETURN"
    DIR_UP_DOWN = "DIR_UP_DOWN"
    FWD_REALIZED_VOL = "FWD_REALIZED_VOL"


class TargetUnit(StrEnum):
    """Explicit physical units for supervised ML forecasting targets."""

    LOG_RETURN = "LOG_RETURN"
    BINARY_CLASS = "BINARY_CLASS"
    ANNUALIZED_VOLATILITY = "ANNUALIZED_VOLATILITY"
    ANNUALIZED_VARIANCE = "ANNUALIZED_VARIANCE"
    LOG_VARIANCE = "LOG_VARIANCE"


class TargetObservationStatus(StrEnum):
    """Granular observation-level status for constructed historical targets."""

    VALID = "VALID"
    MISSING_ENDPOINT_BAR = "MISSING_ENDPOINT_BAR"
    MISSING_SESSION = "MISSING_SESSION"
    INVALID_PRICE = "INVALID_PRICE"
    CORPORATE_ACTION_UNVERIFIED = "CORPORATE_ACTION_UNVERIFIED"
    LIFECYCLE_BLOCKED = "LIFECYCLE_BLOCKED"
    LABEL_UNAVAILABLE_AT_CUTOFF = "LABEL_UNAVAILABLE_AT_CUTOFF"


class TargetSeriesStatus(StrEnum):
    """Aggregate status for a constructed target series."""

    SUCCESS = "SUCCESS"
    PARTIAL_ABSTAINED = "PARTIAL_ABSTAINED"
    FAILED = "FAILED"
