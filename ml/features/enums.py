"""Enumerations for OptionsLab Phase 11.2 point-in-time historical feature engineering."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "FeatureComputationStatus",
    "FeatureFamily",
    "FeatureObservationStatus",
    "FeatureUnit",
    "MissingDataPolicy",
    "PriceSeriesBasis",
    "VolatilityAnnualizationBasis",
    "WarmupPolicy",
]


class FeatureFamily(StrEnum):
    """Supported Phase 11.2 historical feature families."""

    RETURNS = "RETURNS"
    REALIZED_VOLATILITY = "REALIZED_VOLATILITY"
    MOMENTUM = "MOMENTUM"
    TREND = "TREND"
    VOLUME_AND_RANGE = "VOLUME_AND_RANGE"


class FeatureUnit(StrEnum):
    """Explicit physical/mathematical measurement units for ML features."""

    SIMPLE_RETURN = "SIMPLE_RETURN"
    LOG_RETURN = "LOG_RETURN"
    PERIODIC_VOLATILITY = "PERIODIC_VOLATILITY"
    ANNUALIZED_VOLATILITY = "ANNUALIZED_VOLATILITY"
    VOLATILITY_RATIO = "VOLATILITY_RATIO"
    PRICE_RATIO = "PRICE_RATIO"
    EFFICIENCY_RATIO = "EFFICIENCY_RATIO"
    Z_SCORE = "Z_SCORE"
    VOLUME_CHANGE = "VOLUME_CHANGE"
    VOLUME_RATIO = "VOLUME_RATIO"
    RANGE_RATIO = "RANGE_RATIO"


class MissingDataPolicy(StrEnum):
    """Explicit handling policy for missing sessions or invalid source observations."""

    FAIL_CLOSED = "FAIL_CLOSED"
    ABSTAIN_ON_GAP = "ABSTAIN_ON_GAP"


class WarmupPolicy(StrEnum):
    """Behavior when available causal history is shorter than required feature warmup."""

    STRICT_REQUIRED = "STRICT_REQUIRED"
    ABSTAIN_UNTIL_READY = "ABSTAIN_UNTIL_READY"


class PriceSeriesBasis(StrEnum):
    """Explicit price series convention preventing silent adjusted/unadjusted mixing."""

    UNADJUSTED_CLOSE = "UNADJUSTED_CLOSE"
    ADJUSTED_CLOSE = "ADJUSTED_CLOSE"


class FeatureObservationStatus(StrEnum):
    """Granular observation-level status preventing disguised missing/blocked features."""

    VALID = "VALID"
    WARMUP_INCOMPLETE = "WARMUP_INCOMPLETE"
    MISSING_SESSION = "MISSING_SESSION"
    MISSING_DATA = "MISSING_DATA"
    INVALID_PRICE = "INVALID_PRICE"
    CORPORATE_ACTION_UNVERIFIED = "CORPORATE_ACTION_UNVERIFIED"
    LIFECYCLE_BLOCKED = "LIFECYCLE_BLOCKED"
    NUMERICAL_ERROR = "NUMERICAL_ERROR"


class FeatureComputationStatus(StrEnum):
    """Overall status of a feature pipeline execution."""

    SUCCESS = "SUCCESS"
    PARTIAL_ABSTAINED = "PARTIAL_ABSTAINED"
    FAILED = "FAILED"


class VolatilityAnnualizationBasis(StrEnum):
    """Supported explicit realized volatility annualization conventions."""

    TRADING_DAYS_252 = "TRADING_DAYS_252"
    WEEKLY_52 = "WEEKLY_52"
    MONTHLY_12 = "MONTHLY_12"
    CALENDAR_DAYS_365 = "CALENDAR_DAYS_365"
    CUSTOM = "CUSTOM"
