"""Enumerations for Phase 10.9 empirical VaR & Expected Shortfall backtesting."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "BaselTrafficLightZone",
    "CalibrationVerdict",
    "OverlappingHorizonPolicy",
    "RealizedLossBasis",
    "RiskAlignmentFailurePolicy",
    "RiskBacktestWarningCode",
    "RiskExclusionReason",
]


class RealizedLossBasis(StrEnum):
    """Explicit realization convention ensuring apples-to-apples forecast/outcome comparison."""

    HYPOTHETICAL_CLEAN = "HYPOTHETICAL_CLEAN"
    ACTUAL_DIRTY = "ACTUAL_DIRTY"


class BaselTrafficLightZone(StrEnum):
    """Basel market-risk backtesting exception zone classification."""

    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


class CalibrationVerdict(StrEnum):
    """Overall statistical calibration judgment for a risk model evaluation."""

    CALIBRATED = "CALIBRATED"
    MARGINAL_WARNING = "MARGINAL_WARNING"
    MISCALIBRATED_UNDERESTIMATED = "MISCALIBRATED_UNDERESTIMATED"
    MISCALIBRATED_OVERCONSERVATIVE = "MISCALIBRATED_OVERCONSERVATIVE"
    CLUSTERED_EXCEPTIONS = "CLUSTERED_EXCEPTIONS"
    INCONCLUSIVE = "INCONCLUSIVE"


class OverlappingHorizonPolicy(StrEnum):
    """Handling policy when consecutive forecast evaluation windows overlap in time."""

    REJECT_OVERLAPPING = "REJECT_OVERLAPPING"
    DEDUPLICATE_NON_OVERLAPPING = "DEDUPLICATE_NON_OVERLAPPING"
    ALLOW_WITH_DEPENDENCE_WARNING = "ALLOW_WITH_DEPENDENCE_WARNING"


class RiskAlignmentFailurePolicy(StrEnum):
    """Behavior when a forecast/outcome record fails causal or domain alignment checks."""

    FAIL_STRICT = "FAIL_STRICT"
    QUARANTINE_WITH_AUDIT = "QUARANTINE_WITH_AUDIT"


class RiskExclusionReason(StrEnum):
    """Machine-readable audit code explaining why an observation was excluded during alignment."""

    MISSING_MATCHING_OUTCOME = "MISSING_MATCHING_OUTCOME"
    CAUSAL_LEAKAGE_VIOLATION = "CAUSAL_LEAKAGE_VIOLATION"
    STALE_OR_CORRUPT_FORECAST = "STALE_OR_CORRUPT_FORECAST"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    LOSS_BASIS_MISMATCH = "LOSS_BASIS_MISMATCH"
    OVERLAPPING_HORIZON_THINNED = "OVERLAPPING_HORIZON_THINNED"
    BOUND_OUTSIDE_EVAL_WINDOW = "BOUND_OUTSIDE_EVAL_WINDOW"


class RiskBacktestWarningCode(StrEnum):
    """Diagnostic warning codes surfaced on Phase 10.9 risk backtesting reports."""

    OVERLAPPING_HORIZON_DEPENDENCE = "OVERLAPPING_HORIZON_DEPENDENCE"
    LOW_STATISTICAL_POWER = "LOW_STATISTICAL_POWER"
    INSUFFICIENT_TAIL_EXCEEDANCES = "INSUFFICIENT_TAIL_EXCEEDANCES"
    NON_POSITIVE_ES_RESIDUAL_FALLBACK = "NON_POSITIVE_ES_RESIDUAL_FALLBACK"
    UNDEFINED_TRANSITION_CELLS = "UNDEFINED_TRANSITION_CELLS"
    ALL_ZERO_BREACHES = "ALL_ZERO_BREACHES"
    ALL_BREACHES_SATURATED = "ALL_BREACHES_SATURATED"
    OVERCONSERVATIVE_ZERO_BREACH_RISK = "OVERCONSERVATIVE_ZERO_BREACH_RISK"
    EXCLUDED_OBSERVATIONS_PRESENT = "EXCLUDED_OBSERVATIONS_PRESENT"
    STALE_OR_INDICATIVE_FORECASTS_PRESENT = "STALE_OR_INDICATIVE_FORECASTS_PRESENT"
    MULTIPLE_TESTING_PENALTY_APPLIED = "MULTIPLE_TESTING_PENALTY_APPLIED"
