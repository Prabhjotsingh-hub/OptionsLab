"""Enumerations for OptionsLab Phase 11.8 offline deterministic ML model monitoring."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "DriftBinningMethod",
    "MonitoringAlertSeverity",
    "MonitoringCategory",
    "MonitoringDataQualityIssue",
    "MonitoringRecommendation",
]


class MonitoringAlertSeverity(StrEnum):
    """Explicit alert & monitoring state governance levels."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    UNAVAILABLE = "UNAVAILABLE"


class MonitoringCategory(StrEnum):
    """Strict separation between data quality, drift, performance, calibration & ops."""

    DATA_QUALITY = "DATA_QUALITY"
    FEATURE_DRIFT = "FEATURE_DRIFT"
    PREDICTION_DRIFT = "PREDICTION_DRIFT"
    PERFORMANCE_DEGRADATION = "PERFORMANCE_DEGRADATION"
    CALIBRATION_DEGRADATION = "CALIBRATION_DEGRADATION"
    UNCERTAINTY_DEGRADATION = "UNCERTAINTY_DEGRADATION"
    OPERATIONAL = "OPERATIONAL"


class MonitoringDataQualityIssue(StrEnum):
    """Granular audit categories for rejected or degraded monitoring observations."""

    MISSING_FEATURE = "MISSING_FEATURE"
    INVALID_FEATURE = "INVALID_FEATURE"
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    MISSING_TIMESTAMP = "MISSING_TIMESTAMP"
    DUPLICATE_OBSERVATION = "DUPLICATE_OBSERVATION"
    UNEXPECTED_FEATURE_AVAILABILITY = "UNEXPECTED_FEATURE_AVAILABILITY"
    TARGET_AVAILABILITY_DELAY = "TARGET_AVAILABILITY_DELAY"
    PREMATURE_LABEL_EVALUATION = "PREMATURE_LABEL_EVALUATION"
    INVALID_PREDICTION_RECORD = "INVALID_PREDICTION_RECORD"
    INVALID_MODEL_VERSION = "INVALID_MODEL_VERSION"


class DriftBinningMethod(StrEnum):
    """Binning strategies for reference-anchored Population Stability Index (PSI)."""

    QUANTILE_REFERENCE = "QUANTILE_REFERENCE"
    UNIFORM_WIDTH = "UNIFORM_WIDTH"


class MonitoringRecommendation(StrEnum):
    """Informational investigation categories (alerts NEVER trigger automated lifecycle actions)."""

    NO_ACTION_REQUIRED = "NO_ACTION_REQUIRED"
    COLLECT_MORE_OBSERVATIONS = "COLLECT_MORE_OBSERVATIONS"
    INVESTIGATE_DATA_PIPELINE = "INVESTIGATE_DATA_PIPELINE"
    INVESTIGATE_COVARIATE_SHIFT = "INVESTIGATE_COVARIATE_SHIFT"
    INVESTIGATE_PERFORMANCE_DECAY = "INVESTIGATE_PERFORMANCE_DECAY"
    INVESTIGATE_CALIBRATION_DECAY = "INVESTIGATE_CALIBRATION_DECAY"
    INVESTIGATE_INTERVAL_COVERAGE = "INVESTIGATE_INTERVAL_COVERAGE"
