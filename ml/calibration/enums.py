"""Enumerations for OptionsLab Phase 11.6 probability calibration & predictive uncertainty."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "BinningStrategy",
    "CalibrationAvailabilityStatus",
    "CalibrationPartitionRole",
    "CalibrationSelectionCriterion",
    "ClassificationCalibrationMethod",
    "DisagreementMetricType",
    "RegressionUncertaintyMethod",
]


class ClassificationCalibrationMethod(StrEnum):
    """Supported binary probability calibration mappings."""

    IDENTITY = "IDENTITY"
    SIGMOID_PLATT = "SIGMOID_PLATT"
    ISOTONIC_PAV = "ISOTONIC_PAV"


class RegressionUncertaintyMethod(StrEnum):
    """Supported regression prediction interval estimation methodologies."""

    CHRONOLOGICAL_RESIDUAL_SYMMETRIC = "CHRONOLOGICAL_RESIDUAL_SYMMETRIC"
    CHRONOLOGICAL_RESIDUAL_QUANTILE = "CHRONOLOGICAL_RESIDUAL_QUANTILE"
    SPLIT_CONFORMAL_SYMMETRIC = "SPLIT_CONFORMAL_SYMMETRIC"
    SPLIT_CONFORMAL_LOCALLY_WEIGHTED = "SPLIT_CONFORMAL_LOCALLY_WEIGHTED"


class CalibrationAvailabilityStatus(StrEnum):
    """Explicit operational status for fitted calibrators and emitted uncertainty outputs."""

    AVAILABLE = "AVAILABLE"
    IDENTITY_FALLBACK = "IDENTITY_FALLBACK"
    UNAVAILABLE_INSUFFICIENT_DATA = "UNAVAILABLE_INSUFFICIENT_DATA"
    UNAVAILABLE_SINGLE_CLASS = "UNAVAILABLE_SINGLE_CLASS"
    UNAVAILABLE_DEGENERATE_SCORES = "UNAVAILABLE_DEGENERATE_SCORES"
    UNAVAILABLE_UNSUPPORTED_TASK = "UNAVAILABLE_UNSUPPORTED_TASK"
    ABSTAINED_RAW_FORECAST = "ABSTAINED_RAW_FORECAST"
    BLOCKED_CAUSALITY = "BLOCKED_CAUSALITY"


class CalibrationPartitionRole(StrEnum):
    """Non-overlapping chronological roles separating training, selection, calibration & eval."""

    TRAIN = "TRAIN"
    VALIDATION_SELECTION = "VALIDATION_SELECTION"
    CALIBRATION_FIT = "CALIBRATION_FIT"
    CALIBRATION_SELECT = "CALIBRATION_SELECT"
    FINAL_EVALUATION = "FINAL_EVALUATION"
    LOCKED_HOLDOUT = "LOCKED_HOLDOUT"


class CalibrationSelectionCriterion(StrEnum):
    """Out-of-sample proper scoring criteria for chronological calibrator selection."""

    LOG_LOSS = "LOG_LOSS"
    BRIER_SCORE = "BRIER_SCORE"


class BinningStrategy(StrEnum):
    """Reliability diagram binning strategy for ECE, MCE, and Murphy decomposition."""

    UNIFORM_WIDTH = "UNIFORM_WIDTH"
    QUANTILE_MASS = "QUANTILE_MASS"


class DisagreementMetricType(StrEnum):
    """Summary dispersion measure computed across ensemble member forecasts."""

    SAMPLE_STD = "SAMPLE_STD"
    IQR_SPREAD = "IQR_SPREAD"
