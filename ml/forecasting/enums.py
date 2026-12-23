"""Enumerations for OptionsLab Phase 11.4 baseline forecasting subsystem."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "ForecastEvaluationStatus",
    "ForecastModelFamily",
    "ForecastSeriesStatus",
    "ForecastStatus",
    "RegimeConditioningMode",
]


class ForecastModelFamily(StrEnum):
    """Supported deterministic Phase 11.4 baseline and linear forecasting models."""

    NAIVE_ZERO = "NAIVE_ZERO"
    NAIVE_PERSISTENCE = "NAIVE_PERSISTENCE"
    NAIVE_HISTORICAL_MEAN = "NAIVE_HISTORICAL_MEAN"
    NAIVE_HISTORICAL_MEDIAN = "NAIVE_HISTORICAL_MEDIAN"
    CLASSIFICATION_BASE_RATE = "CLASSIFICATION_BASE_RATE"
    HISTORICAL_VOL_PERSISTENCE = "HISTORICAL_VOL_PERSISTENCE"
    EWMA_VOLATILITY = "EWMA_VOLATILITY"
    AR1_VOLATILITY = "AR1_VOLATILITY"
    RIDGE_REGRESSION = "RIDGE_REGRESSION"
    LOGISTIC_REGRESSION = "LOGISTIC_REGRESSION"
    REGIME_CONDITIONED_RIDGE = "REGIME_CONDITIONED_RIDGE"


class ForecastStatus(StrEnum):
    """Point-in-time status for a single emitted forecast output."""

    VALID = "VALID"
    ABSTAINED_MISSING_FEATURE = "ABSTAINED_MISSING_FEATURE"
    ABSTAINED_REGIME_UNAVAILABLE = "ABSTAINED_REGIME_UNAVAILABLE"
    BLOCKED_CAUSALITY = "BLOCKED_CAUSALITY"
    NUMERICAL_ERROR = "NUMERICAL_ERROR"


class ForecastSeriesStatus(StrEnum):
    """Aggregate status for a sequential forecast output series."""

    SUCCESS = "SUCCESS"
    PARTIAL_ABSTAINED = "PARTIAL_ABSTAINED"
    FAILED = "FAILED"


class RegimeConditioningMode(StrEnum):
    """Explicit handling of causal Phase 11.3 regimes inside conditioned baselines."""

    NONE = "NONE"
    PROBABILISTIC_MIXTURES = "PROBABILISTIC_MIXTURES"
    HARD_GROUPED = "HARD_GROUPED"


class ForecastEvaluationStatus(StrEnum):
    """Outcome summary status for walk-forward benchmark evaluation."""

    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
