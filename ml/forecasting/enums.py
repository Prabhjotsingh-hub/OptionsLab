"""Enumerations for OptionsLab Phase 11.4-11.5 forecasting subsystem."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "FeatureImportanceMethod",
    "ForecastEvaluationStatus",
    "ForecastModelFamily",
    "ForecastSeriesStatus",
    "ForecastStatus",
    "HyperparameterMetric",
    "RegimeConditioningMode",
]


class ForecastModelFamily(StrEnum):
    """Supported deterministic Phase 11.4-11.5 baseline and advanced forecasting models."""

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
    # Phase 11.5 advanced nonlinear & tree ensemble families
    RANDOM_FOREST_REGRESSOR = "RANDOM_FOREST_REGRESSOR"
    RANDOM_FOREST_CLASSIFIER = "RANDOM_FOREST_CLASSIFIER"
    EXTRA_TREES_REGRESSOR = "EXTRA_TREES_REGRESSOR"
    EXTRA_TREES_CLASSIFIER = "EXTRA_TREES_CLASSIFIER"
    GRADIENT_BOOSTED_REGRESSOR = "GRADIENT_BOOSTED_REGRESSOR"
    GRADIENT_BOOSTED_CLASSIFIER = "GRADIENT_BOOSTED_CLASSIFIER"
    KERNEL_RIDGE_REGRESSION = "KERNEL_RIDGE_REGRESSION"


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
    """Explicit handling of causal Phase 11.3 regimes inside conditioned models."""

    NONE = "NONE"
    PROBABILISTIC_MIXTURES = "PROBABILISTIC_MIXTURES"
    HARD_GROUPED = "HARD_GROUPED"


class ForecastEvaluationStatus(StrEnum):
    """Outcome summary status for walk-forward benchmark evaluation."""

    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class HyperparameterMetric(StrEnum):
    """Optimization objective directions supported by inner walk-forward selection."""

    MAE = "MAE"
    RMSE = "RMSE"
    QLIKE = "QLIKE"
    LOG_LOSS = "LOG_LOSS"
    BRIER_SCORE = "BRIER_SCORE"
    OOS_R2_VS_ZERO = "OOS_R2_VS_ZERO"


class FeatureImportanceMethod(StrEnum):
    """Methodology distinguishing fold-local permutation vs training split impurity."""

    PERMUTATION_VALIDATION = "PERMUTATION_VALIDATION"
    TRAINING_IMPURITY = "TRAINING_IMPURITY"
