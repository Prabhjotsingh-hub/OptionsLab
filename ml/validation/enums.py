"""Enumerations for OptionsLab Phase 11.7 walk-forward ML validation & statistical testing."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "EmpiricalValidationStatus",
    "HACWeightingKernel",
    "LossDifferentialFunction",
    "MLExclusionReason",
    "RobustnessAnalysisCategory",
    "RobustnessDimension",
    "StatisticalTestMethod",
    "ValidationVerdict",
]


class MLExclusionReason(StrEnum):
    """Explicit reason explaining retention or exclusion of each dataset sample."""

    VALID_ELIGIBLE = "VALID_ELIGIBLE"
    NON_VALID_TARGET = "NON_VALID_TARGET"
    MISSING_LABEL_AVAILABILITY = "MISSING_LABEL_AVAILABILITY"
    MISSING_FEATURE = "MISSING_FEATURE"
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    WRONG_MODEL_OR_TARGET_IDENTITY = "WRONG_MODEL_OR_TARGET_IDENTITY"
    HORIZON_MISMATCH = "HORIZON_MISMATCH"
    DUPLICATE_TIMESTAMP_OR_SAMPLE = "DUPLICATE_TIMESTAMP_OR_SAMPLE"
    INVALID_REGIME_ALIGNMENT = "INVALID_REGIME_ALIGNMENT"
    PURGED_OVERLAPPING_INFO = "PURGED_OVERLAPPING_INFO"
    EMBARGOED_POST_EVALUATION = "EMBARGOED_POST_EVALUATION"
    HOLDOUT_QUARANTINED = "HOLDOUT_QUARANTINED"
    INSUFFICIENT_SUBGROUP_SAMPLES = "INSUFFICIENT_SUBGROUP_SAMPLES"
    SINGLE_CLASS_FOLD = "SINGLE_CLASS_FOLD"


class StatisticalTestMethod(StrEnum):
    """Supported statistical comparison and multiple-hypothesis correction methods."""

    DIEBOLD_MARIANO_HAC = "DIEBOLD_MARIANO_HAC"
    BLOCK_BOOTSTRAP_LOSS_DIFF = "BLOCK_BOOTSTRAP_LOSS_DIFF"
    BENJAMINI_HOCHBERG_FDR = "BENJAMINI_HOCHBERG_FDR"
    BENJAMINI_YEKUTIELI_FDR = "BENJAMINI_YEKUTIELI_FDR"


class HACWeightingKernel(StrEnum):
    """Long-run covariance kernel accounting for serial correlation across overlapping horizons."""

    BARTLETT_NEWEY_WEST = "BARTLETT_NEWEY_WEST"


class LossDifferentialFunction(StrEnum):
    """Point-wise scoring rules used in paired Diebold-Mariano loss differentials."""

    SQUARED_ERROR = "SQUARED_ERROR"
    ABSOLUTE_ERROR = "ABSOLUTE_ERROR"
    QLIKE = "QLIKE"
    LOG_LOSS = "LOG_LOSS"
    BRIER_SCORE = "BRIER_SCORE"
    WINKLER_SCORE = "WINKLER_SCORE"


class RobustnessAnalysisCategory(StrEnum):
    """Distinguishes predeclared robustness checks from post-hoc exploratory slices."""

    PREDECLARED = "PREDECLARED"
    EXPLORATORY = "EXPLORATORY"


class RobustnessDimension(StrEnum):
    """Controlled sensitivity axes evaluated without leaking back into model selection."""

    WINDOW_MODE = "WINDOW_MODE"
    TRAINING_WINDOW_LENGTH = "TRAINING_WINDOW_LENGTH"
    RANDOM_SEED = "RANDOM_SEED"
    FEATURE_SUBSET = "FEATURE_SUBSET"
    CALIBRATION_METHOD = "CALIBRATION_METHOD"
    FORECAST_HORIZON = "FORECAST_HORIZON"


class EmpiricalValidationStatus(StrEnum):
    """Explicit epistemic status separating synthetic fixture tests from live NSE proof."""

    SYNTHETIC_FIXTURE_ONLY = "SYNTHETIC_FIXTURE_ONLY"
    EMPIRICAL_VALIDATION_PENDING = "EMPIRICAL_VALIDATION_PENDING"
    HISTORICAL_MARKET_DATA_EVALUATED = "HISTORICAL_MARKET_DATA_EVALUATED"


class ValidationVerdict(StrEnum):
    """Honest overall outcome verdict summarizing benchmark dominance, stability & causality."""

    PASS = "PASS"
    INCONCLUSIVE_INSUFFICIENT_DATA = "INCONCLUSIVE_INSUFFICIENT_DATA"
    FAIL_BENCHMARK_NOT_BEATEN = "FAIL_BENCHMARK_NOT_BEATEN"
    FAIL_INSTABILITY_ACROSS_FOLDS = "FAIL_INSTABILITY_ACROSS_FOLDS"
    FAIL_CALIBRATION_OR_COVERAGE = "FAIL_CALIBRATION_OR_COVERAGE"
    FAIL_LEAKAGE_DETECTED = "FAIL_LEAKAGE_DETECTED"
    SYNTHETIC_FIXTURE_ONLY = "SYNTHETIC_FIXTURE_ONLY"
