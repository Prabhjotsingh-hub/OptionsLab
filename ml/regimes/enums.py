"""Enumerations for OptionsLab Phase 11.3 causal market-regime detection."""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "CanonicalRegimeLabel",
    "CanonicalizationBasis",
    "CovarianceRegularizationMode",
    "HMMInitDistributionMode",
    "InitializationStrategy",
    "PreprocessingMethod",
    "RegimeInferenceStatus",
    "RegimeModelFamily",
    "RegimeSeriesStatus",
    "RegimeTrendDescriptor",
]


class RegimeModelFamily(StrEnum):
    """Supported causal regime detection model paradigms."""

    RULE_HYSTERESIS = "RULE_HYSTERESIS"
    REGULARIZED_GMM = "REGULARIZED_GMM"
    FORWARD_FILTERED_HMM = "FORWARD_FILTERED_HMM"


class CanonicalRegimeLabel(StrEnum):
    """Canonical volatility-ordered market regime descriptors (statistical states)."""

    LOW_VOLATILITY = "LOW_VOLATILITY"
    NORMAL_VOLATILITY = "NORMAL_VOLATILITY"
    ELEVATED_VOLATILITY = "ELEVATED_VOLATILITY"
    HIGH_VOLATILITY_STRESS = "HIGH_VOLATILITY_STRESS"


class RegimeTrendDescriptor(StrEnum):
    """Secondary causal trend descriptor accompanying volatility regimes."""

    UPTREND = "UPTREND"
    RANGE_BOUND = "RANGE_BOUND"
    DOWNTREND = "DOWNTREND"
    UNAVAILABLE = "UNAVAILABLE"


class PreprocessingMethod(StrEnum):
    """Training-partition feature standardization methodology."""

    STANDARD_ZSCORE = "STANDARD_ZSCORE"
    ROBUST_MEDIAN_IQR = "ROBUST_MEDIAN_IQR"


class CovarianceRegularizationMode(StrEnum):
    """Covariance matrix regularization mode for Gaussian regime models."""

    DIAGONAL_SHRINKAGE = "DIAGONAL_SHRINKAGE"
    FULL_RIDGE = "FULL_RIDGE"


class InitializationStrategy(StrEnum):
    """Deterministic mixture/HMM parameter initialization methods."""

    KMEANS_PLUS_PLUS = "KMEANS_PLUS_PLUS"
    VOLATILITY_QUANTILES = "VOLATILITY_QUANTILES"


class HMMInitDistributionMode(StrEnum):
    """Prior distribution strategy at out-of-sample HMM forward filter start."""

    STATIONARY_DISTRIBUTION = "STATIONARY_DISTRIBUTION"
    FITTED_INITIAL_PI = "FITTED_INITIAL_PI"
    UNIFORM = "UNIFORM"


class CanonicalizationBasis(StrEnum):
    """Deterministic criterion for aligning component/state indices across fits."""

    ASCENDING_VOLATILITY_CENTROID = "ASCENDING_VOLATILITY_CENTROID"


class RegimeInferenceStatus(StrEnum):
    """Point-in-time status of an emitted regime inference."""

    VALID = "VALID"
    VALID_BURN_IN = "VALID_BURN_IN"
    ABSTAINED_WARMUP = "ABSTAINED_WARMUP"
    ABSTAINED_MISSING_DATA = "ABSTAINED_MISSING_DATA"
    BLOCKED_CAUSALITY = "BLOCKED_CAUSALITY"
    NUMERICAL_ERROR = "NUMERICAL_ERROR"


class RegimeSeriesStatus(StrEnum):
    """Aggregate status for a regime inference time series."""

    SUCCESS = "SUCCESS"
    PARTIAL_ABSTAINED = "PARTIAL_ABSTAINED"
    FAILED = "FAILED"
