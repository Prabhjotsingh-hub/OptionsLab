"""Point-in-time trend and trend-strength feature calculators (Float64 bounded kernels)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ml.features.exceptions import FeatureCalculationError
from ml.features.returns import validate_positive_float64_array

__all__ = [
    "calculate_causal_ewma_series",
    "calculate_efficiency_ratio",
    "calculate_ewma_ratio",
    "calculate_sma_ratio",
]


def calculate_sma_ratio(
    prices: NDArray[np.float64],
    *,
    fast_window: int = 10,
    slow_window: int = 20,
) -> float:
    """Compute causal SMA ratio SMA_fast / SMA_slow - 1."""
    if fast_window < 1 or slow_window <= fast_window:
        raise FeatureCalculationError("Require 1 <= fast_window < slow_window.")
    clean = validate_positive_float64_array(prices, "prices", min_length=slow_window)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            sma_fast = float(np.mean(clean[-fast_window:]))
            sma_slow = float(np.mean(clean[-slow_window:]))
            if sma_slow <= 0.0:
                raise FeatureCalculationError("Slow SMA denominator must be > 0.")
            ratio = sma_fast / sma_slow - 1.0
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"SMA ratio calculation failed: {exc}") from exc
    if not math.isfinite(ratio):
        raise FeatureCalculationError("SMA ratio produced non-finite output.")
    return ratio


def calculate_causal_ewma_series(prices: NDArray[np.float64], *, span: int) -> float:
    """Compute final causal EWMA value with alpha=2/(span+1) initialized at prices[0]."""
    if span < 1:
        raise FeatureCalculationError("EWMA span must be >= 1.")
    clean = validate_positive_float64_array(prices, "prices", min_length=span)
    alpha = 2.0 / float(span + 1)
    one_minus_alpha = 1.0 - alpha
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ewma = float(clean[0])
            for price in clean[1:]:
                ewma = alpha * float(price) + one_minus_alpha * ewma
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Causal EWMA calculation failed: {exc}") from exc
    if not math.isfinite(ewma) or ewma <= 0.0:
        raise FeatureCalculationError("Causal EWMA produced non-finite or non-positive value.")
    return ewma


def calculate_ewma_ratio(
    prices: NDArray[np.float64],
    *,
    fast_span: int = 12,
    slow_span: int = 26,
    warmup_window: int = 78,
) -> float:
    """Compute EWMA_fast / EWMA_slow - 1 strictly over trailing fixed `warmup_window`."""
    if fast_span < 1 or slow_span <= fast_span:
        raise FeatureCalculationError("Require 1 <= fast_span < slow_span.")
    if warmup_window < slow_span:
        raise FeatureCalculationError("warmup_window must be >= slow_span.")
    clean = validate_positive_float64_array(prices, "prices", min_length=warmup_window)
    windowed = clean[-warmup_window:]
    fast_val = calculate_causal_ewma_series(windowed, span=fast_span)
    slow_val = calculate_causal_ewma_series(windowed, span=slow_span)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ratio = fast_val / slow_val - 1.0
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"EWMA ratio calculation failed: {exc}") from exc
    if not math.isfinite(ratio):
        raise FeatureCalculationError("EWMA ratio produced non-finite output.")
    return ratio


def calculate_efficiency_ratio(prices: NDArray[np.float64], *, window: int = 20) -> float:
    """Compute Kaufman Efficiency Ratio |P_t - P_{t-W}| / sum |P_i - P_{i-1}| in [0, 1]."""
    if window < 1:
        raise FeatureCalculationError("Efficiency ratio window must be >= 1.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window + 1)
    tail = clean[-(window + 1) :]
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            net_move = abs(float(tail[-1] - tail[0]))
            path_len = float(np.sum(np.abs(np.diff(tail))))
            if path_len == 0.0:
                return 0.0
            ratio = min(max(net_move / path_len, 0.0), 1.0)
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Efficiency ratio calculation failed: {exc}") from exc
    if not math.isfinite(ratio):
        raise FeatureCalculationError("Efficiency ratio produced non-finite output.")
    return ratio
