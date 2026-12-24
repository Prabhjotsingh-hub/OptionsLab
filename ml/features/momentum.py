"""Point-in-time momentum feature calculators (Float64 bounded kernels)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ml.features.exceptions import FeatureCalculationError
from ml.features.returns import validate_positive_float64_array

__all__ = [
    "calculate_lagged_cumulative_return",
    "calculate_price_to_sma_ratio",
    "calculate_rate_of_change",
]


def calculate_rate_of_change(prices: NDArray[np.float64], *, window: int) -> float:
    """Compute causal Rate-of-Change P_t / P_{t-window} - 1."""
    if window < 1:
        raise FeatureCalculationError("Rate-of-change window must be >= 1.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window + 1)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            roc = float(clean[-1] / clean[-1 - window] - 1.0)
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Rate-of-change computation failed: {exc}") from exc
    if not math.isfinite(roc):
        raise FeatureCalculationError("Rate-of-change produced non-finite output.")
    return roc


def calculate_price_to_sma_ratio(prices: NDArray[np.float64], *, window: int) -> float:
    """Compute price relative to trailing causal Simple Moving Average: P_t / SMA_W - 1."""
    if window < 1:
        raise FeatureCalculationError("SMA window must be >= 1.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window)
    tail = clean[-window:]
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            sma = float(np.mean(tail))
            if sma <= 0.0:
                raise FeatureCalculationError("SMA denominator must be > 0.")
            rel = float(tail[-1] / sma - 1.0)
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Price-to-SMA calculation failed: {exc}") from exc
    if not math.isfinite(rel):
        raise FeatureCalculationError("Price-to-SMA produced non-finite output.")
    return rel


def calculate_lagged_cumulative_return(
    prices: NDArray[np.float64], *, window: int = 5, lag: int = 1
) -> float:
    """Compute trailing lagged cumulative return P_{t-lag} / P_{t-lag-window} - 1."""
    if window < 1 or lag < 0:
        raise FeatureCalculationError("Require window >= 1 and lag >= 0.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window + lag + 1)
    idx_end = clean.size - 1 - lag
    idx_start = idx_end - window
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ret = float(clean[idx_end] / clean[idx_start] - 1.0)
        except FloatingPointError as exc:
            raise FeatureCalculationError(
                f"Lagged cumulative return computation failed: {exc}"
            ) from exc
    if not math.isfinite(ret):
        raise FeatureCalculationError("Lagged cumulative return produced non-finite output.")
    return ret
