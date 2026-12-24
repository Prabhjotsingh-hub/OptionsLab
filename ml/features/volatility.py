"""Point-in-time realized volatility feature calculators (Float64 bounded kernels)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ml.features.exceptions import FeatureCalculationError
from ml.features.returns import calculate_log_returns_array, validate_positive_float64_array

__all__ = [
    "calculate_annualized_realized_volatility",
    "calculate_rolling_log_return_std",
    "calculate_volatility_ratio",
]


def calculate_rolling_log_return_std(prices: NDArray[np.float64], *, window: int) -> float:
    """Compute unannualized sample standard deviation (ddof=1) of trailing `window` log returns."""
    if window < 2:
        raise FeatureCalculationError("Sample std requires window >= 2 returns.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window + 1)
    rets = calculate_log_returns_array(clean[-(window + 1) :])
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            mean_r = float(np.mean(rets))
            diff = rets - mean_r
            var = float(np.dot(diff, diff) / float(window - 1))
            std = math.sqrt(max(var, 0.0))
        except (FloatingPointError, ValueError, OverflowError) as exc:
            raise FeatureCalculationError(f"Rolling std calculation failed: {exc}") from exc
    if not math.isfinite(std):
        raise FeatureCalculationError("Rolling log-return std produced non-finite output.")
    return std


def calculate_annualized_realized_volatility(
    prices: NDArray[np.float64],
    *,
    window: int,
    annualization_factor: float = 252.0,
) -> float:
    """Compute uncentered annualized realized volatility sqrt((A / W) * sum(r_i^2))."""
    if window < 1:
        raise FeatureCalculationError("Realized volatility window must be >= 1.")
    if not isinstance(annualization_factor, (int, float)) or isinstance(annualization_factor, bool):
        raise FeatureCalculationError("annualization_factor must be a positive finite float.")
    ann = float(annualization_factor)
    if not math.isfinite(ann) or ann <= 0.0:
        raise FeatureCalculationError("annualization_factor must be finite and > 0.")

    clean = validate_positive_float64_array(prices, "prices", min_length=window + 1)
    rets = calculate_log_returns_array(clean[-(window + 1) :])
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            rv = float((ann / float(window)) * np.dot(rets, rets))
            vol = math.sqrt(max(rv, 0.0))
        except (FloatingPointError, ValueError, OverflowError) as exc:
            raise FeatureCalculationError(f"Realized volatility computation failed: {exc}") from exc
    if not math.isfinite(vol):
        raise FeatureCalculationError("Annualized realized volatility produced non-finite output.")
    return vol


def calculate_volatility_ratio(
    prices: NDArray[np.float64],
    *,
    fast_window: int = 5,
    slow_window: int = 20,
    annualization_factor: float = 252.0,
) -> float:
    """Compute causal short/long realized volatility ratio fast_vol / slow_vol."""
    if fast_window < 1 or slow_window <= fast_window:
        raise FeatureCalculationError("Require 1 <= fast_window < slow_window.")
    fast_vol = calculate_annualized_realized_volatility(
        prices, window=fast_window, annualization_factor=annualization_factor
    )
    slow_vol = calculate_annualized_realized_volatility(
        prices, window=slow_window, annualization_factor=annualization_factor
    )
    if slow_vol <= 1e-15:
        raise FeatureCalculationError(
            f"Denominator slow_window={slow_window} realized volatility is zero; "
            "cannot compute ratio."
        )
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ratio = fast_vol / slow_vol
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Volatility ratio overflow/underflow: {exc}") from exc
    if not math.isfinite(ratio):
        raise FeatureCalculationError("Volatility ratio produced non-finite output.")
    return ratio
