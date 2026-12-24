"""Point-in-time historical return feature calculators (Float64 bounded kernels)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ml.features.exceptions import FeatureCalculationError

__all__ = [
    "calculate_cumulative_log_return",
    "calculate_cumulative_simple_return",
    "calculate_lagged_log_return",
    "calculate_log_returns_array",
    "calculate_one_period_log_return",
    "calculate_one_period_simple_return",
    "validate_positive_float64_array",
]


def validate_positive_float64_array(
    values: NDArray[np.float64] | tuple[float, ...] | list[float],
    field_name: str = "prices",
    *,
    min_length: int = 1,
) -> NDArray[np.float64]:
    """Validate 1D array of strictly positive finite IEEE-754 float64 values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise FeatureCalculationError(f"{field_name} must be a 1D sequence.")
    if arr.size < min_length:
        raise FeatureCalculationError(
            f"{field_name} requires at least {min_length} observations; got {arr.size}."
        )
    if not np.all(np.isfinite(arr)):
        raise FeatureCalculationError(f"{field_name} contains NaN or Inf values.")
    if np.any(arr <= 0.0):
        raise FeatureCalculationError(f"{field_name} must contain strictly positive values.")
    return arr


def _validate_finite_scalar(value: float, feature_name: str) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise FeatureCalculationError(
            f"Feature '{feature_name}' produced non-finite output {out!r}."
        )
    return out


def calculate_log_returns_array(prices: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute exact 1-period causal log returns ln(P_t / P_{t-1}) with overflow checks."""
    clean = validate_positive_float64_array(prices, "prices", min_length=2)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            log_p = np.log(clean)
            out = log_p[1:] - log_p[:-1]
        except FloatingPointError as exc:
            raise FeatureCalculationError(
                f"Log-return computation overflow/underflow: {exc}"
            ) from exc
    if not np.all(np.isfinite(out)):
        raise FeatureCalculationError("Log-return array contains non-finite values.")
    return out


def calculate_one_period_simple_return(prices: NDArray[np.float64]) -> float:
    """Compute causal 1-period simple return P_t / P_{t-1} - 1."""
    clean = validate_positive_float64_array(prices, "prices", min_length=2)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ret = float(clean[-1] / clean[-2] - 1.0)
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Simple return overflow/underflow: {exc}") from exc
    return _validate_finite_scalar(ret, "ret_simple_1p")


def calculate_one_period_log_return(prices: NDArray[np.float64]) -> float:
    """Compute causal 1-period log return ln(P_t / P_{t-1})."""
    clean = validate_positive_float64_array(prices, "prices", min_length=2)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ret = float(math.log(float(clean[-1])) - math.log(float(clean[-2])))
        except (FloatingPointError, ValueError, OverflowError) as exc:
            raise FeatureCalculationError(f"Log return computation failed: {exc}") from exc
    return _validate_finite_scalar(ret, "ret_log_1p")


def calculate_lagged_log_return(prices: NDArray[np.float64], *, lag: int = 1) -> float:
    """Compute trailing lagged 1-period log return ln(P_{t-lag} / P_{t-lag-1})."""
    if lag < 0:
        raise FeatureCalculationError("lag must be >= 0.")
    clean = validate_positive_float64_array(prices, "prices", min_length=lag + 2)
    idx_curr = clean.size - 1 - lag
    idx_prev = idx_curr - 1
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ret = float(math.log(float(clean[idx_curr])) - math.log(float(clean[idx_prev])))
        except (FloatingPointError, ValueError, OverflowError) as exc:
            raise FeatureCalculationError(f"Lagged log return failed: {exc}") from exc
    return _validate_finite_scalar(ret, f"ret_log_lag{lag}p")


def calculate_cumulative_simple_return(prices: NDArray[np.float64], *, window: int) -> float:
    """Compute trailing cumulative simple return P_t / P_{t-window} - 1."""
    if window < 1:
        raise FeatureCalculationError("window must be >= 1.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window + 1)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ret = float(clean[-1] / clean[-1 - window] - 1.0)
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Cumulative simple return failed: {exc}") from exc
    return _validate_finite_scalar(ret, f"ret_cum_simple_{window}p")


def calculate_cumulative_log_return(prices: NDArray[np.float64], *, window: int) -> float:
    """Compute trailing cumulative log return ln(P_t / P_{t-window})."""
    if window < 1:
        raise FeatureCalculationError("window must be >= 1.")
    clean = validate_positive_float64_array(prices, "prices", min_length=window + 1)
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            ret = float(math.log(float(clean[-1])) - math.log(float(clean[-1 - window])))
        except (FloatingPointError, ValueError, OverflowError) as exc:
            raise FeatureCalculationError(f"Cumulative log return failed: {exc}") from exc
    return _validate_finite_scalar(ret, f"ret_cum_log_{window}p")
