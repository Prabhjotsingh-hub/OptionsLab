"""Point-in-time volume and OHLC range feature calculators (Float64 bounded kernels)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from ml.features.exceptions import FeatureCalculationError
from ml.features.returns import validate_positive_float64_array

__all__ = [
    "calculate_high_low_relative_range",
    "calculate_relative_atr",
    "calculate_rolling_volume_zscore",
    "calculate_volume_change",
    "calculate_volume_relative_sma",
]


def _validate_nonneg_float64_array(
    values: NDArray[np.float64] | tuple[float, ...] | list[float],
    field_name: str,
    *,
    min_length: int,
) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < min_length:
        raise FeatureCalculationError(
            f"{field_name} must be a 1D array with at least {min_length} entries."
        )
    if not np.all(np.isfinite(arr)):
        raise FeatureCalculationError(f"{field_name} contains NaN or Inf.")
    if np.any(arr < 0.0):
        raise FeatureCalculationError(f"{field_name} cannot contain negative values.")
    return arr


def calculate_volume_change(volumes: NDArray[np.float64]) -> float:
    """Compute causal 1-period volume change V_t / V_{t-1} - 1 (requires V_{t-1} > 0)."""
    clean = _validate_nonneg_float64_array(volumes, "volumes", min_length=2)
    prev = float(clean[-2])
    curr = float(clean[-1])
    if prev <= 0.0:
        raise FeatureCalculationError(
            "Previous period volume is zero; cannot compute relative volume change."
        )
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            res = curr / prev - 1.0
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Volume change computation failed: {exc}") from exc
    if not math.isfinite(res):
        raise FeatureCalculationError("Volume change produced non-finite output.")
    return res


def calculate_volume_relative_sma(volumes: NDArray[np.float64], *, window: int = 20) -> float:
    """Compute V_t / mean(V_{t-window+1..t}) (requires positive mean volume)."""
    if window < 1:
        raise FeatureCalculationError("window must be >= 1.")
    clean = _validate_nonneg_float64_array(volumes, "volumes", min_length=window)
    tail = clean[-window:]
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            mean_v = float(np.mean(tail))
            if mean_v <= 0.0:
                raise FeatureCalculationError("Rolling volume mean is zero; cannot divide.")
            ratio = float(tail[-1] / mean_v)
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Relative volume SMA failed: {exc}") from exc
    if not math.isfinite(ratio):
        raise FeatureCalculationError("Volume relative SMA produced non-finite output.")
    return ratio


def calculate_rolling_volume_zscore(volumes: NDArray[np.float64], *, window: int = 20) -> float:
    """Compute causal rolling z-score (V_t - mean(V)) / std(V, ddof=1) over window."""
    if window < 2:
        raise FeatureCalculationError("Volume z-score requires window >= 2.")
    clean = _validate_nonneg_float64_array(volumes, "volumes", min_length=window)
    tail = clean[-window:]
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            mean_v = float(np.mean(tail))
            diff = tail - mean_v
            var = float(np.dot(diff, diff) / float(window - 1))
            if var <= 0.0:
                return 0.0
            std_v = math.sqrt(var)
            z = float((tail[-1] - mean_v) / std_v)
        except (FloatingPointError, ValueError, OverflowError) as exc:
            raise FeatureCalculationError(f"Rolling volume z-score failed: {exc}") from exc
    if not math.isfinite(z):
        raise FeatureCalculationError("Rolling volume z-score produced non-finite output.")
    return z


def calculate_high_low_relative_range(
    highs: NDArray[np.float64],
    lows: NDArray[np.float64],
    closes: NDArray[np.float64],
) -> float:
    """Compute latest single-bar high-low relative range (H_t - L_t) / P_t."""
    h = validate_positive_float64_array(highs, "highs", min_length=1)
    l_arr = validate_positive_float64_array(lows, "lows", min_length=1)
    c = validate_positive_float64_array(closes, "closes", min_length=1)
    if h.size != l_arr.size or h.size != c.size:
        raise FeatureCalculationError("highs, lows, closes must have identical lengths.")
    if h[-1] < l_arr[-1]:
        raise FeatureCalculationError("Latest bar high < low.")
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            rng = float((h[-1] - l_arr[-1]) / c[-1])
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"High-low range failed: {exc}") from exc
    if not math.isfinite(rng):
        raise FeatureCalculationError("High-low range produced non-finite output.")
    return rng


def calculate_relative_atr(
    highs: NDArray[np.float64],
    lows: NDArray[np.float64],
    closes: NDArray[np.float64],
    *,
    window: int = 14,
) -> float:
    """Compute relative Simple ATR_W / P_t over trailing `window` bars (+1 prior close)."""
    if window < 1:
        raise FeatureCalculationError("ATR window must be >= 1.")
    h = validate_positive_float64_array(highs, "highs", min_length=window + 1)
    l_arr = validate_positive_float64_array(lows, "lows", min_length=window + 1)
    c = validate_positive_float64_array(closes, "closes", min_length=window + 1)
    if h.size != l_arr.size or h.size != c.size:
        raise FeatureCalculationError("highs, lows, closes must have identical lengths.")
    h_tail = h[-window:]
    l_tail = l_arr[-window:]
    prev_c = c[-(window + 1) : -1]
    if np.any(h_tail < l_tail):
        raise FeatureCalculationError("Bar envelope violation: high < low in ATR window.")
    with np.errstate(divide="raise", over="raise", invalid="raise", under="ignore"):
        try:
            hl = h_tail - l_tail
            hc = np.abs(h_tail - prev_c)
            lc = np.abs(l_tail - prev_c)
            tr = np.maximum(hl, np.maximum(hc, lc))
            atr_rel = float(np.mean(tr) / c[-1])
        except FloatingPointError as exc:
            raise FeatureCalculationError(f"Relative ATR computation failed: {exc}") from exc
    if not math.isfinite(atr_rel):
        raise FeatureCalculationError("Relative ATR produced non-finite output.")
    return atr_rel
