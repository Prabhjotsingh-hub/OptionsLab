"""Feature distribution drift (PSI, quantiles, z-shift) & prediction drift statistics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ml.features.enums import FeatureObservationStatus
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.enums import DriftBinningMethod, MonitoringAlertSeverity
from ml.monitoring.exceptions import (
    MLMonitoringCausalityError,
    MLMonitoringConfigError,
    MLMonitoringDataError,
)
from ml.monitoring.models import (
    FeatureBaselineStats,
    FeatureDriftMetric,
    FeatureDriftReport,
    MonitoringObservationInput,
    MonitoringThresholdConfig,
    PredictionBaselineStats,
    PredictionDriftReport,
)
from ml.targets.enums import TargetUnit

__all__ = [
    "build_feature_baseline_stats",
    "build_prediction_baseline_stats",
    "compute_psi_from_edges",
    "evaluate_feature_drift",
    "evaluate_prediction_drift",
]


def _deduplicate_observations(
    observations: Sequence[MonitoringObservationInput],
) -> list[MonitoringObservationInput]:
    seen: set[str] = set()
    unique: list[MonitoringObservationInput] = []
    for obs in observations:
        if obs.observation_id not in seen:
            seen.add(obs.observation_id)
            unique.append(obs)
    return unique


def _extract_finite_feature_arrays(
    observations: Sequence[MonitoringObservationInput],
    feature_id: str,
) -> tuple[np.ndarray, int, int]:
    """Return finite values array, valid count, and total count without dropping outliers."""
    deduped = _deduplicate_observations(observations)
    vals: list[float] = []
    tot = len(deduped)
    for obs in deduped:
        fv = obs.feature_vector
        if fv is None:
            continue
        try:
            fobs = fv.get(feature_id)
        except Exception:
            continue
        if (
            fobs.available_at_utc is not None
            and fobs.available_at_utc > fv.prediction_timestamp_utc
        ):
            raise MLMonitoringCausalityError(
                f"Observation '{obs.observation_id}' feature '{feature_id}' "
                "available_at_utc exceeds prediction_timestamp_utc."
            )
        if (
            fobs.status == FeatureObservationStatus.VALID
            and fobs.value is not None
            and math.isfinite(float(fobs.value))
        ):
            vals.append(float(fobs.value))
    return np.asarray(vals, dtype=np.float64), len(vals), tot


def _build_bin_edges(
    values: np.ndarray,
    *,
    method: DriftBinningMethod,
    n_bins: int,
) -> tuple[float, ...]:
    if values.size == 0:
        raise MLMonitoringDataError(
            "Cannot construct drift bin edges from zero valid observations."
        )
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    if abs(v_max - v_min) <= 1e-12:
        # Constant reference feature: single threshold split detects any departure
        return (v_min,)

    if method == DriftBinningMethod.QUANTILE_REFERENCE:
        qs = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
        raw_edges = [float(np.percentile(values, q)) for q in qs]
    else:
        raw_edges = np.linspace(v_min, v_max, n_bins + 1)[1:-1].tolist()

    # Keep strictly increasing interior boundaries cleanly
    unique_edges: list[float] = []
    for e in raw_edges:
        if not unique_edges or e > unique_edges[-1] + 1e-12:
            unique_edges.append(float(e))
    if not unique_edges:
        unique_edges = [0.5 * (v_min + v_max)]
    return tuple(unique_edges)


def _bin_counts(values: np.ndarray, interior_edges: tuple[float, ...]) -> np.ndarray:
    n_bins = len(interior_edges) + 1
    if values.size == 0:
        return np.zeros(n_bins, dtype=np.int64)
    edges_arr = np.asarray(interior_edges, dtype=np.float64)
    idx = np.searchsorted(edges_arr, values, side="right")
    counts = np.bincount(idx, minlength=n_bins)
    return counts[:n_bins]


def compute_psi_from_edges(
    *,
    reference_proportions: Sequence[float],
    current_values: Sequence[float],
    interior_edges: tuple[float, ...],
    eps: float = 1e-4,
) -> tuple[float, int]:
    """Compute finite Population Stability Index with explicit zero-count smoothing."""
    if not current_values:
        raise MLMonitoringDataError("Cannot compute PSI from empty current values.")
    if eps <= 0.0:
        raise MLMonitoringConfigError("psi_smoothing_eps must be positive.")

    cur_arr = np.asarray(current_values, dtype=np.float64)
    cur_counts = _bin_counts(cur_arr, interior_edges)
    zero_smoothed = int(np.sum(cur_counts == 0))
    n_cur = float(cur_arr.size)

    p = np.asarray(reference_proportions, dtype=np.float64)
    q = cur_counts.astype(np.float64) / n_cur
    if p.size != q.size:
        raise MLMonitoringConfigError("PSI reference bin length mismatches current bin edges.")

    p_s = p + eps
    q_s = q + eps
    p_s = p_s / float(np.sum(p_s))
    q_s = q_s / float(np.sum(q_s))

    psi = float(np.sum((q_s - p_s) * np.log(q_s / p_s)))
    return max(0.0, psi), zero_smoothed


def build_feature_baseline_stats(
    observations: Sequence[MonitoringObservationInput],
    *,
    feature_id: str,
    feature_version: str,
    binning_method: DriftBinningMethod,
    thresholds: MonitoringThresholdConfig,
) -> FeatureBaselineStats:
    """Compute fixed reference distribution statistics & bin edges for one feature."""
    arr, valid_cnt, tot_cnt = _extract_finite_feature_arrays(observations, feature_id)
    if valid_cnt < 5:
        raise MLMonitoringDataError(
            f"Feature '{feature_id}' has insufficient valid reference rows ({valid_cnt} < 5)."
        )
    edges = _build_bin_edges(arr, method=binning_method, n_bins=thresholds.n_bins)
    counts = _bin_counts(arr, edges)
    props = (counts.astype(np.float64) / float(valid_cnt)).tolist()
    return FeatureBaselineStats(
        feature_id=feature_id,
        feature_version=feature_version,
        sample_count=tot_cnt,
        valid_count=valid_cnt,
        missing_rate=float(tot_cnt - valid_cnt) / float(tot_cnt),
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if valid_cnt >= 2 else 0.0,
        q10=float(np.percentile(arr, 10.0)),
        q50=float(np.percentile(arr, 50.0)),
        q90=float(np.percentile(arr, 90.0)),
        bin_edges=edges,
        reference_bin_proportions=tuple(float(x) for x in props),
    )


def build_prediction_baseline_stats(
    observations: Sequence[MonitoringObservationInput],
) -> PredictionBaselineStats:
    """Compute fixed reference distribution summary for unlabeled predictions & intervals."""
    if not observations:
        raise MLMonitoringDataError("Prediction baseline requires non-empty observations.")
    preds: list[float] = []
    widths: list[float] = []
    disagrees: list[float] = []
    for obs in observations:
        out = obs.forecast_output
        if (
            out is not None
            and out.status == ForecastStatus.VALID
            and out.point_prediction is not None
            and math.isfinite(float(out.point_prediction))
        ):
            preds.append(float(out.point_prediction))
        if obs.prediction_interval is not None and math.isfinite(
            obs.prediction_interval.interval_width
        ):
            widths.append(float(obs.prediction_interval.interval_width))
        if obs.ensemble_disagreement is not None and math.isfinite(obs.ensemble_disagreement):
            disagrees.append(float(obs.ensemble_disagreement))

    if len(preds) < 5:
        raise MLMonitoringDataError(
            f"Prediction baseline requires >= 5 valid forecasts; got {len(preds)}."
        )
    arr = np.asarray(preds, dtype=np.float64)
    tot = len(observations)
    return PredictionBaselineStats(
        sample_count=tot,
        valid_count=len(preds),
        abstention_rate=float(tot - len(preds)) / float(tot),
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if len(preds) >= 2 else 0.0,
        q10=float(np.percentile(arr, 10.0)),
        q50=float(np.percentile(arr, 50.0)),
        q90=float(np.percentile(arr, 90.0)),
        mean_interval_width=(float(np.mean(widths)) if widths else None),
        mean_disagreement=(float(np.mean(disagrees)) if disagrees else None),
    )


def evaluate_feature_drift(
    *,
    feature_stats: dict[str, FeatureBaselineStats],
    observations: Sequence[MonitoringObservationInput],
    thresholds: MonitoringThresholdConfig,
) -> FeatureDriftReport:
    """Evaluate PSI, quantile shifts, standardized mean shifts & missingness changes."""
    metrics: list[FeatureDriftMetric] = []
    severities: list[MonitoringAlertSeverity] = []

    for fid in sorted(feature_stats.keys()):
        ref = feature_stats[fid]
        arr, valid_cnt, tot_cnt = _extract_finite_feature_arrays(observations, fid)
        miss_cur = (float(tot_cnt - valid_cnt) / float(tot_cnt)) if tot_cnt > 0 else 0.0
        miss_delta = miss_cur - ref.missing_rate

        if valid_cnt < thresholds.min_drift_samples:
            metrics.append(
                FeatureDriftMetric(
                    feature_id=fid,
                    feature_version=ref.feature_version,
                    reference_count=ref.valid_count,
                    current_count=valid_cnt,
                    missingness_delta=miss_delta,
                    status=MonitoringAlertSeverity.INSUFFICIENT_DATA,
                )
            )
            severities.append(MonitoringAlertSeverity.INSUFFICIENT_DATA)
            continue

        psi, z_bins = compute_psi_from_edges(
            reference_proportions=ref.reference_bin_proportions,
            current_values=arr.tolist(),
            interior_edges=ref.bin_edges,
            eps=thresholds.psi_smoothing_eps,
        )
        cur_mean = float(np.mean(arr))
        cur_std = float(np.std(arr, ddof=1)) if valid_cnt >= 2 else 0.0
        z_shift = (
            abs(cur_mean - ref.mean) / ref.std
            if ref.std > 1e-12
            else (0.0 if abs(cur_mean - ref.mean) <= 1e-12 else 999.0)
        )
        var_ratio = (cur_std**2) / (ref.std**2) if ref.std > 1e-12 else None
        q10_d = float(np.percentile(arr, 10.0)) - ref.q10
        q50_d = float(np.percentile(arr, 50.0)) - ref.q50
        q90_d = float(np.percentile(arr, 90.0)) - ref.q90

        sev = MonitoringAlertSeverity.NORMAL
        if (
            psi >= thresholds.psi_critical
            or z_shift >= thresholds.mean_shift_z_critical
            or miss_delta >= thresholds.missingness_increase_critical
        ):
            sev = MonitoringAlertSeverity.CRITICAL
        elif (
            psi >= thresholds.psi_warning
            or z_shift >= thresholds.mean_shift_z_warning
            or miss_delta >= thresholds.missingness_increase_warning
        ):
            sev = MonitoringAlertSeverity.WARNING

        metrics.append(
            FeatureDriftMetric(
                feature_id=fid,
                feature_version=ref.feature_version,
                reference_count=ref.valid_count,
                current_count=valid_cnt,
                psi=psi,
                zero_count_bins_smoothed=z_bins,
                standardized_mean_shift=z_shift,
                variance_ratio=var_ratio,
                q10_delta=q10_d,
                q50_delta=q50_d,
                q90_delta=q90_d,
                missingness_delta=miss_delta,
                status=sev,
            )
        )
        severities.append(sev)

    overall = MonitoringAlertSeverity.NORMAL
    if MonitoringAlertSeverity.CRITICAL in severities:
        overall = MonitoringAlertSeverity.CRITICAL
    elif MonitoringAlertSeverity.WARNING in severities:
        overall = MonitoringAlertSeverity.WARNING
    elif severities and all(s == MonitoringAlertSeverity.INSUFFICIENT_DATA for s in severities):
        overall = MonitoringAlertSeverity.INSUFFICIENT_DATA

    insuff_note = (
        f"One or more features below min_drift_samples={thresholds.min_drift_samples}."
        if MonitoringAlertSeverity.INSUFFICIENT_DATA in severities
        else None
    )
    return FeatureDriftReport(
        overall_status=overall,
        per_feature=tuple(metrics),
        insufficient_data_note=insuff_note,
    )


def evaluate_prediction_drift(
    *,
    prediction_stats: PredictionBaselineStats,
    observations: Sequence[MonitoringObservationInput],
    target_unit: TargetUnit,
    thresholds: MonitoringThresholdConfig,
) -> PredictionDriftReport:
    """Monitor output shifts, abstention rates & interval widths separately from targets."""
    deduped = _deduplicate_observations(observations)
    tot = len(deduped)
    preds: list[float] = []
    pos_cnt = 0
    widths: list[float] = []
    disagrees: list[float] = []

    for obs in deduped:
        out = obs.forecast_output
        if (
            out is not None
            and out.status == ForecastStatus.VALID
            and out.point_prediction is not None
            and math.isfinite(float(out.point_prediction))
        ):
            p_val = float(out.point_prediction)
            preds.append(p_val)
            eval_p = (
                float(obs.calibrated_probability)
                if obs.calibrated_probability is not None
                else p_val
            )
            if eval_p >= 0.5:
                pos_cnt += 1
        if obs.prediction_interval is not None and math.isfinite(
            obs.prediction_interval.interval_width
        ):
            widths.append(float(obs.prediction_interval.interval_width))
        if obs.ensemble_disagreement is not None and math.isfinite(obs.ensemble_disagreement):
            disagrees.append(float(obs.ensemble_disagreement))

    valid_cnt = len(preds)
    abst_rate = (float(tot - valid_cnt) / float(tot)) if tot > 0 else 1.0

    if valid_cnt < thresholds.min_drift_samples:
        return PredictionDriftReport(
            current_count=tot,
            valid_prediction_count=valid_cnt,
            abstention_rate=abst_rate,
            status=MonitoringAlertSeverity.INSUFFICIENT_DATA,
            note=f"INSUFFICIENT_DATA: {valid_cnt} < {thresholds.min_drift_samples}.",
        )

    arr = np.asarray(preds, dtype=np.float64)
    c_mean = float(np.mean(arr))
    c_std = float(np.std(arr, ddof=1)) if valid_cnt >= 2 else 0.0
    z_shift = (
        abs(c_mean - prediction_stats.mean) / prediction_stats.std
        if prediction_stats.std > 1e-12
        else (0.0 if abs(c_mean - prediction_stats.mean) <= 1e-12 else 999.0)
    )

    sev = MonitoringAlertSeverity.NORMAL
    if (
        z_shift >= thresholds.prediction_mean_shift_z_critical
        or abst_rate >= thresholds.abstention_rate_critical
    ):
        sev = MonitoringAlertSeverity.CRITICAL
    elif (
        z_shift >= thresholds.prediction_mean_shift_z_warning
        or abst_rate >= thresholds.abstention_rate_warning
    ):
        sev = MonitoringAlertSeverity.WARNING

    return PredictionDriftReport(
        current_count=tot,
        valid_prediction_count=valid_cnt,
        abstention_rate=abst_rate,
        mean_prediction=c_mean,
        std_prediction=c_std,
        q10=float(np.percentile(arr, 10.0)),
        q50=float(np.percentile(arr, 50.0)),
        q90=float(np.percentile(arr, 90.0)),
        mean_shift_z=z_shift,
        predicted_positive_rate=(
            float(pos_cnt) / float(valid_cnt) if target_unit == TargetUnit.BINARY_CLASS else None
        ),
        mean_interval_width=(float(np.mean(widths)) if widths else None),
        mean_disagreement=(float(np.mean(disagrees)) if disagrees else None),
        status=sev,
        note=("Unlabeled prediction shift check only; does not establish target accuracy decay."),
    )
