"""Data-quality audit & label-gated performance, calibration & uncertainty monitoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np

from ml.calibration.enums import CalibrationAvailabilityStatus
from ml.calibration.metrics import (
    compute_classification_calibration_metrics,
    evaluate_uncertainty_intervals,
)
from ml.calibration.models import PredictionIntervalOutput
from ml.features.enums import FeatureObservationStatus
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.enums import MonitoringAlertSeverity, MonitoringDataQualityIssue
from ml.monitoring.exceptions import MLMonitoringCausalityError
from ml.monitoring.models import (
    CalibrationMonitoringReport,
    DataQualityReport,
    MonitoringObservationInput,
    MonitoringThresholdConfig,
    PerformanceBaselineStats,
    PerformanceMonitoringReport,
    UncertaintyMonitoringReport,
)
from ml.regimes.models import RegimeInferenceResult
from ml.targets.enums import TargetObservationStatus, TargetUnit
from ml.targets.models import TargetObservation

__all__ = [
    "evaluate_calibration_monitoring",
    "evaluate_data_quality_batch",
    "evaluate_labeled_performance",
    "evaluate_uncertainty_monitoring",
]


def evaluate_data_quality_batch(
    *,
    observations: Sequence[MonitoringObservationInput],
    expected_model_id: str,
    expected_model_version_id: str,
    expected_feature_ids: tuple[str, ...],
    evaluation_as_of_utc: datetime,
    strict_causality: bool = True,
) -> DataQualityReport:
    """Audit feature completeness, non-finite inputs, duplicates, predictions & label delays."""
    counts: dict[str, int] = {}
    seen_ids: set[str] = set()
    dup_cnt = 0
    valid_feats = 0
    valid_preds = 0
    released_lbls = 0

    def _inc(issue: MonitoringDataQualityIssue) -> None:
        counts[issue.value] = counts.get(issue.value, 0) + 1

    for obs in observations:
        if obs.observation_id in seen_ids:
            dup_cnt += 1
            _inc(MonitoringDataQualityIssue.DUPLICATE_OBSERVATION)
        else:
            seen_ids.add(obs.observation_id)

        if obs.model_id != expected_model_id or obs.model_version_id != expected_model_version_id:
            _inc(MonitoringDataQualityIssue.INVALID_MODEL_VERSION)

        fv = obs.feature_vector
        if fv is None:
            _inc(MonitoringDataQualityIssue.MISSING_FEATURE)
        else:
            f_ok = True
            for fid in expected_feature_ids:
                try:
                    fobs = fv.get(fid)
                except Exception:
                    _inc(MonitoringDataQualityIssue.MISSING_FEATURE)
                    f_ok = False
                    continue
                if fobs.available_at_utc is not None and (
                    fobs.available_at_utc > fv.prediction_timestamp_utc
                ):
                    _inc(MonitoringDataQualityIssue.UNEXPECTED_FEATURE_AVAILABILITY)
                    if strict_causality:
                        raise MLMonitoringCausalityError(
                            f"Observation '{obs.observation_id}' feature '{fid}' "
                            "available_at_utc exceeds prediction_timestamp_utc."
                        )
                    f_ok = False
                    continue
                if not f_ok:
                    continue
                if fobs.status != FeatureObservationStatus.VALID or fobs.value is None:
                    _inc(MonitoringDataQualityIssue.INVALID_FEATURE)
                    f_ok = False
                elif not math.isfinite(float(fobs.value)):
                    _inc(MonitoringDataQualityIssue.NON_FINITE_VALUE)
                    f_ok = False
                elif fobs.available_at_utc is None or fobs.observation_timestamp_utc is None:
                    _inc(MonitoringDataQualityIssue.MISSING_TIMESTAMP)
                    f_ok = False
            if f_ok:
                valid_feats += 1

        out = obs.forecast_output
        if out is None or out.status != ForecastStatus.VALID or out.point_prediction is None:
            _inc(MonitoringDataQualityIssue.INVALID_PREDICTION_RECORD)
        elif not math.isfinite(float(out.point_prediction)):
            _inc(MonitoringDataQualityIssue.NON_FINITE_VALUE)
            _inc(MonitoringDataQualityIssue.INVALID_PREDICTION_RECORD)
        else:
            valid_preds += 1

        tgt = obs.target_observation
        if tgt is not None:
            if tgt.label_available_at_utc is None:
                _inc(MonitoringDataQualityIssue.MISSING_TIMESTAMP)
            elif tgt.label_available_at_utc > evaluation_as_of_utc:
                _inc(MonitoringDataQualityIssue.TARGET_AVAILABILITY_DELAY)
            elif tgt.status != TargetObservationStatus.VALID or tgt.value is None:
                _inc(MonitoringDataQualityIssue.INVALID_PREDICTION_RECORD)
            elif not math.isfinite(float(tgt.value)):
                _inc(MonitoringDataQualityIssue.NON_FINITE_VALUE)
            else:
                released_lbls += 1

    tot = len(observations)
    bad_ratio = (float(tot - min(valid_feats, valid_preds)) / float(tot)) if tot > 0 else 1.0
    non_delay_issues = {
        k: v
        for k, v in counts.items()
        if k != MonitoringDataQualityIssue.TARGET_AVAILABILITY_DELAY.value and v > 0
    }
    sev = MonitoringAlertSeverity.NORMAL
    if (
        counts.get(MonitoringDataQualityIssue.UNEXPECTED_FEATURE_AVAILABILITY.value, 0) > 0
        or counts.get(MonitoringDataQualityIssue.NON_FINITE_VALUE.value, 0) > 0
        or bad_ratio >= 0.25
    ):
        sev = MonitoringAlertSeverity.CRITICAL
    elif non_delay_issues or bad_ratio >= 0.05:
        sev = MonitoringAlertSeverity.WARNING

    return DataQualityReport(
        total_observations=tot,
        valid_feature_observations=valid_feats,
        valid_prediction_observations=valid_preds,
        released_label_observations=released_lbls,
        duplicate_count=dup_cnt,
        issue_counts=counts,
        status=sev,
    )


def _extract_labeled_pairs(
    observations: Sequence[MonitoringObservationInput],
    *,
    evaluation_as_of_utc: datetime,
) -> tuple[
    list[float],
    list[float],
    list[TargetObservation],
    list[float],
    list[PredictionIntervalOutput | None],
    list[RegimeInferenceResult | None],
    list[int],
    int,
]:
    preds: list[float] = []
    ys: list[float] = []
    tgts: list[TargetObservation] = []
    cal_probs: list[float] = []
    intervals: list[PredictionIntervalOutput | None] = []
    regimes: list[RegimeInferenceResult | None] = []
    horizons: list[int] = []
    premature_cnt = 0
    seen_ids: set[str] = set()

    for obs in observations:
        if obs.observation_id in seen_ids:
            continue
        seen_ids.add(obs.observation_id)
        tgt = obs.target_observation
        if tgt is None:
            continue
        if tgt.label_available_at_utc is None or tgt.label_available_at_utc > evaluation_as_of_utc:
            premature_cnt += 1
            continue
        if tgt.status != TargetObservationStatus.VALID or tgt.value is None:
            continue
        if not math.isfinite(float(tgt.value)):
            continue
        out = obs.forecast_output
        if out is None or out.status != ForecastStatus.VALID or out.point_prediction is None:
            continue
        if not math.isfinite(float(out.point_prediction)):
            continue
        if obs.regime_result is not None and not obs.regime_result.is_forward_filtered:
            raise MLMonitoringCausalityError(
                "Backward-smoothed regime_result forbidden in causal monitoring evaluation."
            )

        p_val = float(out.point_prediction)
        preds.append(p_val)
        ys.append(float(tgt.value))
        tgts.append(tgt)
        cal_probs.append(
            float(obs.calibrated_probability) if obs.calibrated_probability is not None else p_val
        )
        intervals.append(obs.prediction_interval)
        regimes.append(obs.regime_result)
        horizons.append(obs.horizon_bars)

    return preds, ys, tgts, cal_probs, intervals, regimes, horizons, premature_cnt


def evaluate_labeled_performance(
    *,
    observations: Sequence[MonitoringObservationInput],
    target_unit: TargetUnit,
    performance_baseline: PerformanceBaselineStats | None,
    evaluation_as_of_utc: datetime,
    thresholds: MonitoringThresholdConfig,
) -> PerformanceMonitoringReport:
    """Evaluate strictly label-released out-of-sample predictive accuracy."""
    preds, ys, _tgts, cal_probs, _ivs, regs, hors, premature = _extract_labeled_pairs(
        observations, evaluation_as_of_utc=evaluation_as_of_utc
    )
    n = len(preds)
    if n < thresholds.min_performance_samples:
        return PerformanceMonitoringReport(
            labeled_sample_count=n,
            premature_labels_excluded_count=premature,
            status=MonitoringAlertSeverity.INSUFFICIENT_DATA,
            note=(
                f"INSUFFICIENT_DATA: released labeled samples {n} < "
                f"{thresholds.min_performance_samples} (premature_excluded={premature})."
            ),
        )

    y_arr = np.asarray(ys, dtype=np.float64)
    p_arr = np.asarray(preds, dtype=np.float64)

    mae: float | None = None
    rmse: float | None = None
    bias: float | None = None
    brier: float | None = None
    logloss: float | None = None
    base_val: float | None = None
    cur_val: float | None = None

    by_reg: dict[str, float] = {}
    by_hor: dict[str, float] = {}

    if target_unit == TargetUnit.BINARY_CLASS:
        cp = np.clip(np.asarray(cal_probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        brier = float(np.mean((cp - y_arr) ** 2))
        logloss = float(-np.mean(y_arr * np.log(cp) + (1.0 - y_arr) * np.log(1.0 - cp)))
        cur_val = logloss
        base_val = performance_baseline.log_loss if performance_baseline is not None else None
        for r_lbl in sorted(
            {
                r.canonical_label.value
                for r in regs
                if r is not None and r.canonical_label is not None
            }
        ):
            idxs = [
                i
                for i, r in enumerate(regs)
                if r is not None
                and r.canonical_label is not None
                and r.canonical_label.value == r_lbl
            ]
            if len(idxs) >= 5:
                by_reg[r_lbl] = float(
                    -np.mean(
                        y_arr[idxs] * np.log(cp[idxs])
                        + (1.0 - y_arr[idxs]) * np.log(1.0 - cp[idxs])
                    )
                )
        for h in sorted(set(hors)):
            idxs = [i for i, hv in enumerate(hors) if hv == h]
            if len(idxs) >= 5:
                by_hor[f"h_{h}"] = float(
                    -np.mean(
                        y_arr[idxs] * np.log(cp[idxs])
                        + (1.0 - y_arr[idxs]) * np.log(1.0 - cp[idxs])
                    )
                )
    else:
        err = p_arr - y_arr
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err * err)))
        bias = float(np.mean(err))
        cur_val = rmse
        base_val = performance_baseline.rmse if performance_baseline is not None else None
        for r_lbl in sorted(
            {
                r.canonical_label.value
                for r in regs
                if r is not None and r.canonical_label is not None
            }
        ):
            idxs = [
                i
                for i, r in enumerate(regs)
                if r is not None
                and r.canonical_label is not None
                and r.canonical_label.value == r_lbl
            ]
            if len(idxs) >= 5:
                by_reg[r_lbl] = float(np.sqrt(np.mean(err[idxs] ** 2)))
        for h in sorted(set(hors)):
            idxs = [i for i, hv in enumerate(hors) if hv == h]
            if len(idxs) >= 5:
                by_hor[f"h_{h}"] = float(np.sqrt(np.mean(err[idxs] ** 2)))

    rel_deg: float | None = None
    sev = MonitoringAlertSeverity.NORMAL
    if cur_val is not None and base_val is not None and abs(base_val) > 1e-12:
        rel_deg = (cur_val - base_val) / abs(base_val)
        if rel_deg >= thresholds.perf_relative_degradation_critical:
            sev = MonitoringAlertSeverity.CRITICAL
        elif rel_deg >= thresholds.perf_relative_degradation_warning:
            sev = MonitoringAlertSeverity.WARNING

    return PerformanceMonitoringReport(
        labeled_sample_count=n,
        premature_labels_excluded_count=premature,
        mae=mae,
        rmse=rmse,
        bias=bias,
        brier_score=brier,
        log_loss=logloss,
        baseline_primary_metric=base_val,
        current_primary_metric=cur_val,
        relative_degradation=rel_deg,
        metrics_by_regime=by_reg,
        metrics_by_horizon=by_hor,
        status=sev,
        note=(
            f"Evaluated strictly on {n} label-released observations "
            f"(premature_excluded={premature})."
        ),
    )


def evaluate_calibration_monitoring(
    *,
    observations: Sequence[MonitoringObservationInput],
    target_unit: TargetUnit,
    performance_baseline: PerformanceBaselineStats | None,
    evaluation_as_of_utc: datetime,
    thresholds: MonitoringThresholdConfig,
) -> CalibrationMonitoringReport:
    """Evaluate classification probability calibration deterioration safely above min samples."""
    if target_unit != TargetUnit.BINARY_CLASS:
        return CalibrationMonitoringReport(
            labeled_sample_count=0,
            status=MonitoringAlertSeverity.UNAVAILABLE,
            note="Classification calibration monitoring applies only to BINARY_CLASS targets.",
        )

    _preds, ys, _tgts, cal_probs, _ivs, _regs, _hors, _prem = _extract_labeled_pairs(
        observations, evaluation_as_of_utc=evaluation_as_of_utc
    )
    n = len(cal_probs)
    if n < thresholds.min_calibration_samples or len(set(ys)) < 2:
        return CalibrationMonitoringReport(
            labeled_sample_count=n,
            status=MonitoringAlertSeverity.INSUFFICIENT_DATA,
            note=(
                f"INSUFFICIENT_DATA: requires >= {thresholds.min_calibration_samples} labeled "
                f"observations and both binary classes; got n={n}."
            ),
        )

    cmet = compute_classification_calibration_metrics(cal_probs, ys, n_bins=thresholds.n_bins)
    gap_delta = (
        (cmet.expected_calibration_error - performance_baseline.ece)
        if (performance_baseline is not None and performance_baseline.ece is not None)
        else None
    )

    sev = MonitoringAlertSeverity.NORMAL
    if cmet.expected_calibration_error >= thresholds.ece_critical:
        sev = MonitoringAlertSeverity.CRITICAL
    elif cmet.expected_calibration_error >= thresholds.ece_warning:
        sev = MonitoringAlertSeverity.WARNING

    return CalibrationMonitoringReport(
        labeled_sample_count=n,
        brier_score=cmet.brier_score,
        log_loss=cmet.log_loss,
        ece=cmet.expected_calibration_error,
        mce=cmet.maximum_calibration_error,
        calibration_slope=cmet.calibration_slope,
        calibration_intercept=cmet.calibration_intercept,
        mean_bin_abs_gap_delta=gap_delta,
        status=sev,
        note="Calibration reliability metrics computed strictly on label-released binary slice.",
    )


def evaluate_uncertainty_monitoring(
    *,
    observations: Sequence[MonitoringObservationInput],
    target_unit: TargetUnit,
    evaluation_as_of_utc: datetime,
    thresholds: MonitoringThresholdConfig,
) -> UncertaintyMonitoringReport:
    """Evaluate interval coverage error separately from sharpness/width shifts."""
    if target_unit == TargetUnit.BINARY_CLASS:
        return UncertaintyMonitoringReport(
            labeled_sample_count=0,
            status=MonitoringAlertSeverity.UNAVAILABLE,
            note="Prediction-interval uncertainty monitoring applies to regression targets.",
        )

    _preds, _ys, tgts, _cp, ivs_opt, regs_opt, hors, _prem = _extract_labeled_pairs(
        observations, evaluation_as_of_utc=evaluation_as_of_utc
    )
    total_labeled = len(tgts)
    valid_idxs = [
        i
        for i, iv in enumerate(ivs_opt)
        if iv is not None and iv.status == CalibrationAvailabilityStatus.AVAILABLE
    ]
    unavail_rate = (
        float(total_labeled - len(valid_idxs)) / float(total_labeled) if total_labeled > 0 else None
    )

    if len(valid_idxs) < thresholds.min_uncertainty_samples:
        return UncertaintyMonitoringReport(
            labeled_sample_count=len(valid_idxs),
            unavailable_interval_rate=unavail_rate,
            status=MonitoringAlertSeverity.INSUFFICIENT_DATA,
            note=(
                f"INSUFFICIENT_DATA: labeled predictions with intervals={len(valid_idxs)} < "
                f"{thresholds.min_uncertainty_samples}."
            ),
        )

    v_ivs: list[PredictionIntervalOutput] = [
        iv for i in valid_idxs if (iv := ivs_opt[i]) is not None
    ]
    v_tgts = [tgts[i] for i in valid_idxs]
    reg_list = [r for i in valid_idxs if (r := regs_opt[i]) is not None]
    v_regs: list[RegimeInferenceResult] | None = (
        reg_list if len(reg_list) == len(valid_idxs) else None
    )

    unc_sum = evaluate_uncertainty_intervals(
        v_ivs,
        v_tgts,
        regime_results=v_regs,
        min_marginal_samples=thresholds.min_uncertainty_samples,
        min_subgroup_samples=5,
    )
    cov_by_reg = {
        s.subgroup_label: float(s.empirical_coverage)
        for s in unc_sum.regime_stratified
        if s.is_sufficient_sample and s.empirical_coverage is not None
    }
    cov_by_hor = {
        s.subgroup_label: float(s.empirical_coverage)
        for s in unc_sum.horizon_stratified
        if s.is_sufficient_sample and s.empirical_coverage is not None
    }
    if not cov_by_hor and hors:
        for h in sorted({hors[i] for i in valid_idxs}):
            h_idx = [j for j in valid_idxs if hors[j] == h]
            if len(h_idx) >= 5:
                hits: list[float] = []
                for j in h_idx:
                    iv_j = ivs_opt[j]
                    if iv_j is not None:
                        hits.append(
                            float(
                                iv_j.lower_bound <= float(tgts[j].value or 0.0) <= iv_j.upper_bound
                            )
                        )
                cov_by_hor[f"h_{h}"] = float(np.mean(hits))

    cov_err = abs(unc_sum.coverage_error) if unc_sum.coverage_error is not None else None
    sev = MonitoringAlertSeverity.NORMAL
    if cov_err is not None:
        if cov_err >= thresholds.coverage_error_critical:
            sev = MonitoringAlertSeverity.CRITICAL
        elif cov_err >= thresholds.coverage_error_warning:
            sev = MonitoringAlertSeverity.WARNING

    return UncertaintyMonitoringReport(
        labeled_sample_count=len(valid_idxs),
        nominal_coverage=unc_sum.nominal_coverage,
        empirical_coverage=unc_sum.empirical_coverage,
        coverage_error=unc_sum.coverage_error,
        mean_interval_width=unc_sum.mean_interval_width,
        mean_winkler_score=unc_sum.mean_winkler_score,
        unavailable_interval_rate=unavail_rate,
        coverage_by_regime=cov_by_reg,
        coverage_by_horizon=cov_by_hor,
        status=sev,
        note=(
            "Empirical coverage evaluated strictly on label-released samples; interval-width shift "
            "is tracked separately from coverage error."
        ),
    )
