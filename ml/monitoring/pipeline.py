"""Offline monitoring baseline creation, batch evaluation, alerts & JSON round-trip."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
from pydantic import ValidationError

from market_data.historical.enums import DataOrigin
from ml.calibration.metrics import (
    compute_classification_calibration_metrics,
    evaluate_uncertainty_intervals,
)
from ml.features.exceptions import FeatureDefinitionError
from ml.forecasting.enums import ForecastStatus
from ml.monitoring.drift import (
    build_feature_baseline_stats,
    build_prediction_baseline_stats,
    evaluate_feature_drift,
    evaluate_prediction_drift,
)
from ml.monitoring.enums import (
    DriftBinningMethod,
    MonitoringAlertSeverity,
    MonitoringCategory,
    MonitoringRecommendation,
)
from ml.monitoring.exceptions import (
    MLMonitoringCausalityError,
    MLMonitoringCompatibilityError,
    MLMonitoringDataError,
    MLMonitoringPersistenceError,
)
from ml.monitoring.metrics import (
    evaluate_calibration_monitoring,
    evaluate_data_quality_batch,
    evaluate_labeled_performance,
    evaluate_uncertainty_monitoring,
)
from ml.monitoring.models import (
    MonitoringAlert,
    MonitoringBaseline,
    MonitoringObservationInput,
    MonitoringReport,
    MonitoringThresholdConfig,
    PerformanceBaselineStats,
)
from ml.monitoring.provenance import (
    MONITORING_SCHEMA_VERSION,
    canonical_monitoring_json_dumps,
    compute_monitoring_sha256,
)
from ml.registry.models import validate_registry_identifier
from ml.targets.enums import TargetObservationStatus, TargetUnit
from ml.targets.models import TargetSpecification

__all__ = [
    "create_monitoring_baseline",
    "load_monitoring_baseline_json",
    "load_monitoring_report_json",
    "query_monitoring_alerts",
    "run_offline_monitoring",
    "serialize_monitoring_baseline_json",
    "serialize_monitoring_report_json",
]


def create_monitoring_baseline(
    *,
    baseline_id: str,
    baseline_version: str,
    model_id: str,
    model_version_id: str,
    target_spec: TargetSpecification,
    feature_ids: Sequence[str],
    reference_observations: Sequence[MonitoringObservationInput],
    binning_method: DriftBinningMethod = DriftBinningMethod.QUANTILE_REFERENCE,
    threshold_config: MonitoringThresholdConfig | None = None,
    replaces_baseline_id: str | None = None,
) -> MonitoringBaseline:
    """Construct immutable versioned monitoring baseline from verified reference observations."""
    validate_registry_identifier(baseline_id, "baseline_id")
    validate_registry_identifier(model_id, "model_id")
    validate_registry_identifier(model_version_id, "model_version_id")
    if not reference_observations:
        raise MLMonitoringDataError(
            "Cannot create monitoring baseline from empty reference window."
        )
    if not feature_ids:
        raise MLMonitoringDataError("MonitoringBaseline requires >= 1 feature_id.")

    thresh = threshold_config or MonitoringThresholdConfig()
    fids = tuple(feature_ids)
    feat_versions: dict[str, str] = {}
    timestamps: list[datetime] = []
    origins_set: set[DataOrigin] = set()
    is_synth = False

    for obs in reference_observations:
        if obs.model_id != model_id or obs.model_version_id != model_version_id:
            raise MLMonitoringCompatibilityError(
                f"Reference observation '{obs.observation_id}' belongs to "
                f"'{obs.model_id}:{obs.model_version_id}', expected "
                f"'{model_id}:{model_version_id}'."
            )
        if (
            obs.target_id != target_spec.target_id
            or obs.target_version != target_spec.version
            or obs.horizon_bars != target_spec.horizon_bars
        ):
            raise MLMonitoringCompatibilityError(
                f"Reference observation '{obs.observation_id}' target/horizon mismatches spec."
            )
        if obs.feature_vector is None:
            raise MLMonitoringDataError("Reference baseline observations require feature_vector.")
        timestamps.append(obs.feature_vector.prediction_timestamp_utc)
        for fid in fids:
            fobs = obs.feature_vector.get(fid)
            origins_set.update(fobs.provenance.source_data_origins)
            if fobs.provenance.is_synthetic_source:
                is_synth = True
            prev_v = feat_versions.get(fid)
            if prev_v is None:
                feat_versions[fid] = fobs.version
            elif prev_v != fobs.version:
                raise MLMonitoringCompatibilityError(
                    f"Inconsistent feature versions in reference baseline for '{fid}': "
                    f"{prev_v} vs {fobs.version}."
                )

    f_stats = {
        fid: build_feature_baseline_stats(
            reference_observations,
            feature_id=fid,
            feature_version=feat_versions[fid],
            binning_method=binning_method,
            thresholds=thresh,
        )
        for fid in fids
    }
    p_stats = build_prediction_baseline_stats(reference_observations)

    # Compute optional labeled reference performance summary if labeled reference rows exist
    perf_stats: PerformanceBaselineStats | None = None
    ref_preds: list[float] = []
    ref_ys: list[float] = []
    ref_cal: list[float] = []
    ref_ivs = []
    ref_tgts = []
    for obs in reference_observations:
        out = obs.forecast_output
        tgt = obs.target_observation
        if (
            out is not None
            and tgt is not None
            and out.status == ForecastStatus.VALID
            and out.point_prediction is not None
            and tgt.status == TargetObservationStatus.VALID
            and tgt.value is not None
            and math.isfinite(float(out.point_prediction))
            and math.isfinite(float(tgt.value))
        ):
            pv = float(out.point_prediction)
            ref_preds.append(pv)
            ref_ys.append(float(tgt.value))
            ref_cal.append(
                float(obs.calibrated_probability) if obs.calibrated_probability is not None else pv
            )
            if obs.prediction_interval is not None:
                ref_ivs.append(obs.prediction_interval)
                ref_tgts.append(tgt)

    if len(ref_preds) >= 5:
        if target_spec.unit == TargetUnit.BINARY_CLASS and len(set(ref_ys)) >= 2:
            cm = compute_classification_calibration_metrics(ref_cal, ref_ys, n_bins=thresh.n_bins)
            perf_stats = PerformanceBaselineStats(
                sample_count=len(ref_preds),
                brier_score=cm.brier_score,
                log_loss=cm.log_loss,
                ece=cm.expected_calibration_error,
            )
        elif target_spec.unit != TargetUnit.BINARY_CLASS:
            err = np.asarray(ref_preds, dtype=np.float64) - np.asarray(ref_ys, dtype=np.float64)
            emp_cov: float | None = None
            nom_cov: float | None = None
            if len(ref_ivs) >= 5:
                us = evaluate_uncertainty_intervals(
                    ref_ivs, ref_tgts, min_marginal_samples=5, min_subgroup_samples=5
                )
                emp_cov = us.empirical_coverage
                nom_cov = us.nominal_coverage
            perf_stats = PerformanceBaselineStats(
                sample_count=len(ref_preds),
                mae=float(np.mean(np.abs(err))),
                rmse=float(np.sqrt(np.mean(err * err))),
                empirical_coverage=emp_cov,
                nominal_coverage=nom_cov,
            )

    draft: dict[str, Any] = {
        "schema_version": MONITORING_SCHEMA_VERSION,
        "baseline_id": baseline_id,
        "baseline_version": baseline_version,
        "model_id": model_id,
        "model_version_id": model_version_id,
        "target_spec": target_spec,
        "horizon_bars": target_spec.horizon_bars,
        "feature_ids": fids,
        "feature_versions": feat_versions,
        "reference_start_utc": min(timestamps),
        "reference_end_utc": max(timestamps),
        "reference_sample_count": len(reference_observations),
        "source_data_origins": tuple(sorted(origins_set, key=lambda o: o.value)),
        "is_synthetic_data": is_synth,
        "binning_method": binning_method,
        "threshold_config": thresh,
        "feature_stats": f_stats,
        "prediction_stats": p_stats,
        "performance_stats": perf_stats,
        "replaces_baseline_id": replaces_baseline_id,
    }
    chk = compute_monitoring_sha256(draft)
    return MonitoringBaseline(**draft, baseline_checksum_sha256=chk)


def _check_batch_compatibility(
    baseline: MonitoringBaseline,
    observations: Sequence[MonitoringObservationInput],
) -> tuple[datetime, datetime, tuple[DataOrigin, ...], bool]:
    if not observations:
        raise MLMonitoringDataError("Monitoring evaluation requires >= 1 observation.")

    timestamps: list[datetime] = []
    origins_set: set[DataOrigin] = set()
    is_synth = False

    for obs in observations:
        if obs.model_id != baseline.model_id or obs.model_version_id != baseline.model_version_id:
            raise MLMonitoringCompatibilityError(
                f"Observation '{obs.observation_id}' model '{obs.model_id}:{obs.model_version_id}' "
                f"incompatible with baseline '{baseline.model_id}:{baseline.model_version_id}'."
            )
        if obs.target_id != baseline.target_spec.target_id or (
            obs.target_version != baseline.target_spec.version
        ):
            raise MLMonitoringCompatibilityError(
                f"Observation '{obs.observation_id}' target mismatches baseline target_spec."
            )
        if obs.horizon_bars != baseline.horizon_bars:
            raise MLMonitoringCompatibilityError(
                f"Observation '{obs.observation_id}' horizon {obs.horizon_bars} != baseline "
                f"{baseline.horizon_bars}."
            )
        if obs.forecast_output is not None:
            fo = obs.forecast_output
            if (
                fo.model_id != baseline.model_id
                or fo.target_id != baseline.target_spec.target_id
                or fo.target_version != baseline.target_spec.version
                or fo.horizon_bars != baseline.horizon_bars
            ):
                raise MLMonitoringCompatibilityError(
                    f"Observation '{obs.observation_id}' forecast_output metadata mismatches spec."
                )
        if obs.target_observation is not None and (
            obs.target_observation.target_id != baseline.target_spec.target_id
            or obs.target_observation.version != baseline.target_spec.version
        ):
            raise MLMonitoringCompatibilityError(
                f"Observation '{obs.observation_id}' target_observation mismatches baseline."
            )
        if obs.feature_vector is not None:
            timestamps.append(obs.feature_vector.prediction_timestamp_utc)
            for fid in baseline.feature_ids:
                try:
                    fobs = obs.feature_vector.get(fid)
                except FeatureDefinitionError:
                    continue
                if fobs.version != baseline.feature_versions[fid]:
                    raise MLMonitoringCompatibilityError(
                        f"Feature '{fid}' version '{fobs.version}' incompatible with baseline "
                        f"version '{baseline.feature_versions[fid]}'."
                    )
                origins_set.update(fobs.provenance.source_data_origins)
                if fobs.provenance.is_synthetic_source:
                    is_synth = True
        elif obs.forecast_output is not None:
            timestamps.append(obs.forecast_output.issue_timestamp_utc)

    if not timestamps:
        raise MLMonitoringDataError("Monitoring batch lacks valid observation timestamps.")
    return (
        min(timestamps),
        max(timestamps),
        tuple(sorted(origins_set, key=lambda o: o.value)),
        is_synth or baseline.is_synthetic_data,
    )


def run_offline_monitoring(
    *,
    report_id: str,
    baseline: MonitoringBaseline,
    observations: Sequence[MonitoringObservationInput],
    evaluation_as_of_utc: datetime,
    threshold_override: MonitoringThresholdConfig | None = None,
    strict_causality: bool = True,
) -> MonitoringReport:
    """Execute offline deterministic monitoring & threshold alerting against a baseline."""
    validate_registry_identifier(report_id, "report_id")
    thresh = threshold_override or baseline.threshold_config
    win_start, win_end, origins, is_synth = _check_batch_compatibility(baseline, observations)
    if win_end > evaluation_as_of_utc and strict_causality:
        raise MLMonitoringCausalityError(
            "Batch observation timestamp exceeds evaluation_as_of_utc."
        )

    dq = evaluate_data_quality_batch(
        observations=observations,
        expected_model_id=baseline.model_id,
        expected_model_version_id=baseline.model_version_id,
        expected_feature_ids=baseline.feature_ids,
        evaluation_as_of_utc=evaluation_as_of_utc,
        strict_causality=strict_causality,
    )
    f_drift = evaluate_feature_drift(
        feature_stats=dict(baseline.feature_stats),
        observations=observations,
        thresholds=thresh,
    )
    p_drift = evaluate_prediction_drift(
        prediction_stats=baseline.prediction_stats,
        observations=observations,
        target_unit=baseline.target_spec.unit,
        thresholds=thresh,
    )
    perf = evaluate_labeled_performance(
        observations=observations,
        target_unit=baseline.target_spec.unit,
        performance_baseline=baseline.performance_stats,
        evaluation_as_of_utc=evaluation_as_of_utc,
        thresholds=thresh,
    )
    cal = evaluate_calibration_monitoring(
        observations=observations,
        target_unit=baseline.target_spec.unit,
        performance_baseline=baseline.performance_stats,
        evaluation_as_of_utc=evaluation_as_of_utc,
        thresholds=thresh,
    )
    unc = evaluate_uncertainty_monitoring(
        observations=observations,
        target_unit=baseline.target_spec.unit,
        evaluation_as_of_utc=evaluation_as_of_utc,
        thresholds=thresh,
    )

    ref_period = (
        f"{baseline.reference_start_utc.isoformat()}..{baseline.reference_end_utc.isoformat()}"
    )
    cur_period = f"{win_start.isoformat()}..{win_end.isoformat()}"
    alerts: list[MonitoringAlert] = []
    a_idx = 0

    def _add_alert(
        *,
        cat: MonitoringCategory,
        sev: MonitoringAlertSeverity,
        metric: str,
        obs_val: float,
        thr_val: float,
        cnt: int,
        rec: MonitoringRecommendation,
        desc: str,
    ) -> None:
        nonlocal a_idx
        a_idx += 1
        alerts.append(
            MonitoringAlert(
                alert_id=f"{report_id}_alert_{a_idx:03d}",
                category=cat,
                severity=sev,
                metric=metric,
                observed_value=obs_val,
                threshold=thr_val,
                reference_period=ref_period,
                current_period=cur_period,
                sample_count=cnt,
                model_version=baseline.model_version_id,
                supporting_monitoring_report_id=report_id,
                recommended_investigation=rec,
                automatically_mutates_lifecycle=False,
                description=desc,
            )
        )

    if dq.status in (MonitoringAlertSeverity.WARNING, MonitoringAlertSeverity.CRITICAL):
        bad_cnt = dq.total_observations - min(
            dq.valid_feature_observations, dq.valid_prediction_observations
        )
        _add_alert(
            cat=MonitoringCategory.DATA_QUALITY,
            sev=dq.status,
            metric="invalid_observation_count",
            obs_val=float(bad_cnt),
            thr_val=0.0,
            cnt=dq.total_observations,
            rec=MonitoringRecommendation.INVESTIGATE_DATA_PIPELINE,
            desc=f"Data quality issues detected: {dict(dq.issue_counts)}",
        )

    for fm in f_drift.per_feature:
        if fm.status in (MonitoringAlertSeverity.WARNING, MonitoringAlertSeverity.CRITICAL):
            # Emit alert anchored strictly to a metric whose own threshold matches fm.status!
            psi_val = fm.psi
            z_val = fm.standardized_mean_shift
            miss_val = fm.missingness_delta
            if fm.status == MonitoringAlertSeverity.CRITICAL:
                if psi_val is not None and psi_val >= thresh.psi_critical:
                    trig_metric = f"feature_psi:{fm.feature_id}"
                    obs_v = psi_val
                    thr_v = thresh.psi_critical
                elif z_val is not None and z_val >= thresh.mean_shift_z_critical:
                    trig_metric = f"feature_mean_shift_z:{fm.feature_id}"
                    obs_v = z_val
                    thr_v = thresh.mean_shift_z_critical
                else:
                    trig_metric = f"feature_missingness_delta:{fm.feature_id}"
                    obs_v = miss_val
                    thr_v = thresh.missingness_increase_critical
            elif psi_val is not None and psi_val >= thresh.psi_warning:
                trig_metric = f"feature_psi:{fm.feature_id}"
                obs_v = psi_val
                thr_v = thresh.psi_warning
            elif z_val is not None and z_val >= thresh.mean_shift_z_warning:
                trig_metric = f"feature_mean_shift_z:{fm.feature_id}"
                obs_v = z_val
                thr_v = thresh.mean_shift_z_warning
            else:
                trig_metric = f"feature_missingness_delta:{fm.feature_id}"
                obs_v = miss_val
                thr_v = thresh.missingness_increase_warning
            _add_alert(
                cat=MonitoringCategory.FEATURE_DRIFT,
                sev=fm.status,
                metric=trig_metric,
                obs_val=obs_v,
                thr_val=thr_v,
                cnt=fm.current_count,
                rec=MonitoringRecommendation.INVESTIGATE_COVARIATE_SHIFT,
                desc=(
                    f"Input distribution shift on '{fm.feature_id}' "
                    f"(PSI={fm.psi}, z_shift={fm.standardized_mean_shift}). "
                    "Requires labeled follow-up before inferring accuracy decay."
                ),
            )

    if p_drift.status in (MonitoringAlertSeverity.WARNING, MonitoringAlertSeverity.CRITICAL):
        if p_drift.status == MonitoringAlertSeverity.CRITICAL:
            if (
                p_drift.mean_shift_z is not None
                and p_drift.mean_shift_z >= thresh.prediction_mean_shift_z_critical
            ):
                p_metric = "prediction_mean_shift_z"
                obs_pv = p_drift.mean_shift_z
                thr_pv = thresh.prediction_mean_shift_z_critical
            else:
                p_metric = "prediction_abstention_rate"
                obs_pv = p_drift.abstention_rate
                thr_pv = thresh.abstention_rate_critical
        elif (
            p_drift.mean_shift_z is not None
            and p_drift.mean_shift_z >= thresh.prediction_mean_shift_z_warning
        ):
            p_metric = "prediction_mean_shift_z"
            obs_pv = p_drift.mean_shift_z
            thr_pv = thresh.prediction_mean_shift_z_warning
        else:
            p_metric = "prediction_abstention_rate"
            obs_pv = p_drift.abstention_rate
            thr_pv = thresh.abstention_rate_warning
        _add_alert(
            cat=MonitoringCategory.PREDICTION_DRIFT,
            sev=p_drift.status,
            metric=p_metric,
            obs_val=obs_pv,
            thr_val=thr_pv,
            cnt=p_drift.valid_prediction_count,
            rec=MonitoringRecommendation.INVESTIGATE_COVARIATE_SHIFT,
            desc=(
                f"Output shift/abstention change detected "
                f"(abstention={p_drift.abstention_rate:.3f})."
            ),
        )

    if perf.status in (MonitoringAlertSeverity.WARNING, MonitoringAlertSeverity.CRITICAL):
        thr_pf = (
            thresh.perf_relative_degradation_critical
            if perf.status == MonitoringAlertSeverity.CRITICAL
            else thresh.perf_relative_degradation_warning
        )
        _add_alert(
            cat=MonitoringCategory.PERFORMANCE_DEGRADATION,
            sev=perf.status,
            metric="relative_performance_degradation",
            obs_val=perf.relative_degradation or 0.0,
            thr_val=thr_pf,
            cnt=perf.labeled_sample_count,
            rec=MonitoringRecommendation.INVESTIGATE_PERFORMANCE_DECAY,
            desc="Label-released out-of-sample accuracy degraded relative to baseline.",
        )

    if cal.status in (MonitoringAlertSeverity.WARNING, MonitoringAlertSeverity.CRITICAL):
        thr_cal = (
            thresh.ece_critical
            if cal.status == MonitoringAlertSeverity.CRITICAL
            else thresh.ece_warning
        )
        _add_alert(
            cat=MonitoringCategory.CALIBRATION_DEGRADATION,
            sev=cal.status,
            metric="expected_calibration_error",
            obs_val=cal.ece or 0.0,
            thr_val=thr_cal,
            cnt=cal.labeled_sample_count,
            rec=MonitoringRecommendation.INVESTIGATE_CALIBRATION_DECAY,
            desc="Binary probability calibration ECE exceeded threshold.",
        )

    if unc.status in (MonitoringAlertSeverity.WARNING, MonitoringAlertSeverity.CRITICAL):
        thr_unc = (
            thresh.coverage_error_critical
            if unc.status == MonitoringAlertSeverity.CRITICAL
            else thresh.coverage_error_warning
        )
        _add_alert(
            cat=MonitoringCategory.UNCERTAINTY_DEGRADATION,
            sev=unc.status,
            metric="abs_interval_coverage_error",
            obs_val=abs(unc.coverage_error or 0.0),
            thr_val=thr_unc,
            cnt=unc.labeled_sample_count,
            rec=MonitoringRecommendation.INVESTIGATE_INTERVAL_COVERAGE,
            desc="Empirical prediction interval coverage deviated from nominal coverage.",
        )

    all_sevs = [
        dq.status,
        f_drift.overall_status,
        p_drift.status,
        perf.status,
        cal.status,
        unc.status,
    ]
    if MonitoringAlertSeverity.CRITICAL in all_sevs:
        overall = MonitoringAlertSeverity.CRITICAL
    elif MonitoringAlertSeverity.WARNING in all_sevs:
        overall = MonitoringAlertSeverity.WARNING
    elif all(
        s in (MonitoringAlertSeverity.INSUFFICIENT_DATA, MonitoringAlertSeverity.UNAVAILABLE)
        for s in all_sevs
    ):
        overall = MonitoringAlertSeverity.INSUFFICIENT_DATA
    else:
        overall = MonitoringAlertSeverity.NORMAL

    synth_note = (
        "OFFLINE_SYNTHETIC_FIXTURE: validates monitoring mechanics only, NOT live NSE monitoring."
        if is_synth
        else "OFFLINE_BATCH_EVALUATION: computed on caller-supplied historical market records."
    )
    draft: dict[str, Any] = {
        "schema_version": MONITORING_SCHEMA_VERSION,
        "report_id": report_id,
        "model_id": baseline.model_id,
        "model_version_id": baseline.model_version_id,
        "baseline_id": baseline.baseline_id,
        "baseline_checksum_sha256": baseline.baseline_checksum_sha256,
        "threshold_config": thresh,
        "evaluation_as_of_utc": evaluation_as_of_utc,
        "current_window_start_utc": win_start,
        "current_window_end_utc": win_end,
        "source_data_origins": origins,
        "is_synthetic_data": is_synth,
        "is_offline_batch_only": True,
        "observation_count": len(observations),
        "excluded_count": max(
            dq.total_observations - dq.valid_feature_observations,
            dq.total_observations - dq.valid_prediction_observations,
        ),
        "data_quality": dq,
        "feature_drift": f_drift,
        "prediction_drift": p_drift,
        "performance": perf,
        "calibration": cal,
        "uncertainty": unc,
        "alerts": tuple(alerts),
        "overall_status": overall,
        "summary_note": synth_note,
    }
    chk = compute_monitoring_sha256(draft)
    return MonitoringReport(**draft, report_checksum_sha256=chk)


def query_monitoring_alerts(
    report: MonitoringReport,
    *,
    category: MonitoringCategory | None = None,
    severity: MonitoringAlertSeverity | None = None,
) -> tuple[MonitoringAlert, ...]:
    """Filter alert objects by category or severity without side effects."""
    out = list(report.alerts)
    if category is not None:
        out = [a for a in out if a.category == category]
    if severity is not None:
        out = [a for a in out if a.severity == severity]
    return tuple(out)


def serialize_monitoring_baseline_json(baseline: MonitoringBaseline) -> str:
    """Serialize MonitoringBaseline into canonical UTF-8 JSON (no pickle)."""
    return canonical_monitoring_json_dumps(baseline.model_dump(mode="json"))


def load_monitoring_baseline_json(raw_json: str) -> MonitoringBaseline:
    """Deserialize and verify SHA-256 integrity of a MonitoringBaseline JSON payload."""
    try:
        parsed = json.loads(raw_json)
        if (
            not isinstance(parsed, dict)
            or parsed.get("schema_version") != MONITORING_SCHEMA_VERSION
        ):
            raise MLMonitoringPersistenceError(
                "MonitoringBaseline schema_version mismatch "
                f"(expected {MONITORING_SCHEMA_VERSION!r})."
            )
        obj = MonitoringBaseline.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise MLMonitoringPersistenceError(f"Invalid MonitoringBaseline JSON: {exc}") from exc
    d = obj.model_dump(mode="python")
    expected = compute_monitoring_sha256(
        {k: v for k, v in d.items() if k != "baseline_checksum_sha256"}
    )
    if expected != obj.baseline_checksum_sha256:
        raise MLMonitoringPersistenceError("MonitoringBaseline SHA-256 verification failed.")
    return obj


def serialize_monitoring_report_json(report: MonitoringReport) -> str:
    """Serialize MonitoringReport into canonical UTF-8 JSON (no pickle)."""
    return canonical_monitoring_json_dumps(report.model_dump(mode="json"))


def load_monitoring_report_json(raw_json: str) -> MonitoringReport:
    """Deserialize and verify SHA-256 integrity of a MonitoringReport JSON payload."""
    try:
        parsed = json.loads(raw_json)
        if (
            not isinstance(parsed, dict)
            or parsed.get("schema_version") != MONITORING_SCHEMA_VERSION
        ):
            raise MLMonitoringPersistenceError(
                "MonitoringReport schema_version mismatch "
                f"(expected {MONITORING_SCHEMA_VERSION!r})."
            )
        obj = MonitoringReport.model_validate(parsed)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise MLMonitoringPersistenceError(f"Invalid MonitoringReport JSON: {exc}") from exc
    d = obj.model_dump(mode="python")
    expected = compute_monitoring_sha256(
        {k: v for k, v in d.items() if k != "report_checksum_sha256"}
    )
    if expected != obj.report_checksum_sha256:
        raise MLMonitoringPersistenceError("MonitoringReport SHA-256 verification failed.")
    return obj
