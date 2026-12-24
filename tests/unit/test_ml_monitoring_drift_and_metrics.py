"""Unit tests for Phase 11.8 monitoring drift, zero-bin PSI, label gating & alerts."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from market_data.historical.enums import DataOrigin
from ml.calibration.enums import CalibrationAvailabilityStatus, RegressionUncertaintyMethod
from ml.calibration.models import PredictionIntervalOutput
from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.forecasting import ForecastModelFamily, ForecastOutput, ForecastProvenance, ForecastStatus
from ml.monitoring import (
    DriftBinningMethod,
    MLMonitoringCausalityError,
    MLMonitoringCompatibilityError,
    MLMonitoringDataError,
    MLMonitoringPersistenceError,
    MonitoringAlert,
    MonitoringAlertSeverity,
    MonitoringCategory,
    MonitoringObservationInput,
    MonitoringRecommendation,
    MonitoringThresholdConfig,
    compute_psi_from_edges,
    create_monitoring_baseline,
    load_monitoring_baseline_json,
    load_monitoring_report_json,
    query_monitoring_alerts,
    run_offline_monitoring,
    serialize_monitoring_baseline_json,
    serialize_monitoring_report_json,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSpecification,
    TargetUnit,
)

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_mon_obs(
    idx: int,
    *,
    day_offset: int = 0,
    vol_val: float = 0.15,
    ret_val: float = 0.005,
    pred_val: float = 0.16,
    target_val: float | None = 0.16,
    feature_version: str = "1.0.0",
    model_version_id: str = "v1.0.0",
    horizon_days: int = 5,
    label_delay_days: int = 2,
    unit: TargetUnit = TargetUnit.ANNUALIZED_VOLATILITY,
    target_name: str = "fwd_rv_ann_5p",
    cal_prob: float | None = None,
    with_interval: bool = True,
    interval_width: float = 0.08,
    status: ForecastStatus = ForecastStatus.VALID,
) -> MonitoringObservationInput:
    obs_ts = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=day_offset + idx)
    avail_ts = obs_ts + timedelta(minutes=30)
    issue_ts = obs_ts + timedelta(hours=1)
    t_end = obs_ts + timedelta(days=label_delay_days)
    lbl_avail = t_end + timedelta(hours=1)

    f_prov = FeatureProvenance(
        source_dataset_ids=("synth_mon",),
        source_names=("SYNTHETIC",),
        source_data_origins=(DataOrigin.SYNTHETIC,),
        source_record_count=1,
        earliest_observation_utc=obs_ts,
        latest_observation_utc=obs_ts,
        max_available_at_utc=avail_ts,
        is_synthetic_source=True,
        input_checksum_sha256="a" * 64,
    )
    o_vol = FeatureObservation(
        feature_id="vol_realized_ann_20p",
        version=feature_version,
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=vol_val,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=FeatureObservationStatus.VALID,
        provenance=f_prov,
    )
    o_ret = FeatureObservation(
        feature_id="ret_log_1p",
        version=feature_version,
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=ret_val,
        unit=FeatureUnit.LOG_RETURN,
        status=FeatureObservationStatus.VALID,
        provenance=f_prov,
    )
    fv = FeatureVector(
        canonical_instrument_id=_NIFTY_ID,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        observations=(o_vol, o_ret),
    )
    out = ForecastOutput(
        canonical_instrument_id=_NIFTY_ID,
        target_id=target_name,
        target_version="1.0.0",
        horizon_bars=horizon_days,
        issue_timestamp_utc=issue_ts,
        feature_availability_cutoff_utc=avail_ts,
        model_id="m_mon",
        model_family=(
            ForecastModelFamily.LOGISTIC_REGRESSION
            if unit == TargetUnit.BINARY_CLASS
            else ForecastModelFamily.RIDGE_REGRESSION
        ),
        model_version="1.0.0",
        artifact_id="art_mon",
        status=status,
        point_prediction=pred_val if status == ForecastStatus.VALID else None,
        prediction_unit=unit,
        provenance=ForecastProvenance(
            input_feature_versions={
                "vol_realized_ann_20p": feature_version,
                "ret_log_1p": feature_version,
            },
            training_start_utc=datetime(2023, 10, 1, tzinfo=UTC),
            training_cutoff_utc=datetime(2023, 12, 31, tzinfo=UTC),
            model_artifact_id="art_mon",
        ),
    )
    iv = (
        PredictionIntervalOutput(
            nominal_coverage=0.90,
            point_prediction=pred_val,
            lower_bound=pred_val - 0.5 * interval_width,
            upper_bound=pred_val + 0.5 * interval_width,
            interval_width=interval_width,
            requires_central_containment=True,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            calibration_artifact_id="iv_mon",
            model_id="m_mon",
            model_version="1.0.0",
            target_id=target_name,
            target_version="1.0.0",
            horizon_bars=horizon_days,
            prediction_unit=unit,
            calibration_start_utc=datetime(2023, 11, 1, tzinfo=UTC),
            calibration_end_utc=datetime(2023, 12, 31, tzinfo=UTC),
            calibration_sample_count=30,
            status=CalibrationAvailabilityStatus.AVAILABLE,
            assumptions_disclosure="Synthetic monitoring interval fixture.",
        )
        if with_interval and unit != TargetUnit.BINARY_CLASS
        else None
    )
    tgt = (
        TargetObservation(
            target_id=target_name,
            version="1.0.0",
            canonical_instrument_id=_NIFTY_ID,
            observation_timestamp_utc=obs_ts,
            issue_timestamp_utc=issue_ts,
            target_start_utc=obs_ts + timedelta(days=1),
            target_end_utc=t_end,
            label_available_at_utc=lbl_avail,
            value=target_val,
            unit=unit,
            status=TargetObservationStatus.VALID,
            provenance=TargetProvenance(
                source_dataset_ids=("synth_mon",),
                source_names=("SYNTHETIC",),
                source_record_count=2,
                is_synthetic_source=True,
                corporate_action_policy_checked=True,
                input_checksum_sha256="b" * 64,
            ),
        )
        if target_val is not None
        else None
    )
    return MonitoringObservationInput(
        observation_id=f"obs_{day_offset + idx:04d}",
        model_id="m_mon",
        model_version_id=model_version_id,
        target_id=target_name,
        target_version="1.0.0",
        horizon_bars=horizon_days,
        feature_vector=fv,
        forecast_output=out,
        calibrated_probability=cal_prob,
        prediction_interval=iv,
        target_observation=tgt,
    )


class TestMonitoringDriftPerformanceCalibrationAndGuards:
    def test_psi_zero_count_bin_smoothing_and_compatibility_guards(self) -> None:
        # Equal uniform 2 bins: edge at 0.5; current falls completely in bin 1 -> zero bin smoothed
        psi, z_cnt = compute_psi_from_edges(
            reference_proportions=(0.5, 0.5),
            current_values=[0.8, 0.9, 0.7, 0.6],
            interior_edges=(0.5,),
            eps=1e-4,
        )
        assert z_cnt == 1
        assert math.isfinite(psi) and psi > 0.25

        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
        with pytest.raises(MLMonitoringDataError, match="empty reference window"):
            create_monitoring_baseline(
                baseline_id="empty_b",
                baseline_version="1.0.0",
                model_id="m_mon",
                model_version_id="v1.0.0",
                target_spec=spec,
                feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
                reference_observations=[],
            )

        ref = [
            _make_mon_obs(i, vol_val=0.14 + 0.005 * (i % 6), pred_val=0.15, target_val=0.155)
            for i in range(25)
        ]
        base = create_monitoring_baseline(
            baseline_id="base_v1",
            baseline_version="1.0.0",
            model_id="m_mon",
            model_version_id="v1.0.0",
            target_spec=spec,
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            reference_observations=ref,
            binning_method=DriftBinningMethod.QUANTILE_REFERENCE,
        )
        raw_b = serialize_monitoring_baseline_json(base)
        assert (
            load_monitoring_baseline_json(raw_b).baseline_checksum_sha256
            == base.baseline_checksum_sha256
        )
        with pytest.raises(MLMonitoringPersistenceError):
            load_monitoring_baseline_json(raw_b.replace("base_v1", "base_tampered", 1))

        # Reject incompatible feature versions & horizons
        bad_feat = [_make_mon_obs(0, day_offset=30, feature_version="2.0.0")]
        with pytest.raises(MLMonitoringCompatibilityError, match="version"):
            run_offline_monitoring(
                report_id="rep_bad_fv",
                baseline=base,
                observations=bad_feat,
                evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
            )
        bad_hor = [_make_mon_obs(0, day_offset=30, horizon_days=10)]
        with pytest.raises(MLMonitoringCompatibilityError, match="horizon"):
            run_offline_monitoring(
                report_id="rep_bad_h",
                baseline=base,
                observations=bad_hor,
                evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
            )

        # Insufficient current observations cleanly flagged as INSUFFICIENT_DATA (never crashes)
        small = [_make_mon_obs(i, day_offset=30) for i in range(5)]
        rep_small = run_offline_monitoring(
            report_id="rep_small",
            baseline=base,
            observations=small,
            evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
        )
        assert rep_small.feature_drift.overall_status == MonitoringAlertSeverity.INSUFFICIENT_DATA
        assert rep_small.performance.status == MonitoringAlertSeverity.INSUFFICIENT_DATA

    def test_premature_labels_excluded_while_drift_perf_and_uncertainty_alert(self) -> None:
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p"))
        ref = [
            _make_mon_obs(
                i,
                vol_val=0.14 + 0.004 * (i % 6),
                ret_val=0.002 * ((i % 5) - 2),
                pred_val=0.15 + 0.001 * (i % 4),
                target_val=0.152 + 0.001 * (i % 4),
            )
            for i in range(30)
        ]
        base = create_monitoring_baseline(
            baseline_id="base_drift",
            baseline_version="1.0.0",
            model_id="m_mon",
            model_version_id="v1.0.0",
            target_spec=spec,
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            reference_observations=ref,
        )

        # Shifted features + degraded error + tight interval; last 5 unreleased at as_of!
        as_of = datetime(2024, 3, 5, 12, 0, tzinfo=UTC)
        cur = [
            _make_mon_obs(
                i,
                day_offset=35,
                vol_val=0.42 + 0.01 * (i % 4),  # severe upward vol shift
                ret_val=-0.04 + 0.001 * (i % 3),
                pred_val=0.15,
                target_val=0.38,  # large error -> outside [0.11, 0.19] interval!
                label_delay_days=(2 if i < 22 else 20),  # i>=22 unreleased at as_of!
                interval_width=0.08,
            )
            for i in range(27)
        ]
        rep = run_offline_monitoring(
            report_id="rep_alerts",
            baseline=base,
            observations=cur,
            evaluation_as_of_utc=as_of,
        )
        # Premature labels excluded rather than evaluated early!
        assert rep.performance.labeled_sample_count == 22
        assert rep.performance.premature_labels_excluded_count == 5
        assert rep.overall_status == MonitoringAlertSeverity.CRITICAL
        assert all(not a.automatically_mutates_lifecycle for a in rep.alerts)
        drift_alerts = query_monitoring_alerts(rep, category=MonitoringCategory.FEATURE_DRIFT)
        perf_alerts = query_monitoring_alerts(
            rep, category=MonitoringCategory.PERFORMANCE_DEGRADATION
        )
        unc_alerts = query_monitoring_alerts(
            rep, category=MonitoringCategory.UNCERTAINTY_DEGRADATION
        )
        assert len(drift_alerts) >= 1
        assert len(perf_alerts) == 1
        assert len(unc_alerts) == 1

        raw_rep = serialize_monitoring_report_json(rep)
        assert (
            load_monitoring_report_json(raw_rep).report_checksum_sha256
            == rep.report_checksum_sha256
        )
        with pytest.raises(MLMonitoringPersistenceError):
            load_monitoring_report_json(raw_rep.replace("rep_alerts", "rep_tampered", 1))

        # Lookahead batch observation exceeding evaluation_as_of_utc raises causality error
        with pytest.raises(MLMonitoringCausalityError, match="exceeds evaluation_as_of_utc"):
            run_offline_monitoring(
                report_id="rep_future",
                baseline=base,
                observations=cur,
                evaluation_as_of_utc=datetime(2024, 1, 20, tzinfo=UTC),
            )

        # Reject automated mutation flag on alerts directly
        with pytest.raises(Exception, match="never mutate lifecycle"):
            MonitoringAlert(
                alert_id="bad_a",
                category=MonitoringCategory.OPERATIONAL,
                severity=MonitoringAlertSeverity.WARNING,
                metric="x",
                observed_value=1.0,
                threshold=0.5,
                reference_period="a",
                current_period="b",
                sample_count=10,
                model_version="v1.0.0",
                supporting_monitoring_report_id="r1",
                recommended_investigation=MonitoringRecommendation.INVESTIGATE_DATA_PIPELINE,
                automatically_mutates_lifecycle=True,
                description="bad",
            )

    def test_binary_classification_calibration_monitoring_and_thresholds(self) -> None:
        spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
        ref = [
            _make_mon_obs(
                i,
                vol_val=0.14 + 0.005 * (i % 6),
                pred_val=0.80 if i % 2 == 0 else 0.20,
                cal_prob=0.80 if i % 2 == 0 else 0.20,
                target_val=1.0 if i % 2 == 0 else 0.0,
                horizon_days=1,
                unit=TargetUnit.BINARY_CLASS,
                target_name="fwd_dir_up_1p",
            )
            for i in range(25)
        ]
        base = create_monitoring_baseline(
            baseline_id="base_cls",
            baseline_version="1.0.0",
            model_id="m_mon",
            model_version_id="v1.0.0",
            target_spec=spec,
            feature_ids=("vol_realized_ann_20p", "ret_log_1p"),
            reference_observations=ref,
        )
        # Inverted calibration probabilities -> high ECE & Brier triggers CRITICAL calibration alert
        cur = [
            _make_mon_obs(
                i,
                day_offset=30,
                vol_val=0.15 + 0.004 * (i % 6),
                pred_val=0.90 if i % 2 == 0 else 0.10,
                cal_prob=0.90 if i % 2 == 0 else 0.10,
                target_val=0.0 if i % 2 == 0 else 1.0,
                horizon_days=1,
                unit=TargetUnit.BINARY_CLASS,
                target_name="fwd_dir_up_1p",
            )
            for i in range(25)
        ]
        rep = run_offline_monitoring(
            report_id="rep_cls",
            baseline=base,
            observations=cur,
            evaluation_as_of_utc=datetime(2024, 6, 1, tzinfo=UTC),
            threshold_override=MonitoringThresholdConfig(),
        )
        assert rep.calibration.status == MonitoringAlertSeverity.CRITICAL
        assert (rep.calibration.ece or 0.0) > 0.5
        # Verify Audit 1 M-02: every alert metric satisfies observed_value >= threshold
        for alert in rep.alerts:
            assert alert.observed_value >= alert.threshold
            assert alert.automatically_mutates_lifecycle is False
