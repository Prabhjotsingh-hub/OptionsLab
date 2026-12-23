"""Unit tests for regression uncertainty, coverage, disagreement & chronological splits."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from ml.calibration import (
    CalibrationAvailabilityStatus,
    CalibrationCausalityError,
    CalibrationPartitionMetadata,
    CalibrationPartitionRole,
    CalibrationPersistenceError,
    CalibrationSchemaMismatchError,
    CalibrationValidationError,
    PredictionIntervalOutput,
    RegressionUncertaintyMethod,
    apply_interval_calibration_step,
    compute_calibration_sha256,
    compute_model_disagreement,
    evaluate_uncertainty_intervals,
    fit_interval_calibrator,
    load_interval_calibrator_json,
    serialize_interval_calibrator_json,
    split_chronological_calibration_windows,
    validate_calibration_sample_role,
)
from ml.forecasting import (
    FittedForecastModelMetadata,
    ForecastDataset,
    ForecastModelFamily,
    ForecastOutput,
    ForecastProvenance,
    ForecastStatus,
)
from ml.regimes import (
    CanonicalRegimeLabel,
    RegimeInferenceResult,
    RegimeInferenceStatus,
    RegimeModelFamily,
    RegimeProbabilityVector,
    RegimeProvenance,
)
from ml.targets import (
    DEFAULT_TARGET_CATALOG,
    TargetObservation,
    TargetObservationStatus,
    TargetProvenance,
    TargetSpecification,
    TargetUnit,
)
from tests.unit.test_ml_forecasting_linear_and_vol import _NIFTY_ID, _make_sample_2d


def _reg_model_meta(*, target_id: str = "fwd_log_ret_1p") -> FittedForecastModelMetadata:
    t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve(target_id))
    return FittedForecastModelMetadata(
        artifact_id="fc_ridge_regression_" + "d" * 16,
        model_id="m_reg",
        model_family=ForecastModelFamily.RIDGE_REGRESSION,
        model_version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        target_id=spec.target_id,
        target_version=spec.version,
        target_unit=spec.unit,
        feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
        feature_versions={"ret_log_1p": "1.0.0", "vol_realized_ann_20p": "1.0.0"},
        training_start_utc=t0,
        training_cutoff_utc=t0 + timedelta(days=30),
        training_max_label_available_at_utc=t0 + timedelta(days=30),
        training_sample_count=30,
        artifact_checksum_sha256="e" * 64,
    )


def _reg_part_meta(
    meta: FittedForecastModelMetadata,
    *,
    day_offset: int = 31,
    n: int = 60,
    target_id: str = "fwd_log_ret_1p",
) -> CalibrationPartitionMetadata:
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve(target_id))
    c_start = meta.training_cutoff_utc + timedelta(days=day_offset - 30)
    c_end = c_start + timedelta(days=60)
    return CalibrationPartitionMetadata(
        partition_id=f"part_reg_{day_offset}",
        role=CalibrationPartitionRole.CALIBRATION_FIT,
        canonical_instrument_id=_NIFTY_ID,
        target_spec=spec,
        horizon_bars=spec.horizon_bars,
        feature_ids=meta.feature_ids,
        feature_versions=meta.feature_versions,
        model_id=meta.model_id,
        model_family=meta.model_family,
        model_version=meta.model_version,
        base_artifact_id=meta.artifact_id,
        training_start_utc=meta.training_start_utc,
        training_cutoff_utc=meta.training_cutoff_utc,
        training_max_label_available_at_utc=meta.training_max_label_available_at_utc,
        calibration_start_utc=c_start,
        calibration_end_utc=c_end,
        label_availability_cutoff_utc=c_end,
        sample_count=n,
        partition_checksum_sha256=compute_calibration_sha256({"id": "part_reg", "n": n}),
    )


def _make_raw_out(
    meta: FittedForecastModelMetadata,
    *,
    day: int,
    pred: float | None,
    model_id: str | None = None,
    status: ForecastStatus = ForecastStatus.VALID,
) -> ForecastOutput:
    ts = datetime(2024, 1, 1, 12, 0, tzinfo=UTC) + timedelta(days=day)
    spec = DEFAULT_TARGET_CATALOG.resolve(meta.target_id)
    return ForecastOutput(
        canonical_instrument_id=_NIFTY_ID,
        target_id=meta.target_id,
        target_version=meta.target_version,
        horizon_bars=spec.horizon_bars,
        issue_timestamp_utc=ts,
        feature_availability_cutoff_utc=ts,
        model_id=model_id or meta.model_id,
        model_family=meta.model_family,
        model_version=meta.model_version,
        artifact_id=meta.artifact_id,
        status=status,
        point_prediction=pred if status == ForecastStatus.VALID else None,
        prediction_unit=meta.target_unit,
        provenance=ForecastProvenance(
            input_feature_versions=meta.feature_versions,
            training_start_utc=meta.training_start_utc,
            training_cutoff_utc=meta.training_cutoff_utc,
            model_artifact_id=meta.artifact_id,
        ),
    )


def _make_obs_tgt(meta: FittedForecastModelMetadata, *, day: int, val: float) -> TargetObservation:
    ts = datetime(2024, 1, 1, 12, 0, tzinfo=UTC) + timedelta(days=day)
    spec = DEFAULT_TARGET_CATALOG.resolve(meta.target_id)
    return TargetObservation(
        target_id=meta.target_id,
        version=meta.target_version,
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=ts - timedelta(hours=2),
        issue_timestamp_utc=ts,
        target_start_utc=ts + timedelta(hours=12),
        target_end_utc=ts + timedelta(days=spec.horizon_bars),
        label_available_at_utc=ts + timedelta(days=spec.horizon_bars, hours=2),
        value=val,
        unit=meta.target_unit,
        status=TargetObservationStatus.VALID,
        provenance=TargetProvenance(input_checksum_sha256="f" * 64),
    )


class TestRegressionIntervalCalibrators:
    def test_symmetric_quantile_conformal_and_locally_weighted_oracles(self) -> None:
        meta = _reg_model_meta()
        p_meta = _reg_part_meta(meta, n=40)
        # Known exact nonconformity scores: |res| = 0.01 * k for k=1..40
        preds = [0.0] * 40
        ys = [0.01 * k for k in range(1, 41)]

        # Split conformal at 90%: ceil((40+1)*0.90) = ceil(36.9) = 37 -> 37th smallest score = 0.37
        conf = fit_interval_calibrator(
            raw_predictions=preds,
            true_targets=ys,
            model_metadata=meta,
            partition_metadata=p_meta,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            nominal_coverage=0.90,
        )
        assert conf.status == CalibrationAvailabilityStatus.AVAILABLE
        assert math.isclose(conf.symmetric_half_width or 0.0, 0.37, abs_tol=1e-12)
        assert "exchangeability" in conf.assumptions_disclosure

        raw_out = _make_raw_out(meta, day=100, pred=0.05)
        iv_c, st_c, _ = apply_interval_calibration_step(conf, raw_out)
        assert st_c == CalibrationAvailabilityStatus.AVAILABLE
        assert iv_c is not None
        assert math.isclose(iv_c.lower_bound, 0.05 - 0.37, abs_tol=1e-12)
        assert math.isclose(iv_c.upper_bound, 0.05 + 0.37, abs_tol=1e-12)

        # Asymmetric shifted distribution: quantile interval captures bias without crossing
        rng = np.random.Generator(np.random.PCG64(99))
        asym_res = rng.exponential(scale=0.02, size=80) + 0.01  # strictly positive bias
        p_meta80 = _reg_part_meta(meta, n=80)
        q_cal = fit_interval_calibrator(
            raw_predictions=[0.0] * 80,
            true_targets=asym_res.tolist(),
            model_metadata=meta,
            partition_metadata=p_meta80,
            method=RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE,
            nominal_coverage=0.80,
        )
        assert q_cal.status == CalibrationAvailabilityStatus.AVAILABLE
        assert q_cal.requires_central_containment is False
        assert q_cal.lower_quantile_offset is not None and q_cal.upper_quantile_offset is not None
        assert q_cal.lower_quantile_offset > 0.0  # biased residuals shift interval upward
        assert q_cal.upper_quantile_offset >= q_cal.lower_quantile_offset
        iv_q, _, _ = apply_interval_calibration_step(q_cal, raw_out)
        assert iv_q is not None and iv_q.lower_bound <= iv_q.upper_bound

        # Locally-weighted split conformal adapts width smoothly by causal local scale
        scales = [0.5 if k % 2 == 0 else 2.0 for k in range(40)]
        het_ys = [0.01 * scales[k] * (k + 1) for k in range(40)]
        lw_cal = fit_interval_calibrator(
            raw_predictions=[0.0] * 40,
            true_targets=het_ys,
            model_metadata=meta,
            partition_metadata=p_meta,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_LOCALLY_WEIGHTED,
            nominal_coverage=0.90,
            local_scales=scales,
        )
        iv_calm, _, _ = apply_interval_calibration_step(lw_cal, raw_out, local_scale=0.5)
        iv_stress, _, _ = apply_interval_calibration_step(lw_cal, raw_out, local_scale=2.0)
        assert iv_calm is not None and iv_stress is not None
        assert math.isclose(iv_stress.interval_width, 4.0 * iv_calm.interval_width, rel_tol=1e-9)

        # JSON serialization round-trip & tamper rejection
        raw_json = serialize_interval_calibrator_json(lw_cal)
        assert load_interval_calibrator_json(raw_json) == lw_cal
        with pytest.raises(CalibrationPersistenceError):
            load_interval_calibrator_json(
                raw_json.replace(lw_cal.artifact_checksum_sha256, "1" * 64)
            )

    def test_heavy_tails_degenerate_zero_residuals_insufficient_and_abstained(self) -> None:
        meta = _reg_model_meta()
        p_meta = _reg_part_meta(meta, n=40)

        # Heavy-tailed Student-t synthetic residuals produce finite valid calibrated widths
        rng = np.random.Generator(np.random.PCG64(13))
        heavy = (0.02 * rng.standard_t(df=2.5, size=40)).tolist()
        ht_cal = fit_interval_calibrator(
            raw_predictions=[0.0] * 40,
            true_targets=heavy,
            model_metadata=meta,
            partition_metadata=p_meta,
            method=RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_SYMMETRIC,
            nominal_coverage=0.90,
        )
        assert ht_cal.status == CalibrationAvailabilityStatus.AVAILABLE
        assert ht_cal.symmetric_half_width is not None and math.isfinite(
            ht_cal.symmetric_half_width
        )

        # Degenerate identical zero residuals -> clean zero-width finite bounds (no div-by-zero)
        zero_cal = fit_interval_calibrator(
            raw_predictions=[0.05] * 25,
            true_targets=[0.05] * 25,
            model_metadata=meta,
            partition_metadata=_reg_part_meta(meta, n=25),
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            nominal_coverage=0.90,
        )
        assert zero_cal.status == CalibrationAvailabilityStatus.AVAILABLE
        assert zero_cal.symmetric_half_width == 0.0
        iv_z, _, _ = apply_interval_calibration_step(
            zero_cal, _make_raw_out(meta, day=100, pred=0.05)
        )
        assert iv_z is not None and iv_z.lower_bound == 0.05 and iv_z.upper_bound == 0.05

        # Split conformal when ceil((n+1)*cov) > n (e.g., n=8 for 95% -> rank 9 > 8)
        small_cal = fit_interval_calibrator(
            raw_predictions=[0.0] * 8,
            true_targets=[0.01] * 8,
            model_metadata=meta,
            partition_metadata=_reg_part_meta(meta, n=8),
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            nominal_coverage=0.95,
            min_samples=5,
        )
        assert small_cal.status == CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA

        # Abstained raw output & invalid inputs
        ab_out = _make_raw_out(
            meta, day=100, pred=None, status=ForecastStatus.ABSTAINED_MISSING_FEATURE
        )
        iv_ab, st_ab, _ = apply_interval_calibration_step(zero_cal, ab_out)
        assert iv_ab is None and st_ab == CalibrationAvailabilityStatus.ABSTAINED_RAW_FORECAST

        with pytest.raises(CalibrationValidationError):
            fit_interval_calibrator(
                raw_predictions=[math.nan] * 20,
                true_targets=[0.0] * 20,
                model_metadata=meta,
                partition_metadata=_reg_part_meta(meta, n=20),
                method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            )


class TestCoverageMetricsAndDisagreement:
    def test_winkler_pinball_identity_oracle_and_marginal_masking_conditional_failure(self) -> None:
        meta = _reg_model_meta()
        p_meta = _reg_part_meta(meta, n=30)
        cal = fit_interval_calibrator(
            raw_predictions=[0.0] * 30,
            true_targets=[(-1) ** k * 0.02 for k in range(30)],
            model_metadata=meta,
            partition_metadata=p_meta,
            method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
            nominal_coverage=0.90,
        )

        # Build 30 calm observations (100% covered) and 10 stress observations (only 20% covered)
        ivs: list[PredictionIntervalOutput] = []
        tgts: list[TargetObservation] = []
        regs: list[RegimeInferenceResult] = []
        reg_prov = RegimeProvenance(
            feature_versions={"ret_log_1p": "1.0.0"}, model_artifact_id="reg_m"
        )

        for i in range(40):
            ts = datetime(2024, 1, 1, 12, 0, tzinfo=UTC) + timedelta(days=100 + i)
            is_stress = i >= 30
            y_val = 0.05 if (is_stress and i % 5 != 0) else 0.01
            raw_o = _make_raw_out(meta, day=100 + i, pred=0.0)
            iv, _, _ = apply_interval_calibration_step(cal, raw_o)
            assert iv is not None
            ivs.append(iv)
            tgts.append(_make_obs_tgt(meta, day=100 + i, val=y_val))
            lbl = (
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS
                if is_stress
                else CanonicalRegimeLabel.NORMAL_VOLATILITY
            )
            regs.append(
                RegimeInferenceResult(
                    canonical_instrument_id=_NIFTY_ID,
                    observation_timestamp_utc=ts,
                    inference_timestamp_utc=ts,
                    available_at_utc=ts,
                    model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
                    model_version="1.0.0",
                    artifact_id="reg_m",
                    status=RegimeInferenceStatus.VALID,
                    raw_state_id="1" if is_stress else "0",
                    canonical_state_id=1 if is_stress else 0,
                    canonical_label=lbl,
                    probability_vector=RegimeProbabilityVector(
                        canonical_labels=(
                            CanonicalRegimeLabel.NORMAL_VOLATILITY,
                            CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
                        ),
                        probabilities=(0.1, 0.9) if is_stress else (0.9, 0.1),
                    ),
                    is_forward_filtered=True,
                    provenance=reg_prov,
                )
            )

        summary = evaluate_uncertainty_intervals(
            ivs, tgts, regime_results=regs, min_marginal_samples=10, min_subgroup_samples=10
        )
        # Marginal coverage looks decent (0.80), while STRESS subgroup exposes 0.20!
        assert math.isclose(summary.empirical_coverage or 0.0, 0.80, abs_tol=1e-12)
        stress_sub = next(
            r for r in summary.regime_stratified if r.subgroup_label == "HIGH_VOLATILITY_STRESS"
        )
        assert stress_sub.is_sufficient_sample is True
        assert math.isclose(stress_sub.empirical_coverage or 0.0, 0.20, abs_tol=1e-12)

        # Mathematical identity: S_alpha(l, u; y) == (2 / alpha) * (pinball_lo + pinball_hi)
        alpha = 1.0 - 0.90
        expected_wink = (2.0 / alpha) * (
            (summary.mean_pinball_loss_lower or 0.0) + (summary.mean_pinball_loss_upper or 0.0)
        )
        assert math.isclose(summary.mean_winkler_score or 0.0, expected_wink, rel_tol=1e-12)

        # Undersized subgroup suppresses coverage cleanly
        summary_sup = evaluate_uncertainty_intervals(
            ivs, tgts, regime_results=regs, min_marginal_samples=10, min_subgroup_samples=15
        )
        stress_sup = next(
            r for r in summary_sup.regime_stratified if r.subgroup_label == "HIGH_VOLATILITY_STRESS"
        )
        assert stress_sup.is_sufficient_sample is False
        assert stress_sup.empirical_coverage is None
        assert stress_sup.coverage_error is None

        # Reject backward-smoothed regime input
        bad_regs = [regs[0].model_copy(update={"is_forward_filtered": False}), *regs[1:]]
        with pytest.raises(CalibrationCausalityError, match="backward-smoothed"):
            evaluate_uncertainty_intervals(ivs, tgts, regime_results=bad_regs)

    def test_model_disagreement_identical_vs_divergent_ensemble(self) -> None:
        meta = _reg_model_meta()
        m1 = _make_raw_out(meta, day=100, pred=0.02, model_id="m_1")
        m2 = _make_raw_out(meta, day=100, pred=0.02, model_id="m_2")
        dis_same = compute_model_disagreement([m1, m2])
        assert dis_same.sample_std == 0.0
        assert dis_same.iqr_spread == 0.0
        assert "NOT calibrated predictive uncertainty" in dis_same.disagreement_interpretation_note

        m3 = _make_raw_out(meta, day=100, pred=0.05, model_id="m_3")
        m4 = _make_raw_out(meta, day=100, pred=-0.01, model_id="m_4")
        dis_diff = compute_model_disagreement([m1, m3, m4])
        assert math.isclose(dis_diff.mean_prediction, 0.02, abs_tol=1e-12)
        assert math.isclose(dis_diff.min_max_range, 0.06, abs_tol=1e-12)
        assert dis_diff.sample_std > 0.0

        # Duplicate member rejected
        with pytest.raises(CalibrationValidationError, match="Duplicate"):
            compute_model_disagreement([m1, m1])


class TestChronologicalPartitionsAndLeakageGuards:
    def test_chronological_4way_split_purging_and_holdout_quarantine(self) -> None:
        spec5 = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_5p")
        )
        samples = [
            _make_sample_2d(
                i,
                ret_1p=0.001 * ((i % 7) - 3),
                vol_20p=0.18,
                target_val=0.002 * ((i % 5) - 2),
                unit=TargetUnit.LOG_RETURN,
                target_id="fwd_log_ret_5p",
            )
            for i in range(100)
        ]
        # Shift horizon label_available_at_utc for H=5 overlap purging check
        h5_samples = [
            s.model_copy(
                update={
                    "target_observation": s.target_observation.model_copy(
                        update={
                            "label_available_at_utc": s.target_observation.issue_timestamp_utc
                            + timedelta(days=5)
                        }
                    )
                }
            )
            for s in samples
        ]
        ds = ForecastDataset(
            dataset_id="ds_h5_split",
            canonical_instrument_id=_NIFTY_ID,
            target_spec=spec5,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            samples=tuple(h5_samples),
        )
        holdout_ts = h5_samples[85].target_observation.observation_timestamp_utc
        split = split_chronological_calibration_windows(ds, holdout_start_utc=holdout_ts)

        assert split.holdout_quarantined_count > 0
        assert split.purged_train_count > 0
        tr_ids = {s.sample_id for s in split.train_samples}
        cf_ids = {s.sample_id for s in split.calibration_fit_samples}
        cs_ids = {s.sample_id for s in split.calibration_select_samples}
        ev_ids = {s.sample_id for s in split.final_eval_samples}
        # Strict pairwise disjointness across all partitions
        assert tr_ids.isdisjoint(cf_ids)
        assert tr_ids.isdisjoint(cs_ids)
        assert tr_ids.isdisjoint(ev_ids)
        assert cf_ids.isdisjoint(cs_ids)
        assert cf_ids.isdisjoint(ev_ids)
        assert cs_ids.isdisjoint(ev_ids)
        # Strict label availability <= next partition start
        lbls_tr = [
            s.target_observation.label_available_at_utc
            for s in split.train_samples
            if s.target_observation.label_available_at_utc is not None
        ]
        max_tr_lbl = max(lbls_tr)
        assert max_tr_lbl <= split.calibration_fit_samples[0].target_observation.issue_timestamp_utc

    def test_validate_calibration_sample_role_catches_leakage_and_wrong_identity(self) -> None:
        meta = _reg_model_meta()
        samples = [
            _make_sample_2d(35 + i, ret_1p=0.001, vol_20p=0.15, target_val=0.002) for i in range(10)
        ]
        c_start = samples[0].target_observation.issue_timestamp_utc
        c_end = samples[-1].target_observation.label_available_at_utc or c_start
        assert c_end is not None

        # Future unavailable label rejected
        with pytest.raises(CalibrationCausalityError, match="not yet available"):
            validate_calibration_sample_role(
                samples,
                role=CalibrationPartitionRole.CALIBRATION_FIT,
                model_metadata=meta,
                window_start_utc=c_start,
                window_end_utc=c_end,
                label_availability_cutoff_utc=c_end - timedelta(days=5),
            )

        # Wrong model target rejected
        wrong_meta = meta.model_copy(update={"target_id": "fwd_log_ret_5p"})
        with pytest.raises(CalibrationSchemaMismatchError, match="mismatches"):
            validate_calibration_sample_role(
                samples,
                role=CalibrationPartitionRole.CALIBRATION_FIT,
                model_metadata=wrong_meta,
                window_start_utc=c_start,
                window_end_utc=c_end,
                label_availability_cutoff_utc=c_end,
            )
