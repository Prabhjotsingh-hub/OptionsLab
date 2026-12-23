"""Unit tests for binary classification calibration (Identity, Platt, Isotonic, Selection)."""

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
    CalibrationSelectionCriterion,
    CalibrationValidationError,
    ClassificationCalibrationMethod,
    apply_classification_calibration_batch,
    apply_classification_calibration_step,
    compute_calibration_sha256,
    compute_classification_calibration_metrics,
    fit_classification_calibrator,
    load_classification_calibrator_json,
    select_classification_calibrator,
    serialize_classification_calibrator_json,
)
from ml.forecasting import FittedForecastModelMetadata, ForecastModelFamily
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification, TargetUnit


def _cls_model_meta() -> FittedForecastModelMetadata:
    t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
    return FittedForecastModelMetadata(
        artifact_id="fc_logistic_regression_" + "b" * 16,
        model_id="m_dir",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        model_version="1.0.0",
        canonical_instrument_id="NSE_EQ|NIFTY_50",
        target_id=spec.target_id,
        target_version=spec.version,
        target_unit=TargetUnit.BINARY_CLASS,
        feature_ids=("ret_log_1p",),
        feature_versions={"ret_log_1p": "1.0.0"},
        training_start_utc=t0,
        training_cutoff_utc=t0 + timedelta(days=40),
        training_max_label_available_at_utc=t0 + timedelta(days=40),
        training_sample_count=40,
        artifact_checksum_sha256="c" * 64,
    )


def _cls_part_meta(
    meta: FittedForecastModelMetadata,
    *,
    role: CalibrationPartitionRole = CalibrationPartitionRole.CALIBRATION_FIT,
    day_offset: int = 41,
    n: int = 120,
    pos: int = 60,
) -> CalibrationPartitionMetadata:
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
    c_start = meta.training_cutoff_utc + timedelta(days=day_offset - 40)
    c_end = c_start + timedelta(days=30)
    return CalibrationPartitionMetadata(
        partition_id=f"part_{role.value.lower()}_{day_offset}",
        role=role,
        canonical_instrument_id=meta.canonical_instrument_id,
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
        positive_count=pos,
        negative_count=n - pos,
        partition_checksum_sha256=compute_calibration_sha256(
            {"pid": role.value, "off": day_offset, "n": n}
        ),
    )


class TestClassificationCalibrators:
    def test_platt_detects_and_fixes_deliberately_overconfident_biased_classifier(self) -> None:
        rng = np.random.Generator(np.random.PCG64(101))
        meta = _cls_model_meta()

        def _gen(n_items: int) -> tuple[list[float], list[float]]:
            z_true = rng.normal(0.0, 1.2, size=n_items)
            p_true = 1.0 / (1.0 + np.exp(-z_true))
            y = rng.binomial(1, p_true).astype(np.float64)
            # Systematically distorted model: overconfident slope=2.8 and shifted +0.9
            p_bad = 1.0 / (1.0 + np.exp(-(2.8 * z_true + 0.9)))
            return p_bad.tolist(), y.tolist()

        fit_p, fit_y = _gen(240)
        eval_p, eval_y = _gen(240)

        p_meta = _cls_part_meta(meta, n=240, pos=round(sum(fit_y)))
        id_cal = fit_classification_calibrator(
            raw_probabilities=fit_p,
            true_labels=fit_y,
            model_metadata=meta,
            partition_metadata=p_meta,
            method=ClassificationCalibrationMethod.IDENTITY,
        )
        platt_cal = fit_classification_calibrator(
            raw_probabilities=fit_p,
            true_labels=fit_y,
            model_metadata=meta,
            partition_metadata=p_meta,
            method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        )
        assert platt_cal.status == CalibrationAvailabilityStatus.AVAILABLE
        assert platt_cal.sigmoid_params is not None
        assert platt_cal.sigmoid_params.converged is True
        # True inverse of (2.8*z + 0.9) has slope ~ 1/2.8 ~= 0.357, negative intercept
        assert 0.2 <= platt_cal.sigmoid_params.slope_a <= 0.65
        assert platt_cal.sigmoid_params.intercept_b < -0.1

        raw_eval = compute_classification_calibration_metrics(eval_p, eval_y)
        # Raw model is clearly flagged miscalibrated (slope << 1, large negative intercept)
        assert raw_eval.calibration_slope is not None and raw_eval.calibration_slope < 0.6

        # Identity preserves exact probabilities
        id_probs = apply_classification_calibration_batch(id_cal, eval_p)
        assert list(id_probs) == eval_p

        platt_probs = apply_classification_calibration_batch(platt_cal, eval_p)
        cal_eval = compute_classification_calibration_metrics(platt_probs, eval_y)
        assert cal_eval.log_loss < raw_eval.log_loss
        assert cal_eval.brier_score < raw_eval.brier_score
        assert cal_eval.expected_calibration_error < raw_eval.expected_calibration_error
        assert all(1e-6 <= p <= 1.0 - 1e-6 for p in platt_probs)

        # Extreme boundaries don't produce NaN/Inf
        for edge in (0.0, 1.0, 1e-12, 1.0 - 1e-12):
            val, st, _ = apply_classification_calibration_step(platt_cal, edge)
            assert st == CalibrationAvailabilityStatus.AVAILABLE
            assert val is not None and math.isfinite(val) and 0.0 < val < 1.0

        # JSON serialization round-trip & tamper detection
        raw_json = serialize_classification_calibrator_json(platt_cal)
        reloaded = load_classification_calibrator_json(raw_json)
        assert reloaded == platt_cal
        with pytest.raises(CalibrationPersistenceError):
            load_classification_calibrator_json(
                raw_json.replace(platt_cal.artifact_checksum_sha256, "0" * 64)
            )

    def test_isotonic_pav_monotonic_ties_order_invariance_and_roundtrip(self) -> None:
        rng = np.random.Generator(np.random.PCG64(77))
        meta = _cls_model_meta()

        # Piece-wise nonlinear distortion with exact repeated scores to test tie pooling
        grid_scores = np.repeat(np.linspace(0.05, 0.95, 19), 15)
        true_probs = np.clip(0.15 + 0.7 * (grid_scores**2), 0.05, 0.95)
        ys = rng.binomial(1, true_probs).astype(np.float64)

        p_meta = _cls_part_meta(meta, n=int(grid_scores.size), pos=int(np.sum(ys)))
        iso = fit_classification_calibrator(
            raw_probabilities=grid_scores.tolist(),
            true_labels=ys.tolist(),
            model_metadata=meta,
            partition_metadata=p_meta,
            method=ClassificationCalibrationMethod.ISOTONIC_PAV,
        )
        assert iso.status == CalibrationAvailabilityStatus.AVAILABLE
        assert iso.isotonic_params is not None

        # Permutation invariance when same tie pairs appear in shuffled order
        perm = rng.permutation(grid_scores.size)
        iso_shuf = fit_classification_calibrator(
            raw_probabilities=grid_scores[perm].tolist(),
            true_labels=ys[perm].tolist(),
            model_metadata=meta,
            partition_metadata=p_meta,
            method=ClassificationCalibrationMethod.ISOTONIC_PAV,
        )
        assert iso_shuf.isotonic_params == iso.isotonic_params

        # Strict monotonicity across dense score sweep [0.0, 1.0]
        dense = np.linspace(0.0, 1.0, 101).tolist()
        mapped = apply_classification_calibration_batch(iso, dense)
        assert all(mapped[i] <= mapped[i + 1] + 1e-15 for i in range(len(mapped) - 1))
        assert all(0.0 < p < 1.0 for p in mapped)

        # Tied inputs map identically
        v1, _, _ = apply_classification_calibration_step(iso, 0.50)
        v2, _, _ = apply_classification_calibration_step(iso, 0.50)
        assert v1 == v2

        raw_json = serialize_classification_calibrator_json(iso)
        assert load_classification_calibrator_json(raw_json) == iso

    def test_insufficient_single_class_rare_class_and_degenerate_handling(self) -> None:
        meta = _cls_model_meta()
        p_small = _cls_part_meta(meta, n=10, pos=5)
        res_small = fit_classification_calibrator(
            raw_probabilities=[0.1 * i for i in range(1, 10)] + [0.95],
            true_labels=[0.0] * 5 + [1.0] * 5,
            model_metadata=meta,
            partition_metadata=p_small,
            method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        )
        assert res_small.status == CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA
        assert res_small.sigmoid_params is None
        val, st, _ = apply_classification_calibration_step(res_small, 0.5)
        assert val is None and st == CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA

        # Single class
        p_single = _cls_part_meta(meta, n=30, pos=30)
        res_single = fit_classification_calibrator(
            raw_probabilities=[0.1 + 0.02 * i for i in range(30)],
            true_labels=[1.0] * 30,
            model_metadata=meta,
            partition_metadata=p_single,
            method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        )
        assert res_single.status == CalibrationAvailabilityStatus.UNAVAILABLE_SINGLE_CLASS

        # Rare minority class (< 5 positives)
        p_rare = _cls_part_meta(meta, n=30, pos=2)
        res_rare = fit_classification_calibrator(
            raw_probabilities=[0.1 + 0.02 * i for i in range(30)],
            true_labels=[1.0, 1.0] + [0.0] * 28,
            model_metadata=meta,
            partition_metadata=p_rare,
            method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        )
        assert res_rare.status == CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA

        # Degenerate constant scores
        p_const = _cls_part_meta(meta, n=30, pos=15)
        res_const = fit_classification_calibrator(
            raw_probabilities=[0.5] * 30,
            true_labels=[0.0] * 15 + [1.0] * 15,
            model_metadata=meta,
            partition_metadata=p_const,
            method=ClassificationCalibrationMethod.SIGMOID_PLATT,
        )
        assert res_const.status == CalibrationAvailabilityStatus.UNAVAILABLE_DEGENERATE_SCORES

        # Isotonic rejected cleanly below N=60 threshold
        res_iso_small = fit_classification_calibrator(
            raw_probabilities=[0.1 + 0.02 * i for i in range(30)],
            true_labels=[0.0] * 15 + [1.0] * 15,
            model_metadata=meta,
            partition_metadata=p_const,
            method=ClassificationCalibrationMethod.ISOTONIC_PAV,
        )
        assert res_iso_small.status == CalibrationAvailabilityStatus.UNAVAILABLE_INSUFFICIENT_DATA

        # Mismatched partition_metadata.sample_count rejected loudly
        with pytest.raises(CalibrationValidationError, match="sample_count"):
            fit_classification_calibrator(
                raw_probabilities=[0.5, 0.5],
                true_labels=[0.0, 1.0],
                model_metadata=meta,
                partition_metadata=p_const,
                method=ClassificationCalibrationMethod.IDENTITY,
            )

        # Wrong target unit rejected loudly
        bad_meta = meta.model_copy(update={"target_unit": TargetUnit.LOG_RETURN})
        with pytest.raises(CalibrationSchemaMismatchError):
            fit_classification_calibrator(
                raw_probabilities=[0.5],
                true_labels=[1.0],
                model_metadata=bad_meta,
                partition_metadata=p_const,
                method=ClassificationCalibrationMethod.IDENTITY,
            )

    def test_chronological_calibrator_selection_identity_and_miscalibration(self) -> None:
        meta = _cls_model_meta()

        # Construct exact population-calibrated CAL_SELECT data (zero sampling fluctuation)
        levels = [0.2, 0.4, 0.6, 0.8]
        p_fit: list[float] = []
        y_fit: list[float] = []
        p_sel: list[float] = []
        y_sel: list[float] = []
        for p_lvl in levels:
            k_pos = round(p_lvl * 30)
            p_fit.extend([p_lvl] * 30)
            y_fit.extend([1.0] * k_pos + [0.0] * (30 - k_pos))
            p_sel.extend([p_lvl] * 30)
            y_sel.extend([1.0] * k_pos + [0.0] * (30 - k_pos))

        fit_meta = _cls_part_meta(
            meta,
            role=CalibrationPartitionRole.CALIBRATION_FIT,
            day_offset=41,
            n=len(p_fit),
            pos=round(sum(y_fit)),
        )
        sel_meta = _cls_part_meta(
            meta,
            role=CalibrationPartitionRole.CALIBRATION_SELECT,
            day_offset=75,
            n=len(p_sel),
            pos=round(sum(y_sel)),
        )
        sel = select_classification_calibrator(
            fit_raw_probabilities=p_fit,
            fit_true_labels=y_fit,
            fit_partition_metadata=fit_meta,
            select_raw_probabilities=p_sel,
            select_true_labels=y_sel,
            select_partition_metadata=sel_meta,
            model_metadata=meta,
            selection_criterion=CalibrationSelectionCriterion.LOG_LOSS,
            min_improvement_threshold=1e-3,
        )
        assert sel.winning_method == ClassificationCalibrationMethod.IDENTITY
        assert sel.identity_retained is True

        # Now deliberately miscalibrate raw scores (shifted/overconfident): Platt beats Identity!
        p_bad_fit = [1.0 / (1.0 + math.exp(-(2.5 * math.log(p / (1.0 - p)) + 0.8))) for p in p_fit]
        p_bad_sel = [1.0 / (1.0 + math.exp(-(2.5 * math.log(p / (1.0 - p)) + 0.8))) for p in p_sel]
        sel_bad = select_classification_calibrator(
            fit_raw_probabilities=p_bad_fit,
            fit_true_labels=y_fit,
            fit_partition_metadata=fit_meta,
            select_raw_probabilities=p_bad_sel,
            select_true_labels=y_sel,
            select_partition_metadata=sel_meta,
            model_metadata=meta,
            selection_criterion=CalibrationSelectionCriterion.LOG_LOSS,
            min_improvement_threshold=1e-3,
        )
        assert sel_bad.winning_method != ClassificationCalibrationMethod.IDENTITY
        assert sel_bad.identity_retained is False

        # Overlapping CAL_FIT & CAL_SELECT rejected loudly!
        overlap_meta = _cls_part_meta(
            meta,
            role=CalibrationPartitionRole.CALIBRATION_SELECT,
            day_offset=45,
            n=len(p_sel),
            pos=round(sum(y_sel)),
        )
        with pytest.raises(CalibrationCausalityError, match="CALIBRATION_SELECT start precedes"):
            select_classification_calibrator(
                fit_raw_probabilities=p_fit,
                fit_true_labels=y_fit,
                fit_partition_metadata=fit_meta,
                select_raw_probabilities=p_sel,
                select_true_labels=y_sel,
                select_partition_metadata=overlap_meta,
                model_metadata=meta,
            )
