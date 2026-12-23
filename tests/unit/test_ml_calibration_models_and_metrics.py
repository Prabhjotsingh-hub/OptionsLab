"""Unit tests for Phase 11.6 calibration contracts, metric oracles & AST purity."""

from __future__ import annotations

import ast
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from ml.calibration import (
    BinningStrategy,
    CalibrationAvailabilityStatus,
    CalibrationCausalityError,
    CalibrationEvaluationError,
    CalibrationPartitionMetadata,
    CalibrationPartitionRole,
    PredictionIntervalOutput,
    RegressionUncertaintyMethod,
    SubgroupCoverageMetrics,
    compare_raw_vs_calibrated,
    compute_calibration_sha256,
    compute_classification_calibration_metrics,
)
from ml.forecasting import ForecastModelFamily
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification

_ROOT = Path(__file__).resolve().parents[2]


def _make_partition_meta(
    *,
    role: CalibrationPartitionRole = CalibrationPartitionRole.CALIBRATION_FIT,
    sample_count: int = 30,
    positive_count: int | None = 15,
    negative_count: int | None = 15,
) -> CalibrationPartitionMetadata:
    spec = TargetSpecification.from_definition(DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p"))
    t0 = datetime(2024, 1, 1, 10, 0, tzinfo=UTC)
    return CalibrationPartitionMetadata(
        partition_id="part_test",
        role=role,
        canonical_instrument_id="NSE_EQ|NIFTY_50",
        target_spec=spec,
        horizon_bars=spec.horizon_bars,
        feature_ids=("ret_log_1p",),
        feature_versions={"ret_log_1p": "1.0.0"},
        model_id="m_cls",
        model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
        model_version="1.0.0",
        base_artifact_id="fc_logistic_regression_" + "a" * 16,
        training_start_utc=t0,
        training_cutoff_utc=t0 + timedelta(days=30),
        training_max_label_available_at_utc=t0 + timedelta(days=30),
        calibration_start_utc=t0 + timedelta(days=31),
        calibration_end_utc=t0 + timedelta(days=60),
        label_availability_cutoff_utc=t0 + timedelta(days=60),
        sample_count=sample_count,
        positive_count=positive_count,
        negative_count=negative_count,
        partition_checksum_sha256=compute_calibration_sha256({"id": "part_test"}),
    )


class TestCalibrationContractsAndGuards:
    def test_partition_metadata_forbids_train_holdout_and_future_overlap(self) -> None:
        with pytest.raises(CalibrationCausalityError, match="cannot be TRAIN"):
            _make_partition_meta(role=CalibrationPartitionRole.TRAIN)
        with pytest.raises(CalibrationCausalityError, match="cannot be LOCKED_HOLDOUT"):
            _make_partition_meta(role=CalibrationPartitionRole.LOCKED_HOLDOUT)

        base = _make_partition_meta()
        with pytest.raises(CalibrationCausalityError, match="training_cutoff_utc"):
            CalibrationPartitionMetadata.model_validate(
                {
                    **base.model_dump(mode="python"),
                    "calibration_start_utc": base.training_cutoff_utc,
                }
            )
        with pytest.raises(CalibrationCausalityError, match="label_availability_cutoff_utc"):
            CalibrationPartitionMetadata.model_validate(
                {
                    **base.model_dump(mode="python"),
                    "label_availability_cutoff_utc": base.calibration_end_utc + timedelta(days=1),
                }
            )

    def test_prediction_interval_bounds_and_suppression_invariants(self) -> None:
        t0 = datetime(2024, 2, 1, 10, 0, tzinfo=UTC)
        with pytest.raises(ValidationError, match="lower_bound"):
            PredictionIntervalOutput(
                nominal_coverage=0.90,
                point_prediction=0.01,
                lower_bound=0.02,
                upper_bound=-0.01,
                interval_width=0.0,
                requires_central_containment=False,
                method=RegressionUncertaintyMethod.CHRONOLOGICAL_RESIDUAL_QUANTILE,
                calibration_artifact_id="cal_1",
                model_id="m_reg",
                model_version="1.0.0",
                target_id="fwd_log_ret_1p",
                target_version="1.0.0",
                horizon_bars=1,
                prediction_unit=DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p").unit,
                calibration_start_utc=t0,
                calibration_end_utc=t0 + timedelta(days=10),
                calibration_sample_count=20,
                status=CalibrationAvailabilityStatus.AVAILABLE,
                assumptions_disclosure="test",
            )

        with pytest.raises(ValidationError, match="Central interval invariant"):
            PredictionIntervalOutput(
                nominal_coverage=0.90,
                point_prediction=0.10,
                lower_bound=-0.02,
                upper_bound=0.02,
                interval_width=0.04,
                requires_central_containment=True,
                method=RegressionUncertaintyMethod.SPLIT_CONFORMAL_SYMMETRIC,
                calibration_artifact_id="cal_1",
                model_id="m_reg",
                model_version="1.0.0",
                target_id="fwd_log_ret_1p",
                target_version="1.0.0",
                horizon_bars=1,
                prediction_unit=DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p").unit,
                calibration_start_utc=t0,
                calibration_end_utc=t0 + timedelta(days=10),
                calibration_sample_count=20,
                status=CalibrationAvailabilityStatus.AVAILABLE,
                assumptions_disclosure="test",
            )

        with pytest.raises(ValidationError, match="suppress empirical_coverage"):
            SubgroupCoverageMetrics(
                subgroup_type="REGIME",
                subgroup_label="HIGH_VOLATILITY_STRESS",
                sample_count=4,
                sufficient_sample_threshold=10,
                is_sufficient_sample=False,
                empirical_coverage=0.25,
            )


class TestClassificationCalibrationMetricsOracles:
    def test_murphy_decomposition_ece_mce_empty_bins_and_boundaries(self) -> None:
        # Discrete probabilities matching bin centers -> exact BS == REL - RES + UNC!
        probs = [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9]
        ys = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        m = compute_classification_calibration_metrics(
            probs, ys, n_bins=5, binning_strategy=BinningStrategy.UNIFORM_WIDTH
        )
        # Hand-computed Brier: 6 misses by 0.1, 2 misses by 0.9 => (0.06 + 1.62) / 8 = 0.21
        assert math.isclose(m.brier_score, 0.21, rel_tol=0.0, abs_tol=1e-12)
        murphy_bs = m.brier_reliability - m.brier_resolution + m.brier_uncertainty
        assert math.isclose(m.brier_score, murphy_bs, rel_tol=0.0, abs_tol=1e-12)
        # Empty interior bins (bins 1, 2, 3 are empty!)
        assert m.non_empty_bin_count == 2
        empty_bins = [b for b in m.reliability_bins if b.sample_count == 0]
        assert len(empty_bins) == 3
        for eb in empty_bins:
            assert eb.mean_predicted_prob is None
            assert eb.empirical_positive_rate is None
            assert eb.abs_calibration_gap is None
        # Bin 0: mean_p=0.1, emp=0.25 -> gap=0.15; Bin 4: mean_p=0.9, emp=0.75 -> gap=0.15
        assert math.isclose(m.expected_calibration_error, 0.15, abs_tol=1e-12)
        assert math.isclose(m.maximum_calibration_error, 0.15, abs_tol=1e-12)
        assert math.isclose(m.positive_class_mean_prob or 0.0, 0.7, abs_tol=1e-12)
        assert math.isclose(m.negative_class_mean_prob or 0.0, 0.3, abs_tol=1e-12)
        assert math.isclose(m.discrimination_slope or 0.0, 0.4, abs_tol=1e-12)

        # Boundary 0.0 / 1.0 + repeated values with quantile strategy
        bm = compute_classification_calibration_metrics(
            [0.0, 0.0, 0.5, 0.5, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            n_bins=4,
            binning_strategy=BinningStrategy.QUANTILE_MASS,
        )
        assert math.isfinite(bm.log_loss)
        assert sum(b.sample_count for b in bm.reliability_bins) == 6

    def test_logistic_recalibration_recovers_miscalibration_and_degeneracy(self) -> None:
        # Population calibrated expectations matching logit(p_true) = -0.6 + 2.0 * z
        rng_logits = [-2.0 + 0.1 * i for i in range(41)]
        p_raw = [1.0 / (1.0 + math.exp(-z)) for z in rng_logits]
        p_true = [1.0 / (1.0 + math.exp(-(-0.6 + 2.0 * z))) for z in rng_logits]
        probs: list[float] = []
        ys: list[float] = []
        for pr, pt in zip(p_raw, p_true, strict=True):
            n_pos = round(pt * 200)
            n_neg = 200 - n_pos
            probs.extend([pr] * 200)
            ys.extend([1.0] * n_pos + [0.0] * n_neg)

        m = compute_classification_calibration_metrics(probs, ys, n_bins=10)
        assert not m.recalibration_degenerate
        assert m.calibration_intercept is not None and m.calibration_slope is not None
        assert math.isclose(m.calibration_intercept, -0.6, abs_tol=0.04)
        assert math.isclose(m.calibration_slope, 2.0, abs_tol=0.06)

        # Degenerate constant scores & single class
        deg_const = compute_classification_calibration_metrics(
            [0.4, 0.4, 0.4, 0.4], [0.0, 1.0, 0.0, 1.0]
        )
        assert deg_const.recalibration_degenerate is True
        assert deg_const.calibration_slope is None
        assert deg_const.calibration_in_the_large_intercept is not None

        deg_single = compute_classification_calibration_metrics([0.2, 0.8], [1.0, 1.0])
        assert deg_single.recalibration_degenerate is True
        assert deg_single.calibration_intercept is None
        assert deg_single.calibration_slope is None
        assert deg_single.brier_skill_score is None

        # Compare helper sanity
        comp = compare_raw_vs_calibrated(
            partition_role=CalibrationPartitionRole.FINAL_EVALUATION,
            raw_probabilities=[0.8, 0.8, 0.2, 0.2],
            calibrated_probabilities=[0.6, 0.6, 0.4, 0.4],
            true_labels=[1.0, 0.0, 1.0, 0.0],
        )
        assert comp.improved_log_loss is True
        assert comp.improved_brier_score is True

    def test_invalid_metric_inputs_rejected_explicitly(self) -> None:
        with pytest.raises(CalibrationEvaluationError):
            compute_classification_calibration_metrics([], [])
        with pytest.raises(CalibrationEvaluationError):
            compute_classification_calibration_metrics([0.5, 0.6], [1.0])
        with pytest.raises(CalibrationEvaluationError):
            compute_classification_calibration_metrics([math.nan, 0.5], [1.0, 0.0])
        with pytest.raises(CalibrationEvaluationError):
            compute_classification_calibration_metrics([1.2, 0.5], [1.0, 0.0])
        with pytest.raises(CalibrationEvaluationError):
            compute_classification_calibration_metrics([0.5, 0.5], [0.5, 0.0])

    def test_calibration_package_ast_purity(self) -> None:
        forbidden_imports = {
            "scipy",
            "sklearn",
            "pandas",
            "matplotlib",
            "requests",
            "urllib",
            "pickle",
        }
        for py_file in sorted((_ROOT / "ml/calibration").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden_imports
                elif isinstance(node, ast.Attribute):
                    assert not (
                        node.attr == "now"
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "datetime"
                    )
