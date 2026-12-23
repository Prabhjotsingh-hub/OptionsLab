"""Unit tests for Phase 11.5 advanced contracts, guards, resource limits, and AST purity."""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from ml.forecasting import (
    MAX_EXACT_KRR_SAMPLES,
    DecisionTreeNodeRecord,
    ForecastCausalityError,
    ForecastFitError,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastSchemaMismatchError,
    KernelRidgePayload,
    fit_forecast_model,
    predict_forecast_series,
)
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification, TargetUnit
from tests.unit.test_ml_forecasting_linear_and_vol import _make_sample_2d

_ROOT = Path(__file__).resolve().parents[2]


class TestAdvancedModelContractsAndGuards:
    def test_hyperparameter_bounds_and_task_compatibility_guards(self) -> None:
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        spec_dir = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p")
        )

        # Classification estimator cannot predict LOG_RETURN
        with pytest.raises(ValidationError, match="BINARY_CLASS"):
            ForecastModelConfig(
                model_id="bad_gbdt_c",
                model_family=ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p",),
            )

        # Regression / Kernel Ridge estimator cannot predict BINARY_CLASS
        for fam in (
            ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
            ForecastModelFamily.EXTRA_TREES_REGRESSOR,
            ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
            ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
        ):
            with pytest.raises(ValidationError, match="cannot predict BINARY_CLASS"):
                ForecastModelConfig(
                    model_id=f"bad_{fam.value.lower()}",
                    model_family=fam,
                    target_spec=spec_dir,
                    feature_ids=("ret_log_1p",),
                )

        # Hyperparameter ranges enforced strictly
        with pytest.raises(ValidationError, match="max_depth"):
            ForecastModelConfig(
                model_id="bad_depth",
                model_family=ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p",),
                max_depth=25,
            )
        with pytest.raises(ValidationError, match="learning_rate"):
            ForecastModelConfig(
                model_id="bad_lr",
                model_family=ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p",),
                learning_rate=0.0,
            )
        with pytest.raises(ValidationError, match="kernel_gamma"):
            ForecastModelConfig(
                model_id="bad_gamma",
                model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p",),
                kernel_gamma=-0.5,
            )

    def test_tree_node_and_kernel_payload_structural_invariants(self) -> None:
        # Leaf node with split feature forbidden
        with pytest.raises(ValidationError, match="Leaf node"):
            DecisionTreeNodeRecord(
                node_index=0,
                feature_index=0,
                threshold=0.5,
                left_child=None,
                right_child=None,
                value=0.1,
                sample_count=10,
            )

        # Mismatched support vector dimensions rejected
        with pytest.raises(ValidationError, match="Inconsistent feature dimensions"):
            KernelRidgePayload(
                support_vectors_z=((0.1, 0.2), (0.3,)),
                dual_weights=(0.1, -0.1),
                target_mean=0.0,
                kernel_gamma=0.5,
                ridge_alpha=1.0,
                gram_condition_number=2.0,
            )

    def test_krr_resource_cap_schema_mismatch_and_causal_cutoff(self) -> None:
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg_krr = ForecastModelConfig(
            model_id="krr_guard",
            model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            min_training_samples=10,
        )
        # Exceeding MAX_EXACT_KRR_SAMPLES blocked cleanly before allocation
        samples = [
            _make_sample_2d(
                i, ret_1p=0.001 * (i % 7), vol_20p=0.12 + 0.002 * (i % 5), target_val=0.01
            )
            for i in range(15)
        ]
        oversized = samples * ((MAX_EXACT_KRR_SAMPLES // len(samples)) + 2)
        with pytest.raises(ForecastFitError, match=r"MAX_EXACT_KRR_SAMPLES|resource guard"):
            fit_forecast_model(oversized, config=cfg_krr)

        # Causal cutoff and feature dimension/version mismatch
        art = fit_forecast_model(samples[:12], config=cfg_krr)
        with pytest.raises(ForecastCausalityError, match="must postdate"):
            predict_forecast_series(art, [samples[11].feature_vector])

        bad_fv = samples[14].feature_vector.model_copy(
            update={
                "observations": (samples[14].feature_vector.observations[0],),
            }
        )
        with pytest.raises(ForecastSchemaMismatchError, match="missing"):
            predict_forecast_series(art, [bad_fv])

        # Single-class rejected on GBDT/RF classifiers
        spec_dir = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p")
        )
        single_cls = [
            _make_sample_2d(
                i,
                ret_1p=0.001 * i,
                vol_20p=0.10 + 0.003 * i,
                target_val=1.0,
                unit=TargetUnit.BINARY_CLASS,
                target_id="fwd_dir_up_1p",
            )
            for i in range(15)
        ]
        for fam in (
            ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
            ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
        ):
            cfg_c = ForecastModelConfig(
                model_id=f"c_{fam.value.lower()}",
                model_family=fam,
                target_spec=spec_dir,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=10,
                n_estimators=10,
            )
            with pytest.raises(ForecastFitError, match="both classes"):
                fit_forecast_model(single_cls, config=cfg_c)

        # Ensure Phase 11.4+11.5 package remains strictly numpy-only (zero sklearn/scipy/pandas)
        forbidden = {"scipy", "sklearn", "pandas", "torch", "lightgbm", "xgboost"}
        for py_file in sorted((_ROOT / "ml/forecasting").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden, (
                            f"{alias.name} in {py_file}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden, f"{node.module} in {py_file}"
                elif isinstance(node, ast.Attribute):
                    assert not (
                        node.attr == "now"
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "datetime"
                    ), f"Forbidden datetime.now() in {py_file}"
        _ = timedelta(days=1)
