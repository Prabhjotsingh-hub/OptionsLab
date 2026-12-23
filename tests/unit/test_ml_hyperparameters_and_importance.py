"""Unit tests for Phase 11.5 inner-fold hyperparameter selection & permutation importance."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from backtesting.validation.enums import EmbargoMode
from backtesting.validation.models import EmbargoConfig
from ml.features.enums import FeatureObservationStatus
from ml.forecasting import (
    ForecastCausalityError,
    ForecastEvaluationError,
    ForecastModelConfig,
    ForecastModelFamily,
    HyperparameterMetric,
    HyperparameterSearchGrid,
    compute_permutation_feature_importance,
    compute_training_impurity_importance,
    default_bounded_search_grid,
    fit_forecast_model,
    select_hyperparameters_within_training_fold,
)
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification
from tests.unit.test_ml_forecasting_linear_and_vol import _make_sample_2d


class TestHyperparameterSelectionAndFeatureImportance:
    def test_bounded_grid_validation_and_chronological_inner_selection(self) -> None:
        rng = np.random.default_rng(19)
        samples = [
            _make_sample_2d(
                i,
                ret_1p=float(x1 := rng.uniform(-0.8, 0.8)),
                vol_20p=0.12 + 0.002 * (i % 10),
                target_val=0.03 * (x1 * x1) + float(rng.normal(0.0, 0.002)),
            )
            for i in range(95)
        ]
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        base_krr = ForecastModelConfig(
            model_id="krr_tuned",
            model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            min_training_samples=15,
        )
        grid = default_bounded_search_grid(base_krr)
        assert len(grid.candidates) == 6
        assert grid.selection_metric == HyperparameterMetric.RMSE

        # Invalid metric mismatch rejected
        with pytest.raises(ValidationError, match="classification metric"):
            HyperparameterSearchGrid(
                search_id="bad_m",
                base_config=base_krr,
                candidates=(base_krr,),
                selection_metric=HyperparameterMetric.LOG_LOSS,
            )

        train_part = samples[:75]
        cutoff = train_part[-1].target_observation.label_available_at_utc
        assert cutoff is not None

        res_a = select_hyperparameters_within_training_fold(
            train_part,
            fold_index=0,
            train_start_utc=train_part[0].target_observation.issue_timestamp_utc,
            train_cutoff_utc=cutoff,
            grid=grid,
            embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=1),
        )
        res_b = select_hyperparameters_within_training_fold(
            train_part,
            fold_index=0,
            train_start_utc=train_part[0].target_observation.issue_timestamp_utc,
            train_cutoff_utc=cutoff,
            grid=grid,
            embargo=EmbargoConfig(mode=EmbargoMode.OBSERVATION_COUNT, embargo_observation_count=1),
        )
        assert res_a.tuning_deferred is False
        assert res_a.inner_fold_count >= 1
        assert len(res_a.trials) == len(grid.candidates)
        assert res_a.selection_sha256 == res_b.selection_sha256
        assert res_a.selected_candidate_id == res_b.selected_candidate_id

        # Tuning must cleanly defer when sample count is below min_total_samples_for_tuning
        res_small = select_hyperparameters_within_training_fold(
            samples[:30],
            fold_index=0,
            train_start_utc=samples[0].target_observation.issue_timestamp_utc,
            train_cutoff_utc=samples[29].target_observation.label_available_at_utc,  # type: ignore[arg-type]
            grid=grid,
        )
        assert res_small.tuning_deferred is True
        assert res_small.selected_config == base_krr

        # Post-cutoff training sample leakage rejected strictly
        with pytest.raises(ForecastCausalityError, match="exceeds training cutoff"):
            select_hyperparameters_within_training_fold(
                train_part,
                fold_index=0,
                train_start_utc=train_part[0].target_observation.issue_timestamp_utc,
                train_cutoff_utc=cutoff - timedelta(hours=1),
                grid=grid,
            )

    def test_permutation_importance_identifies_signal_and_forbids_holdout_or_train(self) -> None:
        # Feature 1 (ret_log_1p) drives target; Feature 2 (vol_realized_ann_20p) is pure noise
        rng = np.random.default_rng(55)
        samples = [
            _make_sample_2d(
                i,
                ret_1p=float(sig := rng.uniform(-1.0, 1.0)),
                vol_20p=float(rng.uniform(0.10, 0.30)),
                target_val=0.05 * (sig * sig) + float(rng.normal(0.0, 0.001)),
            )
            for i in range(90)
        ]
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg_rf = ForecastModelConfig(
            model_id="rf_imp",
            model_family=ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            n_estimators=35,
            max_depth=5,
            min_samples_leaf=2,
            max_features_ratio=1.0,
            min_training_samples=20,
        )
        art = fit_forecast_model(samples[:60], config=cfg_rf)

        imp_train = compute_training_impurity_importance(art, fold_index=0)
        assert imp_train.entries[0].feature_id == "ret_log_1p"
        assert imp_train.evaluation_partition_role == "TRAIN"

        val_samples = samples[65:]  # strictly post-cutoff!
        perm_rep = compute_permutation_feature_importance(
            art,
            val_samples,
            evaluation_partition_role="VALIDATION",
            metric=HyperparameterMetric.RMSE,
            n_repeats=6,
            random_seed=42,
            fold_index=0,
        )
        by_fid = {e.feature_id: e for e in perm_rep.entries}
        assert by_fid["ret_log_1p"].rank == 1
        assert by_fid["ret_log_1p"].importance_mean > by_fid["vol_realized_ann_20p"].importance_mean
        assert "not" in perm_rep.non_causal_disclosure.lower()

        # LOCKED_HOLDOUT and TRAIN must raise ForecastCausalityError!
        with pytest.raises(ForecastCausalityError, match="LOCKED_HOLDOUT"):
            compute_permutation_feature_importance(
                art, val_samples, evaluation_partition_role="LOCKED_HOLDOUT"
            )
        with pytest.raises(ForecastCausalityError, match="not TRAIN"):
            compute_permutation_feature_importance(
                art, val_samples, evaluation_partition_role="TRAIN"
            )
        with pytest.raises(ForecastCausalityError, match="not strictly after"):
            compute_permutation_feature_importance(
                art, samples[:15], evaluation_partition_role="VALIDATION"
            )

        # A115-H1: non-VALID/missing feature inside eval_samples must raise (no zero imputation)
        bad_obs = (
            val_samples[0]
            .feature_vector.observations[0]
            .model_copy(
                update={"status": FeatureObservationStatus.WARMUP_INCOMPLETE, "value": None}
            )
        )
        bad_fv = val_samples[0].feature_vector.model_copy(
            update={"observations": (bad_obs, val_samples[0].feature_vector.observations[1])}
        )
        bad_samp = val_samples[0].model_copy(update={"feature_vector": bad_fv})
        with pytest.raises(ForecastEvaluationError, match="non-VALID"):
            compute_permutation_feature_importance(
                art, [bad_samp, *val_samples[1:10]], evaluation_partition_role="VALIDATION"
            )
