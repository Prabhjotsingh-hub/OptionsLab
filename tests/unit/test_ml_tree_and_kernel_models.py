"""Unit tests & mathematical oracles for tree ensembles (RF, ExtraTrees, GBDT) & KRR."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.forecasting import (
    AlignedTrainingSample,
    ForecastCausalityError,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastStatus,
    RegimeConditioningMode,
    fit_forecast_model,
    predict_forecast_series,
)
from ml.targets import DEFAULT_TARGET_CATALOG, TargetSpecification, TargetUnit
from tests.unit.test_ml_forecasting_linear_and_vol import _make_regime_res, _make_sample_2d


class TestTreeAndKernelNonlinearOracles:
    def test_nonlinear_regression_trees_and_krr_beat_misspecified_linear_synthetic(self) -> None:
        # Pure symmetric U-shaped payoff: zero linear slope, strong nonlinear signal
        rng = np.random.default_rng(123)
        n_total = 110
        x1 = rng.uniform(-1.5, 1.5, size=n_total)
        x2 = rng.uniform(0.05, 0.35, size=n_total)
        # Centered even function y = cos(2*x1) + noise -> zero linear correlation with x1
        y = (
            0.05 * np.cos(2.0 * x1)
            + 0.02 * ((x2 - 0.2) ** 2) * 20.0
            + rng.normal(0.0, 0.002, size=n_total)
        )

        samples = [
            _make_sample_2d(i, ret_1p=float(x1[i]), vol_20p=float(x2[i]), target_val=float(y[i]))
            for i in range(n_total)
        ]
        train = samples[:75]
        test = samples[78:]  # 3-day purged gap for H=1 + lag=1
        y_test = y[78:]
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )

        # Ridge baseline misses symmetric cos(2*x1) nonlinear signal
        cfg_ridge = ForecastModelConfig(
            model_id="ridge",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            ridge_alpha=1.0,
        )
        art_ridge = fit_forecast_model(train, config=cfg_ridge)
        ser_ridge = predict_forecast_series(art_ridge, [s.feature_vector for s in test])
        rmse_ridge = float(
            np.sqrt(
                np.mean(
                    [
                        (float(o.point_prediction or 0.0) - float(yt)) ** 2
                        for o, yt in zip(ser_ridge.outputs, y_test, strict=True)
                    ]
                )
            )
        )

        cfgs = [
            ForecastModelConfig(
                model_id="rf_nl",
                model_family=ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=20,
                random_seed=42,
                n_estimators=40,
                max_depth=5,
                min_samples_leaf=2,
                max_features_ratio=1.0,
            ),
            ForecastModelConfig(
                model_id="et_nl",
                model_family=ForecastModelFamily.EXTRA_TREES_REGRESSOR,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=20,
                random_seed=42,
                n_estimators=40,
                max_depth=5,
                min_samples_leaf=2,
                max_features_ratio=1.0,
            ),
            ForecastModelConfig(
                model_id="gbdt_nl",
                model_family=ForecastModelFamily.GRADIENT_BOOSTED_REGRESSOR,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=20,
                random_seed=42,
                n_estimators=60,
                max_depth=3,
                min_samples_leaf=3,
                learning_rate=0.1,
                early_stopping_validation_fraction=0.2,
                early_stopping_patience=6,
            ),
            ForecastModelConfig(
                model_id="krr_nl",
                model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
                target_spec=spec_ret,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                min_training_samples=20,
                random_seed=42,
                kernel_alpha=0.1,
                kernel_gamma=1.5,
            ),
        ]
        for cfg in cfgs:
            art_a = fit_forecast_model(train, config=cfg)
            art_b = fit_forecast_model(train, config=cfg)
            assert (
                art_a.metadata.artifact_checksum_sha256 == art_b.metadata.artifact_checksum_sha256
            )

            ser_a = predict_forecast_series(art_a, [s.feature_vector for s in test])
            ser_b = predict_forecast_series(art_b, [s.feature_vector for s in test])
            assert ser_a.series_checksum_sha256 == ser_b.series_checksum_sha256

            rmse_adv = float(
                np.sqrt(
                    np.mean(
                        [
                            (float(o.point_prediction or 0.0) - float(yt)) ** 2
                            for o, yt in zip(ser_a.outputs, y_test, strict=True)
                        ]
                    )
                )
            )
            # Every nonlinear model must beat misspecified linear Ridge on U/cos synthetic signal
            assert rmse_adv < 0.65 * rmse_ridge, (
                f"{cfg.model_family.value} failed to learn nonlinear structure"
            )

    def test_kernel_ridge_exact_dual_oracle_match(self) -> None:
        x1 = np.linspace(-1.0, 1.0, 24)
        x2 = np.sin(np.arange(24) * 0.4) * 0.2 + 0.15
        y = np.exp(-x1 * x1) + 0.3 * x2
        samples = [
            _make_sample_2d(i, ret_1p=float(x1[i]), vol_20p=float(x2[i]), target_val=float(y[i]))
            for i in range(24)
        ]
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg = ForecastModelConfig(
            model_id="krr_oracle",
            model_family=ForecastModelFamily.KERNEL_RIDGE_REGRESSION,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            kernel_alpha=0.25,
            kernel_gamma=1.2,
            use_feature_scaling=True,
            min_training_samples=10,
        )
        art = fit_forecast_model(samples[:18], config=cfg)
        assert art.preprocessing is not None and art.kernel_payload is not None

        # Independent closed-form RBF KRR verification
        c = np.asarray(art.preprocessing.centers, dtype=np.float64)
        s = np.asarray(art.preprocessing.scales, dtype=np.float64)
        z_tr = (np.column_stack([x1[:18], x2[:18]]) - c) / s
        y_tr = y[:18]
        diffs = z_tr[:, None, :] - z_tr[None, :, :]
        k_tr = np.exp(-1.2 * np.sum(diffs * diffs, axis=2))
        dual_oracle = np.linalg.solve(k_tr + 0.25 * np.eye(18), y_tr - y_tr.mean())

        np.testing.assert_allclose(art.kernel_payload.dual_weights, dual_oracle, atol=1e-12)

        ser = predict_forecast_series(art, [samp.feature_vector for samp in samples[20:]])
        z_te = (np.column_stack([x1[20:], x2[20:]]) - c) / s
        diff_te = z_te[:, None, :] - z_tr[None, :, :]
        pred_oracle = y_tr.mean() + np.exp(-1.2 * np.sum(diff_te * diff_te, axis=2)) @ dual_oracle
        for out, exp in zip(ser.outputs, pred_oracle, strict=True):
            assert math.isclose(out.point_prediction or 0.0, float(exp), abs_tol=1e-12)

    def test_nonlinear_xor_binary_classification_trees_and_bounds(self) -> None:
        # Quadrant XOR separation: (x1 > 0) XOR (x2 > 0.2)
        rng = np.random.default_rng(77)
        x1 = rng.uniform(-1.0, 1.0, size=100)
        x2 = rng.uniform(0.05, 0.35, size=100)
        y_bin = np.array([1.0 if ((x1[i] > 0.0) != (x2[i] > 0.2)) else 0.0 for i in range(100)])

        samples = [
            _make_sample_2d(
                i,
                ret_1p=float(x1[i]),
                vol_20p=float(x2[i]),
                target_val=float(y_bin[i]),
                unit=TargetUnit.BINARY_CLASS,
                target_id="fwd_dir_up_1p",
            )
            for i in range(100)
        ]
        train, test = samples[:70], samples[73:]
        spec_dir = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p")
        )

        clf_cfgs = [
            ForecastModelConfig(
                model_id="rf_xor",
                model_family=ForecastModelFamily.RANDOM_FOREST_CLASSIFIER,
                target_spec=spec_dir,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                max_features_ratio=1.0,
                min_samples_leaf=2,
                min_training_samples=20,
                n_estimators=35,
                max_depth=4,
            ),
            ForecastModelConfig(
                model_id="et_xor",
                model_family=ForecastModelFamily.EXTRA_TREES_CLASSIFIER,
                target_spec=spec_dir,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                max_features_ratio=1.0,
                min_samples_leaf=2,
                min_training_samples=20,
                n_estimators=35,
                max_depth=5,
            ),
            ForecastModelConfig(
                model_id="gbdt_xor",
                model_family=ForecastModelFamily.GRADIENT_BOOSTED_CLASSIFIER,
                target_spec=spec_dir,
                feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
                max_features_ratio=1.0,
                min_samples_leaf=2,
                min_training_samples=20,
                n_estimators=45,
                max_depth=3,
                learning_rate=0.15,
            ),
        ]
        for cfg in clf_cfgs:
            art = fit_forecast_model(train, config=cfg)
            ser = predict_forecast_series(art, [s.feature_vector for s in test])
            probs = [o.point_prediction or 0.5 for o in ser.outputs]
            assert all(0.0 <= p <= 1.0 for p in probs)
            acc = sum(
                1
                for p, s in zip(probs, test, strict=True)
                if (p >= 0.5) == (s.target_observation.value == 1.0)
            ) / len(test)
            assert acc >= 0.75, f"{cfg.model_family.value} XOR OOS accuracy too low ({acc:.2f})"

    def test_regime_conditioned_tree_and_krr_enforce_forward_filtered_only(self) -> None:
        train: list[AlignedTrainingSample] = []
        for i in range(50):
            x = 0.02 * math.sin(0.5 * i)
            is_hi = i >= 25
            val = (-3.0 if is_hi else 3.0) * abs(x)
            s_raw = _make_sample_2d(i, ret_1p=x, vol_20p=0.25 if is_hi else 0.10, target_val=val)
            rr = _make_regime_res(
                s_raw.feature_vector,
                p_low=0.05 if is_hi else 0.95,
                p_high=0.95 if is_hi else 0.05,
            )
            train.append(s_raw.model_copy(update={"regime_result": rr}))

        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg_rf_reg = ForecastModelConfig(
            model_id="rf_rc",
            model_family=ForecastModelFamily.RANDOM_FOREST_REGRESSOR,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p",),
            n_estimators=20,
            max_depth=3,
            regime_conditioning_mode=RegimeConditioningMode.PROBABILISTIC_MIXTURES,
            min_regime_effective_weight=5.0,
            fallback_on_uncertain_regime=True,
            use_feature_scaling=False,
            min_training_samples=20,
        )
        art_rf = fit_forecast_model(train, config=cfg_rf_reg)
        te_s = _make_sample_2d(55, ret_1p=0.015, vol_20p=0.10, target_val=0.0)
        rr_ok = _make_regime_res(te_s.feature_vector, p_low=0.95, p_high=0.05)
        rr_unc = _make_regime_res(te_s.feature_vector, p_low=0.52, p_high=0.48)
        rr_smoothed = rr_ok.model_copy(update={"is_forward_filtered": False})

        ser = predict_forecast_series(
            art_rf,
            [
                te_s.feature_vector,
                _make_sample_2d(56, ret_1p=0.015, vol_20p=0.15, target_val=0.0).feature_vector,
            ],
            regime_results=[rr_ok, rr_unc],
        )
        assert ser.outputs[0].status == ForecastStatus.VALID
        assert ser.outputs[1].provenance.regime_fallback_used is True

        with pytest.raises(ForecastCausalityError, match="smoothed"):
            predict_forecast_series(art_rf, [te_s.feature_vector], regime_results=[rr_smoothed])
