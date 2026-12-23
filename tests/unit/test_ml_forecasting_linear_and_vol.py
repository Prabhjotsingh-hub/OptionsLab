"""Unit tests & oracles for Ridge, Logistic IRLS, Regime Ridge, and Volatility baselines."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from ml.features.enums import FeatureObservationStatus, FeatureUnit
from ml.features.models import FeatureObservation, FeatureProvenance, FeatureVector
from ml.forecasting import (
    AlignedTrainingSample,
    ForecastCausalityError,
    ForecastFitError,
    ForecastModelConfig,
    ForecastModelFamily,
    ForecastStatus,
    RegimeConditioningMode,
    fit_forecast_model,
    predict_forecast_series,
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

_NIFTY_ID = "NSE_INDEX:NIFTY 50"


def _make_sample_2d(
    idx: int,
    *,
    ret_1p: float,
    vol_20p: float,
    target_val: float,
    unit: TargetUnit = TargetUnit.LOG_RETURN,
    target_id: str = "fwd_log_ret_1p",
    regime: RegimeInferenceResult | None = None,
) -> AlignedTrainingSample:
    obs_ts = datetime(2024, 1, 1, 10, 0, tzinfo=UTC) + timedelta(days=idx)
    avail_ts = obs_ts + timedelta(minutes=90)
    issue_ts = obs_ts + timedelta(hours=2)
    t_start = obs_ts + timedelta(days=1)
    t_end = obs_ts + timedelta(days=2)
    lbl_avail = t_end + timedelta(hours=2)

    f_prov = FeatureProvenance(
        source_dataset_ids=("synth_lin",),
        source_names=("SYNTHETIC",),
        source_record_count=1,
        earliest_observation_utc=obs_ts,
        latest_observation_utc=obs_ts,
        max_available_at_utc=avail_ts,
        is_synthetic_source=True,
        input_checksum_sha256="a" * 64,
    )
    o_ret = FeatureObservation(
        feature_id="ret_log_1p",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=ret_1p,
        unit=FeatureUnit.LOG_RETURN,
        status=FeatureObservationStatus.VALID,
        provenance=f_prov,
    )
    o_vol = FeatureObservation(
        feature_id="vol_realized_ann_20p",
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        available_at_utc=avail_ts,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        value=vol_20p,
        unit=FeatureUnit.ANNUALIZED_VOLATILITY,
        status=FeatureObservationStatus.VALID,
        provenance=f_prov,
    )
    fv = FeatureVector(
        canonical_instrument_id=_NIFTY_ID,
        prediction_timestamp_utc=issue_ts,
        computed_at_utc=issue_ts,
        observations=(o_ret, o_vol),
    )
    t_prov = TargetProvenance(
        source_dataset_ids=("synth_lin",),
        source_names=("SYNTHETIC",),
        source_record_count=2,
        is_synthetic_source=True,
        corporate_action_policy_checked=True,
        input_checksum_sha256="b" * 64,
    )
    tgt = TargetObservation(
        target_id=target_id,
        version="1.0.0",
        canonical_instrument_id=_NIFTY_ID,
        observation_timestamp_utc=obs_ts,
        issue_timestamp_utc=issue_ts,
        target_start_utc=t_start,
        target_end_utc=t_end,
        label_available_at_utc=lbl_avail,
        value=target_val,
        unit=unit,
        status=TargetObservationStatus.VALID,
        provenance=t_prov,
    )
    return AlignedTrainingSample(
        sample_id=f"s_{idx:03d}",
        feature_vector=fv,
        target_observation=tgt,
        regime_result=regime,
    )


def _make_regime_res(
    fv: FeatureVector,
    *,
    p_low: float,
    p_high: float,
    forward_filtered: bool = True,
    status: RegimeInferenceStatus = RegimeInferenceStatus.VALID,
) -> RegimeInferenceResult:
    is_hi = p_high >= p_low
    lbl = (
        CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS
        if is_hi
        else CanonicalRegimeLabel.LOW_VOLATILITY
    )
    max_p = max(p_low, p_high)
    return RegimeInferenceResult(
        canonical_instrument_id=fv.canonical_instrument_id,
        observation_timestamp_utc=fv.observations[0].observation_timestamp_utc,
        available_at_utc=fv.prediction_timestamp_utc,
        inference_timestamp_utc=fv.prediction_timestamp_utc,
        model_family=RegimeModelFamily.FORWARD_FILTERED_HMM,
        model_version="1.0.0",
        artifact_id="hmm_art_001",
        status=status,
        raw_state_id="state_1" if is_hi else "state_0",
        canonical_state_id=1 if is_hi else 0,
        canonical_label=lbl,
        most_likely_regime=lbl,
        model_reported_max_probability=max_p,
        probability_vector=RegimeProbabilityVector(
            canonical_labels=(
                CanonicalRegimeLabel.LOW_VOLATILITY,
                CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS,
            ),
            probabilities=(p_low, p_high),
        ),
        is_uncertain=max_p < 0.65,
        is_forward_filtered=forward_filtered,
        provenance=RegimeProvenance(
            feature_versions={"ret_log_1p": "1.0.0", "vol_realized_ann_20p": "1.0.0"},
            model_artifact_id="hmm_art_001",
            training_end_utc=datetime(2023, 12, 31, tzinfo=UTC),
        ),
    )


class TestLinearAndLogisticBaselines:
    def test_ridge_regression_matches_closed_form_oracle_and_handles_collinearity(self) -> None:
        rng = np.random.default_rng(7)
        x1 = rng.normal(0.0, 0.02, size=40)
        # Collinear second predictor: exact affine function of x1
        x2 = 0.15 + 0.5 * x1
        y = 0.005 + 1.8 * x1 - 0.6 * x2 + rng.normal(0.0, 1e-4, size=40)

        samples = [
            _make_sample_2d(i, ret_1p=float(x1[i]), vol_20p=float(x2[i]), target_val=float(y[i]))
            for i in range(40)
        ]
        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg = ForecastModelConfig(
            model_id="ridge_test",
            model_family=ForecastModelFamily.RIDGE_REGRESSION,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            ridge_alpha=0.5,
            use_feature_scaling=True,
            min_training_samples=20,
        )
        # Purge 2 overlapping boundary bars so OOS test starts strictly after training max_lbl
        art = fit_forecast_model(samples[:28], config=cfg)

        # Verify against independent closed-form centered Ridge on the train-fitted RobustScaler
        assert art.preprocessing is not None
        x_tr = np.column_stack([x1[:28], x2[:28]])
        y_tr = y[:28]
        centers = np.asarray(art.preprocessing.centers, dtype=np.float64)
        scales = np.asarray(art.preprocessing.scales, dtype=np.float64)
        z_tr = (x_tr - centers) / scales
        zc = z_tr - z_tr.mean(axis=0)
        yc = y_tr - y_tr.mean()
        coef_oracle = np.linalg.solve(zc.T @ zc + 0.5 * np.eye(2), zc.T @ yc)
        int_oracle = float(y_tr.mean() - z_tr.mean(axis=0) @ coef_oracle)

        assert math.isclose(art.intercept, int_oracle, abs_tol=1e-12)
        assert math.isclose(art.coefficients["ret_log_1p"], float(coef_oracle[0]), abs_tol=1e-12)
        assert math.isclose(
            art.coefficients["vol_realized_ann_20p"], float(coef_oracle[1]), abs_tol=1e-12
        )

        # Verify train-only scaling on strictly OOS predictions (samples[30:])
        ser = predict_forecast_series(art, [s.feature_vector for s in samples[30:]])
        z_te = (np.column_stack([x1[30:], x2[30:]]) - centers) / scales
        y_oracle = int_oracle + z_te @ coef_oracle
        for out, exp in zip(ser.outputs, y_oracle, strict=True):
            assert math.isclose(out.point_prediction or 0.0, float(exp), abs_tol=1e-12)

    def test_logistic_regression_irls_optimality_and_single_class_failure(self) -> None:
        x1 = np.linspace(-2.0, 2.0, 40)
        x2 = np.cos(np.arange(40) * 0.5) * 0.3 + 0.15
        y_bin = np.array([1.0 if (0.8 * x1[i] - 0.1 * x2[i]) > 0.0 else 0.0 for i in range(40)])

        samples = [
            _make_sample_2d(
                i,
                ret_1p=float(x1[i]),
                vol_20p=float(x2[i]),
                target_val=float(y_bin[i]),
                unit=TargetUnit.BINARY_CLASS,
                target_id="fwd_dir_up_1p",
            )
            for i in range(40)
        ]
        spec_dir = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_dir_up_1p")
        )
        cfg = ForecastModelConfig(
            model_id="logit_test",
            model_family=ForecastModelFamily.LOGISTIC_REGRESSION,
            target_spec=spec_dir,
            feature_ids=("ret_log_1p", "vol_realized_ann_20p"),
            logistic_l2_penalty=0.25,
            logistic_max_iter=100,
            logistic_tol=1e-10,
            use_feature_scaling=True,
            min_training_samples=20,
        )
        art = fit_forecast_model(samples[:28], config=cfg)
        assert art.metadata.training_diagnostics["converged"] == 1.0
        assert art.metadata.training_diagnostics["grad_norm"] < 1e-8

        ser = predict_forecast_series(art, [s.feature_vector for s in samples[30:]])
        preds = [o.point_prediction or 0.0 for o in ser.outputs]
        assert all(0.0 < p < 1.0 for p in preds)
        assert preds[-1] > 0.9

        # Single-class training partition must fail loudly
        single_cls = [
            _make_sample_2d(
                i,
                ret_1p=float(x1[i]),
                vol_20p=0.15 + 0.002 * i,
                target_val=1.0,
                unit=TargetUnit.BINARY_CLASS,
                target_id="fwd_dir_up_1p",
            )
            for i in range(25)
        ]
        with pytest.raises(ForecastFitError, match="single class"):
            fit_forecast_model(single_cls, config=cfg)

    def test_regime_conditioned_ridge_probabilistic_mixture_and_fallback(self) -> None:
        # Distinct slopes in LOW_VOLATILITY (+2.0*x) vs HIGH_VOLATILITY_STRESS (-2.0*x)
        train_samples: list[AlignedTrainingSample] = []
        for i in range(40):
            x = 0.02 * math.sin(0.7 * i + 0.3)
            is_high = i >= 20
            slope = -2.0 if is_high else 2.0
            s_raw = _make_sample_2d(
                i, ret_1p=x, vol_20p=0.25 if is_high else 0.10, target_val=slope * x
            )
            rr = _make_regime_res(
                s_raw.feature_vector,
                p_low=0.05 if is_high else 0.95,
                p_high=0.95 if is_high else 0.05,
            )
            train_samples.append(s_raw.model_copy(update={"regime_result": rr}))

        spec_ret = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_log_ret_1p")
        )
        cfg = ForecastModelConfig(
            model_id="rc_ridge",
            model_family=ForecastModelFamily.REGIME_CONDITIONED_RIDGE,
            target_spec=spec_ret,
            feature_ids=("ret_log_1p",),
            ridge_alpha=1e-6,
            regime_conditioning_mode=RegimeConditioningMode.PROBABILISTIC_MIXTURES,
            min_regime_effective_weight=5.0,
            fallback_on_uncertain_regime=True,
            use_feature_scaling=False,
            min_training_samples=20,
        )
        art = fit_forecast_model(train_samples, config=cfg)
        assert (
            art.regime_coefficients[CanonicalRegimeLabel.LOW_VOLATILITY.value]["ret_log_1p"] > 1.5
        )
        assert (
            art.regime_coefficients[CanonicalRegimeLabel.HIGH_VOLATILITY_STRESS.value]["ret_log_1p"]
            < -1.5
        )

        # Test samples strictly after train max_lbl (idx 42+)
        s_te_low = _make_sample_2d(45, ret_1p=0.03, vol_20p=0.10, target_val=0.06)
        s_te_hi = _make_sample_2d(46, ret_1p=0.03, vol_20p=0.25, target_val=-0.06)
        s_te_unc = _make_sample_2d(47, ret_1p=0.03, vol_20p=0.18, target_val=0.0)
        s_te_sm = _make_sample_2d(48, ret_1p=0.03, vol_20p=0.18, target_val=0.0)

        rr_low = _make_regime_res(s_te_low.feature_vector, p_low=0.95, p_high=0.05)
        rr_hi = _make_regime_res(s_te_hi.feature_vector, p_low=0.05, p_high=0.95)
        rr_unc = _make_regime_res(s_te_unc.feature_vector, p_low=0.52, p_high=0.48)
        rr_sm = _make_regime_res(s_te_sm.feature_vector, p_low=0.9, p_high=0.1).model_copy(
            update={"is_forward_filtered": False}
        )

        ser = predict_forecast_series(
            art,
            [s_te_low.feature_vector, s_te_hi.feature_vector, s_te_unc.feature_vector],
            regime_results=[rr_low, rr_hi, rr_unc],
        )
        assert (ser.outputs[0].point_prediction or 0.0) > 0.04
        assert (ser.outputs[1].point_prediction or 0.0) < -0.04
        # Uncertain fell back to pooled unconditional ridge
        assert ser.outputs[2].status == ForecastStatus.VALID
        assert ser.outputs[2].provenance.regime_fallback_used is True

        # Smoothed (non-forward-filtered) regime must be rejected strictly
        with pytest.raises(ForecastCausalityError, match="smoothed"):
            predict_forecast_series(art, [s_te_sm.feature_vector], regime_results=[rr_sm])


class TestVolatilityBaselinesAndRiskMetricsEWMA:
    def test_ewma_volatility_matches_manual_riskmetrics_loop(self) -> None:
        rets = [0.01, -0.02, 0.015, -0.005, 0.025, -0.01, 0.03, -0.025, 0.008, -0.012, 0.02, 0.01]
        all_samples = [
            _make_sample_2d(
                i,
                ret_1p=rets[i],
                vol_20p=0.18,
                target_val=0.20,
                unit=TargetUnit.ANNUALIZED_VOLATILITY,
                target_id="fwd_rv_ann_5p",
            )
            for i in range(12)
        ]
        lam = 0.94
        spec_rv = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p")
        )
        cfg = ForecastModelConfig(
            model_id="ewma_094",
            model_family=ForecastModelFamily.EWMA_VOLATILITY,
            target_spec=spec_rv,
            feature_ids=("ret_log_1p",),
            ewma_decay_lambda=lam,
            ewma_return_feature_id="ret_log_1p",
            min_training_samples=5,
        )
        # Purge 2 days between train[0..6] and OOS[9..11] so issue_ts > max_lbl
        art = fit_forecast_model(all_samples[:7], config=cfg)

        seed_var = max(float(np.mean(np.square(rets[:7]))), 1e-12)
        assert math.isclose(art.scalar_state or 0.0, seed_var, rel_tol=1e-14)

        ser = predict_forecast_series(art, [s.feature_vector for s in all_samples[9:]])
        v = seed_var
        for i, out in enumerate(ser.outputs):
            r = rets[9 + i]
            v = lam * v + (1.0 - lam) * (r * r)
            expected_ann_vol = math.sqrt(252.0 * v)
            assert math.isclose(out.point_prediction or 0.0, expected_ann_vol, rel_tol=1e-12)

    def test_hv_persistence_and_ar1_volatility_baselines(self) -> None:
        samples = [
            _make_sample_2d(
                i,
                ret_1p=0.005 * ((-1) ** i),
                vol_20p=0.12 + 0.01 * (i % 5),
                target_val=0.13 + 0.009 * (i % 5),
                unit=TargetUnit.ANNUALIZED_VOLATILITY,
                target_id="fwd_rv_ann_5p",
            )
            for i in range(30)
        ]
        spec_rv = TargetSpecification.from_definition(
            DEFAULT_TARGET_CATALOG.resolve("fwd_rv_ann_5p")
        )
        cfg_pers = ForecastModelConfig(
            model_id="hv_pers",
            model_family=ForecastModelFamily.HISTORICAL_VOL_PERSISTENCE,
            target_spec=spec_rv,
            feature_ids=("vol_realized_ann_20p",),
            ar_vol_feature_id="vol_realized_ann_20p",
            min_training_samples=10,
        )
        # Train on [:18], evaluate OOS on [20:]
        art_p = fit_forecast_model(samples[:18], config=cfg_pers)
        ser_p = predict_forecast_series(art_p, [s.feature_vector for s in samples[20:]])
        for out, samp in zip(ser_p.outputs, samples[20:], strict=True):
            assert math.isclose(
                out.point_prediction or 0.0,
                samp.feature_vector.get("vol_realized_ann_20p").value or 0.0,
                rel_tol=1e-14,
            )

        cfg_ar1 = ForecastModelConfig(
            model_id="ar1_vol",
            model_family=ForecastModelFamily.AR1_VOLATILITY,
            target_spec=spec_rv,
            feature_ids=("vol_realized_ann_20p",),
            ar_vol_feature_id="vol_realized_ann_20p",
            ridge_alpha=0.1,
            min_training_samples=10,
        )
        art_ar = fit_forecast_model(samples[:18], config=cfg_ar1)
        assert art_ar.preprocessing is not None
        x_tr_v = np.array(
            [s.feature_vector.get("vol_realized_ann_20p").value for s in samples[:18]],
            dtype=np.float64,
        )[:, None]
        y_tr_v = np.array(
            [s.target_observation.value for s in samples[:18]],
            dtype=np.float64,
        )
        c_v = np.asarray(art_ar.preprocessing.centers, dtype=np.float64)
        s_v = np.asarray(art_ar.preprocessing.scales, dtype=np.float64)
        z_v = (x_tr_v - c_v) / s_v
        zc_v = z_v - z_v.mean(axis=0)
        yc_v = y_tr_v - y_tr_v.mean()
        w_v = np.linalg.solve(zc_v.T @ zc_v + 0.1 * np.eye(1), zc_v.T @ yc_v)
        int_v = float(y_tr_v.mean() - z_v.mean(axis=0) @ w_v)
        assert math.isclose(art_ar.intercept, int_v, abs_tol=1e-12)
        assert math.isclose(
            art_ar.coefficients["vol_realized_ann_20p"], float(w_v[0]), abs_tol=1e-12
        )

        ser_ar = predict_forecast_series(art_ar, [s.feature_vector for s in samples[20:]])
        assert all((o.point_prediction or 0.0) > 0.0 for o in ser_ar.outputs)

        # Constant feature dispersion translates cleanly to ForecastFitError
        const_samples = [
            _make_sample_2d(
                i,
                ret_1p=0.01,
                vol_20p=0.15,
                target_val=0.15,
                unit=TargetUnit.ANNUALIZED_VOLATILITY,
                target_id="fwd_rv_ann_5p",
            )
            for i in range(15)
        ]
        with pytest.raises(ForecastFitError, match="preprocessing failed"):
            fit_forecast_model(const_samples, config=cfg_ar1)
